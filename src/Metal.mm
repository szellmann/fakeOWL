// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <malloc/malloc.h>
#include <unistd.h>

#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "Accel.h"
#include "ClosestHit.h"
#include "Context.h"
#include "Geom.h"
#include "Logging.h"
#include "Metal.h"
#include "MetalShared.h"
#include "Miss.h"
#include "Module.h"
#include "Params.h"
#include "RayGen.h"
#include "TextureBackend.h"
#include "Trace.h"

namespace fake
{
    namespace metal
    {
        namespace
        {
            id<MTLDevice> device()
            {
                static id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                return dev;
            }

            id<MTLCommandQueue> queue()
            {
                static id<MTLCommandQueue> q = [device() newCommandQueue];
                return q;
            }

            struct ModuleData
            {
                id<MTLLibrary> library;
                id<MTLComputePipelineState> pipeline;
            };

            // Makes host memory that pointers in SBT data and launch params
            // point to visible to the GPU, for the duration of one launch.
            // Host memory comes from malloc (also cudaMalloc and OWL's
            // buffers): page aligned allocations (the large ones) are used
            // directly, others are copied in and out.
            class HostMemory
            {
            public:
                // GPU address for a host pointer; values that are not
                // pointers to the start of a malloc'd block stay as they are
                uint64_t translate(uint64_t value)
                {
                    if (value == 0)
                        return 0;

                    auto it = blocks.find(value);
                    if (it != blocks.end())
                        return it->second.buffer.gpuAddress;

                    void* ptr = (void*)value;
                    size_t size = malloc_size(ptr);
                    if (size == 0)
                        return value;

                    size_t page = size_t(getpagesize());
                    Block block;
                    if (value % page == 0)
                    {
                        block.buffer = [device() newBufferWithBytesNoCopy:ptr
                                                                   length:(size + page - 1) / page * page
                                                                  options:MTLResourceStorageModeShared
                                                              deallocator:nil];
                    }
                    if (block.buffer == nil)
                    {
                        block.buffer = [device() newBufferWithBytes:ptr
                                                             length:size
                                                            options:MTLResourceStorageModeShared];
                        block.copyBack = true;
                        block.size = size;
                    }
                    blocks[value] = block;
                    return block.buffer.gpuAddress;
                }

                void use(id<MTLComputeCommandEncoder> encoder)
                {
                    for (auto& [ptr, block] : blocks)
                        [encoder useResource:block.buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                }

                void copyBack()
                {
                    for (auto& [ptr, block] : blocks)
                        if (block.copyBack)
                            std::memcpy((void*)ptr, block.buffer.contents, block.size);
                }

            private:
                struct Block
                {
                    id<MTLBuffer> buffer = nil;
                    bool copyBack = false;
                    size_t size = 0;
                };
                std::map<uint64_t, Block> blocks;
            };

            // Collects a launch's data (MetalLaunch, records, SBT data and
            // launch params) in one buffer
            class LaunchData
            {
            public:
                size_t add(const void* data, size_t size)
                {
                    size_t offset = (bytes.size() + 15) & ~size_t(15);
                    bytes.resize(offset + size);
                    if (data != nullptr)
                        std::memcpy(bytes.data() + offset, data, size);
                    return offset;
                }

                // A program's variables, with pointers made visible to the GPU
                size_t add(const VarDecl* vars, HostMemory& memory)
                {
                    size_t offset = add(vars->dataPtr, vars->sizeOfVarStruct);
                    for (const OWLVarDecl& var : vars->inputVars)
                    {
                        if (var.type != OWL_RAW_POINTER && var.type != OWL_BUFPTR)
                            continue;
                        uint64_t value;
                        std::memcpy(&value, bytes.data() + offset + var.offset, sizeof(value));
                        value = memory.translate(value);
                        std::memcpy(bytes.data() + offset + var.offset, &value, sizeof(value));
                    }
                    return offset;
                }

                template <typename T>
                T& at(size_t offset)
                {
                    return *(T*)(bytes.data() + offset);
                }

                std::vector<uint8_t> bytes;
            };
        } // namespace

        // Acceleration structure of a group; registers itself as its
        // traversable's accessor
        class Accel : public fake::Accel
        {
        public:
            Accel()
            {
                fake::Traversable traversable;
                traversable.accessor = this;
                traversableHandle = registerTraversable(traversable);
                live().insert(this);
            }

            ~Accel()
            {
                live().erase(this);
            }

            // Accessors of traversables may outlive their accels (see
            // InstanceGroup)
            static std::set<const Accel*>& live()
            {
                static std::set<const Accel*> accels;
                return accels;
            }

            void reset(UserGeom**, std::size_t numUserGeoms) override
            {
                if (numUserGeoms > 0)
                    FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: user geometry is not supported yet";
                geoms.clear();
                kind = TkNone;
            }

            void reset(TrianglesGeom** triGeoms, std::size_t numTriGeoms) override
            {
                geoms.assign(triGeoms, triGeoms + numTriGeoms);
                kind = TkTriangles;
            }

            void reset(Accel::SP*, unsigned*, float*, std::size_t numChildren) override
            {
                // A single identity instance is skipped (InstanceGroup)
                if (numChildren > 1)
                    FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: instances are not supported yet";
                geoms.clear();
                kind = TkNone;
            }

            void build() override
            {
                accel = nil;
                if (kind != TkTriangles || geoms.empty())
                    return;

                @autoreleasepool
                {
                    // Vertices and indices are copied, as OWL buffers have
                    // arbitrary offsets and strides
                    NSMutableArray* descriptors = [NSMutableArray array];
                    for (TrianglesGeom* geom : geoms)
                    {
                        size_t numVertices = geom->getVertexCount();
                        size_t numTriangles = geom->getIndexCount();
                        id<MTLBuffer> vertices = [device() newBufferWithLength:std::max<size_t>(numVertices, 1) * 12
                                                                       options:MTLResourceStorageModeShared];
                        id<MTLBuffer> indices = [device() newBufferWithLength:std::max<size_t>(numTriangles, 1) * 12
                                                                      options:MTLResourceStorageModeShared];
                        float* v = (float*)vertices.contents;
                        for (size_t i = 0; i < numVertices; ++i)
                        {
                            owl::vec3f p = geom->getVertex(i);
                            v[i * 3] = p.x;
                            v[i * 3 + 1] = p.y;
                            v[i * 3 + 2] = p.z;
                        }
                        uint32_t* idx = (uint32_t*)indices.contents;
                        for (size_t i = 0; i < numTriangles; ++i)
                        {
                            owl::vec3i t = geom->getIndex(i);
                            idx[i * 3] = uint32_t(t.x);
                            idx[i * 3 + 1] = uint32_t(t.y);
                            idx[i * 3 + 2] = uint32_t(t.z);
                        }

                        MTLAccelerationStructureTriangleGeometryDescriptor* d
                                = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                        d.vertexBuffer = vertices;
                        d.vertexStride = 12;
                        d.vertexFormat = MTLAttributeFormatFloat3;
                        d.indexBuffer = indices;
                        d.indexType = MTLIndexTypeUInt32;
                        d.triangleCount = numTriangles;
                        d.opaque = YES;
                        [descriptors addObject:d];
                    }

                    MTLPrimitiveAccelerationStructureDescriptor* desc
                            = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                    desc.geometryDescriptors = descriptors;

                    MTLAccelerationStructureSizes sizes = [device() accelerationStructureSizesWithDescriptor:desc];
                    accel = [device() newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                    id<MTLBuffer> scratch = [device() newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 1)
                                                                  options:MTLResourceStorageModePrivate];
                    id<MTLCommandBuffer> commands = [queue() commandBuffer];
                    id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
                    [encoder buildAccelerationStructure:accel descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
                    [encoder endEncoding];
                    [commands commit];
                    [commands waitUntilCompleted];
                    if (commands.error != nil)
                    {
                        FAKE_LOG(fake::logging::Level::Error) << "Metal acceleration structure build failed: "
                                                              << commands.error.localizedDescription.UTF8String;
                        accel = nil;
                    }
                }
            }

            void refit() override
            {
                build();
            }

            TraversableKind kind = TkNone;
            std::vector<TrianglesGeom*> geoms;
            id<MTLAccelerationStructure> accel = nil;
        };

        void* loadModule(const char* path)
        {
            @autoreleasepool
            {
                NSError* error = nil;
                id<MTLLibrary> library = [device() newLibraryWithURL:[NSURL fileURLWithPath:@(path)]
                                                               error:&error];
                if (library == nil)
                {
                    FAKE_LOG(fake::logging::Level::Error) << "Could not load metallib " << path << ": "
                                                          << error.localizedDescription.UTF8String;
                    return nullptr;
                }

                id<MTLFunction> function = [library newFunctionWithName:@"fakeOwlLaunch"];
                id<MTLComputePipelineState> pipeline = function == nil ? nil
                        : [device() newComputePipelineStateWithFunction:function error:&error];
                if (pipeline == nil)
                {
                    FAKE_LOG(fake::logging::Level::Error) << "Could not create the launch pipeline for " << path
                            << (error != nil ? std::string(": ") + error.localizedDescription.UTF8String : "");
                    return nullptr;
                }

                return new ModuleData{ library, pipeline };
            }
        }

        void releaseModule(void* handle)
        {
            delete (ModuleData*)handle;
        }

        void launch(Module* module, RayGen* rayGen, int w, int h, Params* params)
        {
            @autoreleasepool
            {
                ModuleData* md = (ModuleData*)module->handle;
                HostMemory memory;
                LaunchData data;

                size_t launchOffset = data.add(nullptr, sizeof(MetalLaunch));

                std::vector<Miss*> miss;
                for (int i = 0; module->haveMissProg(i); ++i)
                    miss.push_back(module->getMissProg(i));
                size_t missOffset = data.add(nullptr, sizeof(Record) * miss.size());

                std::vector<size_t> missData(miss.size());
                for (size_t i = 0; i < miss.size(); ++i)
                    if (miss[i] != nullptr && miss[i]->isValid())
                        missData[i] = data.add(miss[i], memory);
                size_t rayGenData = data.add(rayGen, memory);
                size_t paramsData = params != nullptr ? data.add(params, memory) : 0;

                // Traversables with the closest-hit programs and SBT data
                // of their geometries
                uint32_t numRayTypes = uint32_t(std::max(rayGen->getContext()->getRayTypeCount(), 1));
                size_t numTraversables = getNumTraversables();
                const fake::Traversable* traversables = getTraversableList();
                size_t traversablesOffset = data.add(nullptr, sizeof(Traversable) * numTraversables);
                std::vector<const Accel*> accels(numTraversables, nullptr);
                std::vector<size_t> hitOffsets(numTraversables);
                std::vector<std::vector<size_t>> geomData(numTraversables);
                std::map<const Geom*, size_t> geomDataOffsets;
                for (size_t i = 0; i < numTraversables; ++i)
                {
                    const Accel* a = (const Accel*)traversables[i].accessor;
                    if (a == nullptr || !Accel::live().count(a) || a->accel == nil)
                        continue;
                    accels[i] = a;
                    hitOffsets[i] = data.add(nullptr, sizeof(Record) * a->geoms.size() * numRayTypes);
                    for (const TrianglesGeom* g : a->geoms)
                    {
                        auto it = geomDataOffsets.find(g);
                        if (it == geomDataOffsets.end())
                            it = geomDataOffsets.emplace(g, data.add(g, memory)).first;
                        geomData[i].push_back(it->second);
                    }
                }

                id<MTLBuffer> buffer = [device() newBufferWithLength:data.bytes.size()
                                                             options:MTLResourceStorageModeShared];
                uint64_t base = buffer.gpuAddress;

                MetalLaunch& launch = data.at<MetalLaunch>(launchOffset);
                launch.rayGen.sbtData = base + rayGenData;
                launch.rayGen.programId = uint32_t(uintptr_t(rayGen->entryPointSym));
                launch.miss = base + missOffset;
                launch.numMiss = uint32_t(miss.size());
                launch.launchParams = params != nullptr ? base + paramsData : 0;
                launch.traversables = base + traversablesOffset;
                launch.numTraversables = uint32_t(numTraversables);
                launch.numRayTypes = numRayTypes;
                for (size_t i = 0; i < numTraversables; ++i)
                {
                    const Accel* a = accels[i];
                    if (a == nullptr)
                        continue;
                    Traversable& t = data.at<Traversable>(traversablesOffset + i * sizeof(Traversable));
                    t.accel = a->accel.gpuResourceID._impl;
                    t.kind = a->kind;
                    t.numGeoms = uint32_t(a->geoms.size());
                    t.hit = base + hitOffsets[i];
                    for (size_t g = 0; g < a->geoms.size(); ++g)
                        for (uint32_t rt = 0; rt < numRayTypes; ++rt)
                        {
                            ClosestHit* ch = a->geoms[g]->getClosestHitProg(int(rt));
                            Record& rec = data.at<Record>(hitOffsets[i] + (g * numRayTypes + rt) * sizeof(Record));
                            rec.sbtData = base + geomData[i][g];
                            rec.programId = ch != nullptr && ((Program*)ch)->isValid()
                                    ? uint32_t(uintptr_t(((Program*)ch)->entryPointSym)) : 0;
                        }
                }
                launch.launchDims[0] = uint32_t(w);
                launch.launchDims[1] = uint32_t(h);
                for (size_t i = 0; i < miss.size(); ++i)
                {
                    Record& record = data.at<Record>(missOffset + i * sizeof(Record));
                    if (miss[i] != nullptr && miss[i]->isValid())
                    {
                        record.sbtData = base + missData[i];
                        record.programId = uint32_t(uintptr_t(miss[i]->entryPointSym));
                    }
                }
                std::memcpy(buffer.contents, data.bytes.data(), data.bytes.size());

                id<MTLCommandBuffer> commands = [queue() commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                [encoder setComputePipelineState:md->pipeline];
                [encoder setBuffer:buffer offset:launchOffset atIndex:0];
                [encoder useResource:buffer usage:MTLResourceUsageRead];
                for (const Accel* a : accels)
                    if (a != nullptr)
                        [encoder useResource:a->accel usage:MTLResourceUsageRead];
                memory.use(encoder);
                [encoder dispatchThreads:MTLSizeMake(NSUInteger(w), NSUInteger(h), 1)
                   threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [encoder endEncoding];
                [commands commit];
                [commands waitUntilCompleted];

                if (commands.error != nil)
                    FAKE_LOG(fake::logging::Level::Error) << "Metal launch failed: "
                                                          << commands.error.localizedDescription.UTF8String;
                memory.copyBack();
            }
        }

    } // metal

    Accel::SP createAccel()
    {
        return std::make_shared<metal::Accel>();
    }

    //--- Textures: not supported yet ---------------------

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat, uint32_t, uint32_t, const void*,
            OWLTextureFilterMode, OWLTextureAddressMode, OWLTextureColorSpace, uint32_t)
    {
        return nullptr;
    }

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat, uint32_t, uint32_t, uint32_t, const void*,
            OWLTextureFilterMode, OWLTextureAddressMode, OWLTextureColorSpace, uint32_t)
    {
        return nullptr;
    }

    std::unique_ptr<ArrayStorage> createArrayStorage(unsigned, size_t, size_t)
    {
        return nullptr;
    }

    void sampleTexture1D(float4& result, cudaTextureObject_t, float)
    {
        result = { 0.f, 0.f, 0.f, 0.f };
    }

    void sampleTexture2D(float4& result, cudaTextureObject_t, float, float)
    {
        result = { 0.f, 0.f, 0.f, 0.f };
    }

    void sampleTexture3D(float& result, cudaTextureObject_t, float, float, float)
    {
        result = 0.f;
    }

    void sampleTexture3D(float4& result, cudaTextureObject_t, float, float, float)
    {
        result = { 0.f, 0.f, 0.f, 0.f };
    }
} // fake
