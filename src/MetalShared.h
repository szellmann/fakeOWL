// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the Metal backend's host side (Metal.mm) passes to its GPU runtime
// (MetalRuntime.metal): one buffer per launch, starting with a
// MetalLaunch. GPU addresses are uint64_t on the host and device pointers
// in the runtime.

#ifdef __METAL_VERSION__
#include <metal_raytracing>
#define FAKE_OWL_GPU_PTR(T) device const T*
#define FAKE_OWL_CONSTANT constant
#define FAKE_OWL_INSTANCE_ACCEL ::metal::raytracing::instance_acceleration_structure
#define FAKE_OWL_TEXTURE2D ::metal::texture2d<float>
#define FAKE_OWL_TEXTURE3D ::metal::texture3d<float>
#define FAKE_OWL_SAMPLER ::metal::sampler
#define FAKE_OWL_PROGRAM_TABLE ::metal::visible_function_table<void(thread void*)>
#else
#include <cstdint>
#define FAKE_OWL_GPU_PTR(T) uint64_t
#define FAKE_OWL_CONSTANT
#define FAKE_OWL_INSTANCE_ACCEL uint64_t // MTLResourceID
#define FAKE_OWL_TEXTURE2D uint64_t
#define FAKE_OWL_TEXTURE3D uint64_t
#define FAKE_OWL_SAMPLER uint64_t
#define FAKE_OWL_PROGRAM_TABLE uint64_t // MTLResourceID
#endif

namespace fake
{
    namespace metal
    {
        // A program and its SBT data
        struct Record
        {
            FAKE_OWL_GPU_PTR(void) sbtData;
            uint32_t programId; // 0: none
            uint32_t pad;
        };

        // The programs and SBT data of a geometry for one ray type
        struct HitRecord
        {
            FAKE_OWL_GPU_PTR(void) sbtData;
            uint32_t closestHit; // program ids, 0: none
            uint32_t anyHit;
            uint32_t intersection;
            uint32_t pad;
        };

        // An instance of a group of geometries, with hit records per
        // geometry and ray type: hit[geomIndex * numRayTypes + rayType]
        // (groups of geometries: one identity instance)
        struct Instance
        {
            FAKE_OWL_GPU_PTR(HitRecord) hit;
            uint32_t numGeoms;
            uint32_t instID; // ~0: not instanced
            // Instances of instance groups: the group's traversable (hit
            // records are its instances'); ~0 otherwise
            uint32_t child;
            uint32_t pad;
            // 3x4, column-major (as optixGet*TransformMatrix()), relative
            // to the instance group
            float objectToWorld[12];
            float worldToObject[12];
        };

        // Instance groups may nest: levels of instances, plus the
        // primitives' (OptiX allows more, Metal needs a limit)
        enum : uint32_t { MaxAccelLevels = 8 };

        enum TraversableKind : uint32_t
        {
            TkNone,
            TkGeoms,     // a group of geometries (traced through one identity instance)
            TkInstances, // a group of instances
        };

        // A traversable (fakeOwl's TraversableHandle::index); its
        // instance accel's instance i is instances[i]
        struct Traversable
        {
            FAKE_OWL_INSTANCE_ACCEL accel;
            FAKE_OWL_GPU_PTR(Instance) instances;
            uint32_t kind;
            uint32_t numInstances;
        };

        // A texture (fakeOwl's texture registry entry; 1D textures are 2D
        // textures of height 1)
        struct Texture
        {
            FAKE_OWL_TEXTURE2D texture2D;
            FAKE_OWL_TEXTURE3D texture3D;
            FAKE_OWL_SAMPLER sampler;
            uint32_t dims; // 0: none
            uint32_t pad;
        };

        // Arguments of the bounds kernel
        // A region of the host's malloc heap, as a Metal buffer: device
        // code moves the pointers it loads from memory that point into a
        // region to the region's GPU address
        struct HeapRegion
        {
            uint64_t host;
            uint64_t gpu;
            uint64_t size;
        };

        struct BoundsArgs
        {
            uint32_t programId;
            uint32_t primCount;
        };

        struct MetalLaunch
        {
            Record rayGen;
            FAKE_OWL_GPU_PTR(Record) miss; // one per ray type
            FAKE_OWL_GPU_PTR(Traversable) traversables;
            FAKE_OWL_GPU_PTR(void) launchParams;
            FAKE_OWL_GPU_PTR(Texture) textures;
            // texture handles are host addresses of the registry entries
            uint64_t textureHandleBase;
            uint32_t textureHandleStride;
            uint32_t numTextures;
            uint32_t numMiss;
            uint32_t numTraversables;
            uint32_t numRayTypes;
            uint32_t launchDims[2];
            uint32_t pad;
            // The heap, sorted by host address (see HeapRegion)
            FAKE_OWL_GPU_PTR(HeapRegion) heap;
            // GPU addresses of the heap regions: pointers in this range are
            // translated already (size 0 if host addresses fall into it)
            uint64_t heapGpuStart;
            uint64_t heapGpuSize;
            uint32_t numHeapRegions;
            // Device printf: records after a header (PrintfLog), that the
            // host prints after the launch; nullptr: no printing
            uint32_t logCapacity;
            FAKE_OWL_GPU_PTR(uint8_t) log;
            // Launches with programs of several modules (pipelines made
            // with fakeOwlCrossModule set): program ids are indices into
            // this table of the programs' visible functions (except the ray
            // generation program's: it is in the pipeline's library)
            FAKE_OWL_PROGRAM_TABLE programs;
            // Launches with frames (pipelines made with fakeOwlFrames
            // set): the GPU addresses of the frame stacks, which pointers
            // loaded from memory may point into (not translated)
            uint64_t stackGpuStart;
            uint64_t stackGpuSize;
            // The arena (Metal.mm: Arena), where device memory is: its
            // host addresses (size 0: don't use this), and what to add to
            // pointers into each of its slots to get GPU pointers
            uint64_t arenaStart;
            uint64_t arenaSize;
            FAKE_OWL_GPU_PTR(uint64_t) arenaOffsets;
        };

        constexpr FAKE_OWL_CONSTANT uint32_t ArenaSlotShift = 25; // 32 MB

        // Program calls get frames, for their stack variables that are
        // stored in memory, from a per-thread stack in device memory
        // (fake_owl_air: moveEscapingAllocas()). Launches with frames run
        // in tiles of rows, so that the stacks of a tile's threads fit into
        // the stack buffer; thread (x, y) of a tile is launch index
        // origin + (x, y), its stack starts at stack + (y * launchDims[0]
        // + x) * stackSize
        struct FrameArgs
        {
            FAKE_OWL_GPU_PTR(uint8_t) stack;
            FAKE_OWL_GPU_PTR(uint32_t) overflow; // set if a stack overflowed
            uint32_t origin[2];
            uint32_t stackSize;
            uint32_t pad;
        };

        // Arguments of the kernel launch: kernel threads run in one linear
        // grid, block after block
        struct KernelLaunch
        {
            uint32_t grid[3];
            uint32_t block[3];
            uint32_t firstThread; // of the tile (launches with frames)
            uint32_t pad;
        };

        // The log starts with the number of bytes used, records follow:
        // a PrintfRecord, the format (zero terminated, padded to 8), then
        // the arguments, each a PrintfArg (strings: followed by their
        // characters, zero terminated, padded to 8)
        struct PrintfRecord
        {
            uint32_t size; // with format and arguments
            uint32_t numArgs;
        };

        enum PrintfArgKind { PaInt = 1, PaFloat = 2, PaString = 3 };

        struct PrintfArg
        {
            uint32_t kind;
            uint32_t length; // strings: of the characters that follow
            uint64_t bits;   // ints and floats
        };

        enum : uint32_t { PrintfLogHeader = 16, PrintfMaxString = 256 };
    } // metal
} // fake
