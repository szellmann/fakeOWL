// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <malloc/malloc.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <memory>
#include <mutex>
#include <set>
#include <system_error>
#include <tuple>
#include <vector>

#include "Accel.h"
#include "AnyHit.h"
#include "Bounds.h"
#include "ClosestHit.h"
#include "Context.h"
#include "Geom.h"
#include "Intersect.h"
#include "Logging.h"
#include "Metal.h"
#include "MetalShared.h"
#include "Miss.h"
#include "Module.h"
#include "Params.h"
#include "RayGen.h"
#include "Texture.h"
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

            // Whether device code may follow pointers to memory of the C
            // library (malloc, new), not only to device memory. CUDA doesn't
            // allow that, and it makes launches slower
            // (FAKE_OWL_METAL_HEAP_POINTERS=1: yes)
            bool heapPointers()
            {
                static const char* env = getenv("FAKE_OWL_METAL_HEAP_POINTERS");
                static const bool result = env != nullptr && *env != 0 && *env != '0';
                return result;
            }

            // Device memory (cudaMalloc, OWL buffers): host memory in one
            // range of addresses, so that device code finds the GPU address
            // of a pointer with a table lookup (fakeOwlTranslatePointer()).
            // The range is reserved, and divided into slots; memory comes
            // from chunks of one or more slots, each a Metal buffer. An
            // allocation is in one chunk, as GPU addresses are only
            // contiguous there. Large allocations get their own.
            class Arena
            {
            public:
                static Arena& get()
                {
                    // (never destroyed: static objects may free memory later)
                    static Arena* arena = new Arena;
                    return *arena;
                }

                void* alloc(size_t n)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (n > size_t(MaxSlots) << ArenaSlotShift)
                        return nullptr;
                    n = (std::max<size_t>(n, 1) + Alignment - 1) / Alignment * Alignment;
                    if (n <= SlotSize / 2)
                        for (auto& [slot, c] : chunks)
                            if (c.shared)
                                if (void* p = take(slot, c, n))
                                    return p;
                    bool shared = n <= SlotSize / 2;
                    size_t bytes = shared ? SlotSize : (n + vm_page_size - 1) / vm_page_size * vm_page_size;
                    uint32_t numSlots = uint32_t((bytes + SlotSize - 1) >> ArenaSlotShift);
                    uint32_t slot = findSlots(numSlots);
                    if (slot != ~0u && mprotect(base + slot * SlotSize, bytes, PROT_READ | PROT_WRITE) == 0)
                    {
                        Chunk& c = chunks[slot];
                        c.bytes = bytes;
                        c.numSlots = numSlots;
                        c.shared = shared;
                        c.free[0] = bytes;
                        return take(slot, c, n);
                    }
                    // Full: with heapPointers(), other memory works, too
                    void* p = nullptr;
                    return heapPointers() && posix_memalign(&p, Alignment, n) == 0 ? p : nullptr;
                }

                void free(void* p)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    size_t offset = size_t((char*)p - base);
                    if (p == nullptr || base == nullptr || offset >= size_t(MaxSlots) << ArenaSlotShift)
                    {
                        ::free(p);
                        return;
                    }
                    auto it = std::prev(chunks.upper_bound(uint32_t(offset >> ArenaSlotShift)));
                    Chunk& c = it->second;
                    size_t start = offset - it->first * SlotSize;
                    auto u = c.used.find(start);
                    if (u == c.used.end())
                    {
                        FAKE_LOG(fake::logging::Level::Error) << "Metal backend: freeing device memory that isn't allocated";
                        return;
                    }
                    size_t size = u->second;
                    c.used.erase(u);
                    if (c.used.empty() && !(c.shared && keepChunk(it->first)))
                    {
                        // Give the memory back, keep the addresses
                        void* m = base + it->first * SlotSize;
                        c.buffer = nil;
                        mmap(m, c.bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE | MAP_FIXED, -1, 0);
                        chunks.erase(it);
                        return;
                    }
                    auto next = c.free.lower_bound(start);
                    if (next != c.free.end() && next->first == start + size)
                    {
                        size += next->second;
                        next = c.free.erase(next);
                    }
                    if (next != c.free.begin())
                    {
                        auto prev = std::prev(next);
                        if (prev->first + prev->second == start)
                        {
                            prev->second += size;
                            return;
                        }
                    }
                    c.free[start] = size;
                }

                // Adds the chunks to the table of heap regions
                void addRegions(std::vector<HeapRegion>& table)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    for (auto& [slot, c] : chunks)
                    {
                        void* m = base + slot * SlotSize;
                        if (c.buffer == nil)
                            c.buffer = [device() newBufferWithBytesNoCopy:m
                                                                   length:c.bytes
                                                                  options:MTLResourceStorageModeShared
                                                              deallocator:nil];
                        if (c.buffer != nil)
                            table.push_back({ uint64_t(m), c.buffer.gpuAddress, c.bytes });
                        else
                            FAKE_LOG(fake::logging::Level::Error) << "Metal backend: could not make a buffer of "
                                                                  << c.bytes << " bytes of device memory";
                    }
                }

                void use(id<MTLComputeCommandEncoder> encoder)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    for (auto& [slot, c] : chunks)
                        if (c.buffer != nil)
                            [encoder useResource:c.buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                }

                uint64_t start() const { return uint64_t(base); }

                // Per slot, up to the last used one: what to add to pointers
                // (table: with addRegions()'s)
                std::vector<uint64_t> offsets(const std::vector<HeapRegion>& table) const
                {
                    std::vector<uint64_t> result;
                    for (const HeapRegion& r : table)
                    {
                        uint64_t offset = r.host - start();
                        if (base == nullptr || offset >= uint64_t(MaxSlots) << ArenaSlotShift)
                            continue;
                        size_t end = size_t((offset + r.size + SlotSize - 1) >> ArenaSlotShift);
                        if (result.size() < end)
                            result.resize(end, 0);
                        for (size_t slot = size_t(offset >> ArenaSlotShift); slot < end; ++slot)
                            result[slot] = r.gpu - r.host;
                    }
                    return result;
                }

            private:
                static constexpr size_t Alignment = 256; // as CUDA's
                static constexpr size_t SlotSize = size_t(1) << ArenaSlotShift;
                static constexpr uint32_t MaxSlots = 8192; // 256 GB

                struct Chunk
                {
                    size_t bytes = 0;
                    uint32_t numSlots = 0;
                    bool shared = false; // by small allocations
                    std::map<size_t, size_t> free, used; // offset -> size
                    id<MTLBuffer> buffer = nil;
                };

                char* base = nullptr;
                std::map<uint32_t, Chunk> chunks; // by first slot
                std::mutex mutex;

                Arena()
                {
                    // Far from GPU addresses (or device code couldn't tell
                    // which pointers are translated already)
                    void* m = mmap((void*)0x200000000000, size_t(MaxSlots) << ArenaSlotShift, PROT_NONE,
                                   MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
                    base = m != MAP_FAILED ? (char*)m : nullptr;
                }

                void* take(uint32_t slot, Chunk& c, size_t n)
                {
                    for (auto it = c.free.begin(); it != c.free.end(); ++it)
                    {
                        auto [start, size] = *it;
                        if (size < n)
                            continue;
                        c.free.erase(it);
                        if (size > n)
                            c.free[start + n] = size - n;
                        c.used[start] = n;
                        return base + slot * SlotSize + start;
                    }
                    return nullptr;
                }

                // The first of n free slots in a row; ~0: none
                uint32_t findSlots(uint32_t n) const
                {
                    if (base == nullptr)
                        return ~0u;
                    uint32_t slot = 0;
                    for (const auto& [first, c] : chunks)
                    {
                        if (first - slot >= n)
                            return slot;
                        slot = first + c.numSlots;
                    }
                    return MaxSlots - slot >= n ? slot : ~0u;
                }

                // Keep one empty shared chunk: programs may allocate and
                // free a little memory again and again
                bool keepChunk(uint32_t slot) const
                {
                    for (const auto& [s, c] : chunks)
                        if (s != slot && c.shared && c.used.empty())
                            return false;
                    return true;
                }
            };

            // The arena and the malloc heap, visible to the GPU: device
            // memory is host memory (the arena, and whatever else device
            // code finds pointers to), and device code follows pointers to
            // it wherever they are stored: fakeOwlTranslatePointer() moves
            // them to the GPU address of their heap region. The regions are
            // the malloc zones' (merged where they touch), as Metal buffers
            // on their memory; each launch updates them. Buffers are kept
            // while their regions are (the GPU maps a buffer when it is
            // first used, which takes about 40 ms per GB).
            class Heap
            {
            public:
                static Heap& get()
                {
                    static Heap heap;
                    return heap;
                }

                // Updates the regions; returns the table for device code
                std::vector<HeapRegion> update()
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    numRanges = 0;
                    if (heapPointers())
                        enumerate();
                    std::map<uint64_t, Region> next;
                    std::vector<HeapRegion> table;
                    for (size_t i = 0; i < numRanges; ++i)
                    {
                        uint64_t start = ranges[i].address, size = ranges[i].size;
                        auto it = regions.find(start);
                        Region r;
                        if (it != regions.end() && it->second.size == size)
                            r = it->second;
                        else
                        {
                            r.size = size;
                            r.buffer = [device() newBufferWithBytesNoCopy:(void*)start
                                                                   length:size
                                                                  options:MTLResourceStorageModeShared
                                                              deallocator:nil];
                            if (r.buffer == nil)
                                continue;
                        }
                        next[start] = r;
                        table.push_back({ start, r.buffer.gpuAddress, size });
                    }
                    regions.swap(next);
                    Arena::get().addRegions(table);
                    std::sort(table.begin(), table.end(),
                              [](const HeapRegion& a, const HeapRegion& b) { return a.host < b.host; });
                    return table;
                }

                void use(id<MTLComputeCommandEncoder> encoder)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    for (auto& [start, r] : regions)
                        [encoder useResource:r.buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                    Arena::get().use(encoder);
                }

            private:
                struct Region
                {
                    uint64_t size = 0;
                    id<MTLBuffer> buffer = nil;
                };
                std::map<uint64_t, Region> regions;
                std::mutex mutex;

                // Filled while the zones are locked: no allocations there
                static constexpr size_t MaxRanges = 1 << 16;
                static vm_range_t ranges[MaxRanges];
                static size_t numRanges;

                static void record(task_t, void*, unsigned, vm_range_t* r, unsigned n)
                {
                    for (unsigned i = 0; i < n && numRanges < MaxRanges; ++i)
                        ranges[numRanges++] = r[i];
                }

                // The heap's regions, sorted, merged, in whole pages
                static void enumerate()
                {
                    numRanges = 0;
                    vm_address_t* zones = nullptr;
                    unsigned numZones = 0;
                    if (malloc_get_all_zones(mach_task_self(), nullptr, &zones, &numZones) != KERN_SUCCESS)
                        return;
                    for (unsigned z = 0; z < numZones; ++z)
                    {
                        malloc_zone_t* zone = (malloc_zone_t*)zones[z];
                        if (zone == nullptr || zone->introspect == nullptr || zone->introspect->enumerator == nullptr)
                            continue;
                        zone->introspect->force_lock(zone);
                        zone->introspect->enumerator(mach_task_self(), nullptr, MALLOC_PTR_REGION_RANGE_TYPE,
                                                     zones[z], nullptr, record);
                        zone->introspect->force_unlock(zone);
                    }
                    if (numRanges == MaxRanges)
                        FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: too many heap regions, "
                                                                   "some are not visible to the GPU";

                    vm_size_t page = vm_page_size;
                    for (size_t i = 0; i < numRanges; ++i)
                    {
                        vm_address_t end = (ranges[i].address + ranges[i].size + page - 1) / page * page;
                        ranges[i].address = ranges[i].address / page * page;
                        ranges[i].size = end - ranges[i].address;
                    }
                    std::sort(ranges, ranges + numRanges,
                              [](const vm_range_t& a, const vm_range_t& b) { return a.address < b.address; });
                    size_t n = 0;
                    for (size_t i = 0; i < numRanges; ++i)
                    {
                        if (n > 0 && ranges[n - 1].address + ranges[n - 1].size >= ranges[i].address)
                        {
                            vm_address_t end = std::max(ranges[n - 1].address + ranges[n - 1].size,
                                                        ranges[i].address + ranges[i].size);
                            ranges[n - 1].size = end - ranges[n - 1].address;
                        }
                        else
                            ranges[n++] = ranges[i];
                    }
                    numRanges = n;
                }
            };

            vm_range_t Heap::ranges[Heap::MaxRanges];
            size_t Heap::numRanges = 0;

            // A pipeline for launches with programs of several modules,
            // and the table of the programs' visible functions it calls
            // them through (program ids are indices into it)
            struct CrossModulePipeline
            {
                id<MTLComputePipelineState> pipeline;
                id<MTLVisibleFunctionTable> table;
            };

            struct ModuleData
            {
                std::string path;
                id<MTLLibrary> library;
                id<MTLComputePipelineState> pipeline;
                id<MTLComputePipelineState> boundsPipeline;
                // For launches that trace nested instance groups, or whose
                // programs use frames (see FrameArgs), by PipelineFlags;
                // made when first needed
                std::map<int, id<MTLComputePipelineState>> pipelines;
                // The visible function of each program and the size of its
                // frame, by program id (see fake_owl_air)
                struct Visible
                {
                    std::string name;
                    uint32_t frame;
                };
                std::map<uint32_t, Visible> visible;
                // Levels of program calls that a launch of the module's ray
                // generation programs gets stack space for: raised when a
                // stack overflows
                uint32_t frameDepth = 2;
                // For launches of the module's ray generation programs
                // with programs of other modules; by the visible functions
                // of their programs (and whether nested); made when first
                // needed
                std::map<std::string, CrossModulePipeline> crossModule;
            };

            // Collects data for the GPU in one buffer; GPU addresses of
            // places in the buffer are filled in by upload()
            class GpuData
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

                // A program's or geometry's variables: pointers to the heap
                // become GPU pointers (device code would translate them,
                // too, but these are used most)
                size_t add(const VarDecl* vars)
                {
                    size_t offset = add(vars->dataPtr, vars->sizeOfVarStruct);
                    for (const OWLVarDecl& var : vars->inputVars)
                    {
                        if (var.type != OWL_RAW_POINTER && var.type != OWL_BUFPTR)
                            continue;
                        uint64_t value;
                        std::memcpy(&value, bytes.data() + offset + var.offset, sizeof(value));
                        value = translate(value);
                        std::memcpy(bytes.data() + offset + var.offset, &value, sizeof(value));
                    }
                    return offset;
                }

                // The heap regions (sorted) that add() translates pointers
                // with
                std::vector<HeapRegion> heap;

                uint64_t translate(uint64_t value) const
                {
                    auto it = std::upper_bound(heap.begin(), heap.end(), value,
                                               [](uint64_t v, const HeapRegion& r) { return v < r.host; });
                    if (it == heap.begin())
                        return value;
                    --it;
                    return value - it->host < it->size ? it->gpu + (value - it->host) : value;
                }

                // Valid until the next add()
                template <typename T>
                T& at(size_t offset)
                {
                    return *(T*)(bytes.data() + offset);
                }

                // The uint64_t at offset becomes the GPU address of target
                void pointer(size_t offset, size_t target)
                {
                    pointers.push_back({ offset, target });
                }

                id<MTLBuffer> upload()
                {
                    id<MTLBuffer> buffer = [device() newBufferWithLength:std::max<size_t>(bytes.size(), 16)
                                                                 options:MTLResourceStorageModeShared];
                    for (auto [offset, target] : pointers)
                        at<uint64_t>(offset) = buffer.gpuAddress + target;
                    std::memcpy(buffer.contents, bytes.data(), bytes.size());
                    return buffer;
                }

            private:
                std::vector<uint8_t> bytes;
                std::vector<std::pair<size_t, size_t>> pointers;
            };

            // The heap table, for a launch's or bounds dispatch's MetalLaunch
            // (data.heap must come from Heap::update())
            void addHeap(GpuData& data, size_t launchOffset)
            {
                const std::vector<HeapRegion>& table = data.heap;
                MetalLaunch& launch = data.at<MetalLaunch>(launchOffset);
                launch.numHeapRegions = uint32_t(table.size());
                uint64_t gpuStart = ~uint64_t(0), gpuEnd = 0;
                for (const HeapRegion& r : table)
                {
                    gpuStart = std::min(gpuStart, r.gpu);
                    gpuEnd = std::max(gpuEnd, r.gpu + r.size);
                }
                bool overlap = false;
                for (const HeapRegion& r : table)
                    overlap |= r.host < gpuEnd && r.host + r.size > gpuStart;
                launch.heapGpuStart = gpuStart;
                launch.heapGpuSize = table.empty() || overlap ? 0 : gpuEnd - gpuStart;
                std::vector<uint64_t> offsets = Arena::get().offsets(table);
                uint64_t arenaStart = Arena::get().start(), arenaSize = uint64_t(offsets.size()) << ArenaSlotShift;
                launch.arenaStart = arenaStart;
                launch.arenaSize = arenaStart < gpuEnd && arenaStart + arenaSize > gpuStart ? 0 : arenaSize;
                if (!offsets.empty())
                    data.pointer(launchOffset + offsetof(MetalLaunch, arenaOffsets),
                                 data.add(offsets.data(), offsets.size() * sizeof(uint64_t)));
                if (!table.empty())
                    data.pointer(launchOffset + offsetof(MetalLaunch, heap),
                                 data.add(table.data(), table.size() * sizeof(HeapRegion)));
            }

            // Device printf: the log launches write to (see PrintfRecord)
            id<MTLBuffer> printfLog()
            {
                static id<MTLBuffer> log = [device() newBufferWithLength:size_t(4) << 20
                                                                 options:MTLResourceStorageModeShared];
                return log;
            }

            // printf's conversions with the recorded arguments; ints are 64
            // bit, floats 32 bit, strings copies
            void printRecord(const uint8_t* record, const uint8_t* end)
            {
                const PrintfRecord* r = (const PrintfRecord*)record;
                const char* format = (const char*)(record + sizeof(PrintfRecord));
                size_t length = strnlen(format, size_t(end - (const uint8_t*)format));
                const uint8_t* a = (const uint8_t*)format + ((length + 1 + 7) & ~size_t(7));
                uint32_t argsLeft = r->numArgs;
                auto next = [&](PrintfArg& arg, const char*& str)
                {
                    arg = {};
                    str = "";
                    if (argsLeft == 0 || a + sizeof(PrintfArg) > end)
                        return false;
                    std::memcpy(&arg, a, sizeof(arg));
                    a += sizeof(PrintfArg);
                    if (arg.kind == PaString)
                    {
                        str = (const char*)a;
                        a += (arg.length + 1 + 7) & ~size_t(7);
                    }
                    --argsLeft;
                    return true;
                };

                std::string out;
                char buf[512];
                for (size_t i = 0; i < length; ++i)
                {
                    if (format[i] != '%')
                    {
                        out += format[i];
                        continue;
                    }
                    if (i + 1 < length && format[i + 1] == '%')
                    {
                        out += '%';
                        ++i;
                        continue;
                    }
                    // %[flags][width][.precision][length]conversion; '*'
                    // takes its value from the arguments
                    std::string spec = "%";
                    bool wide = false;
                    size_t j = i + 1;
                    for (; j < length && std::strchr("-+ #0123456789.*", format[j]); ++j)
                    {
                        if (format[j] == '*')
                        {
                            PrintfArg arg; const char* str;
                            next(arg, str);
                            spec += std::to_string(int32_t(arg.bits));
                        }
                        else
                            spec += format[j];
                    }
                    for (; j < length && std::strchr("hlLqjzt", format[j]); ++j)
                        wide |= std::strchr("lLqjzt", format[j]) != nullptr;
                    char conv = j < length ? format[j] : 0;
                    i = j;
                    PrintfArg arg;
                    const char* str;
                    next(arg, str);
                    if (std::strchr("di", conv))
                        snprintf(buf, sizeof(buf), (spec + "lld").c_str(), wide ? (long long)arg.bits : (long long)int32_t(arg.bits));
                    else if (std::strchr("uoxX", conv))
                        snprintf(buf, sizeof(buf), (spec + "ll" + conv).c_str(), wide ? (unsigned long long)arg.bits : (unsigned long long)uint32_t(arg.bits));
                    else if (std::strchr("eEfFgGaA", conv))
                    {
                        float f;
                        uint32_t bits = uint32_t(arg.bits);
                        std::memcpy(&f, &bits, sizeof(f));
                        snprintf(buf, sizeof(buf), (spec + conv).c_str(), double(f));
                    }
                    else if (conv == 'c')
                        snprintf(buf, sizeof(buf), (spec + "c").c_str(), int(arg.bits));
                    else if (conv == 's')
                        snprintf(buf, sizeof(buf), (spec + "s").c_str(), str);
                    else if (conv == 'p')
                        snprintf(buf, sizeof(buf), (spec + "p").c_str(), (void*)uintptr_t(arg.bits));
                    else
                        snprintf(buf, sizeof(buf), "%s", (spec + conv).c_str());
                    out += buf;
                }
                fputs(out.c_str(), stdout);
            }

            void printLog(id<MTLBuffer> log)
            {
                const uint8_t* data = (const uint8_t*)log.contents;
                uint32_t used = *(const uint32_t*)data;
                size_t capacity = log.length - PrintfLogHeader;
                if (used > capacity)
                    FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: device printf output is cut off";
                const uint8_t* p = data + PrintfLogHeader;
                const uint8_t* end = p + std::min<size_t>(used, capacity);
                while (p + sizeof(PrintfRecord) <= end)
                {
                    uint32_t size = ((const PrintfRecord*)p)->size;
                    if (size == 0 || p + size > end)
                        break;
                    printRecord(p, p + size);
                    p += size;
                }
                fflush(stdout);
            }

            uint32_t programId(const Program* program)
            {
                return program != nullptr && program->isValid() ? uint32_t(uintptr_t(program->entryPointSym)) : 0;
            }

            bool waitFor(id<MTLCommandBuffer> commands, const char* what)
            {
                [commands commit];
                [commands waitUntilCompleted];
                if (commands.error == nil)
                    return true;
                FAKE_LOG(fake::logging::Level::Error) << "Metal " << what << " failed: "
                                                      << commands.error.localizedDescription.UTF8String
                        << (commands.error.code == MTLCommandBufferErrorPageFault && !heapPointers()
                            ? " (if device code follows pointers to host memory that isn't CUDA's or OWL's, "
                              "set FAKE_OWL_METAL_HEAP_POINTERS=1)" : "");
                return false;
            }

            // compact: takes another command buffer, but the accel only needs
            // about half the memory
            id<MTLAccelerationStructure> buildAccel(MTLAccelerationStructureDescriptor* desc, bool compact = false)
            {
                MTLAccelerationStructureSizes sizes = [device() accelerationStructureSizesWithDescriptor:desc];
                id<MTLAccelerationStructure> accel = [device() newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                id<MTLBuffer> scratch = [device() newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 1)
                                                              options:MTLResourceStorageModePrivate];
                id<MTLCommandBuffer> commands = [queue() commandBuffer];
                id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
                [encoder buildAccelerationStructure:accel descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
                id<MTLBuffer> size = nil;
                if (compact)
                {
                    size = [device() newBufferWithLength:sizeof(uint64_t) options:MTLResourceStorageModeShared];
                    [encoder writeCompactedAccelerationStructureSize:accel
                                                            toBuffer:size
                                                              offset:0
                                                        sizeDataType:MTLDataTypeULong];
                }
                [encoder endEncoding];
                if (!waitFor(commands, "acceleration structure build"))
                    return nil;
                if (!compact)
                    return accel;

                id<MTLAccelerationStructure> compacted
                        = [device() newAccelerationStructureWithSize:*(const uint64_t*)size.contents];
                if (compacted == nil)
                    return accel;
                commands = [queue() commandBuffer];
                encoder = [commands accelerationStructureCommandEncoder];
                [encoder copyAndCompactAccelerationStructure:accel toAccelerationStructure:compacted];
                [encoder endEncoding];
                return waitFor(commands, "acceleration structure compaction") ? compacted : accel;
            }

            // An instance accel over the given primitive accels
            id<MTLAccelerationStructure> buildInstances(NSArray* accels,
                                                        const std::vector<MTLAccelerationStructureInstanceDescriptor>& instances)
            {
                id<MTLBuffer> buffer = [device() newBufferWithBytes:instances.data()
                                                             length:std::max<size_t>(instances.size(), 1) * sizeof(instances[0])
                                                            options:MTLResourceStorageModeShared];
                MTLInstanceAccelerationStructureDescriptor* desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
                desc.instancedAccelerationStructures = accels;
                desc.instanceCount = instances.size();
                desc.instanceDescriptorBuffer = buffer;
                desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
                return buildAccel(desc);
            }

            // m and result: 3x4, column-major
            void invertAffine(const float* m, float* result)
            {
                float a = m[0], b = m[3], c = m[6];
                float d = m[1], e = m[4], f = m[7];
                float g = m[2], h = m[5], k = m[8];
                float A = e * k - f * h, B = f * g - d * k, C = d * h - e * g;
                float det = a * A + b * B + c * C;
                float inv = det != 0.f ? 1.f / det : 0.f;
                float r[9] = { A * inv, (c * h - b * k) * inv, (b * f - c * e) * inv,
                               B * inv, (a * k - c * g) * inv, (c * d - a * f) * inv,
                               C * inv, (b * g - a * h) * inv, (a * e - b * d) * inv };
                // r is row-major; result columns: r's columns
                for (int col = 0; col < 3; ++col)
                    for (int row = 0; row < 3; ++row)
                        result[col * 3 + row] = r[row * 3 + col];
                for (int row = 0; row < 3; ++row)
                    result[9 + row] = -(r[row * 3] * m[9] + r[row * 3 + 1] * m[10] + r[row * 3 + 2] * m[11]);
            }

            MTLAccelerationStructureInstanceDescriptor instance(const float* transform, uint32_t accelIndex)
            {
                static const float I[12] = { 1.f, 0.f, 0.f,  0.f, 1.f, 0.f,  0.f, 0.f, 1.f,  0.f, 0.f, 0.f };
                const float* m = transform != nullptr ? transform : I;
                MTLAccelerationStructureInstanceDescriptor d = {};
                for (int c = 0; c < 4; ++c)
                    for (int r = 0; r < 3; ++r)
                        d.transformationMatrix.columns[c].elements[r] = m[c * 3 + r];
                d.options = MTLAccelerationStructureInstanceOptionNone;
                d.mask = 0xFF;
                d.intersectionFunctionTableOffset = 0;
                d.accelerationStructureIndex = accelIndex;
                return d;
            }
        } // namespace

        // Acceleration structure of a group; registers itself as its
        // traversable's accessor. Every group is traced through an
        // instance accel (top): groups of geometries through one identity
        // instance of their primitive accel.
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

            void reset(UserGeom** userGeoms, std::size_t numUserGeoms) override
            {
                clear();
                geoms.assign(userGeoms, userGeoms + numUserGeoms);
                kind = TkGeoms;
                user = true;
            }

            void reset(TrianglesGeom** triGeoms, std::size_t numTriGeoms) override
            {
                clear();
                geoms.assign(triGeoms, triGeoms + numTriGeoms);
                kind = TkGeoms;
            }

            void reset(Accel::SP* children, unsigned* instIDs, float* transforms, std::size_t numChildren) override
            {
                clear();
                this->children.assign(children, children + numChildren);
                for (std::size_t i = 0; i < numChildren; ++i)
                    this->instIDs.push_back(instIDs != nullptr ? instIDs[i] : unsigned(i));
                if (transforms != nullptr)
                    this->transforms.assign(transforms, transforms + numChildren * 12);
                kind = TkInstances;
            }

            void build() override
            {
                build(true);
            }

            // (rebuilds; not compacted, as refits may happen every frame)
            void refit() override
            {
                build(false);
            }

            void build(bool compact)
            {
                @autoreleasepool
                {
                    primitive = nil;
                    top = nil;
                    instanced.clear();
                    if (kind == TkGeoms && !geoms.empty())
                    {
                        primitive = user ? buildUserGeoms(compact) : buildTriangles(compact);
                        if (primitive != nil)
                            top = buildInstances(@[ primitive ], { instance(nullptr, 0) });
                    }
                    else if (kind == TkInstances && !children.empty())
                        buildInstanceGroup();
                }
            }

            // The accel of child i of an instance group if it can be
            // instanced: a group of geometries (instanced: its primitive
            // accel), or an instance group (its top accel)
            const Accel* child(size_t i) const
            {
                const Accel* c = dynamic_cast<const Accel*>(children[i].get());
                if (c == nullptr)
                    return nullptr;
                if (c->kind == TkGeoms)
                    return c->primitive != nil ? c : nullptr;
                return c->kind == TkInstances && c->top != nil ? c : nullptr;
            }

            id<MTLAccelerationStructure> instanceable() const
            {
                return kind == TkGeoms ? primitive : top;
            }

            // Levels of accels below and including top (2: one level of
            // instances)
            int levels() const
            {
                if (kind != TkInstances)
                    return 2;
                int n = 2;
                for (size_t i = 0; i < children.size(); ++i)
                    if (const Accel* c = child(i))
                        n = std::max(n, c->kind == TkInstances ? c->levels() + 1 : 2);
                return n;
            }

            TraversableKind kind = TkNone;
            bool user = false;
            std::vector<Geom*> geoms;
            std::vector<Accel::SP> children;
            std::vector<unsigned> instIDs;
            std::vector<float> transforms;
            id<MTLAccelerationStructure> primitive = nil;
            id<MTLAccelerationStructure> top = nil;
            std::vector<id<MTLAccelerationStructure>> instanced; // child primitive accels

        private:
            void clear()
            {
                kind = TkNone;
                user = false;
                geoms.clear();
                children.clear();
                instIDs.clear();
                transforms.clear();
            }

            id<MTLAccelerationStructure> buildTriangles(bool compact)
            {
                // Vertices and indices are copied, as OWL buffers have
                // arbitrary offsets and strides
                NSMutableArray* descriptors = [NSMutableArray array];
                for (Geom* g : geoms)
                {
                    TrianglesGeom* geom = (TrianglesGeom*)g;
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
                    d.opaque = !geom->hasAnyHitProg();
                    [descriptors addObject:d];
                }

                MTLPrimitiveAccelerationStructureDescriptor* desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                desc.geometryDescriptors = descriptors;
                return buildAccel(desc, compact);
            }

            // Bounding boxes come from the bounds programs, run on the GPU
            id<MTLAccelerationStructure> buildUserGeoms(bool compact)
            {
                GpuData data;
                data.heap = Heap::get().update();
                std::vector<size_t> geomData;
                for (Geom* g : geoms)
                    geomData.push_back(data.add(g));
                // The heap, for the bounds programs' pointers
                size_t launchOffset = data.add(nullptr, sizeof(MetalLaunch));
                addHeap(data, launchOffset);
                id<MTLBuffer> geomBuffer = data.upload();

                NSMutableArray* descriptors = [NSMutableArray array];
                id<MTLCommandBuffer> commands = [queue() commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                [encoder useResource:geomBuffer usage:MTLResourceUsageRead];
                Heap::get().use(encoder);
                for (size_t i = 0; i < geoms.size(); ++i)
                {
                    UserGeom* geom = (UserGeom*)geoms[i];
                    size_t primCount = geom->getPrimCount();
                    id<MTLBuffer> boxes = [device() newBufferWithLength:std::max<size_t>(primCount, 1) * 24
                                                                options:MTLResourceStorageModeShared];
                    Bounds* bounds = geom->getBoundsProg();
                    ModuleData* md = bounds != nullptr && bounds->module != nullptr
                            ? (ModuleData*)bounds->module->handle : nullptr;
                    if (md == nullptr || md->boundsPipeline == nil || programId(bounds) == 0)
                        FAKE_LOG(fake::logging::Level::Error) << "Metal backend: no bounds program for user geometry";
                    else if (primCount > 0)
                    {
                        BoundsArgs args = { programId(bounds), uint32_t(primCount) };
                        [encoder setComputePipelineState:md->boundsPipeline];
                        [encoder setBuffer:geomBuffer offset:geomData[i] atIndex:0];
                        [encoder setBuffer:boxes offset:0 atIndex:1];
                        [encoder setBytes:&args length:sizeof(args) atIndex:2];
                        [encoder setBuffer:geomBuffer offset:launchOffset atIndex:3];
                        [encoder dispatchThreads:MTLSizeMake(primCount, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }

                    MTLAccelerationStructureBoundingBoxGeometryDescriptor* d
                            = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                    d.boundingBoxBuffer = boxes;
                    d.boundingBoxStride = 24;
                    d.boundingBoxCount = primCount;
                    d.opaque = NO;
                    [descriptors addObject:d];
                }
                [encoder endEncoding];
                if (!waitFor(commands, "bounds program launch"))
                    return nil;

                MTLPrimitiveAccelerationStructureDescriptor* desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                desc.geometryDescriptors = descriptors;
                return buildAccel(desc, compact);
            }

            void buildInstanceGroup()
            {
                NSMutableArray* accels = [NSMutableArray array];
                std::map<const Accel*, uint32_t> accelIndex;
                std::vector<MTLAccelerationStructureInstanceDescriptor> instances;
                for (size_t i = 0; i < children.size(); ++i)
                {
                    const Accel* c = child(i);
                    if (c == nullptr)
                    {
                        FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: instance " << i
                                << " skipped (its group has no accel)";
                        MTLAccelerationStructureInstanceDescriptor d = instance(nullptr, 0);
                        d.mask = 0;
                        instances.push_back(d);
                        continue;
                    }
                    auto it = accelIndex.find(c);
                    if (it == accelIndex.end())
                    {
                        it = accelIndex.emplace(c, uint32_t(accelIndex.size())).first;
                        [accels addObject:c->instanceable()];
                        instanced.push_back(c->instanceable());
                    }
                    instances.push_back(instance(transforms.empty() ? nullptr : transforms.data() + i * 12, it->second));
                }
                if (accels.count == 0)
                    return;
                if (levels() > int(MaxAccelLevels))
                    FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: instance groups nest deeper than "
                                                            << MaxAccelLevels - 1 << " levels; deeper ones are not hit";
                top = buildInstances(accels, instances);
            }
        };

        // What the texture registry's accessors point to
        struct TextureAccessor
        {
            id<MTLTexture> texture = nil;
            id<MTLSamplerState> sampler = nil;
            uint32_t dims = 0;

            TextureAccessor()
            {
                live().insert(this);
            }

            ~TextureAccessor()
            {
                live().erase(this);
            }

            // Registry entries may outlive their textures
            static std::set<const TextureAccessor*>& live()
            {
                static std::set<const TextureAccessor*> accessors;
                return accessors;
            }
        };

        namespace
        {
            MTLSamplerAddressMode addressMode(int cudaMode)
            {
                switch (cudaMode)
                {
                case cudaAddressModeWrap:
                    return MTLSamplerAddressModeRepeat;
                case cudaAddressModeMirror:
                    return MTLSamplerAddressModeMirrorRepeat;
                case cudaAddressModeBorder:
                    return MTLSamplerAddressModeClampToBorderColor;
                default:
                    return MTLSamplerAddressModeClampToEdge;
                }
            }

            int cudaAddressMode(OWLTextureAddressMode mode)
            {
                switch (mode)
                {
                case OWL_TEXTURE_WRAP:
                    return cudaAddressModeWrap;
                case OWL_TEXTURE_MIRROR:
                    return cudaAddressModeMirror;
                case OWL_TEXTURE_BORDER:
                    return cudaAddressModeBorder;
                default:
                    return cudaAddressModeClamp;
                }
            }

            id<MTLSamplerState> makeSampler(bool linear, const int cudaModes[3], bool normalized, bool floatTexels)
            {
                if (linear && floatTexels && !device().supports32BitFloatFiltering)
                    linear = false;
                MTLSamplerDescriptor* d = [MTLSamplerDescriptor new];
                d.minFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
                d.magFilter = d.minFilter;
                d.normalizedCoordinates = normalized;
                MTLSamplerAddressMode modes[3];
                for (int i = 0; i < 3; ++i)
                    modes[i] = normalized ? addressMode(cudaModes[i]) : MTLSamplerAddressModeClampToEdge;
                d.sAddressMode = modes[0];
                d.tAddressMode = modes[1];
                d.rAddressMode = modes[2];
                d.borderColor = MTLSamplerBorderColorTransparentBlack;
                d.supportArgumentBuffers = YES;
                return [device() newSamplerStateWithDescriptor:d];
            }

            id<MTLTexture> makeTexture(MTLPixelFormat format, uint32_t dims, uint32_t w, uint32_t h, uint32_t d,
                                       const void* texels, size_t bytesPerRow)
            {
                MTLTextureDescriptor* desc = [MTLTextureDescriptor new];
                desc.textureType = dims == 3 ? MTLTextureType3D : MTLTextureType2D;
                desc.pixelFormat = format;
                desc.width = std::max(w, 1u);
                desc.height = std::max(h, 1u);
                desc.depth = dims == 3 ? std::max(d, 1u) : 1;
                desc.usage = MTLTextureUsageShaderRead;
                desc.storageMode = MTLStorageModeShared;
                id<MTLTexture> texture = [device() newTextureWithDescriptor:desc];
                if (texels != nullptr)
                    [texture replaceRegion:MTLRegionMake3D(0, 0, 0, desc.width, desc.height, desc.depth)
                               mipmapLevel:0
                                     slice:0
                                 withBytes:texels
                               bytesPerRow:bytesPerRow
                             bytesPerImage:bytesPerRow * desc.height];
                return texture;
            }
        } // namespace

        class TextureStorage : public fake::TextureStorage
        {
        public:
            const void* accessor() const override
            {
                return acc.texture != nil ? &acc : nullptr;
            }

            TextureAccessor acc;
        };

        // CUDA arrays: texels are copied into data(), and become a Metal
        // texture when a texture object is created. Texture objects share
        // it if they can, and it replaces the texels in host memory
        class ArrayStorage : public fake::ArrayStorage
        {
        public:
            ArrayStorage(const cudaChannelFormatDesc& format, unsigned channels, size_t w, size_t h, size_t d)
                : format(format)
                , channels(channels)
                , width(w)
                , height(std::max<size_t>(h, 1))
                , depth(std::max<size_t>(d, 1))
                , dims(d != 0 ? 3 : h > 1 ? 2 : 1)
                , texels(size_t(format.x / 8) * channels * width * height * depth)
            {
            }

            static bool supported(const cudaChannelFormatDesc& f)
            {
                return f.x == 8 || f.x == 16 || f.x == 32;
            }

            char* data() override
            {
                restoreTexels();
                texture = nil; // about to be outdated
                return texels.data();
            }

            const void* createAccessor(const cudaTextureDesc& desc) override
            {
                size_t n = width * height * depth, bytes = format.x / 8;
                bool isFloat = format.f == cudaChannelFormatKindFloat;
                bool isSigned = format.f == cudaChannelFormatKindSigned;
                unsigned c = channels;

                // Integers read as they are (not normalized): as floats
                bool toFloat = !isFloat && (desc.readMode != cudaReadModeNormalizedFloat || bytes == 4);
                // The texture has the same texels as the array
                bool sameTexels = !toFloat && c != 3;

                auto acc = std::make_unique<TextureAccessor>();
                int modes[3] = { desc.addressMode[0], desc.addressMode[1], desc.addressMode[2] };
                acc->sampler = makeSampler(desc.filterMode == cudaFilterModeLinear, modes, desc.normalizedCoords != 0,
                                           toFloat || (isFloat && bytes == 4));
                acc->dims = dims;
                accessors.push_back(std::move(acc));
                TextureAccessor* result = accessors.back().get();

                if (sameTexels && texture != nil && bool(desc.sRGB) == textureSRGB)
                {
                    result->texture = texture;
                    return result;
                }

                restoreTexels();
                const char* src = texels.data();

                std::vector<float> floats;
                if (toFloat)
                {
                    floats.resize(n * c);
                    for (size_t i = 0; i < n * c; ++i)
                    {
                        const char* v = src + i * bytes;
                        floats[i] = bytes == 1 ? (isSigned ? float(*(const int8_t*)v) : float(*(const uint8_t*)v))
                                : bytes == 2 ? (isSigned ? float(*(const int16_t*)v) : float(*(const uint16_t*)v))
                                             : (isSigned ? float(*(const int32_t*)v) : float(*(const uint32_t*)v));
                    }
                    src = (const char*)floats.data();
                    bytes = 4;
                    isFloat = true;
                }

                // Metal has no formats of three channels: expanded to four
                std::vector<char> rgba;
                if (c == 3)
                {
                    rgba.resize(n * 4 * bytes, 0);
                    for (size_t i = 0; i < n; ++i)
                        std::memcpy(rgba.data() + i * 4 * bytes, src + i * 3 * bytes, 3 * bytes);
                    src = rgba.data();
                    c = 4;
                }

                int k = c == 1 ? 0 : c == 2 ? 1 : 2;
                static const MTLPixelFormat float32[] = { MTLPixelFormatR32Float, MTLPixelFormatRG32Float, MTLPixelFormatRGBA32Float };
                static const MTLPixelFormat float16[] = { MTLPixelFormatR16Float, MTLPixelFormatRG16Float, MTLPixelFormatRGBA16Float };
                static const MTLPixelFormat unorm16[] = { MTLPixelFormatR16Unorm, MTLPixelFormatRG16Unorm, MTLPixelFormatRGBA16Unorm };
                static const MTLPixelFormat snorm16[] = { MTLPixelFormatR16Snorm, MTLPixelFormatRG16Snorm, MTLPixelFormatRGBA16Snorm };
                static const MTLPixelFormat unorm8[] = { MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm, MTLPixelFormatRGBA8Unorm };
                static const MTLPixelFormat srgb8[] = { MTLPixelFormatR8Unorm_sRGB, MTLPixelFormatRG8Unorm_sRGB, MTLPixelFormatRGBA8Unorm_sRGB };
                static const MTLPixelFormat snorm8[] = { MTLPixelFormatR8Snorm, MTLPixelFormatRG8Snorm, MTLPixelFormatRGBA8Snorm };
                MTLPixelFormat pixelFormat = isFloat ? (bytes == 4 ? float32[k] : float16[k])
                        : bytes == 2 ? (isSigned ? snorm16[k] : unorm16[k])
                        : isSigned ? snorm8[k] : desc.sRGB ? srgb8[k] : unorm8[k];

                result->texture = makeTexture(pixelFormat, dims == 3 ? 3 : 2, uint32_t(width), uint32_t(height),
                                              uint32_t(depth), src, width * c * bytes);
                if (sameTexels && result->texture != nil)
                {
                    texture = result->texture;
                    textureSRGB = desc.sRGB;
                    std::vector<char>().swap(texels);
                }
                return result;
            }

        private:
            size_t bytesPerRow() const
            {
                return size_t(format.x / 8) * channels * width;
            }

            // Reads the texels back if only the texture has them
            void restoreTexels()
            {
                if (!texels.empty() || texture == nil)
                    return;
                texels.resize(bytesPerRow() * height * depth);
                [texture getBytes:texels.data()
                      bytesPerRow:bytesPerRow()
                    bytesPerImage:bytesPerRow() * height
                       fromRegion:MTLRegionMake3D(0, 0, 0, width, height, depth)
                      mipmapLevel:0
                            slice:0];
            }

            cudaChannelFormatDesc format;
            unsigned channels;
            size_t width, height, depth;
            uint32_t dims;
            std::vector<char> texels;
            // The last texture with the same texels as the array
            id<MTLTexture> texture = nil;
            bool textureSRGB = false;
            std::vector<std::unique_ptr<TextureAccessor>> accessors;
        };

        std::shared_ptr<fake::TextureStorage> createTextureStorage(
                OWLTexelFormat texelFormat, uint32_t dims, uint32_t w, uint32_t h, uint32_t d,
                const void* texels, OWLTextureFilterMode filterMode, const OWLTextureAddressMode* addressModes,
                OWLTextureColorSpace colorSpace, uint32_t linePitchInBytes)
        {
            MTLPixelFormat format;
            size_t texelSize;
            bool floatTexels = false;
            switch (texelFormat)
            {
            case OWL_TEXEL_FORMAT_RGBA8:
                format = colorSpace == OWL_COLOR_SPACE_SRGB ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
                texelSize = 4;
                break;
            case OWL_TEXEL_FORMAT_RGBA32F:
                format = MTLPixelFormatRGBA32Float;
                texelSize = 16;
                floatTexels = true;
                break;
            case OWL_TEXEL_FORMAT_R8:
                format = MTLPixelFormatR8Unorm;
                texelSize = 1;
                break;
            case OWL_TEXEL_FORMAT_R32F:
                format = MTLPixelFormatR32Float;
                texelSize = 4;
                floatTexels = true;
                break;
            default:
                FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: texel format " << texelFormat
                                                        << " not supported";
                return std::make_shared<TextureStorage>();
            }

            auto storage = std::make_shared<TextureStorage>();
            size_t bytesPerRow = linePitchInBytes != 0 ? linePitchInBytes : w * texelSize;
            storage->acc.texture = makeTexture(format, dims, w, h, d, texels, bytesPerRow);
            int modes[3];
            for (int i = 0; i < 3; ++i)
                modes[i] = cudaAddressMode(addressModes[i]);
            storage->acc.sampler = makeSampler(filterMode == OWL_TEXTURE_LINEAR, modes, true, floatTexels);
            storage->acc.dims = dims;
            return storage;
        }

        enum PipelineFlags { PfNested = 1, PfFrames = 2 };

        // kernel: id of the kernel (fakeOwlKernelLaunch pipelines)
        MTLFunctionConstantValues* functionConstants(int flags, bool crossModule, uint32_t kernel = 0)
        {
            bool nested = flags & PfNested, frames = flags & PfFrames;
            MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&nested type:MTLDataTypeBool atIndex:0];
            [constants setConstantValue:&crossModule type:MTLDataTypeBool atIndex:1];
            [constants setConstantValue:&frames type:MTLDataTypeBool atIndex:2];
            [constants setConstantValue:&kernel type:MTLDataTypeUInt atIndex:3];
            bool heap = heapPointers();
            [constants setConstantValue:&heap type:MTLDataTypeBool atIndex:4];
            return constants;
        }

        // linked: visible functions of programs (precompiled: to binaries)
        // (cross-module launches)
        id<MTLComputePipelineState> makePipeline(id<MTLLibrary> library, NSString* name, int flags,
                                                 const std::string& path,
                                                 NSArray<id<MTLFunction>>* linked = nil, uint32_t kernel = 0,
                                                 bool precompiled = false)
        {
            NSError* error = nil;
            MTLFunctionConstantValues* constants = functionConstants(flags, linked != nil, kernel);
            id<MTLFunction> function = [library newFunctionWithName:name constantValues:constants error:&error];
            id<MTLComputePipelineState> pipeline = nil;
            // Recursive programs (tracing from closest-hit) need a call
            // stack: as deep as the GPU's stack space allows
            for (NSUInteger depth = 32; function != nil && pipeline == nil && depth >= 1; depth /= 2)
            {
                MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = function;
                desc.maxCallStackDepth = depth;
                if (linked != nil)
                {
                    MTLLinkedFunctions* functions = [MTLLinkedFunctions new];
                    if (precompiled)
                        functions.binaryFunctions = linked;
                    else
                        functions.functions = linked;
                    desc.linkedFunctions = functions;
                }
                error = nil;
                pipeline = [device() newComputePipelineStateWithDescriptor:desc
                                                                   options:MTLPipelineOptionNone
                                                                reflection:nil
                                                                     error:&error];
                if (pipeline != nil && depth < 32)
                    FAKE_LOG(fake::logging::Level::Warning) << "Metal backend: call stack depth limited to "
                                                            << depth << " for " << path;
            }
            if (pipeline == nil)
                FAKE_LOG(fake::logging::Level::Error) << "Could not create the " << name.UTF8String
                        << " pipeline for " << path
                        << (error != nil ? std::string(": ") + error.localizedDescription.UTF8String : "");
            return pipeline;
        }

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

                id<MTLComputePipelineState> launch = makePipeline(library, @"fakeOwlLaunch", 0, path);
                id<MTLComputePipelineState> bounds = makePipeline(library, @"fakeOwlBounds", 0, path);
                if (launch == nil || bounds == nil)
                    return nullptr;
                ModuleData* md = new ModuleData{ path, library, launch, bounds };
                // fakeOwlVisible_<tag>_<frame size>_<program>
                for (NSString* name in library.functionNames)
                {
                    std::string n = name.UTF8String;
                    static const std::string prefix = "fakeOwlVisible_";
                    size_t tagEnd = n.find('_', prefix.size());
                    size_t frameEnd = tagEnd != std::string::npos ? n.find('_', tagEnd + 1) : tagEnd;
                    if (n.compare(0, prefix.size(), prefix) == 0 && frameEnd != std::string::npos)
                        md->visible[programId(n.substr(frameEnd + 1))]
                                = { n, uint32_t(std::stoul(n.substr(tagEnd + 1, frameEnd - tagEnd - 1))) };
                }
                return md;
            }
        }

        // Frame stacks (see FrameArgs): at most this many bytes, launches
        // with more threads run in tiles
        constexpr uint64_t MaxStackBytes = 256ull << 20;

        // Shared by all launches (one at a time), made larger as needed
        id<MTLBuffer> stackBuffer(uint64_t size)
        {
            static id<MTLBuffer> buffer = nil;
            if (buffer == nil || buffer.length < size)
            {
                buffer = [device() newBufferWithLength:std::max<uint64_t>(size, 16)
                                               options:MTLResourceStorageModePrivate];
                if (buffer == nil)
                    FAKE_LOG(fake::logging::Level::Error) << "Metal backend: could not allocate "
                                                          << size << " bytes of frame stacks";
            }
            return buffer;
        }

        id<MTLBuffer> stackOverflowFlag()
        {
            static id<MTLBuffer> flag = [device() newBufferWithLength:16 options:MTLResourceStorageModeShared];
            return flag;
        }

        // Whether to compile the programs' visible functions to binaries,
        // once for all pipelines, which then call them. Otherwise Metal's
        // compiler inlines them where the pipeline's code calls through the
        // table. What is faster depends: a path tracer that shades in its
        // ray generation program is 15% faster inlined, but one that does
        // it in any-hit programs is 15% slower (these run in the middle of
        // the traversal). Inlining large programs can also take minutes. So
        // precompile if there are any-hit programs, or if the modules with
        // the programs are large, together.
        // (FAKE_OWL_METAL_PRECOMPILE=0|1: never, always)
        static bool precompile(const std::vector<const Program*>& programs, bool anyHit)
        {
            static const char* env = getenv("FAKE_OWL_METAL_PRECOMPILE");
            if (env != nullptr && *env != 0)
                return *env != '0';
            if (anyHit)
                return true;
            const size_t maxInlined = 400 * 1024;
            std::set<std::string> paths;
            size_t size = 0;
            for (const Program* p : programs)
            {
                const std::string& path = ((ModuleData*)p->module->handle)->path;
                std::error_code error;
                if (paths.insert(path).second)
                {
                    auto fileSize = std::filesystem::file_size(path, error);
                    size += error ? 0 : size_t(fileSize);
                }
            }
            return size > maxInlined;
        }

        // The programs' visible functions (names[i]: programs[i]'s);
        // nil: failed
        static std::vector<id<MTLFunction>> visibleFunctions(const std::vector<const Program*>& programs,
                                                             const std::vector<std::string>& names, int flags, bool precompiled)
        {
            // (by name: it has the hash of the module's code)
            static std::map<std::tuple<std::string, int, bool>, id<MTLFunction>> cache;
            static std::mutex mutex;
            std::lock_guard<std::mutex> lock(mutex);

            std::vector<size_t> missing;
            std::set<std::string> seen;
            for (size_t i = 0; i < programs.size(); ++i)
                if (!cache.count({ names[i], flags, precompiled }) && seen.insert(names[i]).second)
                    missing.push_back(i);

            // The compiler runs several requests at a time
            std::vector<id<MTLFunction>> compiled(missing.size());
            std::vector<NSError*> errors(missing.size());
            id<MTLFunction> __strong* compiledPtr = compiled.data();
            NSError* __strong* errorsPtr = errors.data();
            const size_t* missingPtr = missing.data();
            const std::vector<const Program*>* programsPtr = &programs;
            const std::vector<std::string>* namesPtr = &names;
            dispatch_apply(missing.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k)
            {
                size_t i = missingPtr[k];
                ModuleData* pmd = (ModuleData*)(*programsPtr)[i]->module->handle;
                MTLFunctionDescriptor* desc = [MTLFunctionDescriptor functionDescriptor];
                desc.name = @((*namesPtr)[i].c_str());
                desc.constantValues = functionConstants(flags, true);
                if (precompiled)
                    desc.options = MTLFunctionOptionCompileToBinary;
                NSError* error = nil;
                compiledPtr[k] = [pmd->library newFunctionWithDescriptor:desc error:&error];
                errorsPtr[k] = error;
            });
            for (size_t k = 0; k < missing.size(); ++k)
            {
                const std::string& name = names[missing[k]];
                if (compiled[k] != nil)
                    cache[{ name, flags, precompiled }] = compiled[k];
                else
                    FAKE_LOG(fake::logging::Level::Error) << "Could not get " << name
                            << (errors[k] != nil ? std::string(": ") + errors[k].localizedDescription.UTF8String : "");
            }

            std::vector<id<MTLFunction>> result;
            for (const std::string& name : names)
            {
                auto it = cache.find({ name, flags, precompiled });
                result.push_back(it != cache.end() ? it->second : nil);
            }
            return result;
        }

        // The pipeline of a launch of md's ray generation program with
        // programs of other modules: programs[i] gets table index i + 1
        // (0: none)
        const CrossModulePipeline* crossModulePipeline(ModuleData* md, const std::vector<const Program*>& programs,
                                                       bool anyHit, int flags)
        {
            std::string key = std::to_string(flags);
            std::vector<std::string> names;
            for (const Program* p : programs)
            {
                ModuleData* pmd = p->module != nullptr ? (ModuleData*)p->module->handle : nullptr;
                std::string name;
                if (pmd != nullptr)
                {
                    auto v = pmd->visible.find(programId(p));
                    if (v != pmd->visible.end())
                        name = v->second.name;
                }
                if (name.empty())
                {
                    FAKE_LOG(fake::logging::Level::Error) << "Metal backend: no visible function of program "
                                                          << programId(p) << " (module built by an older fake_owl_air?)";
                    return nullptr;
                }
                names.push_back(name);
                key += " " + name;
            }
            auto it = md->crossModule.find(key);
            if (it != md->crossModule.end())
                return it->second.pipeline != nil ? &it->second : nullptr;

            // Each function once: programs of the same module, loaded
            // twice, share their visible functions' names
            CrossModulePipeline& cmp = md->crossModule[key];
            const bool precompiled = precompile(programs, anyHit);
            std::vector<id<MTLFunction>> functions = visibleFunctions(programs, names, flags, precompiled);
            NSMutableArray<id<MTLFunction>>* linked = [NSMutableArray array];
            for (id<MTLFunction> f : functions)
            {
                if (f == nil)
                    return nullptr;
                if (![linked containsObject:f])
                    [linked addObject:f];
            }
            cmp.pipeline = makePipeline(md->library, @"fakeOwlLaunch", flags, md->path, linked, 0, precompiled);
            if (cmp.pipeline == nil)
                return nullptr;
            MTLVisibleFunctionTableDescriptor* desc = [MTLVisibleFunctionTableDescriptor new];
            desc.functionCount = programs.size() + 1;
            cmp.table = [cmp.pipeline newVisibleFunctionTableWithDescriptor:desc];
            for (size_t i = 0; i < functions.size(); ++i)
                [cmp.table setFunction:[cmp.pipeline functionHandleWithFunction:functions[i]] atIndex:i + 1];
            return &cmp;
        }

        void releaseModule(void* handle)
        {
            delete (ModuleData*)handle;
        }

        // The texture table, for a launch's MetalLaunch; returns the textures
        static std::vector<id<MTLTexture>> addTextures(GpuData& data, size_t launchOffset)
        {
            size_t numTextures = getNumTextures();
            const fake::Texture::Reference* textures = getTextureList();
            size_t texturesOffset = data.add(nullptr, sizeof(Texture) * numTextures);
            {
                MetalLaunch& launch = data.at<MetalLaunch>(launchOffset);
                launch.numTextures = uint32_t(numTextures);
                launch.textureHandleBase = uint64_t(uintptr_t(textures));
                launch.textureHandleStride = uint32_t(sizeof(fake::Texture::Reference));
            }
            data.pointer(launchOffset + offsetof(MetalLaunch, textures), texturesOffset);

            std::vector<id<MTLTexture>> used;
            for (size_t i = 0; i < numTextures; ++i)
            {
                const TextureAccessor* acc = (const TextureAccessor*)textures[i].accessor;
                if (acc == nullptr || !TextureAccessor::live().count(acc) || acc->texture == nil)
                    continue;
                Texture& t = data.at<Texture>(texturesOffset + i * sizeof(Texture));
                if (acc->dims == 3)
                    t.texture3D = acc->texture.gpuResourceID._impl;
                else
                    t.texture2D = acc->texture.gpuResourceID._impl;
                t.sampler = acc->sampler.gpuResourceID._impl;
                t.dims = acc->dims;
                used.push_back(acc->texture);
            }
            return used;
        }

        void launch(Module* module, RayGen* rayGen, int w, int h, Params* params)
        {
            @autoreleasepool
            {
                ModuleData* md = (ModuleData*)module->handle;
                if (md == nullptr)
                    return;

                GpuData data;
                data.heap = Heap::get().update();

                // Program ids are written last: ids (see fake_owl_air) if
                // all programs are the ray generation program's module's,
                // indices into a table of their visible functions otherwise
                // (but the ray generation program's)
                std::vector<std::pair<size_t, const Program*>> programAt;
                auto useProgram = [&](size_t offset, const Program* program)
                {
                    if (programId(program) != 0)
                        programAt.push_back({ offset, program });
                };

                size_t launchOffset = data.add(nullptr, sizeof(MetalLaunch));
                {
                    MetalLaunch& launch = data.at<MetalLaunch>(launchOffset);
                    launch.rayGen.programId = programId(rayGen); // always by id (see MetalLaunch::programs)
                    launch.launchDims[0] = uint32_t(w);
                    launch.launchDims[1] = uint32_t(h);
                }
                data.pointer(launchOffset + offsetof(MetalLaunch, rayGen.sbtData), data.add(rayGen));
                if (params != nullptr)
                    data.pointer(launchOffset + offsetof(MetalLaunch, launchParams), data.add(params));

                // Miss programs, one per ray type
                std::vector<Miss*> miss;
                for (int i = 0; module->haveMissProg(i); ++i)
                    miss.push_back(module->getMissProg(i));
                size_t missOffset = data.add(nullptr, sizeof(Record) * miss.size());
                data.at<MetalLaunch>(launchOffset).numMiss = uint32_t(miss.size());
                data.pointer(launchOffset + offsetof(MetalLaunch, miss), missOffset);
                for (size_t i = 0; i < miss.size(); ++i)
                {
                    size_t r = missOffset + i * sizeof(Record);
                    if (miss[i] == nullptr || programId(miss[i]) == 0)
                        continue;
                    useProgram(r + offsetof(Record, programId), miss[i]);
                    data.pointer(r + offsetof(Record, sbtData), data.add(miss[i]));
                }

                // Hit records of a group of geometries, per geometry and ray
                // type; shared by all its instances
                uint32_t numRayTypes = uint32_t(std::max(rayGen->getContext()->getRayTypeCount(), 1));
                std::map<const Geom*, size_t> geomData;
                std::map<const Accel*, size_t> hitRecords;
                bool anyHit = false; // are there any-hit programs?
                auto hitRecordsOf = [&](const Accel* a) -> size_t
                {
                    auto it = hitRecords.find(a);
                    if (it != hitRecords.end())
                        return it->second;
                    size_t offset = data.add(nullptr, sizeof(HitRecord) * a->geoms.size() * numRayTypes);
                    for (size_t g = 0; g < a->geoms.size(); ++g)
                    {
                        const Geom* geom = a->geoms[g];
                        auto gd = geomData.find(geom);
                        if (gd == geomData.end())
                            gd = geomData.emplace(geom, data.add(geom)).first;
                        for (uint32_t rt = 0; rt < numRayTypes; ++rt)
                        {
                            size_t r = offset + (g * numRayTypes + rt) * sizeof(HitRecord);
                            useProgram(r + offsetof(HitRecord, closestHit), geom->getClosestHitProg(int(rt)));
                            useProgram(r + offsetof(HitRecord, anyHit), geom->getAnyHitProg(int(rt)));
                            anyHit = anyHit || programId(geom->getAnyHitProg(int(rt))) != 0;
                            if (a->user)
                                useProgram(r + offsetof(HitRecord, intersection),
                                           ((const UserGeom*)geom)->getIntersectProg(int(rt)));
                            data.pointer(r + offsetof(HitRecord, sbtData), gd->second);
                        }
                    }
                    hitRecords[a] = offset;
                    return offset;
                };

                // Traversables
                size_t numTraversables = getNumTraversables();
                const fake::Traversable* traversables = getTraversableList();
                size_t traversablesOffset = data.add(nullptr, sizeof(Traversable) * numTraversables);
                {
                    MetalLaunch& launch = data.at<MetalLaunch>(launchOffset);
                    launch.numTraversables = uint32_t(numTraversables);
                    launch.numRayTypes = numRayTypes;
                }
                data.pointer(launchOffset + offsetof(MetalLaunch, traversables), traversablesOffset);
                std::set<id<MTLAccelerationStructure>> accels;
                bool nested = false;
                for (size_t i = 0; i < numTraversables; ++i)
                {
                    const Accel* a = (const Accel*)traversables[i].accessor;
                    if (a == nullptr || !Accel::live().count(a) || a->top == nil)
                        continue;
                    accels.insert(a->top);
                    size_t numInstances = a->kind == TkGeoms ? 1 : a->children.size();
                    size_t instancesOffset = data.add(nullptr, sizeof(Instance) * numInstances);
                    for (size_t k = 0; k < numInstances; ++k)
                    {
                        const Accel* c = a->kind == TkGeoms ? a : a->child(k);
                        size_t r = instancesOffset + k * sizeof(Instance);
                        if (c == nullptr)
                            continue;
                        accels.insert(c->instanceable());
                        // before taking inst: adding them may move data's bytes
                        size_t hit = c->kind == TkInstances ? 0 : hitRecordsOf(c);
                        Instance& inst = data.at<Instance>(r);
                        inst.instID = a->kind == TkGeoms ? ~0u : a->instIDs[k];
                        inst.child = ~0u;
                        if (c->kind == TkInstances)
                            inst.child = uint32_t(getTraversableIndex(c->traversableHandle));
                        else
                        {
                            inst.numGeoms = uint32_t(c->geoms.size());
                            data.pointer(r + offsetof(Instance, hit), hit);
                        }
                        static const float I[12] = { 1.f, 0.f, 0.f,  0.f, 1.f, 0.f,  0.f, 0.f, 1.f,  0.f, 0.f, 0.f };
                        const float* m = a->kind == TkInstances && !a->transforms.empty()
                                ? a->transforms.data() + k * 12 : I;
                        std::memcpy(inst.objectToWorld, m, sizeof(inst.objectToWorld));
                        invertAffine(m, inst.worldToObject);
                    }
                    size_t t = traversablesOffset + i * sizeof(Traversable);
                    Traversable& trav = data.at<Traversable>(t);
                    trav.accel = a->top.gpuResourceID._impl;
                    trav.kind = a->kind;
                    trav.numInstances = uint32_t(numInstances);
                    nested = nested || a->levels() > 2;
                    data.pointer(t + offsetof(Traversable, instances), instancesOffset);
                }

                std::vector<id<MTLTexture>> usedTextures = addTextures(data, launchOffset);
                addHeap(data, launchOffset);

                id<MTLBuffer> log = printfLog();
                *(uint32_t*)log.contents = 0;
                data.at<MetalLaunch>(launchOffset).log = log.gpuAddress;
                data.at<MetalLaunch>(launchOffset).logCapacity = uint32_t(log.length);

                bool crossModule = std::any_of(programAt.begin(), programAt.end(),
                                               [&](const auto& pa) { return pa.second->module != module; });

                // Frames: a stack per thread for the ray generation
                // program's frame and frameDepth levels of other programs'
                // (any-hit runs during intersection: two frames a level)
                auto frameOf = [](const Program* program) -> uint32_t
                {
                    ModuleData* pmd = program->module != nullptr ? (ModuleData*)program->module->handle : nullptr;
                    if (pmd == nullptr)
                        return 0;
                    auto v = pmd->visible.find(programId(program));
                    return v != pmd->visible.end() ? v->second.frame : 0;
                };
                uint32_t rayGenFrame = frameOf(rayGen), maxFrame = 0;
                for (const auto& [offset, program] : programAt)
                    maxFrame = std::max(maxFrame, frameOf(program));
                uint32_t stackSize = rayGenFrame + md->frameDepth * 2 * maxFrame;
                bool frames = stackSize != 0;
                int flags = (nested ? PfNested : 0) | (frames ? PfFrames : 0);
                // Tiles of rows whose stacks fit into the stack buffer
                uint32_t tileRows = uint32_t(h);
                id<MTLBuffer> stack = nil;
                if (frames)
                {
                    tileRows = uint32_t(std::clamp<uint64_t>(MaxStackBytes / (uint64_t(w) * stackSize), 1, h));
                    stack = stackBuffer(uint64_t(w) * tileRows * stackSize);
                    if (stack == nil)
                        return;
                    data.at<MetalLaunch>(launchOffset).stackGpuStart = stack.gpuAddress;
                    data.at<MetalLaunch>(launchOffset).stackGpuSize = stack.length;
                }

                const CrossModulePipeline* cmp = nullptr;
                if (crossModule)
                {
                    // In an order that does not depend on the scene's
                    // (pipelines are made per set of programs)
                    std::vector<const Program*> programs;
                    for (const auto& pa : programAt)
                        programs.push_back(pa.second);
                    std::sort(programs.begin(), programs.end(), [](const Program* a, const Program* b)
                    {
                        return a->module != b->module ? std::less<const Module*>()(a->module, b->module)
                                                      : programId(a) < programId(b);
                    });
                    programs.erase(std::unique(programs.begin(), programs.end()), programs.end());
                    cmp = crossModulePipeline(md, programs, anyHit, flags);
                    if (cmp == nullptr)
                        return;
                    for (const auto& [offset, program] : programAt)
                        data.at<uint32_t>(offset) = uint32_t(std::find(programs.begin(), programs.end(), program)
                                                             - programs.begin()) + 1;
                    data.at<MetalLaunch>(launchOffset).programs = cmp->table.gpuResourceID._impl;
                }
                else
                {
                    for (const auto& [offset, program] : programAt)
                        data.at<uint32_t>(offset) = programId(program);
                }

                id<MTLBuffer> buffer = data.upload();

                id<MTLCommandBuffer> commands = [queue() commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                id<MTLComputePipelineState> pipeline = md->pipeline;
                if (cmp != nullptr)
                    pipeline = cmp->pipeline;
                else if (flags != 0)
                {
                    pipeline = md->pipelines[flags];
                    if (pipeline == nil)
                        pipeline = md->pipelines[flags]
                                = makePipeline(md->library, @"fakeOwlLaunch", flags, md->path);
                    if (pipeline == nil)
                        return;
                }
                [encoder setComputePipelineState:pipeline];
                [encoder setBuffer:buffer offset:launchOffset atIndex:0];
                [encoder useResource:buffer usage:MTLResourceUsageRead];
                if (cmp != nullptr)
                    [encoder useResource:cmp->table usage:MTLResourceUsageRead];
                for (id<MTLAccelerationStructure> a : accels)
                    [encoder useResource:a usage:MTLResourceUsageRead];
                for (id<MTLTexture> t : usedTextures)
                    [encoder useResource:t usage:MTLResourceUsageRead];
                Heap::get().use(encoder);
                [encoder useResource:log usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                // Rays that are traced together should be close to each
                // other: blocks of an image; but tall and narrow launches
                // are lists of rays, wrapped into rows, whose neighbors are
                // in the same row
                MTLSize threadgroup = uint64_t(h) > uint64_t(w) * 4 ? MTLSizeMake(64, 1, 1) : MTLSizeMake(8, 8, 1);
                if (!frames)
                {
                    [encoder dispatchThreads:MTLSizeMake(NSUInteger(w), NSUInteger(h), 1)
                       threadsPerThreadgroup:threadgroup];
                }
                else
                {
                    id<MTLBuffer> overflow = stackOverflowFlag();
                    *(uint32_t*)overflow.contents = 0;
                    [encoder useResource:stack usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                    [encoder useResource:overflow usage:MTLResourceUsageWrite];
                    // The encoder runs the tiles one after the other (they
                    // share the stacks)
                    for (uint32_t y = 0; y < uint32_t(h); y += tileRows)
                    {
                        FrameArgs args = { stack.gpuAddress, overflow.gpuAddress, { 0, y }, stackSize, 0 };
                        [encoder setBytes:&args length:sizeof(args) atIndex:1];
                        if (y != 0)
                            [encoder memoryBarrierWithResources:&stack count:1];
                        [encoder dispatchThreads:MTLSizeMake(NSUInteger(w), std::min<NSUInteger>(tileRows, h - y), 1)
                           threadsPerThreadgroup:threadgroup];
                    }
                }
                [encoder endEncoding];
                if (waitFor(commands, "launch"))
                    printLog(log);
                if (frames && *(uint32_t*)stackOverflowFlag().contents != 0)
                {
                    md->frameDepth = std::min(md->frameDepth * 2, 64u);
                    FAKE_LOG(fake::logging::Level::Error) << "Metal backend: a frame stack overflowed, results of "
                            "this launch are wrong; next launches of " << md->path << " get stacks for "
                            << md->frameDepth << " levels of program calls";
                }
            }
        }

        //--- kernels ---------------------------------------------------

        namespace
        {
            struct KernelPipeline
            {
                // Threads to launch at once. macOS kills launches that keep the
                // GPU busy with long running threads ("Internal Error"), so
                // that grows as long as the kernel proves to be fast
                static constexpr uint64_t MinPart = 8192;
                uint64_t part = MinPart;
                id<MTLComputePipelineState> pipeline = nil;
                uint32_t frame = 0; // the stack each thread needs
            };

            // The pipeline of a kernel (symbol: <frame size>_<entry point>)
            // of the metallib at path; made when first launched
            KernelPipeline& kernelPipeline(const char* path, const char* symbol)
            {
                static std::mutex mutex;
                static std::map<std::string, id<MTLLibrary>> libraries;
                static std::map<std::pair<std::string, std::string>, KernelPipeline> pipelines;
                std::lock_guard<std::mutex> lock(mutex);

                auto key = std::make_pair(std::string(path), std::string(symbol));
                auto it = pipelines.find(key);
                if (it != pipelines.end())
                    return it->second;
                KernelPipeline& result = pipelines[key];

                auto lib = libraries.find(path);
                if (lib == libraries.end())
                {
                    NSError* error = nil;
                    id<MTLLibrary> library = [device() newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&error];
                    if (library == nil)
                        FAKE_LOG(fake::logging::Level::Error) << "Could not load metallib " << path << ": "
                                                              << error.localizedDescription.UTF8String;
                    lib = libraries.emplace(path, library).first;
                }
                if (lib->second == nil)
                    return result;

                const char* entry = strchr(symbol, '_') + 1;
                result.frame = uint32_t(std::atoi(symbol));
                result.pipeline = makePipeline(lib->second, @"fakeOwlKernelLaunch", result.frame ? PfFrames : 0,
                                               std::string(path) + " (" + entry + ")", nil, metal::programId(std::string(entry)));
                return result;
            }
        } // namespace

        void launchKernel(const char* path, const char* symbol, const unsigned* grid, const unsigned* block,
                          const void* args, unsigned size)
        {
            @autoreleasepool
            {
                KernelPipeline& kp = kernelPipeline(path, symbol);
                if (kp.pipeline == nil)
                    return;

                GpuData data;
                data.heap = Heap::get().update();
                size_t launchOffset = data.add(nullptr, sizeof(MetalLaunch));
                std::vector<id<MTLTexture>> usedTextures = addTextures(data, launchOffset);
                addHeap(data, launchOffset);
                id<MTLBuffer> log = printfLog();
                *(uint32_t*)log.contents = 0;
                data.at<MetalLaunch>(launchOffset).log = log.gpuAddress;
                data.at<MetalLaunch>(launchOffset).logCapacity = uint32_t(log.length);
                size_t argsOffset = data.add(args, size);

                uint64_t threads = uint64_t(grid[0]) * grid[1] * grid[2] * block[0] * block[1] * block[2];
                uint64_t tile = std::min<uint64_t>(threads, 1ull << 31);
                id<MTLBuffer> stack = nil;
                if (kp.frame != 0)
                {
                    tile = std::clamp<uint64_t>(MaxStackBytes / kp.frame, 1, tile);
                    stack = stackBuffer(tile * kp.frame);
                    if (stack == nil)
                        return;
                    data.at<MetalLaunch>(launchOffset).stackGpuStart = stack.gpuAddress;
                    data.at<MetalLaunch>(launchOffset).stackGpuSize = stack.length;
                }
                if (threads > ~0u)
                {
                    FAKE_LOG(fake::logging::Level::Error) << "Metal backend: too many kernel threads";
                    return;
                }

                id<MTLBuffer> buffer = data.upload();
                id<MTLBuffer> overflow = stackOverflowFlag();
                if (stack != nil)
                    *(uint32_t*)overflow.contents = 0;

                bool ok = true;
                for (uint64_t begin = 0, end; ok && begin < threads; begin = end)
                {
                    uint64_t part = kp.part;
                    end = std::min(threads, begin + part);

                    id<MTLCommandBuffer> commands = [queue() commandBuffer];
                    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
                    [encoder setComputePipelineState:kp.pipeline];
                    [encoder setBuffer:buffer offset:launchOffset atIndex:0];
                    [encoder setBuffer:buffer offset:argsOffset atIndex:3];
                    for (id<MTLTexture> t : usedTextures)
                        [encoder useResource:t usage:MTLResourceUsageRead];
                    Heap::get().use(encoder);
                    [encoder useResource:log usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                    if (stack != nil)
                    {
                        [encoder useResource:stack usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                        [encoder useResource:overflow usage:MTLResourceUsageWrite];
                    }
                    for (uint64_t first = begin; first < end; first += tile)
                    {
                        KernelLaunch kl = { { grid[0], grid[1], grid[2] }, { block[0], block[1], block[2] },
                                            uint32_t(first), 0 };
                        [encoder setBytes:&kl length:sizeof(kl) atIndex:2];
                        if (stack != nil)
                        {
                            FrameArgs fa = { stack.gpuAddress, overflow.gpuAddress, { 0, 0 }, kp.frame, 0 };
                            [encoder setBytes:&fa length:sizeof(fa) atIndex:1];
                            if (first != begin)
                                [encoder memoryBarrierWithResources:&stack count:1];
                        }
                        [encoder dispatchThreads:MTLSizeMake(NSUInteger(std::min(tile, end - first)), 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(kp.pipeline.threadExecutionWidth, 1, 1)];
                    }
                    [encoder endEncoding];
                    ok = waitFor(commands, "kernel launch");

                    double ms = (commands.GPUEndTime - commands.GPUStartTime) * 1000.;
                    if (ms > 100.)
                        kp.part = std::max(part / 8, KernelPipeline::MinPart);
                    else if (ms < 10. && end - begin == part)
                        kp.part = std::min<uint64_t>(part * 8, 1ull << 32);
                }
                if (ok)
                    printLog(log);
                if (stack != nil && *(uint32_t*)overflow.contents != 0)
                    FAKE_LOG(fake::logging::Level::Error) << "Metal backend: the frame stack of kernel "
                            << symbol << " overflowed, its results are wrong";
            }
        }
    } // metal

    extern "C" void* fakeOwlDeviceAlloc(size_t n)
    {
        return metal::Arena::get().alloc(n);
    }

    extern "C" void fakeOwlDeviceFree(void* p)
    {
        metal::Arena::get().free(p);
    }

    Accel::SP createAccel()
    {
        return std::make_shared<metal::Accel>();
    }

    //--- Textures (TextureBackend.h); sampled on the GPU only ---

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat texelFormat, uint32_t size_x, uint32_t size_y, const void* texels,
            OWLTextureFilterMode filterMode, OWLTextureAddressMode addressMode_x,
            OWLTextureAddressMode addressMode_y, OWLTextureColorSpace colorSpace, uint32_t linePitchInBytes)
    {
        OWLTextureAddressMode addressModes[3] = { addressMode_x, addressMode_y, addressMode_y };
        return metal::createTextureStorage(texelFormat, 2, size_x, size_y, 1, texels,
                                           filterMode, addressModes, colorSpace, linePitchInBytes);
    }

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat texelFormat, uint32_t size_x, uint32_t size_y, uint32_t size_z, const void* texels,
            OWLTextureFilterMode filterMode, OWLTextureAddressMode addressMode,
            OWLTextureColorSpace colorSpace, uint32_t linePitchInBytes)
    {
        OWLTextureAddressMode addressModes[3] = { addressMode, addressMode, addressMode };
        return metal::createTextureStorage(texelFormat, 3, size_x, size_y, size_z, texels,
                                           filterMode, addressModes, colorSpace, linePitchInBytes);
    }

    std::unique_ptr<ArrayStorage> createArrayStorage(const cudaChannelFormatDesc& format, size_t width,
                                                     size_t height, size_t depth)
    {
        unsigned channels = (format.x != 0) + (format.y != 0) + (format.z != 0) + (format.w != 0);
        if (channels == 0 || !metal::ArrayStorage::supported(format))
            return nullptr;
        return std::make_unique<metal::ArrayStorage>(format, channels, width, height, depth);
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
