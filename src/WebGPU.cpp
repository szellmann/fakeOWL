// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// The WebGPU backend's host side: acceleration structures (Visionaray's
// binary BVHs, which the device runtime traverses, see WebGPUDevice.cpp),
// launches, and textures. The host is wasm32: its memory is mirrored to
// the GPU for a launch, so the data structures here (WebGPUShared.h) are
// used by the device where they are.

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <thread>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

#include <visionaray/aligned_vector.h>
#include <visionaray/bvh.h>
#if FAKE_OWL_WEBGPU_CWBVH
#include <visionaray/detail/thread_pool.h>
#endif

#include "Accel.h"
#include "AnyHit.h"
#include "Bounds.h"
#include "ClosestHit.h"
#include "Context.h"
#include "Geom.h"
#include "Intersect.h"
#include "Logging.h"
#include "Miss.h"
#include "Module.h"
#include "Params.h"
#include "RayGen.h"
#include "Texture.h"
#include "TextureBackend.h"
#include "Trace.h"
#include "WebGPU.h"
#include "WebGPUShared.h"

#ifdef __EMSCRIPTEN_PTHREADS__
#include <emscripten/threading.h>
#endif

// WebGPULibrary.js: WebGPU calls; they wait for the GPU (JSPI)
extern "C"
{
    int fakeOwlGpuInit();
    void fakeOwlGpuSetOptions(int debug, int tileMs, int tilePixels);
    int fakeOwlGpuLoadModule(const char* wgsl);
    int fakeOwlGpuCombineModules(const int* ids, int n, const uint32_t* programs, int numPrograms);
    // copies ranges (pairs of addresses) of the GPU heap to host memory
    int fakeOwlGpuRead(uint32_t ranges, uint32_t numRanges);
    int fakeOwlGpuLaunch(int module, int entryPoint, uint32_t launch, uint32_t w, uint32_t h, uint32_t heapTop,
                         uint32_t params, uint32_t paramsSize, uint32_t mirror);
}

namespace fake
{
    namespace webgpu
    {
        using namespace visionaray;

        static_assert(sizeof(TextureRef) == sizeof(fake::Texture::Reference), "TextureRef: see fake::Texture::Reference");

        //--- the thread that talks to the GPU --------------------------

        // Each browser thread has a WebGPU device of its own, and only
        // threads whose function JavaScript called with JSPI can wait for
        // the GPU (main(), and pthreads; not the callbacks of a page's main
        // loop). When programs first use the GPU from another thread than the
        // page's, all of it is done by one thread, for which the others
        // wait (the page's, too: it does nothing else meanwhile). Else, as
        // in builds without threads, the callers do it: the page stays
        // responsive while main() waits. FAKE_OWL_GPU_THREAD=0|1 sets which.
#ifdef __EMSCRIPTEN_PTHREADS__
        class GpuThread
        {
        public:
            static bool used()
            {
                static const bool u = []() {
                    if (const char* e = std::getenv("FAKE_OWL_GPU_THREAD"))
                        return std::atoi(e) != 0;
                    return !emscripten_is_main_browser_thread();
                }();
                return u;
            }

            static GpuThread& get()
            {
                static GpuThread* t = new GpuThread; // (the thread never ends)
                return *t;
            }

            void run(const std::function<void()>& func)
            {
                if (std::this_thread::get_id() == thread.get_id())
                {
                    func();
                    return;
                }
                Task task{ &func };
                std::unique_lock<std::mutex> lock(mutex);
                tasks.push_back(&task);
                wake.notify_one();
                done.wait(lock, [&]() { return task.done; });
            }

        private:
            struct Task
            {
                const std::function<void()>* func;
                bool done = false;
            };

            GpuThread()
            {
                std::lock_guard<std::mutex> lock(mutex);
                thread = std::thread([this]() { loop(); });
            }

            void loop()
            {
                for (;;)
                {
                    Task* task = nullptr;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        wake.wait(lock, [&]() { return !tasks.empty(); });
                        task = tasks.front();
                        tasks.pop_front();
                    }
                    (*task->func)();
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        task->done = true;
                    }
                    done.notify_all();
                }
            }

            std::mutex mutex;
            std::condition_variable wake, done;
            std::deque<Task*> tasks;
            std::thread thread;
        };
#endif

        template <typename Func>
        static void onGpuThread(const Func& func)
        {
#ifdef __EMSCRIPTEN_PTHREADS__
            if (GpuThread::used())
            {
                GpuThread::get().run(func);
                return;
            }
#endif
            func();
        }

        //--- the mirror of host memory ---------------------------------

        // The GPU heap mirrors host memory, which the device code sees
        // where it is. A launch uploads only what the host changed since
        // the last (WebGPULibrary.js uploads all of it when it creates the
        // GPU heap):
        // - memory the host writes without telling: OWL buffers, and
        //   cudaMallocHost() and cudaMallocManaged() memory (regions
        //   compared with a copy of what was uploaded, by page)
        // - what the host says it changed: cudaMemcpy() and cudaMemset()
        //   to cudaMalloc() memory, cudaMemcpy2DToArray(), and the backend's
        //   own data (BVHs, hit records, the launch's data, SBT data)
        // What launches store is copied back: the pages they changed, where
        // they are in a region (and its copy), and elsewhere the words they
        // stored (the device runtime marks them, see markSt). Memory the
        // host only reads with CUDA's functions (cudaMalloc(), OWL device
        // buffers) is not copied back by the launch, but when the host
        // reads it (see memoryRead(); "stale" is where the host's copy is
        // older than the GPU's; FAKE_OWL_MIRROR=eager turns this off). With
        // FAKE_OWL_MIRROR=full (or ?fakeOwlMirror=full in the page's URL),
        // all of host memory is uploaded for each launch;
        // FAKE_OWL_MIRROR=check checks that the GPU heap equals host
        // memory in the regions after the upload, and says where it doesn't.
        class Mirror
        {
        public:
            enum Mode : uint32_t { MmIncremental = 0, MmFull = 1, MmCheck = 2 };
            typedef std::pair<uint32_t, uint32_t> Range; // [first, second)

            // What a launch passes to fakeOwlGpuLaunch() (pairs of byte
            // addresses [begin, end))
            struct Info
            {
                uint32_t mode;
                uint32_t numUploads;
                uint32_t uploads;
                uint32_t numRegions;
                uint32_t regions;
                uint32_t numWritten; // set by the launch: what it copied back
                uint32_t written;
                uint32_t writtenCapacity;
                uint32_t lazy;       // per region: 1, not to be copied back
                uint32_t numStale;   // set by the launch: what it stored there
                uint32_t stale;      // (instead, if there are more than the
                                     // capacity: bigger ranges)
            };

            // A launch's lists (its Info points to them)
            struct Lists
            {
                Info info = {};
                std::vector<Range> uploads, writeBack, written, stale;
                std::vector<uint32_t> lazy; // (as writeBack)

                uint32_t address()
                {
                    info.numUploads = uint32_t(uploads.size());
                    info.uploads = addr(uploads.data());
                    info.numRegions = uint32_t(writeBack.size());
                    info.regions = addr(writeBack.data());
                    info.written = addr(written.data());
                    info.writtenCapacity = uint32_t(written.size());
                    info.numWritten = 0;
                    info.lazy = addr(lazy.data());
                    info.stale = addr(stale.data());
                    info.numStale = 0;
                    return addr(&info);
                }
            };

            static Mirror& get()
            {
                static Mirror m;
                return m;
            }

            void allocated(const void* p, std::size_t n, bool compared)
            {
                if (p == nullptr || n == 0)
                    return;
                std::lock_guard<std::mutex> lock(mutex);
                Region& r = regions[addr(p)];
                r.end = addr(p) + uint32_t(n);
                removeStale(addr(p), r.end);
                r.compared = compared;
                r.fresh = true; // (uploaded whole, at the next launch)
                r.shadow.clear();
                r.shadow.shrink_to_fit();
            }

            void released(const void* p)
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto it = regions.find(addr(p));
                if (it == regions.end())
                    return;
                removeStale(it->first, it->second.end);
                regions.erase(it);
            }

            // Before the host reads memory: what launches stored there
            void read(const void* p, std::size_t n)
            {
                if (p == nullptr || n == 0)
                    return;
                uint32_t begin = addr(p) & ~3u, end = (addr(p) + uint32_t(n) + 3) & ~3u;
                std::vector<Range> ranges;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    ranges = takeStale(begin, end);
                }
                fetch(ranges);
            }

            void changed(const void* p, std::size_t n)
            {
                if (p == nullptr || n == 0)
                    return;
                uint32_t begin = addr(p), end = addr(p) + uint32_t(n);
                // Uploads are of words: the other bytes of the first and the
                // last have to be the GPU's
                for (uint32_t w : { begin & ~3u, (end - 1) & ~3u })
                {
                    uint32_t b = std::max(begin, w), e = std::min(end, w + 4);
                    if (e - b == 4)
                        continue;
                    std::vector<Range> word;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        word = takeStale(w, w + 4);
                    }
                    if (word.empty())
                        continue;
                    uint8_t bytes[4];
                    std::memcpy(bytes, (const void*)uintptr_t(b), e - b);
                    fetch(word);
                    std::memcpy((void*)uintptr_t(b), bytes, e - b);
                }
                std::lock_guard<std::mutex> lock(mutex);
                removeStale(begin & ~3u, (end + 3) & ~3u);
                dirty.push_back({ begin, end });
            }

            // Before a launch: what to upload, and where stores go back
            // (extra: a range the launch stores into, e.g. its results)
            void prepare(Lists& l, const void* extra = nullptr, std::size_t extraBytes = 0)
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto& uploads = l.uploads;
                auto& writeBack = l.writeBack;
                uploads.clear();
                writeBack.clear();
                l.lazy.clear();
                // (each thread has a WebGPU device, and a GPU heap, of its own)
                if (pthread_t self = pthread_self(); !owned || !pthread_equal(owner, self))
                {
                    if (owned)
                        for (auto& entry : regions)
                            entry.second.fresh = true;
                    if (!stale.empty())
                    {
                        FAKE_LOG(fake::logging::Level::Error)
                            << "WebGPU backend: launches in several threads: what the last thread's stored is lost "
                               "(FAKE_OWL_MIRROR=eager copies it back)";
                        stale.clear();
                    }
                    owner = self;
                    owned = true;
                }
                const bool lazy = mode() == MmIncremental && !eager();
                for (auto& [begin, r] : regions)
                {
                    writeBack.push_back({ begin, r.end });
                    l.lazy.push_back(lazy && !r.compared ? 1 : 0);
                    if (!r.compared)
                    {
                        if (r.fresh)
                            uploads.push_back({ begin, r.end });
                        r.fresh = false;
                        continue;
                    }
                    const uint8_t* host = (const uint8_t*)uintptr_t(begin);
                    std::size_t size = r.end - begin;
                    if (r.fresh || r.shadow.size() != size)
                    {
                        uploads.push_back({ begin, r.end });
                        r.shadow.assign(host, host + size);
                        r.fresh = false;
                        continue;
                    }
                    for (std::size_t o = 0; o < size; o += PageBytes)
                    {
                        std::size_t len = std::min<std::size_t>(PageBytes, size - o);
                        if (same(host + o, r.shadow.data() + o, len))
                            continue;
                        std::memcpy(r.shadow.data() + o, host + o, len);
                        uint32_t a = begin + uint32_t(o);
                        if (!uploads.empty() && uploads.back().second == a)
                            uploads.back().second = a + uint32_t(len);
                        else
                            uploads.push_back({ a, a + uint32_t(len) });
                    }
                }
                uploads.insert(uploads.end(), dirty.begin(), dirty.end());
                dirty.clear();
                std::sort(uploads.begin(), uploads.end());
                std::vector<std::pair<uint32_t, uint32_t>> merged;
                for (const auto& u : uploads)
                    if (!merged.empty() && u.first <= merged.back().second + 64
                        && (u.first <= merged.back().second || !isStale(merged.back().second & ~3u, (u.first + 3) & ~3u)))
                        merged.back().second = std::max(merged.back().second, u.second);
                    else
                        merged.push_back(u);
                uploads.swap(merged);
                if (extra != nullptr && extraBytes != 0)
                {
                    Range r{ addr(extra), addr(extra) + uint32_t(extraBytes) };
                    auto at = std::lower_bound(writeBack.begin(), writeBack.end(), r);
                    l.lazy.insert(l.lazy.begin() + (at - writeBack.begin()), 0);
                    writeBack.insert(at, r);
                }
                l.written.resize(4096);
                l.stale.resize(4096);
                l.info.mode = mode();
            }

            // After a launch: the copies of the regions it stored into
            void finish(const Lists& l)
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (uint32_t i = 0; i < l.info.numStale; ++i)
                    addStale(l.stale[i].first, l.stale[i].second);
                uint32_t n = std::min(l.info.numWritten, l.info.writtenCapacity);
                for (uint32_t i = 0; i < n; ++i)
                {
                    uint32_t begin = l.written[i].first, end = l.written[i].second;
                    auto it = regions.upper_bound(begin);
                    if (it != regions.begin())
                        --it;
                    for (; it != regions.end() && it->first < end; ++it)
                    {
                        Region& r = it->second;
                        if (!r.compared || r.shadow.size() != r.end - it->first)
                            continue;
                        uint32_t a = std::max(begin, it->first), b = std::min(end, r.end);
                        if (a < b)
                            std::memcpy(r.shadow.data() + (a - it->first), (const void*)uintptr_t(a), b - a);
                    }
                }
            }

        private:
            enum { PageBytes = 4096 };

            // (stale: disjoint ranges by their first address)
            void addStale(uint32_t begin, uint32_t end)
            {
                auto it = stale.upper_bound(begin);
                if (it != stale.begin() && std::prev(it)->second >= begin)
                    --it;
                while (it != stale.end() && it->first <= end)
                {
                    begin = std::min(begin, it->first);
                    end = std::max(end, it->second);
                    it = stale.erase(it);
                }
                if (begin < end)
                    stale[begin] = end;
            }

            bool isStale(uint32_t begin, uint32_t end) const
            {
                auto it = stale.lower_bound(end);
                return begin < end && it != stale.begin() && std::prev(it)->second > begin;
            }

            // what of a range is stale, which it is no longer after this
            std::vector<Range> takeStale(uint32_t begin, uint32_t end)
            {
                std::vector<Range> taken;
                if (begin >= end || stale.empty())
                    return taken;
                auto it = stale.upper_bound(begin);
                if (it != stale.begin() && std::prev(it)->second > begin)
                    --it;
                while (it != stale.end() && it->first < end)
                {
                    Range r = *it;
                    it = stale.erase(it);
                    taken.push_back({ std::max(r.first, begin), std::min(r.second, end) });
                    if (r.first < begin)
                        stale[r.first] = begin;
                    if (r.second > end)
                        stale[end] = r.second;
                }
                return taken;
            }

            void removeStale(uint32_t begin, uint32_t end)
            {
                takeStale(begin, end);
            }

            // copies ranges of the GPU heap to host memory
            void fetch(const std::vector<Range>& ranges)
            {
                if (ranges.empty())
                    return;
                bool ok = false;
                onGpuThread([&]() {
                    ok = pthread_equal(owner, pthread_self())
                         && fakeOwlGpuRead(addr(ranges.data()), uint32_t(ranges.size()));
                });
                if (!ok)
                    FAKE_LOG(fake::logging::Level::Error)
                        << "WebGPU backend: cannot read what a launch stored (other threads than the one that launched "
                           "cannot, FAKE_OWL_MIRROR=eager copies it back)";
            }

            static bool eager()
            {
                static const bool e = []() {
                    const char* v = std::getenv("FAKE_OWL_MIRROR");
                    return v != nullptr && std::string(v) == "eager";
                }();
                return e;
            }

            struct Region
            {
                uint32_t end = 0;
                bool compared = false;
                bool fresh = true;
                std::vector<uint8_t> shadow; // (compared regions: what was uploaded)
            };

            static uint32_t addr(const void* p)
            {
                return uint32_t(uintptr_t(p));
            }

            // (memcmp() compares bytes, one at a time)
            static bool same(const uint8_t* a, const uint8_t* b, std::size_t n)
            {
                std::size_t i = 0;
                for (; i + 32 <= n; i += 32)
                {
                    uint64_t x[4], y[4];
                    std::memcpy(x, a + i, 32);
                    std::memcpy(y, b + i, 32);
                    if (((x[0] ^ y[0]) | (x[1] ^ y[1]) | (x[2] ^ y[2]) | (x[3] ^ y[3])) != 0)
                        return false;
                }
                for (; i < n; ++i)
                    if (a[i] != b[i])
                        return false;
                return true;
            }

            static uint32_t mode()
            {
                static const uint32_t m = []() {
                    const char* e = std::getenv("FAKE_OWL_MIRROR");
                    std::string v = e != nullptr ? e : "";
                    return v == "full" ? uint32_t(MmFull) : v == "check" ? uint32_t(MmCheck) : uint32_t(MmIncremental);
                }();
                return m;
            }

            std::mutex mutex;
            std::map<uint32_t, Region> regions; // by first address
            std::vector<std::pair<uint32_t, uint32_t>> dirty;
            std::map<uint32_t, uint32_t> stale;
            pthread_t owner = {}; // the thread that launches
            bool owned = false;
        };

        void memoryAllocated(const void* p, std::size_t n, bool hostWritable)
        {
            Mirror::get().allocated(p, n, hostWritable);
        }

        void memoryReleased(const void* p)
        {
            Mirror::get().released(p);
        }

        void memoryRead(const void* p, std::size_t n)
        {
            Mirror::get().read(p, n);
        }

        void memoryChanged(const void* p, std::size_t n)
        {
            Mirror::get().changed(p, n);
        }

        template <typename V>
        static void changedData(const V& v)
        {
            if (!v.empty())
                memoryChanged(v.data(), v.size() * sizeof(v[0]));
        }

        // Bounds of user geometry primitives while their BVH is built (by
        // geom_id, then prim_id), for get_bounds()
        static const std::vector<std::vector<aabb>>* userPrimBounds = nullptr;

        inline aabb get_bounds(const UserPrim& prim)
        {
            return (*userPrimBounds)[prim.geom_id][prim.prim_id];
        }

        inline aabb get_bounds(const InstancePrim& inst)
        {
            return inst.bounds;
        }

        // Spatial splits (SBVH) are not used
        inline void split_primitive(aabb&, aabb&, float, int, const UserPrim&)
        {
        }

        inline void split_primitive(aabb&, aabb&, float, int, const InstancePrim&)
        {
        }

        namespace
        {
            // Marks the any-hit programs of user geometry in the list of the
            // programs a launch uses (WebGPULibrary.js has it, too)
            const uint32_t UserAnyHitBits = 0x55555555u;

            enum EntryPoint { EpLaunch = 0, EpBounds = 1, EpKernels = 2 };

            uint32_t address(const void* p)
            {
                return uint32_t(uintptr_t(p));
            }

            uint32_t programId(const Program* program)
            {
                return program != nullptr && program->isValid() ? uint32_t(uintptr_t(program->entryPointSym)) : 0;
            }

            // The GPU heap mirrors the host's memory up to the break
            uint32_t heapTop()
            {
                return address(sbrk(0));
            }

            // OWL's 3x4 transforms are column-major, as mat4x3
            mat4x3 toMat4x3(const float* m)
            {
                return mat4x3(vec3(m[0], m[1], m[2]), vec3(m[3], m[4], m[5]), vec3(m[6], m[7], m[8]),
                              vec3(m[9], m[10], m[11]));
            }

            // a after b
            mat4x3 compose(const mat4x3& a, const mat4x3& b)
            {
                mat3 la(a.col0, a.col1, a.col2);
                return mat4x3(la * b.col0, la * b.col1, la * b.col2, la * b.col3 + a.col3);
            }

            mat4x3 invertAffine(const mat4x3& m)
            {
                mat3 a(m.col0, m.col1, m.col2);
                mat3 inv = inverse(a);
                return mat4x3(inv.col0, inv.col1, inv.col2, -(inv * m.col3));
            }

            aabb transformBounds(const aabb& b, const mat4x3& m)
            {
                aabb result;
                result.invalidate();
                for (int i = 0; i < 8; ++i)
                {
                    vec3 p((i & 1) ? b.max.x : b.min.x, (i & 2) ? b.max.y : b.min.y, (i & 4) ? b.max.z : b.min.z);
                    result.insert(m.col0 * p.x + m.col1 * p.y + m.col2 * p.z + m.col3);
                }
                return result;
            }

            template <typename P>
            bvh<P> buildBvh(aligned_vector<P>& prims, int maxLeafSize)
            {
                binned_sah_builder builder;
                builder.enable_spatial_splits(false);
                return builder.build(bvh<P>{}, prims.data(), prims.size(), maxLeafSize, maxLeafSize);
            }
        } // namespace

        // A module's WGSL. The WebGPU state (device, modules, pipelines;
        // WebGPULibrary.js) is per thread, as JavaScript's is per worker,
        // and OWL calls come from several (a device's commits and its
        // renderer may run on different ones): each thread loads the
        // modules it launches into its own state, when it first does
        struct ModuleData
        {
            std::string wgsl;
            uint64_t serial = 0; // (addresses get reused)
        };
        std::atomic<uint64_t> moduleSerial{ 0 };

        // The id of a module in this thread's WebGPU state (0 on errors)
        static int gpuModuleHere(const ModuleData* md)
        {
            thread_local std::map<uint64_t, int> loaded;
            auto it = loaded.find(md->serial);
            if (it != loaded.end())
                return it->second;
            int id = 0;
            if (loaded.empty()) // (this thread's first)
            {
                auto env = [](const char* name) { const char* v = std::getenv(name); return v ? std::atoi(v) : 0; };
                fakeOwlGpuSetOptions(env("FAKE_OWL_DEBUG"), env("FAKE_OWL_TILE_MS"), env("FAKE_OWL_TILE_PIXELS"));
            }
            if (!fakeOwlGpuInit())
                FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: no WebGPU device";
            else if ((id = fakeOwlGpuLoadModule(md->wgsl.c_str())) == 0)
                FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: could not create the module's pipelines";
            loaded[md->serial] = id;
            return id;
        }

        int gpuModule(const ModuleData* md)
        {
            int id = 0;
            onGpuThread([&]() { id = gpuModuleHere(md); });
            return id;
        }

        // Adds the GPU module of a program to modules, once
        void addModule(std::vector<int>& modules, const Program* program)
        {
            if (program == nullptr || !program->isValid() || program->module == nullptr)
                return;
            auto* md = (const ModuleData*)program->module->handle;
            int id = md != nullptr ? gpuModule(md) : 0;
            if (id != 0 && std::find(modules.begin(), modules.end(), id) == modules.end())
                modules.push_back(id);
        }

        void* loadModule(const char* wgsl)
        {
            bool ok = false;
            onGpuThread([&]() { ok = fakeOwlGpuInit() != 0; });
            if (!ok)
            {
                FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: no WebGPU device";
                return nullptr;
            }
            ModuleData* md = new ModuleData;
            md->wgsl = wgsl;
            md->serial = ++moduleSerial;
            if (gpuModule(md) == 0) // (checks it)
            {
                delete md;
                return nullptr;
            }
            return md;
        }

        void releaseModule(void* handle)
        {
            delete (ModuleData*)handle;
        }

        // Runs a user geometry's bounds program on the GPU, for each of its
        // primitives
        static std::vector<aabb> computeBounds(const UserGeom* geom)
        {
            std::size_t primCount = geom->getPrimCount();
            std::vector<aabb> result(primCount);
            if (primCount == 0)
                return result;

            Bounds* bounds = geom->getBoundsProg();
            ModuleData* md = bounds != nullptr && bounds->module != nullptr ? (ModuleData*)bounds->module->handle
                                                                             : nullptr;
            if (md == nullptr || programId(bounds) == 0)
            {
                FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: no bounds program for user geometry";
                return result;
            }

            std::vector<float> out(primCount * 6, 0.f);
            Launch launch;
            launch.kind = LkBounds;
            launch.boundsProgram = programId(bounds);
            launch.boundsData = geom->dataPtr;
            launch.boundsOut = out.data();
            launch.boundsCount = uint32_t(primCount);
            int id = gpuModule(md);
            if (id == 0)
                return result;
            memoryChanged(&launch, sizeof(launch));
            memoryChanged(geom->dataPtr, geom->sizeOfVarStruct);
            Mirror::Lists mirror;
            onGpuThread([&]() {
                Mirror::get().prepare(mirror, out.data(), out.size() * sizeof(float));
                if (!fakeOwlGpuLaunch(id, EpBounds, address(&launch), uint32_t(primCount), 1, heapTop(), 0, 0,
                                      mirror.address()))
                    FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: bounds program launch failed";
                Mirror::get().finish(mirror);
            });

            for (std::size_t i = 0; i < primCount; ++i)
            {
                const float* b = out.data() + i * 6;
                result[i] = aabb(vec3(b[0], b[1], b[2]), vec3(b[3], b[4], b[5]));
            }
            return result;
        }

        // Acceleration structure of a group, and its traversable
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

            // Registry entries may outlive their accels
            static std::set<const Accel*>& live()
            {
                static std::set<const Accel*> accels;
                return accels;
            }

            void reset(UserGeom** userGeoms, std::size_t numUserGeoms) override
            {
                clear();
                geoms.assign(userGeoms, userGeoms + numUserGeoms);
                kind = GkUser;
            }

            void reset(TrianglesGeom** triGeoms, std::size_t numTriGeoms) override
            {
                clear();
                geoms.assign(triGeoms, triGeoms + numTriGeoms);
                kind = GkTriangles;
            }

            void reset(fake::Accel::SP* children, unsigned* instIDs, float* transforms, std::size_t numChildren) override
            {
                clear();
                this->children.assign(children, children + numChildren);
                for (std::size_t i = 0; i < numChildren; ++i)
                {
                    this->instIDs.push_back(instIDs != nullptr ? instIDs[i] : unsigned(i));
                    static const float I[12] = { 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f };
                    this->transforms.push_back(toMat4x3(transforms != nullptr ? transforms + i * 12 : I));
                }
                kind = GkInstances;
            }

            void build() override
            {
                group = Group();
                trianglesBvh = {};
#if FAKE_OWL_WEBGPU_CWBVH
                trianglesCwbvh = {};
#endif
                userBvh = {};
                instances.clear();
                instanceBounds.clear();
                instancesBvh = {};
                flatBvh = {};
#if FAKE_OWL_WEBGPU_CWBVH
                flatCwbvh = {};
#endif

                if (kind == GkTriangles)
                    buildTriangles();
                else if (kind == GkUser)
                    buildUser();
                else if (kind == GkInstances)
                    flattenInstances();
                // (rebuilt after at most one launch with the flattened BVH)
                rebuiltSoon = flattened && launchesSinceBuild <= 1 ? rebuiltSoon + 1 : 0;
                flattened = false;
                launchesSinceBuild = 0;

                if (group.kind == GkTriangles || group.kind == GkUser)
                {
                    // Traced directly: one instance of itself
                    Instance self;
                    self.group = &group;
                    self.instID = ~0u;
                    self.instIndex = 0;
                    self.objectToWorld = self.worldToObject = mat4x3(mat3::identity(), vec3(0.f));
                    instances.push_back(self);
                    instanceBounds.push_back(group.bounds);
                }
                group.instanceData = instances.data();
                group.numInstances = uint32_t(instances.size());
                if (!instances.empty() && instances.size() <= MaxLinearInstances)
                {
                    // Few: traces loop over them
                    if (group.kind == GkInstances)
                    {
                        group.bounds.invalidate();
                        for (const aabb& b : instanceBounds)
                            group.bounds.insert(b);
                    }
                }
                else if (!instances.empty())
                {
                    aligned_vector<InstancePrim> prims(instances.size());
                    for (std::size_t i = 0; i < instances.size(); ++i)
                    {
                        prims[i].geom_id = 0;
                        prims[i].prim_id = unsigned(i);
                        prims[i].bounds = instanceBounds[i];
                    }
                    // One instance per leaf: each costs a traversal of its
                    // own BVH
                    instancesBvh = buildBvh(prims, 1);
                    group.instances = instancesBvh.ref();
                    if (group.kind == GkInstances)
                        group.bounds = instancesBvh.node(0).get_bounds();
                }
                // (what traces read, see Mirror)
#if FAKE_OWL_WEBGPU_CWBVH
                changedData(trianglesCwbvh.nodes());
                changedData(trianglesCwbvh.primitives());
#else
                changedData(trianglesBvh.nodes());
                changedData(trianglesBvh.primitives());
#endif
                changedData(userBvh.nodes());
                changedData(userBvh.primitives());
                changedData(instancesBvh.nodes());
                changedData(instancesBvh.primitives());
                changedData(instances);
                memoryChanged(&group, sizeof(group));
            }

            void refit() override
            {
                build();
            }

            // Before a launch: groups of instances get their flattened BVH
            // (see buildFlat) at their first launch after a build, or, once
            // they were rebuilt right after it twice (animated), at their
            // second: those rebuilt for each launch don't pay for building it
            void beforeLaunch()
            {
                const unsigned at = rebuiltSoon >= 2 ? 1 : 0;
                if (launchesSinceBuild++ != at || group.kind != GkInstances)
                    return;
                flattened = true;
                buildFlat();
                if (group.flat.num_nodes() == 0)
                    return;
#if FAKE_OWL_WEBGPU_CWBVH
                changedData(flatCwbvh.nodes());
                changedData(flatCwbvh.primitives());
#else
                changedData(flatBvh.nodes());
                changedData(flatBvh.primitives());
#endif
                memoryChanged(&group, sizeof(group));
            }

            // Hit records per geometry and ray type, for a launch
            // (and adds the GPU modules of the hit programs to modules,
            // and their ids to programs)
            void updateHitRecords(uint32_t numRayTypes, std::vector<int>& modules, std::vector<uint32_t>& programs)
            {
                hit.assign(std::max<std::size_t>(geoms.size() * numRayTypes, 1), HitRecord{});
                group.anyHit = 0;
                for (std::size_t g = 0; g < geoms.size(); ++g)
                {
                    const Geom* geom = geoms[g];
                    for (uint32_t rt = 0; rt < numRayTypes; ++rt)
                    {
                        HitRecord& r = hit[g * numRayTypes + rt];
                        r.sbtData = geom->dataPtr;
                        r.closestHit = programId(geom->getClosestHitProg(int(rt)));
                        r.anyHit = programId(geom->getAnyHitProg(int(rt)));
                        group.anyHit |= r.anyHit != 0 ? 1u : 0u;
                        if (kind == GkUser)
                            r.intersection = programId(((const UserGeom*)geom)->getIntersectProg(int(rt)));
                        // (any-hit programs of user geometry have a
                        // dispatch of their own, see WebGPULibrary.js)
                        uint32_t anyHit = kind == GkUser && r.anyHit != 0 ? r.anyHit ^ UserAnyHitBits : r.anyHit;
                        programs.insert(programs.end(), { r.closestHit, anyHit, r.intersection });
                        addModule(modules, geom->getClosestHitProg(int(rt)));
                        addModule(modules, geom->getAnyHitProg(int(rt)));
                        if (kind == GkUser)
                            addModule(modules, ((const UserGeom*)geom)->getIntersectProg(int(rt)));
                    }
                }
                group.hit = hit.data();
                changedData(hit);
                memoryChanged(&group, sizeof(group));
                for (const Geom* geom : geoms)
                    memoryChanged(geom->dataPtr, geom->sizeOfVarStruct);
            }

            Group group;

        private:
            GroupKind kind = GkNone;
            unsigned launchesSinceBuild = 0;
            unsigned rebuiltSoon = 0;
            bool flattened = false;
            std::vector<Geom*> geoms;
            std::vector<fake::Accel::SP> children;
            std::vector<unsigned> instIDs;
            std::vector<mat4x3> transforms;

            bvh<TrianglePrim> trianglesBvh;
#if FAKE_OWL_WEBGPU_CWBVH
            cwbvh<TrianglePrim> trianglesCwbvh;
#endif
            bvh<UserPrim> userBvh;
            // Where traces start (see Group): the flattened instances
            aligned_vector<Instance> instances;
            aligned_vector<aabb> instanceBounds;
            bvh<InstancePrim> instancesBvh;
            // the triangles of all instances, in world space (see Group::flat)
            bvh<TrianglePrim> flatBvh;
#if FAKE_OWL_WEBGPU_CWBVH
            cwbvh<TrianglePrim> flatCwbvh;
#endif
            std::vector<HitRecord> hit;

            void clear()
            {
                kind = GkNone;
                geoms.clear();
                children.clear();
                instIDs.clear();
                transforms.clear();
            }

            void buildTriangles()
            {
                aligned_vector<TrianglePrim> prims;
                for (std::size_t g = 0; g < geoms.size(); ++g)
                {
                    TrianglesGeom* geom = (TrianglesGeom*)geoms[g];
                    geom->readBuffers();
                    for (std::size_t i = 0; i < geom->getIndexCount(); ++i)
                    {
                        owl::vec3i index = geom->getIndex(i);
                        owl::vec3f v1 = geom->getVertex(size_t(index.x));
                        owl::vec3f v2 = geom->getVertex(size_t(index.y));
                        owl::vec3f v3 = geom->getVertex(size_t(index.z));
                        TrianglePrim t;
                        t.v1 = vec3(v1.x, v1.y, v1.z);
                        t.e1 = vec3(v2.x - v1.x, v2.y - v1.y, v2.z - v1.z);
                        t.e2 = vec3(v3.x - v1.x, v3.y - v1.y, v3.z - v1.z);
                        t.geom_id = unsigned(g);
                        t.prim_id = unsigned(i);
                        prims.push_back(t);
                    }
                }
                if (prims.empty())
                    return;
#if FAKE_OWL_WEBGPU_CWBVH
                group.triangles = buildTriangleBvh(prims, trianglesBvh, trianglesCwbvh, group.bounds);
#else
                group.triangles = buildTriangleBvh(prims, trianglesBvh, group.bounds);
#endif
                group.kind = GkTriangles;
                group.numGeoms = uint32_t(geoms.size());
            }

            // A BVH over triangles, as traces traverse them
#if FAKE_OWL_WEBGPU_CWBVH
            static bvh_ref_t<TrianglePrim, TriangleNode> buildTriangleBvh(aligned_vector<TrianglePrim>& prims,
                                                                         bvh<TrianglePrim>& binary,
                                                                         cwbvh<TrianglePrim>& wide, aabb& bounds)
            {
                // (leaves of at most 3 triangles, as compressed wide nodes
                // need)
                binary = buildBvh(prims, 3);
                bounds = binary.node(0).get_bounds();
                wide = {};
                thread_pool pool(0); // (unused by the collapser: no threads, which wasm32 builds
                                     // without pthreads could not start)
                cwbvh_collapser().collapse(binary, wide, pool);
                binary = {};
                return wide.ref();
            }
#else
            static bvh_ref_t<TrianglePrim, TriangleNode> buildTriangleBvh(aligned_vector<TrianglePrim>& prims,
                                                                         bvh<TrianglePrim>& binary, aabb& bounds)
            {
                binary = buildBvh(prims, 4);
                bounds = binary.node(0).get_bounds();
                return binary.ref();
            }
#endif

            // Instances of triangle groups overlap, and traces traverse the
            // BVH of each instance whose bounds they reach: with one BVH over
            // the triangles of all instances, in world space, they traverse
            // one. (Not with transforms that mirror, under which the faces'
            // sides would change, nor with too many triangles to build a BVH
            // over in time: FAKE_OWL_FLATTEN=<max. triangles>, 0: never)
            void buildFlat()
            {
                if (instances.size() < 2)
                    return;
                std::size_t maxTriangles = 2000000;
                if (const char* e = std::getenv("FAKE_OWL_FLATTEN"))
                    maxTriangles = std::size_t(std::strtoull(e, nullptr, 10));
                if (instances.size() >= (1u << (32 - FlatInstanceShift)))
                    return;
                std::size_t total = 0;
                for (const Instance& inst : instances)
                {
                    const Group* g = inst.group;
                    if (g->kind != GkTriangles || g->numGeoms > (1u << FlatInstanceShift))
                        return;
                    const mat4x3& m = inst.objectToWorld;
                    if (dot(m.col0, cross(m.col1, m.col2)) <= 0.f)
                        return;
                    total += g->triangles.num_primitives();
                    if (total > maxTriangles)
                        return;
                }
                aligned_vector<TrianglePrim> prims;
                prims.reserve(total);
                for (std::size_t i = 0; i < instances.size(); ++i)
                {
                    const Instance& inst = instances[i];
                    const mat4x3& m = inst.objectToWorld;
                    const bvh_ref_t<TrianglePrim, TriangleNode>& tris = inst.group->triangles;
                    for (std::size_t j = 0; j < tris.num_primitives(); ++j)
                    {
                        const TrianglePrim& t = tris.primitive(j);
                        TrianglePrim w = t;
                        w.v1 = m.col0 * t.v1.x + m.col1 * t.v1.y + m.col2 * t.v1.z + m.col3;
                        w.e1 = m.col0 * t.e1.x + m.col1 * t.e1.y + m.col2 * t.e1.z;
                        w.e2 = m.col0 * t.e2.x + m.col1 * t.e2.y + m.col2 * t.e2.z;
                        w.geom_id = (unsigned(i) << FlatInstanceShift) | t.geom_id;
                        prims.push_back(w);
                    }
                }
                aabb bounds;
#if FAKE_OWL_WEBGPU_CWBVH
                group.flat = buildTriangleBvh(prims, flatBvh, flatCwbvh, bounds);
#else
                group.flat = buildTriangleBvh(prims, flatBvh, bounds);
#endif
            }

            void buildUser()
            {
                std::vector<std::vector<aabb>> bounds(geoms.size());
                aligned_vector<UserPrim> prims;
                for (std::size_t g = 0; g < geoms.size(); ++g)
                {
                    bounds[g] = computeBounds((const UserGeom*)geoms[g]);
                    for (std::size_t i = 0; i < bounds[g].size(); ++i)
                    {
                        UserPrim p;
                        p.geom_id = unsigned(g);
                        p.prim_id = unsigned(i);
                        prims.push_back(p);
                    }
                }
                if (prims.empty())
                    return;
                userPrimBounds = &bounds;
                userBvh = buildBvh(prims, 1);
                userPrimBounds = nullptr;
                group.kind = GkUser;
                group.user = userBvh.ref();
                group.bounds = userBvh.node(0).get_bounds();
                group.numGeoms = uint32_t(geoms.size());
            }

            // The instances of all levels below, with their transforms
            // composed (see InstancePrim): children are built before their
            // parents (as with OptiX)
            void flattenInstances()
            {
                for (std::size_t i = 0; i < children.size(); ++i)
                {
                    const Accel* child = dynamic_cast<const Accel*>(children[i].get());
                    if (child == nullptr || child->group.kind == GkNone)
                        continue;
                    const mat4x3& xfm = transforms[i];
                    mat4x3 inv = invertAffine(xfm);
                    if (child->group.kind == GkInstances)
                    {
                        for (const Instance& below : child->instances)
                        {
                            Instance inst = below;
                            inst.objectToWorld = compose(xfm, below.objectToWorld);
                            inst.worldToObject = compose(below.worldToObject, inv);
                            instances.push_back(inst);
                            instanceBounds.push_back(transformBounds(below.group->bounds, inst.objectToWorld));
                        }
                    }
                    else
                    {
                        Instance inst;
                        inst.group = &child->group;
                        inst.instID = instIDs[i];
                        inst.instIndex = unsigned(i);
                        inst.objectToWorld = xfm;
                        inst.worldToObject = inv;
                        instances.push_back(inst);
                        instanceBounds.push_back(transformBounds(child->group.bounds, xfm));
                    }
                }
                if (!instances.empty())
                    group.kind = GkInstances;
            }
        };

        // The module of a launch with programs of several modules (ids: of
        // the GPU modules, the ray generation program's first), made once
        // per set of modules
        // (with dispatch of only the programs the launch uses)
        static int combinedModuleHere(const std::vector<int>& ids, std::vector<uint32_t> programs)
        {
            if (ids.size() == 1)
                return ids[0];
            std::sort(programs.begin(), programs.end());
            programs.erase(std::unique(programs.begin(), programs.end()), programs.end());
            programs.erase(std::remove(programs.begin(), programs.end(), 0u), programs.end());
            thread_local std::map<std::pair<std::vector<int>, std::vector<uint32_t>>, int> combined; // (see ModuleData)
            auto key = std::make_pair(ids, programs);
            auto it = combined.find(key);
            if (it != combined.end())
                return it->second;
            int id = fakeOwlGpuCombineModules(ids.data(), int(ids.size()), programs.data(), int(programs.size()));
            if (id == 0)
                FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: cannot combine the programs' modules";
            combined[key] = id;
            return id;
        }

        static int combinedModule(const std::vector<int>& ids, const std::vector<uint32_t>& programs)
        {
            int id = 0;
            onGpuThread([&]() { id = combinedModuleHere(ids, programs); });
            return id;
        }

        void launch(Module* module, RayGen* rayGen, int w, int h, Params* params)
        {
            ModuleData* md = (ModuleData*)module->handle;
            if (md == nullptr || w <= 0 || h <= 0)
                return;

            Launch launch;
            launch.kind = LkRays;
            launch.rayGen.sbtData = rayGen->dataPtr;
            launch.rayGen.programId = programId(rayGen);
            int rayGenModule = gpuModule(md);
            if (rayGenModule == 0)
                return;
            std::vector<int> modules{ rayGenModule };
            std::vector<uint32_t> programs{ launch.rayGen.programId };

            // Miss programs, one per ray type
            std::vector<Record> miss;
            for (int i = 0; module->haveMissProg(i); ++i)
            {
                Miss* m = module->getMissProg(i);
                miss.push_back(m != nullptr ? Record{ m->dataPtr, programId(m) } : Record{});
                programs.push_back(miss.back().programId);
                addModule(modules, m);
            }
            launch.miss = miss.data();
            launch.numMiss = uint32_t(miss.size());

            // Groups, by traversable index, with this launch's hit records
            launch.numRayTypes = uint32_t(std::max(rayGen->getContext()->getRayTypeCount(), 1));
            std::size_t numTraversables = getNumTraversables();
            const fake::Traversable* traversables = getTraversableList();
            std::vector<const Group*> groups(std::max<std::size_t>(numTraversables, 1), nullptr);
            for (std::size_t i = 0; i < numTraversables; ++i)
            {
                Accel* a = (Accel*)traversables[i].accessor;
                if (a == nullptr || !Accel::live().count(a))
                    continue;
                a->beforeLaunch();
                a->updateHitRecords(launch.numRayTypes, modules, programs);
                groups[i] = &a->group;
            }
            launch.traversables = groups.data();
            launch.numTraversables = uint32_t(numTraversables);

            uint32_t paramsData = params != nullptr ? address(params->dataPtr) : 0;
            uint32_t paramsSize = params != nullptr ? uint32_t(params->sizeOfVarStruct) : 0;
            int gpuModule = combinedModule(modules, programs);
            if (gpuModule == 0)
                return;
            memoryChanged(&launch, sizeof(launch));
            memoryChanged(rayGen->dataPtr, rayGen->sizeOfVarStruct);
            changedData(miss);
            for (int i = 0; module->haveMissProg(i); ++i)
                if (Miss* m = module->getMissProg(i))
                    memoryChanged(m->dataPtr, m->sizeOfVarStruct);
            changedData(groups);
            if (params != nullptr)
                memoryChanged(params->dataPtr, params->sizeOfVarStruct);
            Mirror::Lists mirror;
            onGpuThread([&]() {
                Mirror::get().prepare(mirror);
                if (!fakeOwlGpuLaunch(gpuModule, EpLaunch, address(&launch), uint32_t(w), uint32_t(h), heapTop(),
                                      paramsData, paramsSize, mirror.address()))
                    FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: launch failed";
                Mirror::get().finish(mirror);
            });
        }

        void launchKernel(const char* wgsl, const char* symbol, const unsigned* grid, const unsigned* block,
                          const void* args, unsigned size)
        {
            uint64_t threads = uint64_t(grid[0]) * grid[1] * grid[2] * block[0] * block[1] * block[2];
            if (threads == 0)
                return;
            if (threads > ~0u - 65535 * 64)
            {
                FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: too many kernel threads";
                return;
            }
            // Kernel modules live as long as the program (static data)
            static std::mutex mutex;
            static std::map<const char*, ModuleData*> modules;
            ModuleData* md;
            {
                std::lock_guard<std::mutex> lock(mutex);
                ModuleData*& entry = modules[wgsl];
                if (entry == nullptr)
                {
                    entry = new ModuleData;
                    entry->wgsl = wgsl;
                    entry->serial = ++moduleSerial;
                }
                md = entry;
            }
            int id = gpuModule(md);
            if (id == 0)
                return;
            int kernel = std::atoi(symbol + std::strlen("fakeOwlKernel"));
            // (in memory of its own: the device reads it from the heap)
            std::vector<uint64_t> data(size / 8 + 3);
            void* argData = (void*)((uintptr_t(data.data()) + 15) & ~uintptr_t(15));
            std::memcpy(argData, args, size);
            memoryChanged(argData, size);
            const uint32_t dims[6] = { grid[0], grid[1], grid[2], block[0], block[1], block[2] };
            Mirror::Lists mirror;
            onGpuThread([&]() {
                Mirror::get().prepare(mirror);
                if (!fakeOwlGpuLaunch(id, EpKernels + kernel, address(argData), uint32_t(threads), 1, heapTop(),
                                      address(dims), sizeof(dims), mirror.address()))
                    FAKE_LOG(fake::logging::Level::Error) << "WebGPU backend: kernel launch failed";
                Mirror::get().finish(mirror);
            });
        }

        //--- textures --------------------------------------------------

        // Texels are kept in host memory, where the device samples them
        // (WebGPUDevice.cpp)
        class TextureStorage : public fake::TextureStorage
        {
        public:
            const void* accessor() const override
            {
                return desc.texels != nullptr ? &desc : nullptr;
            }

            TextureDesc desc = {};
            std::vector<uint8_t> texels;
        };

        static int cudaAddressMode(OWLTextureAddressMode mode)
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

        static std::shared_ptr<fake::TextureStorage> createTextureStorage(
                OWLTexelFormat texelFormat, uint32_t dims, uint32_t w, uint32_t h, uint32_t d, const void* texels,
                OWLTextureFilterMode filterMode, const OWLTextureAddressMode* addressModes,
                OWLTextureColorSpace colorSpace, uint32_t linePitchInBytes)
        {
            auto storage = std::make_shared<TextureStorage>();
            TextureDesc& t = storage->desc;
            size_t texelSize;
            switch (texelFormat)
            {
            case OWL_TEXEL_FORMAT_RGBA8:
                t.format = TfUnorm8;
                t.channels = 4;
                texelSize = 4;
                break;
            case OWL_TEXEL_FORMAT_RGBA32F:
                t.format = TfFloat;
                t.channels = 4;
                texelSize = 16;
                break;
            case OWL_TEXEL_FORMAT_R8:
                t.format = TfUnorm8;
                t.channels = 1;
                texelSize = 1;
                break;
            case OWL_TEXEL_FORMAT_R32F:
                t.format = TfFloat;
                t.channels = 1;
                texelSize = 4;
                break;
            default:
                FAKE_LOG(fake::logging::Level::Warning) << "WebGPU backend: texel format " << texelFormat
                                                        << " not supported";
                return storage;
            }
            w = std::max(w, 1u);
            h = std::max(h, 1u);
            d = std::max(d, 1u);
            t.dims = dims;
            t.size[0] = w;
            t.size[1] = h;
            t.size[2] = d;
            t.rowPitch = uint32_t(w * texelSize);
            t.linear = filterMode == OWL_TEXTURE_LINEAR;
            t.normalized = 1;
            t.srgb = colorSpace == OWL_COLOR_SPACE_SRGB;
            for (int i = 0; i < 3; ++i)
                t.addressMode[i] = uint32_t(cudaAddressMode(addressModes[i]));

            size_t srcPitch = linePitchInBytes != 0 ? linePitchInBytes : t.rowPitch;
            storage->texels.resize(size_t(t.rowPitch) * h * d);
            if (texels != nullptr)
                for (size_t row = 0; row < size_t(h) * d; ++row)
                    std::memcpy(storage->texels.data() + row * t.rowPitch, (const uint8_t*)texels + row * srcPitch,
                                t.rowPitch);
            t.texels = storage->texels.data();
            changedData(storage->texels);
            memoryChanged(&t, sizeof(t));
            return storage;
        }

    } // webgpu

    Accel::SP createAccel()
    {
        return std::make_shared<webgpu::Accel>();
    }

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat texelFormat, uint32_t size_x, uint32_t size_y, const void* texels,
            OWLTextureFilterMode filterMode, OWLTextureAddressMode addressMode_x, OWLTextureAddressMode addressMode_y,
            OWLTextureColorSpace colorSpace, uint32_t linePitchInBytes)
    {
        OWLTextureAddressMode addressModes[3] = { addressMode_x, addressMode_y, addressMode_y };
        return webgpu::createTextureStorage(texelFormat, 2, size_x, size_y, 1, texels, filterMode, addressModes,
                                            colorSpace, linePitchInBytes);
    }

    std::shared_ptr<TextureStorage> createTextureStorage(
            OWLTexelFormat texelFormat, uint32_t size_x, uint32_t size_y, uint32_t size_z, const void* texels,
            OWLTextureFilterMode filterMode, OWLTextureAddressMode addressMode, OWLTextureColorSpace colorSpace,
            uint32_t linePitchInBytes)
    {
        OWLTextureAddressMode addressModes[3] = { addressMode, addressMode, addressMode };
        return webgpu::createTextureStorage(texelFormat, 3, size_x, size_y, size_z, texels, filterMode, addressModes,
                                            colorSpace, linePitchInBytes);
    }

    std::unique_ptr<ArrayStorage> createArrayStorage(const cudaChannelFormatDesc& format, size_t width,
                                                     size_t height, size_t depth)
    {
        return createSampledArrayStorage(format, width, height, depth);
    }

    // Device code runs on the GPU only: the host-side sampling functions
    // are not used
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
