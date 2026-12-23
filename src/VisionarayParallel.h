// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "for_each.h"

namespace fake
{
    // Visionaray's thread pool, for BVH builds
    inline visionaray::thread_pool& backendThreadPool()
    {
        static visionaray::thread_pool pool{std::thread::hardware_concurrency()};
        return pool;
    }

    // Threads for launches. Unlike Visionaray's pool, a loop only ends once
    // all threads have left it: with many short launches in a row, a thread
    // that is late would otherwise take part in the next one, while that is
    // being set up
    class LaunchPool
    {
    public:
        explicit LaunchPool(unsigned numThreads)
        {
            for (unsigned i = 0; i < numThreads; ++i)
                threads.emplace_back([this]() { threadLoop(); });
        }

       ~LaunchPool()
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                quit = true;
            }
            start.notify_all();
            for (std::thread& t : threads)
                t.join();
        }

        // Calls func(0) to func(n-1)
        template <typename Func>
        void run(int64_t n, const Func& func)
        {
            std::lock_guard<std::mutex> oneAtATime(runMutex);
            std::unique_lock<std::mutex> lock(mutex);
            call = [](const void* data, int64_t i) { (*(const Func*)data)(i); };
            data = &func;
            numItems = n;
            nextItem = 0;
            numRunning = unsigned(threads.size());
            ++generation;
            start.notify_all();
            done.wait(lock, [this]() { return numRunning == 0; });
        }

    private:
        void threadLoop()
        {
            uint64_t seen = 0;
            std::unique_lock<std::mutex> lock(mutex);
            while (true)
            {
                start.wait(lock, [&]() { return quit || generation != seen; });
                if (quit)
                    return;
                seen = generation;
                lock.unlock();
                for (int64_t i = nextItem++; i < numItems; i = nextItem++)
                    call(data, i);
                lock.lock();
                if (--numRunning == 0)
                    done.notify_one();
            }
        }

        std::vector<std::thread> threads;
        std::mutex runMutex, mutex;
        std::condition_variable start, done;
        uint64_t generation = 0;
        unsigned numRunning = 0;
        bool quit = false;

        void (*call)(const void*, int64_t) = nullptr;
        const void* data = nullptr;
        int64_t numItems = 0;
        std::atomic<int64_t> nextItem{0};
    };

    inline LaunchPool& launchPool()
    {
        static LaunchPool pool{std::max(1u, std::thread::hardware_concurrency())};
        return pool;
    }

    // Runs launches (ray gen programs and kernels)
    class Executor
    {
    public:
        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax, Func func)
        {
            const int64_t tileSize = 1024;
            const int64_t numTiles = (int64_t(xmax) - xmin + tileSize - 1) / tileSize;
            auto runTile = [&](int64_t tile)
            {
                int64_t begin = xmin + tile * tileSize;
                int64_t end = std::min(begin + tileSize, int64_t(xmax));
                for (int64_t x = begin; x < end; ++x)
                    func(int32_t(x));
            };
            if (numTiles == 1)
                runTile(0);
            else if (numTiles > 1)
                launchPool().run(numTiles, runTile);
        }

        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax,
                      int32_t ymin, int32_t ymax,
                      Func func)
        {
            if (xmin >= xmax || ymin >= ymax)
                return;
            const int32_t tileSize = 64;
            const int64_t nx = (int64_t(xmax) - xmin + tileSize - 1) / tileSize;
            const int64_t ny = (int64_t(ymax) - ymin + tileSize - 1) / tileSize;
            launchPool().run(nx * ny, [&](int64_t tile)
            {
                int32_t x0 = int32_t(xmin + (tile % nx) * tileSize), x1 = std::min(x0 + tileSize, xmax);
                int32_t y0 = int32_t(ymin + (tile / nx) * tileSize), y1 = std::min(y0 + tileSize, ymax);
                for (int32_t y = y0; y < y1; ++y)
                    for (int32_t x = x0; x < x1; ++x)
                        func(x, y);
            });
        }
    };
} // fake
