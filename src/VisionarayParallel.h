// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <thread>

#include "for_each.h"

namespace fake
{
    // The Visionaray backend's thread pool, shared by ray gen launches and
    // BVH builds (which never run at the same time)
    inline visionaray::thread_pool& backendThreadPool()
    {
        static visionaray::thread_pool pool{std::thread::hardware_concurrency()};
        return pool;
    }

    // Runs ray gen launches on Visionaray's thread pool
    class Executor
    {
    public:
        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax, Func func)
        {
            fake::parallel::for_each(backendThreadPool(), xmin, xmax, func);
        }

        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax,
                      int32_t ymin, int32_t ymax,
                      Func func)
        {
            fake::parallel::for_each(backendThreadPool(), xmin, xmax,
                                     ymin, ymax, func);
        }
    };
} // fake
