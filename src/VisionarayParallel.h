// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <thread>

#include "for_each.h"

namespace fake
{
    // Runs ray gen launches on Visionaray's thread pool
    class Executor
    {
    public:
        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax, Func func)
        {
            visionaray::parallel::for_each(threadPool, xmin, xmax, func);
        }

        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax,
                      int32_t ymin, int32_t ymax,
                      Func func)
        {
            visionaray::parallel::for_each(threadPool, xmin, xmax,
                                           ymin, ymax, func);
        }

    private:
        visionaray::thread_pool threadPool{std::thread::hardware_concurrency()};
    };
} // fake
