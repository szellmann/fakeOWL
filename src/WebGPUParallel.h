// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace fake
{
    // With the WebGPU backend, ray gen launches run on the GPU; CUDA
    // kernel launches in host code run on the CPU, serially (the backend
    // is built without threads)
    class Executor
    {
    public:
        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax, Func func)
        {
            for (int32_t x = xmin; x < xmax; ++x)
                func(x);
        }

        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax,
                      int32_t ymin, int32_t ymax,
                      Func func)
        {
            for (int32_t y = ymin; y < ymax; ++y)
                for (int32_t x = xmin; x < xmax; ++x)
                    func(x, y);
        }
    };
} // fake
