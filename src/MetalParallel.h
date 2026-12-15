// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <dispatch/dispatch.h>

namespace fake
{
    // Runs loops on the CPU with Grand Central Dispatch: with the Metal
    // backend, ray gen launches run on the GPU, but CUDA kernel launches
    // in host code still run on the CPU
    class Executor
    {
    public:
        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax, Func func)
        {
            dispatch_apply(size_t(xmax - xmin), DISPATCH_APPLY_AUTO,
                           ^(size_t i) { func(xmin + int32_t(i)); });
        }

        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax,
                      int32_t ymin, int32_t ymax,
                      Func func)
        {
            dispatch_apply(size_t(ymax - ymin), DISPATCH_APPLY_AUTO,
                           ^(size_t j) {
                               for (int32_t x = xmin; x < xmax; ++x)
                                   func(x, ymin + int32_t(j));
                           });
        }
    };
} // fake
