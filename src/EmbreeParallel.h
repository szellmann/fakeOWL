// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// FAKE_OWL_HAVE_TBB is set by the Embree backend's CMake configuration
#include "for_each.h"

namespace fake
{
    // Runs ray gen launches with TBB (which Embree uses as well)
    class Executor
    {
    public:
        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax, Func func)
        {
            visionaray::tbb::for_each(xmin, xmax, func);
        }

        template <typename Func>
        void for_each(int32_t xmin, int32_t xmax,
                      int32_t ymin, int32_t ymax,
                      Func func)
        {
            visionaray::tbb::for_each(xmin, xmax, ymin, ymax, func);
        }
    };
} // fake
