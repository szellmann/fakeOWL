// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "BackendParallel.h"

namespace fake
{
    // Declared in fake/cuda.h, which does not go with the backend's headers
    void parallelFor(size_t n, void (*func)(void* data, size_t i), void* data);

    void parallelFor(size_t n, void (*func)(void* data, size_t i), void* data)
    {
        // The executors loop over int32_t
        const size_t maxChunk = size_t(INT32_MAX);
        Executor executor;
        for (size_t begin = 0; begin < n; begin += maxChunk)
        {
            size_t count = std::min(n - begin, maxChunk);
            executor.for_each(0, int32_t(count),
                [=](int32_t i)
                {
                    func(data, begin + size_t(i));
                });
        }
    }
} // fake
