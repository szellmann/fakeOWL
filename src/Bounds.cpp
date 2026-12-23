// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <climits>
#include <cstdint>

#include <fake/cuda.h>

#include "Bounds.h"

namespace fake
{
    std::string Bounds::entryPointPrefix()
    {
        return "__boundsFunc__";
    }

    void Bounds::call(const void* geomData, owl::common::box3f& bounds, int primID) const
    {
        using namespace owl::common;

        if (!isKernel)
        {
            ((void (*)(const void*, box3f&, const int))entryPointSym)(geomData, bounds, primID);
            return;
        }

        // The kernel thread of primitive primID, which writes boundsArray[primID]
        KernelBuiltins& builtins = kernelBuiltins();
        builtins.gridDim = dim3(unsigned(INT_MAX));
        builtins.blockDim = dim3(1);
        builtins.blockIdx = { unsigned(primID), 0, 0 };
        builtins.threadIdx = { 0, 0, 0 };
        box3f* boundsArray = (box3f*)(uintptr_t(&bounds) - size_t(primID) * sizeof(box3f));
        ((void (*)(const void*, box3f*, int))entryPointSym)(geomData, boundsArray, INT_MAX);
    }
} // fake
