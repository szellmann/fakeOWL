// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the Metal backend's host side (Metal.mm) passes to its GPU runtime
// (MetalRuntime.metal): one buffer per launch, starting with a
// MetalLaunch. GPU addresses are uint64_t on the host and device pointers
// in the runtime.

#ifdef __METAL_VERSION__
#define FAKE_OWL_GPU_PTR(T) device const T*
#else
#include <cstdint>
#define FAKE_OWL_GPU_PTR(T) uint64_t
#endif

namespace fake
{
    namespace metal
    {
        // A program and its SBT data
        struct Record
        {
            FAKE_OWL_GPU_PTR(void) sbtData;
            uint32_t programId; // 0: none
            uint32_t pad;
        };

        struct MetalLaunch
        {
            Record rayGen;
            FAKE_OWL_GPU_PTR(Record) miss; // one per ray type
            FAKE_OWL_GPU_PTR(void) launchParams;
            uint32_t numMiss;
            uint32_t launchDims[2];
            uint32_t pad;
        };
    } // metal
} // fake
