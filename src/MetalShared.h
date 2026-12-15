// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the Metal backend's host side (Metal.mm) passes to its GPU runtime
// (MetalRuntime.metal): one buffer per launch, starting with a
// MetalLaunch. GPU addresses are uint64_t on the host and device pointers
// in the runtime.

#ifdef __METAL_VERSION__
#include <metal_raytracing>
#define FAKE_OWL_GPU_PTR(T) device const T*
#define FAKE_OWL_PRIMITIVE_ACCEL ::metal::raytracing::primitive_acceleration_structure
#else
#include <cstdint>
#define FAKE_OWL_GPU_PTR(T) uint64_t
#define FAKE_OWL_PRIMITIVE_ACCEL uint64_t // MTLResourceID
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

        enum TraversableKind : uint32_t
        {
            TkNone,
            TkTriangles,
        };

        // A traversable (fakeOwl's TraversableHandle::index), with the
        // closest-hit program and SBT data of each geometry and ray type
        // (hit[geomIndex * numRayTypes + rayType])
        struct Traversable
        {
            FAKE_OWL_PRIMITIVE_ACCEL accel;
            FAKE_OWL_GPU_PTR(Record) hit;
            uint32_t kind;
            uint32_t numGeoms;
        };

        struct MetalLaunch
        {
            Record rayGen;
            FAKE_OWL_GPU_PTR(Record) miss; // one per ray type
            FAKE_OWL_GPU_PTR(Traversable) traversables;
            FAKE_OWL_GPU_PTR(void) launchParams;
            uint32_t numMiss;
            uint32_t numTraversables;
            uint32_t numRayTypes;
            uint32_t launchDims[2];
            uint32_t pad;
        };
    } // metal
} // fake
