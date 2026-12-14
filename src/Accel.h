// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <fake/owl.h>

namespace fake
{
    class TrianglesGeom;
    class UserGeom;

    // Acceleration structure over the contents of one group. Each ray
    // tracing backend implements this; groups only talk to this interface.
    // Called at build time only, never per ray.
    class Accel
    {
    public:
        typedef std::shared_ptr<Accel> SP;

        virtual ~Accel() = default;

        // Set what the accel is built over. Exactly one of these is used,
        // depending on the kind of group. The arrays must stay alive until
        // build() was called.
        virtual void reset(UserGeom** userGeoms, std::size_t numUserGeoms) = 0;
        virtual void reset(TrianglesGeom** triGeoms, std::size_t numTrianglesGeoms) = 0;
        virtual void reset(Accel::SP* children, unsigned* instIDs, float* transforms, std::size_t numChildren) = 0;

        virtual void build() = 0;
        virtual void refit() = 0;

        // A handle to retrieve the traversable for this accel
        TraversableHandle traversableHandle = { nullptr, nullptr, uint64_t(-1) };
    };

    // Creates an empty accel of the backend this library was built with
    Accel::SP createAccel();

} // fake
