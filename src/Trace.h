// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include <owl/common/math/vec.h>
#include <owl/owl_host.h>
#include <fake/owl.h>

namespace fake
{
    class Geom;
    struct Module;
    struct Traversable;

    //--- Backend trace interface -------------------------

    // A ray as passed to optixTrace()
    struct TraceRay
    {
        owl::vec3f origin;
        owl::vec3f direction;

        float tmin;
        float tmax;

        unsigned rayType;
        uint32_t visibilityMask; // OptixVisibilityMask
        unsigned rayFlags;

        // Payload registers
        unsigned* p0;
        unsigned* p1;
    };

    // What the backend found; used to call closest-hit or miss
    struct TraceHit
    {
        bool hit = false;

        float t = 0.f;

        unsigned primID = 0;
        unsigned instID = ~0U;
        unsigned instIndex = 0;
        unsigned sbtGASIndex = 0;

        float triangleBarycentricU = 0.f;
        float triangleBarycentricV = 0.f;

        unsigned hitKind = 0;

        // Transforms handed to closest-hit (3x4, column-major)
        float objectToWorldTransform[12];
        float worldToObjectTransform[12];

        owl::vec3f objectRayOrigin;
        owl::vec3f objectRayDirection;

        const Geom* geom = nullptr;
    };

    // The backend's traceRay() is declared and documented in BackendTrace.h

    //--- Traversable -------------------------------------

    struct Traversable
    {
        TraversableHandle handle = 0;
        const void* accessor = nullptr;
    };

    TraversableHandle registerTraversable(Traversable traversable);

    Traversable& getTraversable(TraversableHandle handle);

    // (of a valid handle)
    inline std::size_t getTraversableIndex(TraversableHandle handle)
    {
        return std::size_t(handle) - 1;
    }

    void traversablesSetCurrentModule(Module* module);

    Traversable* getTraversableList();

    std::size_t getNumTraversables();

} // fake
