// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "BackendTrace.h" // keep on top!

#include <fake/optix.h>
#include <fake/owl.h>

#include "ClosestHit.h"
#include "Geom.h"
#include "Miss.h"
#include "Module.h"
#include "ProgramCalls.h"
#include "Trace.h"

namespace fake
{
    // Handles point into the array, which must not move; natively it is
    // virtual memory until used, in wasm32 (Emscripten builds) it is not
#ifdef __EMSCRIPTEN__
    static constexpr std::size_t MaxTraversables = 1 << 16;
#else
    static constexpr std::size_t MaxTraversables = 1 << 24;
#endif
    static Traversable traversables[MaxTraversables];
    static std::size_t numTraversables = 0;

    TraversableHandle registerTraversable(Traversable traversable)
    {
        assert(numTraversables < MaxTraversables);
        traversable.handle = { nullptr, &traversables[0], (uint64_t)numTraversables };
        traversables[numTraversables++] = traversable;
        return traversable.handle;
    }

    Traversable& getTraversable(TraversableHandle handle)
    {
        return traversables[handle.index];
    }

    void traversablesSetCurrentModule(Module* module)
    {
        for (std::size_t i = 0; i < numTraversables; ++i)
        {
            traversables[i].handle.currentModule = (void*)module;
        }
    }

    Traversable* getTraversableList()
    {
        return &traversables[0];
    }

    std::size_t getNumTraversables()
    {
        return numTraversables;
    }
}

// TODO: at least on macOS, looking up the address of this function
// from the shared lib is extremely slow (tlv_get_addr(), tl=thread local).
// Maybe inline this, anyway?
void optixTrace(OptixTraversableHandle handle,
                float3 rayOrigin,
                float3 rayDirection,
                float tmin,
                float tmax,
                float rayTime,
                OptixVisibilityMask visibilityMask,
                unsigned int rayFlags,
                unsigned int SBToffset,
                unsigned int SBTstride,
                unsigned int missSBTIndex,
                unsigned int & p0,
                unsigned int & p1)
{
    if (handle.traversables == nullptr)
        return;

    fake::TraceRay ray;
    ray.origin = fake::toVec3f(rayOrigin);
    ray.direction = fake::toVec3f(rayDirection);
    ray.tmin = tmin;
    ray.tmax = tmax;
    ray.rayType = SBToffset;
    ray.visibilityMask = visibilityMask;
    ray.rayFlags = rayFlags;
    ray.p0 = &p0;
    ray.p1 = &p1;

    fake::Traversable* traversables = (fake::Traversable*)handle.traversables;
    fake::Traversable traversable = traversables[handle.index];

    fake::TraceHit hr;
    fake::traceRay(traversable, ray, hr);

    if (hr.hit)
    {
        fake::Geom* geom = (fake::Geom*)hr.geom;

        fake::ClosestHit* chProg = geom->getClosestHitProg(ray.rayType);

        if (chProg != nullptr)
        {
            fake::ProgramCallArgs args;
            args.primID = hr.primID;
            args.instID = hr.instID;
            args.instIndex = hr.instIndex;
            args.sbtGASIndex = hr.sbtGASIndex;
            args.triangleBarycentricU = hr.triangleBarycentricU;
            args.triangleBarycentricV = hr.triangleBarycentricV;
            args.hitKind = hr.hitKind;
            args.objectToWorldTransform = hr.objectToWorldTransform;
            args.worldToObjectTransform = hr.worldToObjectTransform;
            args.worldRayOrigin = ray.origin;
            args.worldRayDirection = ray.direction;
            args.objectRayOrigin = hr.objectRayOrigin;
            args.objectRayDirection = hr.objectRayDirection;
            args.rayTmin = tmin;
            args.rayTmax = hr.t; // returns hitT in rayTmax
            args.p0 = p0;
            args.p1 = p1;

            fake::callClosestHit(chProg, geom->dataPtr, args);
        }
    }
    else
    {
        if (traversable.handle.currentModule != nullptr)
        {
            fake::Module* module = (fake::Module*)traversable.handle.currentModule;

            if (module->haveMissProg(0/*TODO: rayType*/))
            {
                fake::Miss* missProg = module->getMissProg(0/*TODO*/);

                fake::ProgramCallArgs args;
                args.worldRayOrigin = ray.origin;
                args.worldRayDirection = ray.direction;
                args.objectRayOrigin = hr.objectRayOrigin;
                args.objectRayDirection = hr.objectRayDirection;
                args.rayTmin = tmin;
                args.rayTmax = tmax;
                args.p0 = p0;
                args.p1 = p1;

                fake::callMiss(missProg, args);
            }
        }
    }
}
