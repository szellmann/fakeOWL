// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "Visionaray.h" // keep on top!

#include <fake/optix.h>
#include <fake/owl.h>

#include "AnyHit.h"
#include "ClosestHit.h"
#include "Miss.h"
#include "Module.h"
#include "ProgramCalls.h"
#include "Trace.h"

namespace fake
{
    static Traversable traversables[1<<24];
    static std::size_t numTraversables = 0;

    TraversableHandle registerTraversable(Traversable traversable)
    {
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

struct AnyHitIntersector : visionaray::basic_intersector<AnyHitIntersector>
{
    template<typename Prim, typename ...Args>
    VSNRAY_FUNC auto operator()(fake::Ray r, const Prim &prim, Args&&... args)
        -> decltype(visionaray::intersect(r, prim, std::forward<Args>(args)...))
    {
        auto hr = intersect(r, prim, std::forward<Args>(args)...);

        if (!hr.hit)
            return hr;

        fake::Geom* geom = (fake::Geom*)hr.geom;
        if (geom == nullptr)
            return hr;

        fake::AnyHit* ahProg = geom->getAnyHitProg(r.payload->rayType);
        if (ahProg == nullptr)
            return hr;

        fake::ProgramCallArgs ahArgs;
        ahArgs.primID = hr.prim_id;
        ahArgs.instID = hr.instID;
        ahArgs.triangleBarycentricU = hr.u;
        ahArgs.triangleBarycentricV = hr.v;
        ahArgs.hitKind = hr.hitKind;
        ahArgs.objectToWorldTransform = r.payload->objectToWorldTransform.data();
        ahArgs.worldToObjectTransform = r.payload->worldToObjectTransform.data();
        ahArgs.worldRayOrigin = fake::toVec3f(rayOrigin);
        ahArgs.worldRayDirection = fake::toVec3f(rayDirection);
        ahArgs.objectRayOrigin = fake::toVec3f(hr.objectRayOrigin);
        ahArgs.objectRayDirection = fake::toVec3f(hr.objectRayDirection);
        ahArgs.rayTmin = tmin;
        ahArgs.rayTmax = hr.t;
        ahArgs.p0 = *r.payload->p0;
        ahArgs.p1 = *r.payload->p1;

        fake::callAnyHit(ahProg, geom->dataPtr, ahArgs);
        return hr;
    }

    float3 rayOrigin, rayDirection;
    float tmin, tmax;
};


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
    using namespace visionaray;

    if (handle.traversables == nullptr)
        return;

    fake::Ray r;
    r.ori = vec3(rayOrigin.x, rayOrigin.y, rayOrigin.z);
    r.dir = vec3(rayDirection.x, rayDirection.y, rayDirection.z);
    r.tmin = tmin;
    r.tmax = tmax;

    fake::Payload pl;
    pl.p0 = &p0;
    pl.p1 = &p1;
    pl.rayType = SBToffset;
    pl.visibilityMask = visibilityMask;
    pl.rayFlags = rayFlags;
    pl.tmax = tmax; // that's the tmax that's always updated as in OptiX
    pl.worldToObjectTransform = { mat3::identity(), vec3(0.f) };
    pl.objectToWorldTransform = { mat3::identity(), vec3(0.f) };
    pl.worldRayOrigin = vec3(rayOrigin.x, rayOrigin.y, rayOrigin.z);
    pl.worldRayDirection = vec3(rayDirection.x, rayDirection.y, rayDirection.z);

    r.payload = &pl;

    fake::Traversable* traversables = (fake::Traversable*)handle.traversables;
    fake::Traversable traversable = traversables[handle.index];

    fake::HitRecord hr;

    GroupBVH::Reference bvh = *(GroupBVH::Reference*)traversable.accessor;

    if (rayFlags & OPTIX_RAY_FLAG_DISABLE_ANYHIT)
    {
        hr = intersect(r, bvh);
    }
    else
    {
        AnyHitIntersector intersector;
        intersector.rayOrigin = rayOrigin;
        intersector.rayDirection = rayDirection;
        intersector.tmin = tmin;
        intersector.tmax = tmax;
        hr = intersector(r, bvh);
    }

    if (hr.hit)
    {
        fake::Geom* geom = (fake::Geom*)hr.geom;

        fake::ClosestHit* chProg = geom->getClosestHitProg(r.payload->rayType);

        if (chProg != nullptr)
        {
            fake::ProgramCallArgs args;
            args.primID = hr.prim_id;
            args.instID = hr.instID;
            args.triangleBarycentricU = hr.u;
            args.triangleBarycentricV = hr.v;
            args.hitKind = hr.hitKind;
            args.objectToWorldTransform = r.payload->objectToWorldTransform.data();
            args.worldToObjectTransform = r.payload->worldToObjectTransform.data();
            args.worldRayOrigin = fake::toVec3f(rayOrigin);
            args.worldRayDirection = fake::toVec3f(rayDirection);
            args.objectRayOrigin = fake::toVec3f(hr.objectRayOrigin);
            args.objectRayDirection = fake::toVec3f(hr.objectRayDirection);
            args.rayTmin = tmin;
            args.rayTmax = hr.t; // returns hitT in rayTmax
            args.p0 = *r.payload->p0;
            args.p1 = *r.payload->p1;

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
                args.worldRayOrigin = fake::toVec3f(rayOrigin);
                args.worldRayDirection = fake::toVec3f(rayDirection);
                args.objectRayOrigin = fake::toVec3f(hr.objectRayOrigin);
                args.objectRayDirection = fake::toVec3f(hr.objectRayDirection);
                args.rayTmin = tmin;
                args.rayTmax = tmax;
                args.p0 = *r.payload->p0;
                args.p1 = *r.payload->p1;

                fake::callMiss(missProg, args);
            }
        }
    }
}


