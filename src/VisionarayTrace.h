// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Visionaray backend's traceRay(), see BackendTrace.h

#include "Visionaray.h" // keep on top!

#include "AnyHit.h"
#include "ProgramCalls.h"
#include "Trace.h"

namespace fake
{
    // Force-inlined into optixTrace(): as a separate function this cost
    // ~10% frame time in int01/int10, even though the traversal code
    // itself was identical.
    inline __forceinline__ void traceRay(const Traversable& traversable, const TraceRay& ray, TraceHit& hit)
    {
        using namespace visionaray;

        visionaray::Ray r;
        r.ori = vec3(ray.origin.x, ray.origin.y, ray.origin.z);
        r.dir = vec3(ray.direction.x, ray.direction.y, ray.direction.z);
        r.tmin = ray.tmin;
        r.tmax = ray.tmax;

        visionaray::Payload pl;
        pl.p0 = ray.p0;
        pl.p1 = ray.p1;
        pl.rayType = ray.rayType;
        pl.instID = ~0U;
        pl.instIndex = 0;
        pl.visibilityMask = ray.visibilityMask;
        pl.rayFlags = ray.rayFlags;
        pl.tmax = ray.tmax; // that's the tmax that's always updated as in OptiX
        pl.terminated = false;
        pl.worldToObjectTransform = { mat3::identity(), vec3(0.f) };
        pl.objectToWorldTransform = { mat3::identity(), vec3(0.f) };
        pl.worldRayOrigin = vec3(ray.origin.x, ray.origin.y, ray.origin.z);
        pl.worldRayDirection = vec3(ray.direction.x, ray.direction.y, ray.direction.z);

        r.payload = &pl;

        visionaray::HitRecord hr;

        GroupBVH::Reference bvh = *(GroupBVH::Reference*)traversable.accessor;

        // Any-hit runs during traversal, see HitIntersector
        hr = intersect(r, bvh);

        hit.hit = hr.hit;
        hit.t = hr.t;
        hit.primID = hr.prim_id;
        hit.instID = hr.instID;
        hit.instIndex = hr.instIndex;
        hit.sbtGASIndex = hr.geom_id;
        hit.triangleBarycentricU = hr.u;
        hit.triangleBarycentricV = hr.v;
        hit.hitKind = hr.hitKind;
        hit.objectRayOrigin = toVec3f(hr.objectRayOrigin);
        hit.objectRayDirection = toVec3f(hr.objectRayDirection);
        hit.geom = hr.geom;

        // NOTE: closest-hit gets the payload's transforms as they are after
        // traversal, not hr's; this is what optixTrace() did before the
        // backend split. Instances restore the payload transforms when
        // traversal leaves them, so for instanced hits these may be the
        // identity: to be checked separately.
        for (int i = 0; i < 12; ++i)
        {
            hit.objectToWorldTransform[i] = pl.objectToWorldTransform.data()[i];
            hit.worldToObjectTransform[i] = pl.worldToObjectTransform.data()[i];
        }
    }

} // fake
