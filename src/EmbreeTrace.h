// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Embree backend's traceRay(), see BackendTrace.h

#include "Embree.h" // keep on top!

#include <limits>

#include <fake/optix.h>

#include "AnyHit.h"
#include "Geom.h"
#include "ProgramCalls.h"
#include "Trace.h"

namespace fake
{
    namespace embree
    {
        // Ray query context handed to filter functions
        struct QueryContext
        {
            RTCRayQueryContext context; // must be first
            unsigned rayFlags;
        };

        // Implements OPTIX_RAY_FLAG_CULL_{BACK,FRONT}_FACING_TRIANGLES.
        // Like the Visionaray backend, front-facing means the ray hits the
        // side cross(v1-v0, v2-v0) points to; Embree's Ng has that same
        // orientation.
        inline void cullFilter(const RTCFilterFunctionNArguments* args)
        {
            const QueryContext* ctx = (const QueryContext*)args->context;

            float ndotv = -(RTCHitN_Ng_x(args->hit, args->N, 0) * RTCRayN_dir_x(args->ray, args->N, 0)
                          + RTCHitN_Ng_y(args->hit, args->N, 0) * RTCRayN_dir_y(args->ray, args->N, 0)
                          + RTCHitN_Ng_z(args->hit, args->N, 0) * RTCRayN_dir_z(args->ray, args->N, 0));

            bool cull = (ctx->rayFlags & OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES) && ndotv < 0.f;
            cull     |= (ctx->rayFlags & OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES) && ndotv >= 0.f;

            if (cull)
                args->valid[0] = 0;
        }
    } // embree

    // Force-inlined into optixTrace(), like the Visionaray backend's
    inline __forceinline__ void traceRay(const Traversable& traversable, const TraceRay& ray, TraceHit& hit)
    {
        // Not instanced yet: object space is world space
        for (int i = 0; i < 12; ++i)
        {
            hit.objectToWorldTransform[i] = (i % 4 == 0) ? 1.f : 0.f;
            hit.worldToObjectTransform[i] = (i % 4 == 0) ? 1.f : 0.f;
        }
        hit.objectRayOrigin = ray.origin;
        hit.objectRayDirection = ray.direction;

        const embree::GroupAccel::Reference& accel
                = *(const embree::GroupAccel::Reference*)traversable.accessor;

        if (accel.scene == nullptr)
            return;

        RTCRayHit rh;
        rh.ray.org_x = ray.origin.x;
        rh.ray.org_y = ray.origin.y;
        rh.ray.org_z = ray.origin.z;
        rh.ray.tnear = ray.tmin;
        rh.ray.dir_x = ray.direction.x;
        rh.ray.dir_y = ray.direction.y;
        rh.ray.dir_z = ray.direction.z;
        rh.ray.time = 0.f;
        rh.ray.tfar = ray.tmax;
        rh.ray.mask = ~0U; // like the Visionaray backend, visibility masks are ignored
        rh.ray.id = 0;
        rh.ray.flags = 0;
        rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rh.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

        embree::QueryContext ctx;
        rtcInitRayQueryContext(&ctx.context);
        ctx.rayFlags = ray.rayFlags;

        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        args.context = &ctx.context;

        if (ray.rayFlags & (OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES | OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES))
        {
            args.flags = RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER;
            args.filter = embree::cullFilter;
        }

        rtcIntersect1(accel.scene, &rh, &args);

        if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID)
            return;

        float ndotv = -(rh.hit.Ng_x * ray.direction.x
                      + rh.hit.Ng_y * ray.direction.y
                      + rh.hit.Ng_z * ray.direction.z);

        hit.hit = true;
        hit.t = rh.ray.tfar;
        hit.primID = rh.hit.primID;
        hit.instID = ~0U; // not instanced
        hit.triangleBarycentricU = rh.hit.u;
        hit.triangleBarycentricV = rh.hit.v;
        hit.hitKind = ndotv >= 0.f ? 0xFE : 0xFF;
        hit.geom = accel.geoms[rh.hit.geomID];

        // Like the Visionaray backend: any-hit runs once, on the closest
        // hit, and its outcome (ignore/terminate) is not evaluated
        if (!(ray.rayFlags & OPTIX_RAY_FLAG_DISABLE_ANYHIT))
        {
            AnyHit* ahProg = hit.geom->getAnyHitProg(ray.rayType);
            if (ahProg != nullptr)
            {
                ProgramCallArgs ahArgs;
                ahArgs.primID = hit.primID;
                ahArgs.instID = hit.instID;
                ahArgs.triangleBarycentricU = hit.triangleBarycentricU;
                ahArgs.triangleBarycentricV = hit.triangleBarycentricV;
                ahArgs.hitKind = hit.hitKind;
                ahArgs.objectToWorldTransform = hit.objectToWorldTransform;
                ahArgs.worldToObjectTransform = hit.worldToObjectTransform;
                ahArgs.worldRayOrigin = ray.origin;
                ahArgs.worldRayDirection = ray.direction;
                ahArgs.objectRayOrigin = hit.objectRayOrigin;
                ahArgs.objectRayDirection = hit.objectRayDirection;
                ahArgs.rayTmin = ray.tmin;
                ahArgs.rayTmax = hit.t;
                ahArgs.p0 = *ray.p0;
                ahArgs.p1 = *ray.p1;

                callAnyHit(ahProg, hit.geom->dataPtr, ahArgs);
            }
        }
    }

} // fake
