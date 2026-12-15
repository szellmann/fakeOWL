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
        // Applies a 3x4 column-major transform
        inline owl::vec3f transformPoint(const float* m, const owl::vec3f& p)
        {
            return { m[0] * p.x + m[3] * p.y + m[6] * p.z + m[9],
                     m[1] * p.x + m[4] * p.y + m[7] * p.z + m[10],
                     m[2] * p.x + m[5] * p.y + m[8] * p.z + m[11] };
        }

        inline owl::vec3f transformVector(const float* m, const owl::vec3f& v)
        {
            return { m[0] * v.x + m[3] * v.y + m[6] * v.z,
                     m[1] * v.x + m[4] * v.y + m[7] * v.z,
                     m[2] * v.x + m[5] * v.y + m[8] * v.z };
        }

        // Fills in the geom, instance and object space ray of a hit;
        // returns whether the geom is user geometry
        inline bool resolveHit(const GroupAccel::Reference& accel, const TraceRay& ray,
                               unsigned geomID, unsigned embreeInstID, TraceHit& hit)
        {
            hit.sbtGASIndex = geomID;

            if (accel.instances != nullptr)
            {
                const GroupAccel::Instance& inst = accel.instances[embreeInstID];
                hit.geom = inst.child->geoms[geomID];
                hit.instID = inst.instID;
                hit.instIndex = embreeInstID;
                hit.objectRayOrigin = transformPoint(inst.worldToObjectTransform, ray.origin);
                hit.objectRayDirection = transformVector(inst.worldToObjectTransform, ray.direction);
                return inst.child->userGeometry;
            }

            hit.geom = accel.geoms[geomID];
            hit.instID = ~0U; // not instanced
            hit.instIndex = 0;
            hit.objectRayOrigin = ray.origin;
            hit.objectRayDirection = ray.direction;
            return accel.userGeometry;
        }

        // Like the Visionaray backend, front-facing means the ray hits the
        // side cross(v1-v0, v2-v0) points to; Embree's Ng has that same
        // orientation, and is in object space, also for instanced hits
        inline unsigned triangleHitKind(float ngx, float ngy, float ngz, const owl::vec3f& objectRayDirection)
        {
            float ndotv = -(ngx * objectRayDirection.x + ngy * objectRayDirection.y + ngz * objectRayDirection.z);
            return ndotv >= 0.f ? 0xFE : 0xFF;
        }

        inline ProgramCallArgs makeHitArgs(const TraceRay& ray, const TraceHit& hit)
        {
            ProgramCallArgs args;
            args.primID = hit.primID;
            args.instID = hit.instID;
            args.instIndex = hit.instIndex;
            args.sbtGASIndex = hit.sbtGASIndex;
            args.triangleBarycentricU = hit.triangleBarycentricU;
            args.triangleBarycentricV = hit.triangleBarycentricV;
            args.hitKind = hit.hitKind;
            args.objectToWorldTransform = hit.objectToWorldTransform;
            args.worldToObjectTransform = hit.worldToObjectTransform;
            args.worldRayOrigin = ray.origin;
            args.worldRayDirection = ray.direction;
            args.objectRayOrigin = hit.objectRayOrigin;
            args.objectRayDirection = hit.objectRayDirection;
            args.rayTmin = ray.tmin;
            args.rayTmax = hit.t;
            args.p0 = *ray.p0;
            args.p1 = *ray.p1;
            return args;
        }

        // Called on each candidate triangle hit (user geometry runs any-hit
        // in its intersect callback): implements the culling ray flags,
        // any-hit, and terminating the traversal
        inline void hitFilter(const RTCFilterFunctionNArguments* args)
        {
            QueryContext* ctx = (QueryContext*)args->context;
            const TraceRay& ray = *ctx->ray;

            if (ctx->terminated)
            {
                args->valid[0] = 0;
                return;
            }

            TraceHit hit;
            resolveHit(*ctx->accel, ray,
                       RTCHitN_geomID(args->hit, args->N, 0),
                       RTCHitN_instID(args->hit, args->N, 0, 0),
                       hit);

            hit.hitKind = triangleHitKind(RTCHitN_Ng_x(args->hit, args->N, 0),
                                          RTCHitN_Ng_y(args->hit, args->N, 0),
                                          RTCHitN_Ng_z(args->hit, args->N, 0),
                                          hit.objectRayDirection);

            if (((ray.rayFlags & OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES) && hit.hitKind == 0xFF)
             || ((ray.rayFlags & OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES) && hit.hitKind == 0xFE))
            {
                args->valid[0] = 0;
                return;
            }

            if (ctx->anyHit)
            {
                AnyHit* ahProg = hit.geom->getAnyHitProg(ray.rayType);
                if (ahProg != nullptr)
                {
                    // Like closest-hit, any-hit gets identity transforms
                    for (int i = 0; i < 12; ++i)
                    {
                        hit.objectToWorldTransform[i] = (i % 4 == 0) ? 1.f : 0.f;
                        hit.worldToObjectTransform[i] = (i % 4 == 0) ? 1.f : 0.f;
                    }
                    hit.t = RTCRayN_tfar(args->ray, args->N, 0); // the candidate's distance
                    hit.primID = RTCHitN_primID(args->hit, args->N, 0);
                    hit.triangleBarycentricU = RTCHitN_u(args->hit, args->N, 0);
                    hit.triangleBarycentricV = RTCHitN_v(args->hit, args->N, 0);

                    HitAction action = callAnyHit(ahProg, hit.geom->dataPtr, makeHitArgs(ray, hit));
                    if (action == HitIgnore)
                    {
                        args->valid[0] = 0;
                        return;
                    }
                    if (action == HitTerminate)
                        ctx->terminated = true;
                }
            }

            if (ray.rayFlags & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT)
                ctx->terminated = true;
        }
    } // embree

    // Force-inlined into optixTrace(), like the Visionaray backend's
    inline __forceinline__ void traceRay(const Traversable& traversable, const TraceRay& ray, TraceHit& hit)
    {
        // NOTE: like the Visionaray backend, closest-hit and any-hit get
        // identity transforms, also for instanced hits; whether that is
        // right is an open question. The object space ray is correct.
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
        ctx.ray = &ray;
        ctx.accel = &accel;

        RTCIntersectArguments args;
        rtcInitIntersectArguments(&args);
        args.context = &ctx.context;

        ctx.anyHit = accel.hasAnyHit && !(ray.rayFlags & OPTIX_RAY_FLAG_DISABLE_ANYHIT);

        if (ctx.anyHit || (ray.rayFlags & (OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES
                                          | OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES
                                          | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT)))
        {
            args.flags = RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER;
            args.filter = embree::hitFilter;
        }

        rtcIntersect1(accel.scene, &rh, &args);

        if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID)
            return;

        bool userGeometry = embree::resolveHit(accel, ray, rh.hit.geomID, rh.hit.instID[0], hit);

        hit.hit = true;
        hit.t = rh.ray.tfar;
        hit.primID = rh.hit.primID;
        hit.triangleBarycentricU = rh.hit.u;
        hit.triangleBarycentricV = rh.hit.v;
        // Like the Visionaray backend: user geometry hits report hitKind 0
        hit.hitKind = userGeometry ? 0U : embree::triangleHitKind(rh.hit.Ng_x, rh.hit.Ng_y, rh.hit.Ng_z,
                                                                  hit.objectRayDirection);
    }

} // fake
