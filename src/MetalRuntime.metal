// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// The Metal backend's GPU runtime: the launch kernel and the fakeOwl*
// functions that device code compiled with FAKE_OWL_DEVICE_IR calls
// (see fake/optix_device_ir.h); fake_owl_air passes them the per-thread
// state. Linked with each module's programs, which provide
// fakeOwlCallProgram().

#include <metal_stdlib>

#include "MetalShared.h"

using namespace metal;
using namespace metal::raytracing;
using namespace fake::metal;

namespace
{
    struct State
    {
        constant MetalLaunch* launch;
        uint launchIndex[2];
        device const void* sbtData;
        thread uint* p0;
        thread uint* p1;
        float3 rayOrigin;
        float3 rayDirection;
        float tmin;
        float tmax;
        // closest-hit
        uint primID;
        uint sbtGASIndex;
        float2 barycentrics;
        uint hitKind;
    };

    // OptiX ray flags
    constant uint RayFlagTerminateOnFirstHit = 1u << 2;
    constant uint RayFlagCullBackFacingTriangles = 1u << 4;
    constant uint RayFlagCullFrontFacingTriangles = 1u << 5;

    constant uint HitKindTriangleFrontFace = 0xFE;
    constant uint HitKindTriangleBackFace = 0xFF;
}

extern "C" void fakeOwlCallProgram(thread void* state, uint id);

#define S ((thread State*)state)

extern "C" uint fakeOwlLaunchIndex(thread void* state, uint dim) { return dim < 2 ? S->launchIndex[dim] : 0; }
extern "C" uint fakeOwlLaunchDims(thread void* state, uint dim) { return dim < 2 ? S->launch->launchDims[dim] : 1; }
extern "C" device const void* fakeOwlSbtData(thread void* state) { return S->sbtData; }
extern "C" uint fakeOwlPayload(thread void* state, uint i) { return i == 0 ? *S->p0 : *S->p1; }

extern "C" float fakeOwlWorldRayOrigin(thread void* state, uint dim) { return S->rayOrigin[dim]; }
extern "C" float fakeOwlWorldRayDirection(thread void* state, uint dim) { return S->rayDirection[dim]; }
extern "C" float fakeOwlObjectRayOrigin(thread void* state, uint dim) { return S->rayOrigin[dim]; }
extern "C" float fakeOwlObjectRayDirection(thread void* state, uint dim) { return S->rayDirection[dim]; }
extern "C" float fakeOwlRayTmin(thread void* state) { return S->tmin; }
extern "C" float fakeOwlRayTmax(thread void* state) { return S->tmax; }

extern "C" uint fakeOwlPrimitiveIndex(thread void* state) { return S->primID; }
extern "C" uint fakeOwlSbtGASIndex(thread void* state) { return S->sbtGASIndex; }
extern "C" uint fakeOwlHitKind(thread void* state) { return S->hitKind; }
extern "C" float fakeOwlTriangleBarycentric(thread void* state, uint i) { return S->barycentrics[i]; }
extern "C" uint fakeOwlPrimitiveType(thread void* state) { return 0x2531; } // OPTIX_PRIMITIVE_TYPE_TRIANGLE

// No instances yet (as on the CPU without instances)
extern "C" uint fakeOwlInstanceId(thread void* state) { return ~0u; }
extern "C" uint fakeOwlInstanceIndex(thread void* state) { return 0; }
extern "C" float fakeOwlWorldToObject(thread void* state, uint i) { return (i == 0 || i == 4 || i == 8) ? 1.f : 0.f; }
extern "C" float fakeOwlObjectToWorld(thread void* state, uint i) { return (i == 0 || i == 4 || i == 8) ? 1.f : 0.f; }
extern "C" uint fakeOwlAttribute(thread void* state, uint i) { return 0; }
extern "C" uint fakeOwlReportIntersection(thread void* state, float hitT, uint hitKind, uint numAttributes,
                                          uint a0, uint a1, uint a2, uint a3,
                                          uint a4, uint a5, uint a6, uint a7) { return 0; }
extern "C" void fakeOwlIgnoreIntersection(thread void* state) {}
extern "C" void fakeOwlTerminateRay(thread void* state) {}

extern "C" void fakeOwlTrace(thread void* state, ulong traversable,
                             float ox, float oy, float oz, float dx, float dy, float dz,
                             float tmin, float tmax, float time, uint visibilityMask,
                             uint rayFlags, uint sbtOffset, uint sbtStride, uint missIndex,
                             thread void* p0, thread void* p1)
{
    constant MetalLaunch* launch = S->launch;

    State sub = *S;
    sub.p0 = (thread uint*)p0;
    sub.p1 = (thread uint*)p1;
    sub.rayOrigin = float3(ox, oy, oz);
    sub.rayDirection = float3(dx, dy, dz);
    sub.tmin = tmin;
    sub.tmax = tmax;

    if (traversable < launch->numTraversables && launch->traversables[traversable].kind == TkTriangles)
    {
        device const Traversable& t = launch->traversables[traversable];

        intersector<triangle_data> isect;
        isect.assume_geometry_type(geometry_type::triangle);
        isect.force_opacity(forced_opacity::opaque);
        isect.set_triangle_front_facing_winding(winding::counterclockwise);
        isect.accept_any_intersection((rayFlags & RayFlagTerminateOnFirstHit) != 0);
        if (rayFlags & RayFlagCullBackFacingTriangles)
            isect.set_triangle_cull_mode(triangle_cull_mode::back);
        else if (rayFlags & RayFlagCullFrontFacingTriangles)
            isect.set_triangle_cull_mode(triangle_cull_mode::front);

        ray r(sub.rayOrigin, sub.rayDirection, tmin, tmax);
        intersection_result<triangle_data> hit = isect.intersect(r, t.accel);

        if (hit.type == intersection_type::triangle)
        {
            uint rayType = sbtOffset;
            if (hit.geometry_id >= t.numGeoms || rayType >= launch->numRayTypes)
                return;
            device const Record& rec = t.hit[hit.geometry_id * launch->numRayTypes + rayType];
            if (rec.programId == 0)
                return;
            sub.sbtData = rec.sbtData;
            sub.tmax = hit.distance;
            sub.primID = hit.primitive_id;
            sub.sbtGASIndex = hit.geometry_id;
            sub.barycentrics = hit.triangle_barycentric_coord;
            sub.hitKind = hit.triangle_front_facing ? HitKindTriangleFrontFace : HitKindTriangleBackFace;
            fakeOwlCallProgram(&sub, rec.programId);
            return;
        }
    }

    if (missIndex >= launch->numMiss || launch->miss[missIndex].programId == 0)
        return;
    sub.sbtData = launch->miss[missIndex].sbtData;
    fakeOwlCallProgram(&sub, launch->miss[missIndex].programId);
}

kernel void fakeOwlLaunch(constant MetalLaunch& launch [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= launch.launchDims[0] || gid.y >= launch.launchDims[1])
        return;

    State state;
    state.launch = &launch;
    state.launchIndex[0] = gid.x;
    state.launchIndex[1] = gid.y;
    state.sbtData = launch.rayGen.sbtData;
    state.p0 = nullptr;
    state.p1 = nullptr;
    fakeOwlCallProgram(&state, launch.rayGen.programId);
}
