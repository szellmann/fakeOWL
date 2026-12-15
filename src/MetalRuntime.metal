// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// The Metal backend's GPU runtime: the launch and bounds kernels and the
// fakeOwl* functions that device code compiled with FAKE_OWL_DEVICE_IR
// calls (see fake/optix_device_ir.h); fake_owl_air passes them the
// per-thread state. Linked with each module's programs, which provide
// fakeOwlCall<Kind>() and fakeOwlCallBounds().

#include <metal_stdlib>

#include "MetalShared.h"

using namespace metal;
using namespace metal::raytracing;
using namespace fake::metal;

namespace
{
    // What the OptiX device functions return; one per program call (and
    // trace)
    struct State
    {
        constant MetalLaunch* launch;
        uint launchIndex[2];
        device const void* sbtData;
        thread uint* p0;
        thread uint* p1;

        float3 worldRayOrigin;
        float3 worldRayDirection;
        float tmin;
        float tmax; // closest hit so far, or the hit (closest-hit, any-hit)

        // hit
        device const Instance* instance; // object ray and transforms
        uint primID;
        uint sbtGASIndex;
        uint instIndex;
        uint primitiveType;
        uint hitKind;
        uint attributes[8]; // triangles: barycentrics

        // any-hit and intersection programs
        uint anyHit;
        bool ignored;
        bool terminated;
        bool reported;
    };

    // OptiX ray flags
    constant uint RayFlagDisableAnyHit = 1u << 0;
    constant uint RayFlagEnforceAnyHit = 1u << 1;
    constant uint RayFlagTerminateOnFirstHit = 1u << 2;
    constant uint RayFlagCullBackFacingTriangles = 1u << 4;
    constant uint RayFlagCullFrontFacingTriangles = 1u << 5;

    constant uint HitKindTriangleFrontFace = 0xFE;
    constant uint HitKindTriangleBackFace = 0xFF;
    constant uint PrimitiveTypeCustom = 0x2500;
    constant uint PrimitiveTypeTriangle = 0x2531;

    // m: 3x4, column-major
    float3 transformPoint(device const float* m, float3 p)
    {
        return float3(m[0] * p.x + m[3] * p.y + m[6] * p.z + m[9],
                      m[1] * p.x + m[4] * p.y + m[7] * p.z + m[10],
                      m[2] * p.x + m[5] * p.y + m[8] * p.z + m[11]);
    }

    float3 transformVector(device const float* m, float3 v)
    {
        return float3(m[0] * v.x + m[3] * v.y + m[6] * v.z,
                      m[1] * v.x + m[4] * v.y + m[7] * v.z,
                      m[2] * v.x + m[5] * v.y + m[8] * v.z);
    }
}

extern "C" void fakeOwlCallRayGen(thread void* state, uint id);
extern "C" void fakeOwlCallClosestHit(thread void* state, uint id);
extern "C" void fakeOwlCallAnyHit(thread void* state, uint id);
extern "C" void fakeOwlCallIntersection(thread void* state, uint id);
extern "C" void fakeOwlCallMiss(thread void* state, uint id);
extern "C" void fakeOwlCallBounds(thread void* state, uint id, device const void* geomData,
                                  thread void* bounds, int primID);

#define S ((thread State*)state)

extern "C" uint fakeOwlLaunchIndex(thread void* state, uint dim) { return dim < 2 ? S->launchIndex[dim] : 0; }
extern "C" uint fakeOwlLaunchDims(thread void* state, uint dim) { return dim < 2 ? S->launch->launchDims[dim] : 1; }
extern "C" device const void* fakeOwlSbtData(thread void* state) { return S->sbtData; }
extern "C" device const void* fakeOwlLaunchParams(thread void* state) { return S->launch->launchParams; }

extern "C" void fakeOwlSampleTexture(thread void* state, ulong handle, uint dims,
                                     float tcx, float tcy, float tcz, thread void* result)
{
    constant MetalLaunch* launch = S->launch;
    thread float* r = (thread float*)result;
    float4 v = float4(0.f);
    ulong index = (handle - launch->textureHandleBase) / launch->textureHandleStride;
    if (handle >= launch->textureHandleBase && index < launch->numTextures)
    {
        device const Texture& t = launch->textures[index];
        if (t.dims == 3)
            v = t.texture3D.sample(t.sampler, float3(tcx, tcy, tcz));
        else if (t.dims == 2)
            v = t.texture2D.sample(t.sampler, float2(tcx, tcy));
        else if (t.dims == 1)
            v = t.texture2D.sample(t.sampler, float2(tcx, 0.5f));
    }
    r[0] = v.x;
    r[1] = v.y;
    r[2] = v.z;
    r[3] = v.w;
}

// Metal shaders have no clock
extern "C" ulong fakeOwlClock(thread void* state) { return 0; }
extern "C" uint fakeOwlPayload(thread void* state, uint i) { return i == 0 ? *S->p0 : *S->p1; }

extern "C" float fakeOwlWorldRayOrigin(thread void* state, uint dim) { return S->worldRayOrigin[dim]; }
extern "C" float fakeOwlWorldRayDirection(thread void* state, uint dim) { return S->worldRayDirection[dim]; }
extern "C" float fakeOwlObjectRayOrigin(thread void* state, uint dim)
{
    return S->instance ? transformPoint(S->instance->worldToObject, S->worldRayOrigin)[dim] : S->worldRayOrigin[dim];
}

extern "C" float fakeOwlObjectRayDirection(thread void* state, uint dim)
{
    return S->instance ? transformVector(S->instance->worldToObject, S->worldRayDirection)[dim] : S->worldRayDirection[dim];
}
extern "C" float fakeOwlRayTmin(thread void* state) { return S->tmin; }
extern "C" float fakeOwlRayTmax(thread void* state) { return S->tmax; }

extern "C" uint fakeOwlPrimitiveIndex(thread void* state) { return S->primID; }
extern "C" uint fakeOwlSbtGASIndex(thread void* state) { return S->sbtGASIndex; }
extern "C" uint fakeOwlInstanceId(thread void* state) { return S->instance ? S->instance->instID : ~0u; }
extern "C" uint fakeOwlInstanceIndex(thread void* state) { return S->instIndex; }
extern "C" uint fakeOwlHitKind(thread void* state) { return S->hitKind; }
extern "C" uint fakeOwlPrimitiveType(thread void* state) { return S->primitiveType; }
extern "C" float fakeOwlTriangleBarycentric(thread void* state, uint i) { return as_type<float>(S->attributes[i]); }

extern "C" float fakeOwlObjectToWorld(thread void* state, uint i)
{
    return S->instance ? S->instance->objectToWorld[i] : (i == 0 || i == 4 || i == 8) ? 1.f : 0.f;
}

extern "C" float fakeOwlWorldToObject(thread void* state, uint i)
{
    return S->instance ? S->instance->worldToObject[i] : (i == 0 || i == 4 || i == 8) ? 1.f : 0.f;
}
extern "C" uint fakeOwlAttribute(thread void* state, uint i) { return i < 8 ? S->attributes[i] : 0; }

extern "C" void fakeOwlIgnoreIntersection(thread void* state) { S->ignored = true; }
extern "C" void fakeOwlTerminateRay(thread void* state) { S->terminated = true; }

// From an intersection program: runs any-hit, then accepts the hit
extern "C" uint fakeOwlReportIntersection(thread void* state, float hitT, uint hitKind, uint numAttributes,
                                          uint a0, uint a1, uint a2, uint a3,
                                          uint a4, uint a5, uint a6, uint a7)
{
    if (hitT < S->tmin || hitT > S->tmax)
        return 0;

    float tmax = S->tmax;
    uint kind = S->hitKind;
    uint attributes[8];
    for (uint i = 0; i < 8; ++i)
        attributes[i] = S->attributes[i];

    S->tmax = hitT;
    S->hitKind = hitKind;
    S->attributes[0] = a0;
    S->attributes[1] = a1;
    S->attributes[2] = a2;
    S->attributes[3] = a3;
    S->attributes[4] = a4;
    S->attributes[5] = a5;
    S->attributes[6] = a6;
    S->attributes[7] = a7;
    if (S->anyHit != 0)
    {
        S->ignored = false;
        fakeOwlCallAnyHit(state, S->anyHit);
        if (S->ignored)
        {
            S->tmax = tmax;
            S->hitKind = kind;
            for (uint i = 0; i < 8; ++i)
                S->attributes[i] = attributes[i];
            return 0;
        }
    }
    S->reported = true;
    return 1;
}

namespace
{
    // The hit record and instance of a hit; nullptr if there is none
    device const HitRecord* hitRecord(constant MetalLaunch* launch, device const Traversable& t,
                                      uint instIndex, uint geom, uint rayType,
                                      thread device const Instance*& instance)
    {
        if (instIndex >= t.numInstances || rayType >= launch->numRayTypes)
            return nullptr;
        instance = &t.instances[instIndex];
        if (geom >= instance->numGeoms)
            return nullptr;
        return &instance->hit[geom * launch->numRayTypes + rayType];
    }
}

extern "C" void fakeOwlTrace(thread void* state, ulong traversable,
                             float ox, float oy, float oz, float dx, float dy, float dz,
                             float tmin, float tmax, float time, uint visibilityMask,
                             uint rayFlags, uint sbtOffset, uint sbtStride, uint missIndex,
                             thread void* p0, thread void* p1)
{
    constant MetalLaunch* launch = S->launch;

    State sub;
    sub.launch = launch;
    sub.launchIndex[0] = S->launchIndex[0];
    sub.launchIndex[1] = S->launchIndex[1];
    sub.p0 = (thread uint*)p0;
    sub.p1 = (thread uint*)p1;
    sub.worldRayOrigin = float3(ox, oy, oz);
    sub.worldRayDirection = float3(dx, dy, dz);
    sub.tmin = tmin;
    sub.tmax = tmax;
    sub.instance = nullptr;
    sub.primID = 0;
    sub.sbtGASIndex = 0;
    sub.instIndex = 0;
    sub.primitiveType = 0;
    sub.hitKind = 0;

    if (traversable < launch->numTraversables && launch->traversables[traversable].kind != TkNone)
    {
        device const Traversable& t = launch->traversables[traversable];
        uint rayType = sbtOffset;
        bool acceptFirst = (rayFlags & RayFlagTerminateOnFirstHit) != 0;

        intersection_params params;
        params.set_triangle_front_facing_winding(winding::counterclockwise);
        params.accept_any_intersection(acceptFirst);
        if (rayFlags & RayFlagCullBackFacingTriangles)
            params.set_triangle_cull_mode(triangle_cull_mode::back);
        else if (rayFlags & RayFlagCullFrontFacingTriangles)
            params.set_triangle_cull_mode(triangle_cull_mode::front);
        if (rayFlags & RayFlagDisableAnyHit)
            params.force_opacity(forced_opacity::opaque);
        else if (rayFlags & RayFlagEnforceAnyHit)
            params.force_opacity(forced_opacity::non_opaque);

        metal::raytracing::ray r(sub.worldRayOrigin, sub.worldRayDirection, tmin, tmax);
        intersection_query<instancing, triangle_data> query(r, t.accel, visibilityMask & 0xFF, params);

        // Hit kind and attributes of the last hit an intersection program
        // reported (other hit data is the query's)
        uint boxHitKind = 0;
        uint boxAttributes[8];

        while (query.next())
        {
            device const Instance* instance = nullptr;
            uint instIndex = query.get_candidate_instance_id();
            uint geom = query.get_candidate_geometry_id();
            device const HitRecord* rec = hitRecord(launch, t, instIndex, geom, rayType, instance);
            if (rec == nullptr)
                continue;

            sub.sbtData = rec->sbtData;
            sub.instance = instance;
            sub.instIndex = t.kind == TkInstances ? instIndex : 0;
            sub.primID = query.get_candidate_primitive_id();
            sub.sbtGASIndex = geom;
            sub.tmax = query.get_committed_intersection_type() != intersection_type::none
                    ? query.get_committed_distance() : tmax;
            sub.anyHit = rec->anyHit;
            sub.ignored = false;
            sub.terminated = false;
            sub.reported = false;

            bool accepted = false;
            if (query.get_candidate_intersection_type() == intersection_type::triangle)
            {
                float2 b = query.get_candidate_triangle_barycentric_coord();
                sub.primitiveType = PrimitiveTypeTriangle;
                sub.tmax = query.get_candidate_triangle_distance();
                sub.hitKind = query.is_candidate_triangle_front_facing() ? HitKindTriangleFrontFace : HitKindTriangleBackFace;
                sub.attributes[0] = as_type<uint>(b.x);
                sub.attributes[1] = as_type<uint>(b.y);
                if (rec->anyHit != 0)
                    fakeOwlCallAnyHit(&sub, rec->anyHit);
                if (!sub.ignored)
                {
                    query.commit_triangle_intersection();
                    accepted = true;
                }
            }
            else if (rec->intersection != 0)
            {
                sub.primitiveType = PrimitiveTypeCustom;
                fakeOwlCallIntersection(&sub, rec->intersection);
                if (sub.reported)
                {
                    query.commit_bounding_box_intersection(sub.tmax);
                    boxHitKind = sub.hitKind;
                    for (uint i = 0; i < 8; ++i)
                        boxAttributes[i] = sub.attributes[i];
                    accepted = true;
                }
            }

            if (accepted && (sub.terminated || acceptFirst))
            {
                query.abort();
                break;
            }
        }

        intersection_type committed = query.get_committed_intersection_type();
        if (committed != intersection_type::none)
        {
            device const Instance* instance = nullptr;
            uint instIndex = query.get_committed_instance_id();
            uint geom = query.get_committed_geometry_id();
            device const HitRecord* rec = hitRecord(launch, t, instIndex, geom, rayType, instance);
            if (rec == nullptr || rec->closestHit == 0)
                return;

            sub.sbtData = rec->sbtData;
            sub.instance = instance;
            sub.instIndex = t.kind == TkInstances ? instIndex : 0;
            sub.primID = query.get_committed_primitive_id();
            sub.sbtGASIndex = geom;
            sub.tmax = query.get_committed_distance();
            if (committed == intersection_type::triangle)
            {
                float2 b = query.get_committed_triangle_barycentric_coord();
                sub.primitiveType = PrimitiveTypeTriangle;
                sub.hitKind = query.is_committed_triangle_front_facing() ? HitKindTriangleFrontFace : HitKindTriangleBackFace;
                sub.attributes[0] = as_type<uint>(b.x);
                sub.attributes[1] = as_type<uint>(b.y);
            }
            else
            {
                sub.primitiveType = PrimitiveTypeCustom;
                sub.hitKind = boxHitKind;
                for (uint i = 0; i < 8; ++i)
                    sub.attributes[i] = boxAttributes[i];
            }
            fakeOwlCallClosestHit(&sub, rec->closestHit);
            return;
        }
    }

    if (missIndex >= launch->numMiss || launch->miss[missIndex].programId == 0)
        return;
    sub.sbtData = launch->miss[missIndex].sbtData;
    sub.instance = nullptr;
    sub.tmax = tmax;
    fakeOwlCallMiss(&sub, launch->miss[missIndex].programId);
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
    state.instance = nullptr;
    fakeOwlCallRayGen(&state, launch.rayGen.programId);
}

// Runs a bounds program for each primitive of a user geometry; boxes as
// MTLAxisAlignedBoundingBox (= OWL's box3f)
kernel void fakeOwlBounds(device const uchar* geomData [[buffer(0)]],
                          device float* boxes [[buffer(1)]],
                          constant BoundsArgs& args [[buffer(2)]],
                          uint primID [[thread_position_in_grid]])
{
    if (primID >= args.primCount)
        return;

    State state;
    state.instance = nullptr;
    float box[6] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    fakeOwlCallBounds(&state, args.programId, geomData, box, int(primID));
    for (uint i = 0; i < 6; ++i)
        boxes[primID * 6 + i] = box[i];
}
