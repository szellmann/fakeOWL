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
        // The instances of the hit, outermost first (object ray and
        // transforms); the innermost one's is the instance ID
        // The innermost instance of the hit (instance ID, index, object ray
        // and transforms); with nested instance groups, the outer ones are
        // in *nested
        device const Instance* instance;
        thread const struct NestedInstances* nested;
        uint primID;
        uint sbtGASIndex;
        uint instIndex;
        uint primitiveType;
        uint hitKind;
        uint attributes[8]; // triangles: barycentrics

        // printf: where the next argument goes, and the end of the record
        device uchar* printfCursor;
        device uchar* printfEnd;

        // Frames (see FrameArgs): this thread's stack, and the first free
        // byte on it
        device uchar* stack;
        uint stackTop;
        uint stackSize;
        device atomic_uint* stackOverflow;

        // any-hit and intersection programs
        uint anyHit;
        bool ignored;
        bool terminated;
        bool reported;

        // kernels
        constant KernelLaunch* kernelLaunch;
        uint3 threadIdx;
        uint3 blockIdx;
    };

    // Pipelines for launches that trace nested instance groups are made
    // with this set (their queries are slower: multi-level ones)
    constant bool fakeOwlNestedInstancesValue [[function_constant(0)]];
    constant bool fakeOwlNestedInstances = is_function_constant_defined(fakeOwlNestedInstancesValue)
                                           && fakeOwlNestedInstancesValue;

    // Pipelines for launches whose programs come from several modules
    // are made with this set: programs are called through the launch's
    // table of their visible functions (with this unset, by id through
    // the module's own fakeOwlCall<Kind>())
    constant bool fakeOwlCrossModuleValue [[function_constant(1)]];
    constant bool fakeOwlCrossModule = is_function_constant_defined(fakeOwlCrossModuleValue)
                                       && fakeOwlCrossModuleValue;

    // Pipelines for launches with programs that use frames (see
    // FrameArgs) are made with this set
    constant bool fakeOwlFramesValue [[function_constant(2)]];
    constant bool fakeOwlFrames = is_function_constant_defined(fakeOwlFramesValue) && fakeOwlFramesValue;

    // Kernels: which one the pipeline is for (the others' code is dropped)
    constant uint fakeOwlKernelId [[function_constant(3)]];

    // Device code may follow pointers to the malloc heap (see
    // heapPointers() in Metal.mm)
    constant bool fakeOwlHeapPointersValue [[function_constant(4)]];
    constant bool fakeOwlHeapPointers = is_function_constant_defined(fakeOwlHeapPointersValue)
                                        && fakeOwlHeapPointersValue;

    // The instances around the innermost one, outermost first
    struct NestedInstances
    {
        device const Instance* outer[MaxAccelLevels - 2];
        uint numOuter;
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

extern "C" void fakeOwlCallKernel(thread void* state, uint id, device const void* args);

#define S ((thread State*)state)

// A program's frame is gone when it returns
#define FAKE_OWL_CALL(Kind, state, id)                       \
    do {                                                     \
        uint stackTop = ((thread State*)(state))->stackTop;  \
        if (fakeOwlCrossModule)                              \
            ((thread State*)(state))->launch->programs[id](state); \
        else                                                 \
            fakeOwlCall##Kind(state, id);                    \
        if (fakeOwlFrames)                                   \
            ((thread State*)(state))->stackTop = stackTop;   \
    } while (false)

// The frame of a program call (fake_owl_air: moveEscapingAllocas()); size:
// a multiple of 16. If the stack is full, the host makes it larger for the
// next launch; this one gets the bottom of the stack (its results are
// wrong).
extern "C" device void* fakeOwlFrame(thread void* state, uint size)
{
    if (!fakeOwlFrames)
        return nullptr;
    if (S->stackTop + size > S->stackSize)
    {
        atomic_store_explicit(S->stackOverflow, 1u, memory_order_relaxed);
        return S->stack;
    }
    device uchar* frame = S->stack + S->stackTop;
    S->stackTop += size;
    return frame;
}

// The end of a frame of a function that device code calls (programs'
// frames end with them)
extern "C" void fakeOwlFramePop(thread void* state, uint size)
{
    if (fakeOwlFrames)
        S->stackTop -= min(size, S->stackTop);
}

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

// libm functions without an AIR intrinsic (see fake_owl_air's others)
extern "C" float ldexpf(float x, int e) { return ldexp(x, e); }
extern "C" float nextafterf(float x, float y)
{
    if (isnan(x) || isnan(y))
        return x + y;
    if (x == y)
        return y;
    if (x == 0.f)
        return as_type<float>(y > 0.f ? 1u : 0x80000001u);
    int bits = as_type<int>(x);
    return as_type<float>((y > x) == (x > 0.f) ? bits + 1 : bits - 1);
}

// CUDA's built-in variables
extern "C" uint fakeOwlThreadIdx(thread void* state, uint dim) { return S->threadIdx[dim]; }
extern "C" uint fakeOwlBlockIdx(thread void* state, uint dim) { return S->blockIdx[dim]; }
extern "C" uint fakeOwlBlockDim(thread void* state, uint dim) { return S->kernelLaunch->block[dim]; }
extern "C" uint fakeOwlGridDim(thread void* state, uint dim) { return S->kernelLaunch->grid[dim]; }

// Metal shaders have no clock
extern "C" ulong fakeOwlClock(thread void* state) { return 0; }
extern "C" uint fakeOwlPayload(thread void* state, uint i) { return i == 0 ? *S->p0 : *S->p1; }

extern "C" float fakeOwlWorldRayOrigin(thread void* state, uint dim) { return S->worldRayOrigin[dim]; }
extern "C" float fakeOwlWorldRayDirection(thread void* state, uint dim) { return S->worldRayDirection[dim]; }
namespace
{
    // Nested instances: element i of the 3x4 (column-major) object to
    // world (or world to object) transform through all levels
    float nestedTransform(thread State* s, uint i, bool toWorld)
    {
        thread const NestedInstances* n = s->nested;
        uint col = i / 3, row = i % 3;
        float3 c = col == 3 ? float3(0.f) : float3(col == 0, col == 1, col == 2);
        if (toWorld)
        {
            device const float* m = s->instance->objectToWorld;
            c = col == 3 ? transformPoint(m, c) : transformVector(m, c);
            for (uint k = n->numOuter; k > 0; --k)
            {
                m = n->outer[k - 1]->objectToWorld;
                c = col == 3 ? transformPoint(m, c) : transformVector(m, c);
            }
        }
        else
        {
            for (uint k = 0; k < n->numOuter; ++k)
            {
                device const float* m = n->outer[k]->worldToObject;
                c = col == 3 ? transformPoint(m, c) : transformVector(m, c);
            }
            device const float* m = s->instance->worldToObject;
            c = col == 3 ? transformPoint(m, c) : transformVector(m, c);
        }
        return c[row];
    }

    float3 nestedToObject(thread State* s, float3 v, bool point)
    {
        thread const NestedInstances* n = s->nested;
        for (uint k = 0; k < n->numOuter; ++k)
            v = point ? transformPoint(n->outer[k]->worldToObject, v) : transformVector(n->outer[k]->worldToObject, v);
        return point ? transformPoint(s->instance->worldToObject, v) : transformVector(s->instance->worldToObject, v);
    }
}

extern "C" float fakeOwlObjectRayOrigin(thread void* state, uint dim)
{
    if (S->nested)
        return nestedToObject(S, S->worldRayOrigin, true)[dim];
    return S->instance ? transformPoint(S->instance->worldToObject, S->worldRayOrigin)[dim] : S->worldRayOrigin[dim];
}

extern "C" float fakeOwlObjectRayDirection(thread void* state, uint dim)
{
    if (S->nested)
        return nestedToObject(S, S->worldRayDirection, false)[dim];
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
    if (S->nested)
        return nestedTransform(S, i, true);
    return S->instance ? S->instance->objectToWorld[i] : (i == 0 || i == 4 || i == 8) ? 1.f : 0.f;
}

extern "C" float fakeOwlWorldToObject(thread void* state, uint i)
{
    if (S->nested)
        return nestedTransform(S, i, false);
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
        FAKE_OWL_CALL(AnyHit, state, S->anyHit);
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
    // The hit record of a hit, from its instances (ids, one per level,
    // outermost first); sets the state's instances and instance index.
    // nullptr if there is none.
    device const HitRecord* hitRecord(constant MetalLaunch* launch, device const Traversable* t,
                                      thread const uint* ids, uint levels, uint geom, uint rayType,
                                      thread State& s, thread NestedInstances& nested)
    {
        if (rayType >= launch->numRayTypes || levels == 0)
            return nullptr;
        bool instanced = t->kind == TkInstances;
        device const Instance* inst = nullptr;
        for (uint d = 0; d < levels; ++d)
        {
            if (d > 0)
            {
                nested.outer[d - 1] = inst;
                if (inst->child >= launch->numTraversables)
                    return nullptr;
                t = &launch->traversables[inst->child];
            }
            if (ids[d] >= t->numInstances)
                return nullptr;
            inst = &t->instances[ids[d]];
        }
        if (inst->child != ~0u || geom >= inst->numGeoms)
            return nullptr;
        nested.numOuter = levels - 1;
        s.instance = inst;
        s.nested = levels > 1 ? &nested : nullptr;
        s.instIndex = instanced ? ids[levels - 1] : 0;
        return &inst->hit[geom * launch->numRayTypes + rayType];
    }
}

namespace
{
    // Instance ids of a candidate or committed hit, outermost first
    typedef intersection_query<instancing, triangle_data> SingleLevelQuery;
    typedef intersection_query<instancing, max_levels<MaxAccelLevels>, triangle_data> MultiLevelQuery;

    uint candidatePath(thread SingleLevelQuery& q, thread uint* ids)
    {
        ids[0] = q.get_candidate_instance_id();
        return 1;
    }

    uint committedPath(thread SingleLevelQuery& q, thread uint* ids)
    {
        ids[0] = q.get_committed_instance_id();
        return 1;
    }

    uint candidatePath(thread MultiLevelQuery& q, thread uint* ids)
    {
        uint n = min(q.get_candidate_instance_count(), MaxAccelLevels - 1);
        for (uint d = 0; d < n; ++d)
            ids[d] = q.get_candidate_instance_id(d);
        return n;
    }

    uint committedPath(thread MultiLevelQuery& q, thread uint* ids)
    {
        uint n = min(q.get_committed_instance_count(), MaxAccelLevels - 1);
        for (uint d = 0; d < n; ++d)
            ids[d] = q.get_committed_instance_id(d);
        return n;
    }

    // Runs the query: any-hit and intersection programs on candidates,
    // closest-hit on the committed hit. False if nothing was hit.
    template <typename Query>
    bool runQuery(metal::raytracing::ray r, device const Traversable& t, uint visibilityMask,
                  intersection_params params, uint rayType, bool acceptFirst, float tmax, thread State& sub)
    {
        constant MetalLaunch* launch = sub.launch;
        Query query(r, t.accel, visibilityMask & 0xFF, params);
        NestedInstances nested;

        // Hit kind and attributes of the last hit an intersection program
        // reported (other hit data is the query's)
        uint boxHitKind = 0;
        uint boxAttributes[8];

        while (query.next())
        {
            uint ids[MaxAccelLevels - 1];
            uint levels = candidatePath(query, ids);
            device const HitRecord* rec = hitRecord(launch, &t, ids, levels, query.get_candidate_geometry_id(), rayType, sub, nested);
            if (rec == nullptr)
                continue;

            sub.sbtData = rec->sbtData;
            sub.primID = query.get_candidate_primitive_id();
            sub.sbtGASIndex = query.get_candidate_geometry_id();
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
                    FAKE_OWL_CALL(AnyHit, &sub, rec->anyHit);
                if (!sub.ignored)
                {
                    query.commit_triangle_intersection();
                    accepted = true;
                }
            }
            else if (rec->intersection != 0)
            {
                sub.primitiveType = PrimitiveTypeCustom;
                FAKE_OWL_CALL(Intersection, &sub, rec->intersection);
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
            uint ids[MaxAccelLevels - 1];
            uint levels = committedPath(query, ids);
            device const HitRecord* rec = hitRecord(launch, &t, ids, levels, query.get_committed_geometry_id(), rayType, sub, nested);
            if (rec == nullptr || rec->closestHit == 0)
                return true;

            sub.sbtData = rec->sbtData;
            sub.primID = query.get_committed_primitive_id();
            sub.sbtGASIndex = query.get_committed_geometry_id();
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
            FAKE_OWL_CALL(ClosestHit, &sub, rec->closestHit);
            return true;
        }
        return false;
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
    sub.stack = S->stack;
    sub.stackTop = S->stackTop;
    sub.stackSize = S->stackSize;
    sub.stackOverflow = S->stackOverflow;
    sub.nested = nullptr;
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

        // Point queries (tmin == tmax) find the boxes around the origin in
        // OptiX; Metal's interval must not be empty
        float queryTmax = tmax > tmin ? tmax : nextafter(tmin, INFINITY);
        metal::raytracing::ray r(sub.worldRayOrigin, sub.worldRayDirection, tmin, queryTmax);
        bool hit = fakeOwlNestedInstances
                ? runQuery<MultiLevelQuery>(r, t, visibilityMask, params, rayType, acceptFirst, tmax, sub)
                : runQuery<SingleLevelQuery>(r, t, visibilityMask, params, rayType, acceptFirst, tmax, sub);
        if (hit)
            return;
    }

    if (missIndex >= launch->numMiss || launch->miss[missIndex].programId == 0)
        return;
    sub.sbtData = launch->miss[missIndex].sbtData;
    sub.instance = nullptr;
    sub.nested = nullptr;
    sub.tmax = tmax;
    FAKE_OWL_CALL(Miss, &sub, launch->miss[missIndex].programId);
}

// Pointers that aren't into the arena: a binary search (having it in the
// code makes launches slower, even if it isn't reached)
static ulong findPointer(constant MetalLaunch* launch, ulong host)
{
    if (host - launch->heapGpuStart < launch->heapGpuSize)
        return host;
    if (fakeOwlFrames && host - launch->stackGpuStart < launch->stackGpuSize)
        return host;
    uint lo = 0, hi = launch->numHeapRegions;
    while (lo < hi) // first region that starts after host
    {
        uint mid = (lo + hi) / 2;
        if (launch->heap[mid].host <= host)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 0)
        return host;
    device const HeapRegion& r = launch->heap[lo - 1];
    ulong offset = host - r.host;
    return offset < r.size ? r.gpu + offset : host;
}

// For pointers device code loads from memory: host pointers into device
// memory (cudaMalloc, OWL buffers: the arena) become GPU pointers, with
// fakeOwlHeapPointers also those into the malloc heap; others stay as they
// are
extern "C" device void* fakeOwlTranslatePointer(thread void* state, device void* p)
{
    constant MetalLaunch* launch = S->launch;
    ulong host = ulong(p);
    ulong offset = host - launch->arenaStart;
    if (offset < launch->arenaSize)
        return (device void*)(host + launch->arenaOffsets[offset >> ArenaSlotShift]);
    return fakeOwlHeapPointers ? (device void*)findPointer(launch, host) : p;
}

// Device printf (see PrintfRecord; fake_owl_air turns each call into
// these): fakeOwlPrintfBegin reserves room for the whole record
extern "C" void fakeOwlPrintfBegin(thread void* state, constant char* format, uint numArgs, uint numStrings)
{
    S->printfCursor = nullptr;
    constant MetalLaunch* launch = S->launch;
    if (launch->log == 0)
        return;
    uint length = 0;
    while (format[length] != 0)
        ++length;
    uint formatSize = (length + 1 + 7) & ~7u;
    uint size = sizeof(PrintfRecord) + formatSize + numArgs * sizeof(PrintfArg) + numStrings * PrintfMaxString;
    device uchar* log = (device uchar*)launch->log;
    uint offset = atomic_fetch_add_explicit((device atomic_uint*)log, size, memory_order_relaxed);
    if (offset + PrintfLogHeader + size > launch->logCapacity)
        return;
    device uchar* record = log + PrintfLogHeader + offset;
    ((device PrintfRecord*)record)->size = size;
    ((device PrintfRecord*)record)->numArgs = numArgs;
    device uchar* f = record + sizeof(PrintfRecord);
    for (uint i = 0; i < formatSize; ++i)
        f[i] = i < length ? uchar(format[i]) : 0;
    S->printfCursor = f + formatSize;
    S->printfEnd = record + size;
}

namespace
{
    void printfArg(thread State* s, uint kind, ulong bits)
    {
        if (s->printfCursor == nullptr || s->printfCursor + sizeof(PrintfArg) > s->printfEnd)
            return;
        device PrintfArg* a = (device PrintfArg*)s->printfCursor;
        a->kind = kind;
        a->length = 0;
        a->bits = bits;
        s->printfCursor += sizeof(PrintfArg);
    }

    template <typename Chars>
    void printfString(thread State* s, Chars str)
    {
        if (s->printfCursor == nullptr || s->printfCursor + sizeof(PrintfArg) > s->printfEnd)
            return;
        device PrintfArg* a = (device PrintfArg*)s->printfCursor;
        device uchar* chars = s->printfCursor + sizeof(PrintfArg);
        uint length = 0;
        if (str != nullptr)
            while (length < PrintfMaxString - 8 && str[length] != 0)
            {
                chars[length] = uchar(str[length]);
                ++length;
            }
        chars[length] = 0;
        a->kind = PaString;
        a->length = length;
        a->bits = 0;
        s->printfCursor = chars + ((length + 1 + 7) & ~7u);
    }
}

extern "C" void fakeOwlPrintfInt(thread void* state, ulong value) { printfArg(S, PaInt, value); }
extern "C" void fakeOwlPrintfFloat(thread void* state, float value) { printfArg(S, PaFloat, as_type<uint>(value)); }
extern "C" void fakeOwlPrintfString(thread void* state, device const char* str) { printfString(S, str); }
extern "C" void fakeOwlPrintfStringConstant(thread void* state, constant char* str) { printfString(S, str); }
extern "C" void fakeOwlPrintfStringThread(thread void* state, thread const char* str) { printfString(S, str); }

// A strong compare and exchange, as CUDA's atomicCAS (and LLVM's cmpxchg)
extern "C" int __fake_owl_atomic_cas_i32(device void* p, int compare, int value)
{
    device atomic_int* a = (device atomic_int*)p;
    int expected = compare;
    while (!atomic_compare_exchange_weak_explicit(a, &expected, value, memory_order_relaxed, memory_order_relaxed))
        if (expected != compare)
            return expected;
    return compare;
}

kernel void fakeOwlLaunch(constant MetalLaunch& launch [[buffer(0)]],
                          constant FrameArgs& frames [[buffer(1), function_constant(fakeOwlFrames)]],
                          uint2 gid [[thread_position_in_grid]])
{
    uint2 index = gid;
    if (fakeOwlFrames)
        index += uint2(frames.origin[0], frames.origin[1]);
    if (index.x >= launch.launchDims[0] || index.y >= launch.launchDims[1])
        return;

    State state;
    state.launch = &launch;
    state.launchIndex[0] = index.x;
    state.launchIndex[1] = index.y;
    state.stack = nullptr;
    state.stackTop = 0;
    state.stackSize = 0;
    state.stackOverflow = nullptr;
    if (fakeOwlFrames)
    {
        state.stack = (device uchar*)frames.stack + ulong(gid.y * launch.launchDims[0] + gid.x) * frames.stackSize;
        state.stackSize = frames.stackSize;
        state.stackOverflow = (device atomic_uint*)frames.overflow;
    }
    state.sbtData = launch.rayGen.sbtData;
    state.p0 = nullptr;
    state.p1 = nullptr;
    state.instance = nullptr;
    state.nested = nullptr;
    // Always from the pipeline's own library (cross-module launches, too:
    // its frame then needn't fit into each level of indirect calls)
    fakeOwlCallRayGen(&state, launch.rayGen.programId);
}

// Runs a bounds program for each primitive of a user geometry; boxes as
// MTLAxisAlignedBoundingBox (= OWL's box3f)
kernel void fakeOwlBounds(device const uchar* geomData [[buffer(0)]],
                          device float* boxes [[buffer(1)]],
                          constant BoundsArgs& args [[buffer(2)]],
                          constant MetalLaunch& launch [[buffer(3)]], // the heap only
                          uint primID [[thread_position_in_grid]])
{
    if (primID >= args.primCount)
        return;

    State state;
    state.launch = &launch;
    state.instance = nullptr;
    state.nested = nullptr;
    float box[6] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    fakeOwlCallBounds(&state, args.programId, geomData, box, int(primID));
    for (uint i = 0; i < 6; ++i)
        boxes[primID * 6 + i] = box[i];
}

// Runs a kernel's threads (independently of each other: no
// __syncthreads(), no shared memory); launch: textures and the heap only
kernel void fakeOwlKernelLaunch(constant MetalLaunch& launch [[buffer(0)]],
                                constant FrameArgs& frames [[buffer(1), function_constant(fakeOwlFrames)]],
                                constant KernelLaunch& kernelLaunch [[buffer(2)]],
                                device const uchar* args [[buffer(3)]],
                                uint gid [[thread_position_in_grid]])
{
    State state;
    state.launch = &launch;
    state.sbtData = nullptr;
    state.p0 = nullptr;
    state.p1 = nullptr;
    state.instance = nullptr;
    state.nested = nullptr;
    state.printfCursor = nullptr;
    state.stack = nullptr;
    state.stackTop = 0;
    state.stackSize = 0;
    state.stackOverflow = nullptr;
    if (fakeOwlFrames)
    {
        state.stack = (device uchar*)frames.stack + ulong(gid) * frames.stackSize;
        state.stackSize = frames.stackSize;
        state.stackOverflow = (device atomic_uint*)frames.overflow;
    }
    uint thread_ = kernelLaunch.firstThread + gid;
    uint3 block = uint3(kernelLaunch.block[0], kernelLaunch.block[1], kernelLaunch.block[2]);
    uint3 grid = uint3(kernelLaunch.grid[0], kernelLaunch.grid[1], kernelLaunch.grid[2]);
    uint blockSize = block.x * block.y * block.z;
    uint t = thread_ % blockSize, b = thread_ / blockSize;
    state.kernelLaunch = &kernelLaunch;
    state.threadIdx = uint3(t % block.x, t / block.x % block.y, t / (block.x * block.y));
    state.blockIdx = uint3(b % grid.x, b / grid.x % grid.y, b / (grid.x * grid.y));
    fakeOwlCallKernel(&state, fakeOwlKernelId, args);
}
