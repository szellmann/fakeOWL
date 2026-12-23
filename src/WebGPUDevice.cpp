// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// The WebGPU backend's device runtime: the fakeOwl* functions that device
// code calls (fake/optix_device_ir.h), tracing with Visionaray's BVH
// traversal, and the entry points of a launch. It is compiled to wasm32
// once, linked with every module's device code, and the result converted
// to WGSL by fake_owl_wgsl, which puts WebGPURuntime.wgsl in front of it
// (memory, 64-bit integers, libm, the WGSL entry points). The data it
// works on (WebGPUShared.h) was built by the host (WebGPU.cpp).
//
// WGSL has no recursion: traces from programs that run in a trace get
// copies of the functions involved per level (made by fake_owl_wgsl, see
// its --max-trace-depth). Nested instance groups were flattened by the
// host (see InstancePrim), so a trace is one traversal of instances, then
// of the geometries of the instance's group.

#include <cfloat>
#include <cstdint>
#include <cstddef>
#include <cstring>

// (CWBVH nodes are loaded as words of the heap, see heapLoad)
extern "C" uint32_t fakeOwlHeapWord(const void* p);
#define VSNRAY_CWBVH_LOAD_WORD(p) fakeOwlHeapWord(p)

#include <visionaray/math/intersect.h>
#include <visionaray/math/ray.h>
#include <visionaray/bvh.h>
#include <visionaray/intersector.h>

#include "WebGPUShared.h"

using namespace visionaray;
using namespace fake::webgpu;

// From WebGPURuntime.wgsl and fake_owl_wgsl (program dispatch by id)
extern "C"
{
    uint32_t fakeOwlLaunchData();
    void fakeOwlCallRayGen(uint32_t id);
    void fakeOwlCallClosestHit(uint32_t id);
    void fakeOwlCallAnyHit(uint32_t id);
    void fakeOwlCallIntersection(uint32_t id);
    void fakeOwlCallMiss(uint32_t id);
    void fakeOwlCallBounds(uint32_t id, const void* geomData, float* bounds, int primID);
}

namespace
{
    // OptixRayFlags
    enum : unsigned
    {
        RayFlagDisableAnyHit = 1u << 0,
        RayFlagTerminateOnFirstHit = 1u << 2,
        RayFlagDisableClosestHit = 1u << 3,
        RayFlagCullBackFacing = 1u << 4,
        RayFlagCullFrontFacing = 1u << 5,
    };

    typedef basic_ray<float> Ray;
    typedef hit_record<Ray, primitive<unsigned>> HR;

    // A hit as programs see it through the OptiX queries (kept small: it
    // is copied in private memory, which is slow on GPUs)
    struct Hit
    {
        const HitRecord* rec = nullptr;      // nullptr: no hit
        const Instance* inst = nullptr;      // transforms, instance IDs
        unsigned primID = 0;
        unsigned geomIndex = 0;
        unsigned hitKind = 0;
        float t = 0.f;
        float u = 0.f;
        float v = 0.f;
        unsigned attribs[8] = {};
    };

    // A thread's state: at the bottom of its private memory (the WGSL
    // stack, see WebGPURuntime.wgsl; the wasm stack grows down towards it)
    struct State
    {
        // The running program's
        const void* sbtData;
        unsigned* p0; // the payload registers
        unsigned* p1;
        vec3 worldOrigin;
        vec3 worldDir;
        // The ray in the space of the instance traversed (in intersection
        // and any-hit programs), or hit (in closest hit programs): what the
        // object ray queries return (computed once, as intersection
        // programs query it for each primitive)
        vec3 objectOrigin;
        vec3 objectDir;
        float tmin;
        float tmax; // of the closest hit so far
        // What the queries return: the closest hit in closest hit
        // programs, the candidate in intersection and any-hit programs.
        // In a trace, before the closest hit program, scratch (the trace
        // saved the caller's state)
        Hit cur;

        // The trace's
        const Launch* launch;
        unsigned rayType;
        unsigned rayFlags;
        unsigned terminated; // (words: bytes are slower to write here)
        unsigned ignored;
        unsigned commits;           // counts hits accepted
        Hit committed;              // the closest hit so far
        const Instance* inst;       // being traversed
    };

    inline State* S()
    {
        return (State*)uintptr_t(0xF0000000u);
    }

    vec3 xfmPoint(const mat4x3& m, const vec3& p)
    {
        return m.col0 * p.x + m.col1 * p.y + m.col2 * p.z + m.col3;
    }

    vec3 xfmVector(const mat4x3& m, const vec3& v)
    {
        return m.col0 * v.x + m.col1 * v.y + m.col2 * v.z;
    }

    const HitRecord* hitRecord(const Group& g, unsigned geom)
    {
        State* s = S();
        unsigned rayType = s->rayType < s->launch->numRayTypes ? s->rayType : 0;
        return g.hit + geom * s->launch->numRayTypes + rayType;
    }

    // The candidate hit (S()->cur): runs the any-hit program, and makes it
    // the closest hit unless that ignored it. Returns whether it was
    // accepted.
    bool accept()
    {
        State* s = S();
        const Hit& cand = s->cur;
        // tmin <= t <= tmax, as optixReportIntersection
        if (!(cand.t <= s->tmax) || s->terminated)
            return false;

        if (!(s->rayFlags & RayFlagDisableAnyHit) && cand.rec->anyHit != 0)
        {
            float tmax = s->tmax;
            s->sbtData = cand.rec->sbtData;
            s->tmax = cand.t; // optixGetRayTmax() in any-hit programs
            s->ignored = 0;
            fakeOwlCallAnyHit(cand.rec->anyHit);
            s->tmax = tmax;
            if (s->ignored)
                return false;
        }

        if (s->rayFlags & RayFlagTerminateOnFirstHit)
            s->terminated = 1;

        s->committed = cand;
        s->tmax = cand.t;
        s->commits++;
        return true;
    }

    // Loads of words known to be in the heap (the hot loops' BVH nodes and
    // primitives): fake_owl_wgsl cannot always tell (pointers that were in
    // the wasm stack may point anywhere), and generic loads first test
    // which buffer an address is in
    template <typename T>
    T heapLoad(const T& x)
    {
        static_assert(sizeof(T) % 4 == 0, "words");
        T r;
        uint32_t w[sizeof(T) / 4];
        for (unsigned i = 0; i < sizeof(T) / 4; ++i)
            w[i] = fakeOwlHeapWord((const uint32_t*)&x + i);
        std::memcpy(&r, w, sizeof(T));
        return r;
    }

    // What the traversal of a trace changes in its inner loops: kept in
    // registers (the State is in private memory, which is slow on GPUs),
    // and written to the State where programs see it
    struct Trav
    {
        unsigned rayFlags = 0;
        bool terminated = false;
        bool hit = false;
        bool inState = false; // the closest hit is the State's committed one
        float t = 0.f;        // of the closest hit so far (tmax)
        float u = 0.f;
        float v = 0.f;
        unsigned primID = 0;
        unsigned geomIndex = 0;
        unsigned hitKind = 0;
        const Instance* inst = nullptr;    // being traversed
        const Instance* hitInst = nullptr; // of the closest hit
        const Group* hitGroup = nullptr;
    };

    // After a program accepted a hit (S()->committed)
    void acceptedByProgram(Trav& tv)
    {
        State* s = S();
        tv.hit = true;
        tv.inState = true;
        tv.t = s->tmax;
        tv.terminated = s->terminated != 0;
    }

    // Primitive tests of the geometry BVHs
    struct GeomIntersector : basic_intersector<GeomIntersector>
    {
        const Group* group;
        Trav* tv;
        // traversing a flattened BVH (Group::flat): the instances, which
        // its triangles' geom_id refer to (group is theirs then)
        const Instance* flat = nullptr;

        using basic_intersector<GeomIntersector>::operator();

        HR operator()(const Ray& r, const TrianglePrim& triangle)
        {
            HR hr;
            if (tv->terminated)
                return hr;

#if FAKE_OWL_WEBGPU_CWBVH
            const TrianglePrim tri = heapLoad(triangle);
#else
            // (the binary BVHs' traversal passes a copy)
            const TrianglePrim& tri = triangle;
#endif
            hr = intersect(r, tri);
            if (!hr.hit || !(hr.t <= tv->t))
            {
                hr.hit = false;
                return hr;
            }

            // the triangle's group, instance and geometry
            const Group* grp = group;
            const Instance* inst = tv->inst;
            unsigned geom = tri.geom_id;
            if (flat != nullptr)
            {
                inst = flat + (tri.geom_id >> FlatInstanceShift);
                grp = (const Group*)uintptr_t(fakeOwlHeapWord(&inst->group));
                geom = tri.geom_id & ((1u << FlatInstanceShift) - 1u);
            }

            vec3 n = cross(tri.e1, tri.e2);
            unsigned hitKind = dot(n, -r.dir) >= 0.f ? 0xFE : 0xFF;
            if (((tv->rayFlags & RayFlagCullBackFacing) && hitKind == 0xFF)
                || ((tv->rayFlags & RayFlagCullFrontFacing) && hitKind == 0xFE))
            {
                hr.hit = false;
                return hr;
            }

            if (grp->anyHit && !(tv->rayFlags & RayFlagDisableAnyHit))
            {
                // any-hit programs see the candidate through the State
                State* s = S();
                if (flat != nullptr)
                {
                    // (the ray in the instance's space, see traverseInstance)
                    const mat4x3 worldToObject = heapLoad(inst->worldToObject);
                    s->objectOrigin = xfmPoint(worldToObject, r.ori);
                    s->objectDir = xfmVector(worldToObject, r.dir);
                }
                Hit& cand = s->cur;
                cand.rec = hitRecord(*grp, geom);
                cand.inst = inst;
                cand.primID = tri.prim_id;
                cand.geomIndex = geom;
                cand.hitKind = hitKind;
                cand.t = hr.t;
                cand.u = hr.u;
                cand.v = hr.v;
                std::memcpy(&cand.attribs[0], &hr.u, 4);
                std::memcpy(&cand.attribs[1], &hr.v, 4);
                s->tmax = tv->t;
                s->terminated = 0;
                hr.hit = accept();
                if (hr.hit)
                    acceptedByProgram(*tv);
                return hr;
            }

            tv->hit = true;
            tv->inState = false;
            tv->t = hr.t;
            tv->u = hr.u;
            tv->v = hr.v;
            tv->primID = tri.prim_id;
            tv->geomIndex = geom;
            tv->hitKind = hitKind;
            tv->hitInst = inst;
            tv->hitGroup = grp;
            if (tv->rayFlags & RayFlagTerminateOnFirstHit)
                tv->terminated = true;
            return hr;
        }

        HR operator()(const Ray& r, const UserPrim& prim)
        {
            (void)r;
            State* s = S();
            HR hr;
            if (tv->terminated)
                return hr;

            const HitRecord* rec = hitRecord(*group, prim.geom_id);
            if (rec->intersection == 0)
                return hr;

            // The intersection program sees this primitive, and reports
            // hits (fakeOwlReportIntersection)
            Hit& view = s->cur;
            view.rec = rec;
            view.inst = tv->inst;
            view.primID = prim.prim_id;
            view.geomIndex = prim.geom_id;
            s->sbtData = rec->sbtData;
            s->tmax = tv->t;
            s->terminated = 0;

            unsigned commits = s->commits;
            fakeOwlCallIntersection(rec->intersection);
            if (s->commits != commits)
            {
                acceptedByProgram(*tv);
                hr.hit = true;
                hr.t = tv->t;
                hr.prim_id = prim.prim_id;
                hr.geom_id = prim.geom_id;
            }
            return hr;
        }
    };

    // The geometries of an instance
    void traverseInstance(const Instance& instance, const Ray& r, Trav& tv)
    {
        const Group* g = (const Group*)uintptr_t(fakeOwlHeapWord(&instance.group));
        if (g == nullptr)
            return;
        tv.inst = &instance;
        const mat4x3 worldToObject = heapLoad(instance.worldToObject);

        // The closest hit so far may be in another instance (t is the
        // same in all spaces, instance transforms keep directions as
        // they are)
        Ray ir;
        ir.ori = xfmPoint(worldToObject, r.ori);
        ir.dir = xfmVector(worldToObject, r.dir);
        ir.tmin = r.tmin;
        ir.tmax = min(r.tmax, tv.t);

        GeomIntersector isect;
        isect.group = g;
        isect.tv = &tv;
        // Rays that terminate on the first hit (shadow rays) leave the BVH
        // there, instead of visiting the nodes closer than it, too: the
        // intersectors report only hits that count (any-hit programs
        // accepted them), as OptiX terminates on the first of those
        const bool firstHit = (tv.rayFlags & RayFlagTerminateOnFirstHit) != 0;
        if (g->kind == GkTriangles)
        {
            if (g->anyHit)
            {
                S()->objectOrigin = ir.ori; // (for any-hit programs)
                S()->objectDir = ir.dir;
            }
#if FAKE_OWL_WEBGPU_CWBVH
            if (firstHit)
                intersect_ray1_cwbvh<detail::AnyHit>(ir, g->triangles, isect);
            else
                intersect_ray1_cwbvh<detail::ClosestHit>(ir, g->triangles, isect);
#else
            if (firstHit)
                intersect<detail::AnyHit>(ir, g->triangles, isect);
            else
                intersect<detail::ClosestHit>(ir, g->triangles, isect);
#endif
        }
        else if (g->kind == GkUser)
        {
            S()->objectOrigin = ir.ori; // (for intersection programs)
            S()->objectDir = ir.dir;
            if (firstHit)
                intersect<detail::AnyHit>(ir, g->user, isect);
            else
                intersect<detail::ClosestHit>(ir, g->user, isect);
        }
    }

    // The instance BVHs' traversal only collects the instances whose
    // leaves the ray reaches, which are traversed after it: traversals
    // of the instances inside it would keep its state (in registers, of
    // which GPUs have the fewest to spare in the inner loops) through
    // theirs. Up to Batch instances at a time; with more, the traversal
    // is repeated (with the same ray, so it reaches them in the same
    // order) for the next ones.
    struct InstanceCollector : basic_intersector<InstanceCollector>
    {
        enum { Batch = 16 };
        unsigned* list;
        unsigned skip = 0;  // reached before (in earlier batches)
        unsigned seen = 0;
        unsigned count = 0;
        bool more = false;

        using basic_intersector<InstanceCollector>::operator();

        HR operator()(const Ray& r, const InstancePrim& prim)
        {
            (void)r;
            if (seen++ >= skip)
            {
                if (count < Batch)
                    list[count++] = prim.prim_id;
                else
                    more = true;
            }
            return {};
        }
    };

    const Launch* launchData()
    {
        return (const Launch*)uintptr_t(fakeOwlLaunchData());
    }
} // namespace

//--- entry points (called by WebGPURuntime.wgsl) --------------------------

// The size of a thread's State (at the bottom of the WGSL stack): what
// fake_owl_wgsl tells the pipeline's stack size from (see //@stack-state)
extern "C" unsigned fakeOwlDeviceStateBytes()
{
    return unsigned(sizeof(State));
}

extern "C" void fakeOwlDeviceRayGen()
{
    State* s = S();
    std::memset(s, 0, sizeof(State));
    s->launch = launchData();
    s->sbtData = s->launch->rayGen.sbtData;
    if (s->launch->rayGen.programId != 0)
        fakeOwlCallRayGen(s->launch->rayGen.programId);
}

extern "C" void fakeOwlDeviceBounds(uint32_t primID)
{
    const Launch* launch = launchData();
    if (primID < launch->boundsCount)
        fakeOwlCallBounds(launch->boundsProgram, launch->boundsData, launch->boundsOut + primID * 6, int(primID));
}

//--- tracing --------------------------------------------------------------

extern "C" void fakeOwlTrace(uint64_t traversable,
                             float ox, float oy, float oz, float dx, float dy, float dz,
                             float tmin, float tmax, float time, unsigned visibilityMask,
                             unsigned rayFlags, unsigned sbtOffset, unsigned sbtStride,
                             unsigned missIndex, unsigned* p0, unsigned* p1)
{
    (void)time;
    (void)visibilityMask;
    (void)sbtStride;

    // The calling program's state, which comes first in State: programs
    // trace (closest hit and miss programs, too), but only after the
    // traversal of theirs, so the trace's part need not be kept
    // (field by field, so it stays in registers: a copy through memory
    // would also keep fake_owl_wgsl from telling the State's pointers into
    // the heap from those onto the stack)
    State* s = S();
    const void* savedSbtData = s->sbtData;
    unsigned* savedP0 = s->p0;
    unsigned* savedP1 = s->p1;
    const vec3 savedWorldOrigin = s->worldOrigin;
    const vec3 savedWorldDir = s->worldDir;
    const vec3 savedObjectOrigin = s->objectOrigin;
    const vec3 savedObjectDir = s->objectDir;
    const float savedTmin = s->tmin;
    const float savedTmax = s->tmax;
    const Hit savedCur = s->cur;

    s->p0 = p0;
    s->p1 = p1;
    s->worldOrigin = vec3(ox, oy, oz);
    s->worldDir = vec3(dx, dy, dz);
    s->tmin = tmin;
    s->tmax = tmax;
    s->rayType = sbtOffset;
    s->rayFlags = rayFlags;
    s->terminated = 0;
    s->ignored = 0;
    s->commits = 0;
    s->committed.rec = nullptr;
    s->inst = nullptr;

    const Launch* launch = s->launch;
    uint32_t index = uint32_t(traversable);
    const Group* g = uint32_t(traversable >> 32) == 0 && index < launch->numTraversables
            ? launch->traversables[index] : nullptr;
    if (g != nullptr && g->kind != GkNone)
    {
        Trav tv;
        tv.rayFlags = rayFlags;
        tv.t = tmax;
        Ray r;
        r.ori = vec3(ox, oy, oz);
        r.dir = vec3(dx, dy, dz);
        r.tmin = tmin;
        r.tmax = tmax;
        if (g->flat.num_nodes() != 0)
        {
            // one BVH over the triangles of all instances, in world space
            GeomIntersector isect;
            isect.group = nullptr;
            isect.tv = &tv;
            isect.flat = g->instanceData;
#if FAKE_OWL_WEBGPU_CWBVH
            if (rayFlags & RayFlagTerminateOnFirstHit) // (see traverseInstance)
                intersect_ray1_cwbvh<detail::AnyHit>(r, g->flat, isect);
            else
                intersect_ray1_cwbvh<detail::ClosestHit>(r, g->flat, isect);
#else
            if (rayFlags & RayFlagTerminateOnFirstHit)
                intersect<detail::AnyHit>(r, g->flat, isect);
            else
                intersect<detail::ClosestHit>(r, g->flat, isect);
#endif
        }
        else if (g->numInstances <= MaxLinearInstances)
        {
            for (unsigned i = 0; i < g->numInstances && !tv.terminated; ++i)
                traverseInstance(g->instanceData[i], r, tv);
        }
        else
        {
            unsigned list[InstanceCollector::Batch];
            for (unsigned done = 0;;)
            {
                InstanceCollector collect;
                collect.list = list;
                collect.skip = done;
                intersect<detail::ClosestHit>(r, g->instances, collect);
                for (unsigned i = 0; i < collect.count && !tv.terminated; ++i)
                    traverseInstance(g->instanceData[list[i]], r, tv);
                if (!collect.more || tv.terminated)
                    break;
                done += collect.count;
            }
        }

        // The closest hit, where programs see it (hits programs accepted
        // are there already)
        if (tv.hit && !tv.inState)
        {
            Hit& c = s->committed;
            c.rec = hitRecord(*tv.hitGroup, tv.geomIndex);
            c.inst = tv.hitInst;
            c.primID = tv.primID;
            c.geomIndex = tv.geomIndex;
            c.hitKind = tv.hitKind;
            c.t = tv.t;
            c.u = tv.u;
            c.v = tv.v;
            std::memcpy(&c.attribs[0], &tv.u, 4);
            std::memcpy(&c.attribs[1], &tv.v, 4);
        }
        s->tmax = tv.t; // (optixGetRayTmax() in closest hit programs)
        s->terminated = tv.terminated ? 1 : 0;
    }

    if (s->committed.rec != nullptr)
    {
        uint32_t ch = s->committed.rec->closestHit;
        if (ch != 0 && !(rayFlags & RayFlagDisableClosestHit))
        {
            s->cur = s->committed;
            s->sbtData = s->committed.rec->sbtData;
            const Instance* inst = s->committed.inst;
            s->objectOrigin = inst != nullptr ? xfmPoint(inst->worldToObject, s->worldOrigin) : s->worldOrigin;
            s->objectDir = inst != nullptr ? xfmVector(inst->worldToObject, s->worldDir) : s->worldDir;
            fakeOwlCallClosestHit(ch);
        }
    }
    else if (missIndex < launch->numMiss && launch->miss[missIndex].programId != 0)
    {
        s->cur.rec = nullptr;
        s->cur.inst = nullptr;
        s->objectOrigin = s->worldOrigin;
        s->objectDir = s->worldDir;
        s->sbtData = launch->miss[missIndex].sbtData;
        fakeOwlCallMiss(launch->miss[missIndex].programId);
    }

    s->sbtData = savedSbtData;
    s->p0 = savedP0;
    s->p1 = savedP1;
    s->worldOrigin = savedWorldOrigin;
    s->worldDir = savedWorldDir;
    s->objectOrigin = savedObjectOrigin;
    s->objectDir = savedObjectDir;
    s->tmin = savedTmin;
    s->tmax = savedTmax;
    s->cur = savedCur;
}

extern "C" unsigned fakeOwlReportIntersection(float hitT, unsigned hitKind, unsigned numAttributes,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned a4, unsigned a5, unsigned a6, unsigned a7)
{
    State* s = S();
    if (s->cur.rec == nullptr || !(hitT >= s->tmin))
        return 0;
    // The candidate is the intersection program's view, which it may keep
    // using after this
    Hit& cand = s->cur;
    cand.t = hitT;
    cand.hitKind = hitKind;
    unsigned a[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
    for (unsigned i = 0; i < 8; ++i)
        cand.attribs[i] = i < numAttributes ? a[i] : 0;
    return accept() ? 1 : 0;
}

extern "C" void fakeOwlIgnoreIntersection()
{
    S()->ignored = 1;
}

extern "C" void fakeOwlTerminateRay()
{
    S()->terminated = 1;
}

//--- queries --------------------------------------------------------------

extern "C" unsigned fakeOwlPrimitiveIndex() { return S()->cur.primID; }

extern "C" unsigned fakeOwlInstanceId()
{
    const Instance* inst = S()->cur.inst;
    return inst != nullptr && inst->instID != ~0u ? inst->instID : 0;
}

extern "C" unsigned fakeOwlInstanceIndex()
{
    const Instance* inst = S()->cur.inst;
    return inst != nullptr ? inst->instIndex : 0;
}

extern "C" unsigned fakeOwlSbtGASIndex() { return S()->cur.geomIndex; }
extern "C" unsigned fakeOwlHitKind() { return S()->cur.hitKind; }

extern "C" unsigned fakeOwlPrimitiveType()
{
    // OPTIX_PRIMITIVE_TYPE_TRIANGLE (hit kinds 0xFE, 0xFF), else CUSTOM
    return S()->cur.hitKind >= 0xFE ? 0x2531 : 0x2500;
}

extern "C" float fakeOwlTriangleBarycentric(unsigned i) { return i == 0 ? S()->cur.u : S()->cur.v; }

namespace
{
    // Element i of a 3x4 transform (column-major), identity without one
    float transformElement(const mat4x3* m, unsigned i)
    {
        if (i >= 12)
            return 0.f;
        if (m == nullptr)
            return i == 0 || i == 4 || i == 8 ? 1.f : 0.f;
        return m->data()[i];
    }
} // namespace

extern "C" float fakeOwlWorldToObject(unsigned i)
{
    const Instance* inst = S()->cur.inst;
    return transformElement(inst != nullptr ? &inst->worldToObject : nullptr, i);
}

extern "C" float fakeOwlObjectToWorld(unsigned i)
{
    const Instance* inst = S()->cur.inst;
    return transformElement(inst != nullptr ? &inst->objectToWorld : nullptr, i);
}

extern "C" float fakeOwlWorldRayOrigin(unsigned d) { return d < 3 ? S()->worldOrigin[d] : 0.f; }
extern "C" float fakeOwlWorldRayDirection(unsigned d) { return d < 3 ? S()->worldDir[d] : 0.f; }

extern "C" float fakeOwlObjectRayOrigin(unsigned d) { return d < 3 ? S()->objectOrigin[d] : 0.f; }
extern "C" float fakeOwlObjectRayDirection(unsigned d) { return d < 3 ? S()->objectDir[d] : 0.f; }

extern "C" float fakeOwlRayTmin() { return S()->tmin; }
extern "C" float fakeOwlRayTmax() { return S()->tmax; }

extern "C" unsigned fakeOwlPayload(unsigned i)
{
    const State* s = S();
    unsigned* p = i == 0 ? s->p0 : s->p1;
    return p != nullptr ? *p : 0;
}

extern "C" const void* fakeOwlSbtData() { return S()->sbtData; }

extern "C" unsigned fakeOwlAttribute(unsigned i) { return i < 8 ? S()->cur.attribs[i] : 0; }

//--- textures -------------------------------------------------------------

namespace
{
    // cudaTextureAddressMode
    enum { AddressWrap = 0, AddressClamp = 1, AddressMirror = 2, AddressBorder = 3 };

    float srgbToLinear(float c)
    {
        return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
    }

    // Texel i of a dimension of n texels; -1: border (black)
    int texelIndex(int i, int n, unsigned mode, bool normalized)
    {
        if (!normalized)
            mode = AddressClamp;
        switch (mode)
        {
        case AddressWrap:
            i %= n;
            return i < 0 ? i + n : i;
        case AddressMirror:
        {
            int p = i % (2 * n);
            if (p < 0)
                p += 2 * n;
            return p < n ? p : 2 * n - 1 - p;
        }
        case AddressBorder:
            return i < 0 || i >= n ? -1 : i;
        default:
            return i < 0 ? 0 : i >= n ? n - 1 : i;
        }
    }

    vec4 fetch(const TextureDesc& t, int x, int y, int z)
    {
        if (x < 0 || y < 0 || z < 0)
            return vec4(0.f);
        size_t row = size_t(z) * t.size[1] + size_t(y);
        const uint8_t* p = t.texels + row * t.rowPitch;
        switch (t.format)
        {
        case TfRGBA8:
        {
            const uint8_t* q = p + x * 4;
            vec4 c(q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, q[3] / 255.f);
            if (t.srgb)
                c = vec4(srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z), c.w);
            return c;
        }
        case TfR8:
            return vec4(p[x] / 255.f, 0.f, 0.f, 1.f);
        case TfR32F:
            return vec4(((const float*)p)[x], 0.f, 0.f, 1.f);
        case TfRGBA32F:
        {
            const float* q = (const float*)p + x * 4;
            return vec4(q[0], q[1], q[2], q[3]);
        }
        default: // TfFloat
        {
            const float* q = (const float*)p + x * t.channels;
            vec4 c(0.f, 0.f, 0.f, 1.f);
            for (unsigned i = 0; i < t.channels && i < 4; ++i)
                c[i] = q[i];
            return c;
        }
        }
    }
} // namespace

extern "C" void fakeOwlSampleTexture(uint64_t handle, unsigned dims, float tcx, float tcy, float tcz, float* result)
{
    (void)dims;
    vec4 v(0.f);
    const TextureRef* ref = (const TextureRef*)uintptr_t(uint32_t(handle));
    const TextureDesc* t = ref != nullptr ? ref->accessor : nullptr;
    if (t != nullptr && t->texels != nullptr)
    {
        float tc[3] = { tcx, t->dims >= 2 ? tcy : 0.5f, t->dims >= 3 ? tcz : 0.5f };
        bool normalized = t->normalized != 0;
        int i0[3], i1[3];
        float f[3];
        for (int d = 0; d < 3; ++d)
        {
            int n = int(t->size[d] > 0 ? t->size[d] : 1);
            float x = normalized ? tc[d] * float(n) : tc[d];
            if (t->linear && d < int(t->dims))
            {
                x -= 0.5f;
                float fl = floorf(x);
                f[d] = x - fl;
                i0[d] = texelIndex(int(fl), n, t->addressMode[d], normalized);
                i1[d] = texelIndex(int(fl) + 1, n, t->addressMode[d], normalized);
            }
            else
            {
                f[d] = 0.f;
                i0[d] = i1[d] = d < int(t->dims) ? texelIndex(int(floorf(x)), n, t->addressMode[d], normalized) : 0;
            }
        }
        if (!t->linear)
            v = fetch(*t, i0[0], i0[1], i0[2]);
        else
        {
            for (int k = 0; k < 8; ++k)
            {
                float w = 1.f;
                int idx[3];
                for (int d = 0; d < 3; ++d)
                {
                    bool hi = (k >> d) & 1;
                    w *= hi ? f[d] : 1.f - f[d];
                    idx[d] = hi ? i1[d] : i0[d];
                }
                if (w != 0.f)
                    v += w * fetch(*t, idx[0], idx[1], idx[2]);
            }
        }
    }
    result[0] = v.x;
    result[1] = v.y;
    result[2] = v.z;
    result[3] = v.w;
}

//--- launch parameters ----------------------------------------------------

// optixLaunchParams, which device code declares (extern): the host writes
// a launch's parameters here, into the module's data (fake_owl_wgsl tells
// it where). Weak, in case device code defines it itself.
extern "C" __attribute__((weak, aligned(16))) unsigned char optixLaunchParams[1 << 14] = {};
