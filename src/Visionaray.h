// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>

#include <visionaray/math/aabb.h>
#include <visionaray/math/forward.h>
#include <visionaray/math/io.h>
#include <visionaray/math/matrix.h>
#include <visionaray/math/intersect.h>
#include <visionaray/math/primitive.h>
#include <visionaray/math/ray.h>
#include <visionaray/bvh.h>
#include <visionaray/traverse.h>

#include <owl/common/math/box.h>
#include <owl/owl_host.h>

#include <fake/owl.h>

#include "Accel.h"
#include "Bounds.h"
#include "Geom.h"
#include "Group.h"
#include "Intersect.h"
#include "Logging.h"
#include "ProgramCalls.h"
#include "Trace.h"
#include "VarDecl.h"

namespace visionaray
{
    // BVHs over geometry (triangles, user geometry) are built as binary
    // BVHs and then collapsed into wide ones, as set by
    // FAKE_OWL_VISIONARAY_BVH_WIDTH (CMake: 8 with AVX2, else 4)
#ifndef FAKE_OWL_VISIONARAY_BVH_WIDTH
#define FAKE_OWL_VISIONARAY_BVH_WIDTH 4
#endif

#if FAKE_OWL_VISIONARAY_BVH_WIDTH == 8
    template <typename P>
    using GeomBVH = bvh8<P>;
#elif FAKE_OWL_VISIONARAY_BVH_WIDTH == 4
    template <typename P>
    using GeomBVH = bvh4<P>;
#else
#error "FAKE_OWL_VISIONARAY_BVH_WIDTH must be 4 or 8"
#endif

    // Ray and hit record types used by the Visionaray backend

    //--- Ray with payload --------------------------------

    struct Payload
    {
        // Registers for the "real" payload
        unsigned* p0;
        unsigned* p1;

        unsigned rayType;

        unsigned instID;
        unsigned instIndex;

        OptixVisibilityMask visibilityMask;
        unsigned rayFlags;

        float tmax;

        // Set when optixTerminateRay() or OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT
        // ended the traversal: the hit accepted last is the result
        bool terminated;

        visionaray::mat4x3 objectToWorldTransform;
        visionaray::mat4x3 worldToObjectTransform;

        visionaray::vec3 worldRayOrigin;
        visionaray::vec3 worldRayDirection;
    };

    struct Ray : visionaray::basic_ray<float>
    {
        Payload* payload;
    };

    struct HitRecord : visionaray::hit_record<Ray, visionaray::primitive<unsigned>>
    {
        unsigned instID = ~0U;
        unsigned instIndex = 0;

        visionaray::mat4x3 objectToWorldTransform;
        visionaray::mat4x3 worldToObjectTransform;

        visionaray::vec3 objectRayOrigin;
        visionaray::vec3 objectRayDirection;

        unsigned hitKind = 0U;

        const fake::Geom* geom = nullptr;
        OWLGeomKind kind;
    };

    template <typename Cond>
    inline void update_if(HitRecord& dst, const HitRecord& src, const Cond& cond)
    {
        using Base = hit_record<Ray, primitive<unsigned>>;

        update_if((Base&)dst, (const Base&)src, cond);
        if (cond)
        {
            if (src.geom != nullptr)
            {
                dst.geom = src.geom;
                dst.kind = src.kind;
            }

            if (src.instID != ~0U)
            {
                dst.instID = src.instID;
                dst.instIndex = src.instIndex;
            }

            dst.objectRayOrigin = src.objectRayOrigin;
            dst.objectRayDirection = src.objectRayDirection;

            dst.objectToWorldTransform = src.objectToWorldTransform;
            dst.worldToObjectTransform = src.worldToObjectTransform;

            dst.hitKind = src.hitKind;
        }
    }


    //--- UserGeomPrimitive -------------------------------

    struct UserGeomPrimitive : primitive<unsigned>
    {
        // User geometry this primitive belongs to
        const fake::UserGeom* userGeom;
    };

    inline aabb get_bounds(UserGeomPrimitive prim)
    {
        fake::Bounds* boundsProg = prim.userGeom->getBoundsProg();
        if (boundsProg == nullptr)
        {
            FAKE_LOG(fake::logging::Level::Error) << "No bounds prog assigned!";
            return {};
        }

        fake::VarDecl* vars = (fake::VarDecl*)prim.userGeom; // slicing
        owl::box3f primBounds;
        boundsProg->call(vars->dataPtr, primBounds, (int)prim.prim_id);

        return {{ primBounds.lower.x,  primBounds.lower.y, primBounds.lower.z },
                { primBounds.upper.x,  primBounds.upper.y, primBounds.upper.z }};
    }

    inline void split_primitive(aabb& L, aabb& R, float plane, int axis, UserGeomPrimitive const& prim)
    {
        VSNRAY_UNUSED(L);
        VSNRAY_UNUSED(R);
        VSNRAY_UNUSED(plane);
        VSNRAY_UNUSED(axis);
        VSNRAY_UNUSED(prim);
    
        // TODO: implement this to support SBVHs
    }

    static __forceinline__ HitRecord intersect(Ray r, const UserGeomPrimitive& prim)
    {
        fake::Intersect* intersectProg = prim.userGeom->getIntersectProg(r.payload->rayType);

        fake::ProgramCallArgs args;
        args.primID = prim.prim_id;
        args.instID = r.payload->instID;
        args.instIndex = r.payload->instIndex;
        args.sbtGASIndex = prim.geom_id;
        args.objectToWorldTransform = r.payload->objectToWorldTransform.data();
        args.worldToObjectTransform = r.payload->worldToObjectTransform.data();
        args.worldRayOrigin = fake::toVec3f(r.payload->worldRayOrigin);
        args.worldRayDirection = fake::toVec3f(r.payload->worldRayDirection);
        args.objectRayOrigin = fake::toVec3f(r.ori);
        args.objectRayDirection = fake::toVec3f(r.dir);
        args.rayTmin = r.tmin;
        args.rayTmax = r.payload->tmax;
        args.p0 = *r.payload->p0;
        args.p1 = *r.payload->p1;

        fake::HitAction action = fake::HitAccept;
        fake::IntersectionResult* res
                = fake::callIntersect(intersectProg, prim.userGeom->dataPtr, args, &action);

        if (action == fake::HitTerminate)
            r.payload->terminated = true;

        HitRecord hr;
        hr.hit = res->wasHit;
        if (hr.hit)
        {
            hr.t = res->hitT;
            hr.prim_id = prim.prim_id;
            hr.geom_id = prim.geom_id;
            hr.geom = prim.userGeom;
            hr.kind = OWL_GEOM_USER;
            hr.objectRayOrigin = r.ori;
            hr.objectRayDirection = r.dir;
            hr.objectToWorldTransform = r.payload->objectToWorldTransform;
            hr.worldToObjectTransform = r.payload->worldToObjectTransform;
        }
        return hr;
    }

    //--- TrianglePrimitive -----------------------------

    // Plain triangles, so that wide BVHs store them packed into SIMD
    // bundles (4 or 8 triangles tested at once). prim_id is the triangle's
    // index in its geometry, geom_id the geometry's index in its group;
    // everything else about a hit is looked up after traversal.
    typedef basic_triangle<3, float> TrianglePrimitive;

    // Masks out hits on culled faces (OPTIX_RAY_FLAG_CULL_xxx_FACING_TRIANGLES);
    // works on single and packed triangles. Only used when one of the
    // culling flags is set.
    struct CullingIntersector : basic_intersector<CullingIntersector>
    {
        bool cullBack = false;
        bool cullFront = false;

        // Boxes etc. (binary BVH traversal)
        using basic_intersector<CullingIntersector>::operator();

        template <typename R, typename F, typename I>
        VSNRAY_FUNC auto operator()(const R& r, const basic_triangle<3, F, I>& tri)
            -> decltype(visionaray::intersect(r, tri))
        {

            auto hr = intersect(r, tri);

            vector<3, F> dir(F(r.dir.x), F(r.dir.y), F(r.dir.z));
            F ndotv = dot(cross(tri.e1, tri.e2), -dir);

            if (cullBack)
                hr.hit = hr.hit && !(ndotv < F(0.f));
            if (cullFront)
                hr.hit = hr.hit && !(ndotv >= F(0.f));

            return hr;
        }
    };

    //--- HitIntersector ----------------------------------

    // Wraps the primitive intersection of a geometry BVH traversal:
    // accepts a hit only if it is closer than the closest hit so far, of
    // all levels (the traversal passes each primitive the ray as it came
    // in), and keeps that up to date in the payload. With AnyHit, it also
    // runs the any-hit program on each candidate hit, and implements
    // terminating the traversal.
    template <typename Base, bool AnyHit>
    struct HitIntersector : basic_intersector<HitIntersector<Base, AnyHit>>
    {
        Base base;

        // Indexed by geom_id
        const fake::Geom* const* geoms = nullptr;

        // Triangles only, see GroupBVH::Reference
        const vec3* normals = nullptr;
        const unsigned* normalsOffsets = nullptr;

        // Boxes etc. (binary BVH traversal)
        using basic_intersector<HitIntersector<Base, AnyHit>>::operator();

        VSNRAY_FUNC auto operator()(const Ray& r, const TrianglePrimitive& tri)
        {
            decltype(base(r, tri)) hr;
            if (r.payload->terminated)
                return hr;

            hr = base(r, tri);
            if (hr.hit)
            {
                unsigned hitKind = 0;
                if constexpr (AnyHit)
                {
                    vec3 n = normals[normalsOffsets[hr.geom_id] + hr.prim_id];
                    hitKind = dot(n, -r.dir) >= 0.f ? 0xFE : 0xFF;
                }
                hr.hit = accept(r, hr, hitKind);
            }
            return hr;
        }

        // Triangles packed into SIMD bundles (wide BVHs). Without any-hit,
        // the bundle's hits go to the traversal as they are, which picks
        // the closest. With any-hit, each hit is accepted on its own,
        // closest first
        template <typename F, typename I,
                  typename = std::enable_if_t<simd::is_simd_vector<F>::value>>
        VSNRAY_FUNC auto operator()(const Ray& r, const basic_triangle<3, F, I>& tri)
        {
            auto hr = base(r, tri);

            if constexpr (AnyHit)
            {
                constexpr int W = simd::num_elements<F>::value;

                // t of the lanes still to be accepted, infinity for others
                // (not FLT_MAX, which is less than an infinite tmax)
                simd::aligned_array_t<F> t;
                store(t, select(hr.hit, hr.t, F(INFINITY)));

                alignas(64) float keep[W] = {};
                while (!r.payload->terminated)
                {
                    int i = 0;
                    for (int j = 1; j < W; ++j)
                        if (t[j] < t[i])
                            i = j;
                    if (!(t[i] < r.payload->tmax))
                        break;

                    hit_record<Ray, primitive<unsigned>> hri;
                    hri.t = t[i];
                    hri.prim_id = simd::get(hr.prim_id, i);
                    hri.geom_id = simd::get(hr.geom_id, i);
                    hri.u = simd::get(hr.u, i);
                    hri.v = simd::get(hr.v, i);
                    t[i] = INFINITY;

                    vec3 n = normals[normalsOffsets[hri.geom_id] + hri.prim_id];
                    unsigned hitKind = dot(n, -r.dir) >= 0.f ? 0xFE : 0xFF;
                    if (accept(r, hri, hitKind))
                        keep[i] = 1.f;
                }
                hr.hit = hr.hit & (F(keep) > F(0.f));
            }
            return hr;
        }

        VSNRAY_FUNC HitRecord operator()(const Ray& r, const UserGeomPrimitive& prim)
        {
            if (r.payload->terminated)
                return {};

            HitRecord hr = base(r, prim);
            if (hr.hit)
                hr.hit = accept(r, hr, 0U);
            return hr;
        }

    private:
        template <typename HR>
        VSNRAY_FUNC bool accept(const Ray& r, const HR& hr, unsigned hitKind)
        {
            Payload* pl = r.payload;

            // (primitives behind the ray's origin share leaves with those in
            // front of it)
            if (!(hr.t >= r.tmin && hr.t < pl->tmax))
                return false;

            if constexpr (AnyHit)
            {
                const fake::Geom* geom = geoms[hr.geom_id];
                fake::AnyHit* ahProg = geom->getAnyHitProg(pl->rayType);
                if (ahProg != nullptr)
                {
                    fake::ProgramCallArgs args;
                    args.primID = hr.prim_id;
                    args.instID = pl->instID;
                    args.instIndex = pl->instIndex;
                    args.sbtGASIndex = hr.geom_id;
                    args.triangleBarycentricU = hr.u;
                    args.triangleBarycentricV = hr.v;
                    args.hitKind = hitKind;
                    args.objectToWorldTransform = pl->objectToWorldTransform.data();
                    args.worldToObjectTransform = pl->worldToObjectTransform.data();
                    args.worldRayOrigin = fake::toVec3f(pl->worldRayOrigin);
                    args.worldRayDirection = fake::toVec3f(pl->worldRayDirection);
                    args.objectRayOrigin = fake::toVec3f(r.ori);
                    args.objectRayDirection = fake::toVec3f(r.dir);
                    args.rayTmin = r.tmin;
                    args.rayTmax = hr.t;
                    args.p0 = *pl->p0;
                    args.p1 = *pl->p1;

                    fake::HitAction action = fake::callAnyHit(ahProg, geom->dataPtr, args);
                    if (action == fake::HitIgnore)
                        return false;
                    if (action == fake::HitTerminate)
                        pl->terminated = true;
                }

                if (pl->rayFlags & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT)
                    pl->terminated = true;
            }

            pl->tmax = hr.t;
            return true;
        }
    };

    //--- GroupBVH ----------------------------------------

    class GroupBVH : public fake::Accel
    {
    public:
        typedef std::shared_ptr<GroupBVH> SP;

        struct Reference : primitive<unsigned>
        {
            struct Instance
            {
                bvh<GroupBVH::Reference>::bvh_inst accessor;

                // World-space bounds; computed by us, as Visionaray's
                // get_bounds() for instances does not know about the
                // transform compensation (see toInstanceTransform())
                aabb bounds;

                unsigned instID;
                unsigned instIndex;

                mat4x3 objectToWorldTransform;
                mat4x3 worldToObjectTransform;
            };

            aabb bounds;

            struct
            {
                GeomBVH<UserGeomPrimitive>::bvh_ref* accessor = nullptr;

                // Indexed by geom_id
                fake::UserGeom* const* userGeoms = nullptr;

                // Whether any geom has an any-hit program
                bool hasAnyHit = false;
            } asUserGeomGroup;

            struct
            {
                GeomBVH<TrianglePrimitive>::bvh_ref* accessor = nullptr;

                // Whether any geom has an any-hit program
                bool hasAnyHit = false;

                // Indexed by geom_id
                fake::TrianglesGeom* const* trianglesGeoms = nullptr;

                // Geometric normals (cross(e1, e2)) of all triangles, and
                // where each geometry's triangles start in that array
                const vec3* normals = nullptr;
                const unsigned* normalsOffsets = nullptr;
            } asTrianglesGeomGroup;

            struct
            {
                bvh<Instance>::bvh_ref* accessor = nullptr;
            } asInstanceGroup;
        };

        typedef Reference Accessor;

    public:
        GroupBVH();
        GroupBVH(fake::UserGeom** userGeoms, std::size_t numUserGeoms);
        GroupBVH(fake::TrianglesGeom** triGeoms, std::size_t numTrianglesGeoms);
        GroupBVH(fake::Accel::SP* groupBVHs, unsigned* instIDs, float* transforms, std::size_t numGroupBVHs);
       ~GroupBVH();

        void reset(fake::UserGeom** userGeoms, std::size_t numUserGeoms) override;
        void reset(fake::TrianglesGeom** triGeoms, std::size_t numTrianglesGeoms) override;
        void reset(fake::Accel::SP* groupBVHs, unsigned* instIDs, float* transforms, std::size_t numGroupBVHs) override;

        void build() override;
        void refit() override;

        Reference::Instance inst(const mat4x3f& trans);

        Reference ref();

    private:
        // The top level BVH, dispatches to child BVHs at run time
        bvh<GroupBVH::Reference> topLevelBVH;

        // An accessor to the BVH
        Accessor accessor;

        // This instances' ID
        unsigned instID = unsigned(-1);

        // The transform to get to the world
        mat4x3 objectToWorldTransform = { mat3::identity(), vec3(0.f) };

        // The transform to get here
        mat4x3 worldToObjectTransform = { mat3::identity(), vec3(0.f) };

        struct
        {
            // The BVH data
            std::shared_ptr<GeomBVH<UserGeomPrimitive>> data = nullptr;

            // An accessor for the BVH data as user geometry
            GeomBVH<UserGeomPrimitive>::bvh_ref accessor;

            // Pointer to the geom data
            fake::UserGeom** userGeoms = nullptr;

            // Number of user geoms
            std::size_t numUserGeoms = 0;
        } asUserGeomGroup;

        struct
        {
            // The BVH data
            std::shared_ptr<GeomBVH<TrianglePrimitive>> data = nullptr;

            // An accessor for the BVH data as user geometry
            GeomBVH<TrianglePrimitive>::bvh_ref accessor;

            // Pointer to the geom data
            fake::TrianglesGeom** trianglesGeoms = nullptr;

            // Number of triangles geoms
            std::size_t numTrianglesGeoms = 0;

            // Geometric normals, and the first normal of each geom
            aligned_vector<vec3> normals;
            std::vector<unsigned> normalsOffsets;
        } asTrianglesGeomGroup;

        struct
        {
            // The BVH data
            std::shared_ptr<bvh<Reference::Instance>> data = nullptr;

            // An instance transform per child group
            std::vector<mat4x3f> transforms;

            // An instance ID per child group
            std::vector<unsigned> instIDs;

            // The blas's this BVH is created over (all GroupBVHs, as they
            // come from the same backend)
            fake::Accel::SP* bottomLevelBVHs = nullptr;

            // The number of blas's
            std::size_t numBottomLevelBVHs = 0;

            // An accessor for the BVH data as user geometry
            bvh<Reference::Instance>::bvh_ref accessor;
        } asInstanceGroup;
    };

    inline aabb get_bounds(const GroupBVH::Reference& bvh)
    {
        return bvh.bounds;
    }

    inline void split_primitive(aabb& L, aabb& R, float plane, int axis, GroupBVH::Reference const& bvh)
    {
        VSNRAY_UNUSED(L);
        VSNRAY_UNUSED(R);
        VSNRAY_UNUSED(plane);
        VSNRAY_UNUSED(axis);
        VSNRAY_UNUSED(bvh);
    
        // TODO: implement this to support SBVHs
    }

    static __forceinline__ HitRecord intersect(Ray r, const GroupBVH::Reference::Instance& bvh);

    // The hit in a (wide) geometry BVH: the first one accepted for rays
    // with OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT (the levels above skip
    // the remaining instances once the ray is terminated), else the
    // closest. Returns IDs, t and barycentrics only, as Visionaray's
    // wide traversal does.
    template <typename BVHRef, typename Intersector>
    static __forceinline__ hit_record<Ray, primitive<unsigned>> traverseGeomBVH(
            const Ray& r, const BVHRef& ref, Intersector& isect)
    {
        if (r.payload->rayFlags & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT)
            return intersect_ray1_bvhN<detail::AnyHit>(r, ref, isect);
        else
            return intersect_ray1_bvhN<detail::ClosestHit>(r, ref, isect);
    }

    // Fills in what the geometry BVH traversal does not return. r is the
    // ray in the geometry's object space, the payload has the instance.
    static __forceinline__ HitRecord makeHitRecord(const Ray& r,
                                                   const hit_record<Ray, primitive<unsigned>>& hr,
                                                   const fake::Geom* geom,
                                                   OWLGeomKind kind)
    {
        HitRecord result;
        result.hit = true;
        result.t = hr.t;
        result.prim_id = hr.prim_id;
        result.geom_id = hr.geom_id;
        result.u = hr.u;
        result.v = hr.v;
        result.geom = geom;
        result.kind = kind;
        result.instID = r.payload->instID;
        result.instIndex = r.payload->instIndex;
        result.objectToWorldTransform = r.payload->objectToWorldTransform;
        result.worldToObjectTransform = r.payload->worldToObjectTransform;
        result.objectRayOrigin = r.ori;
        result.objectRayDirection = r.dir;
        return result;
    }

    // Traverses a geometry BVH with a HitIntersector over the given base
    // intersector, with or without any-hit
    template <typename Base, typename BVHRef, typename Setup>
    static __forceinline__ hit_record<Ray, primitive<unsigned>> traverseGeoms(
            const Ray& r, const BVHRef& ref, bool anyHit, const Setup& setup)
    {
        if (anyHit)
        {
            HitIntersector<Base, true> isect;
            setup(isect);
            return traverseGeomBVH(r, ref, isect);
        }
        else
        {
            HitIntersector<Base, false> isect;
            setup(isect);
            return traverseGeomBVH(r, ref, isect);
        }
    }

    static __forceinline__ HitRecord intersect(Ray r, const GroupBVH::Reference& bvh)
    {
        if (r.payload->terminated)
            return {};

        // Visionaray's traversal of the levels above passes every primitive
        // (here: a group's BVH) the ray as it came in, so start from the
        // closest hit found so far, e.g. in another instance (t is the same
        // in all spaces, instance transforms don't normalize directions)
        r.tmax = min(r.tmax, r.payload->tmax);

        unsigned flags = r.payload->rayFlags;
        bool anyHitEnabled = !(flags & OPTIX_RAY_FLAG_DISABLE_ANYHIT);
        bool terminateOnFirstHit = flags & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;

        if (bvh.asUserGeomGroup.accessor)
        {
            const auto& group = bvh.asUserGeomGroup;
            bool anyHit = (group.hasAnyHit && anyHitEnabled) || terminateOnFirstHit;

            auto hr = traverseGeoms<default_intersector>(r, *group.accessor, anyHit,
                [&](auto& isect) {
                    isect.geoms = (const fake::Geom* const*)group.userGeoms;
                });
            if (!hr.hit)
                return {};

            const fake::UserGeom* geom = group.userGeoms[hr.geom_id];
            return makeHitRecord(r, hr, geom, OWL_GEOM_USER);
        }
        else if (bvh.asTrianglesGeomGroup.accessor)
        {
            const auto& group = bvh.asTrianglesGeomGroup;
            bool anyHit = (group.hasAnyHit && anyHitEnabled) || terminateOnFirstHit;

            auto setup = [&](auto& isect) {
                isect.geoms = (const fake::Geom* const*)group.trianglesGeoms;
                isect.normals = group.normals;
                isect.normalsOffsets = group.normalsOffsets;
            };

            hit_record<Ray, primitive<unsigned>> hr;
            if (flags & (OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES | OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES))
            {
                bool cullBack = flags & OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES;
                bool cullFront = flags & OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES;
                hr = traverseGeoms<CullingIntersector>(r, *group.accessor, anyHit,
                    [&](auto& isect) {
                        setup(isect);
                        isect.base.cullBack = cullBack;
                        isect.base.cullFront = cullFront;
                    });
            }
            else
            {
                hr = traverseGeoms<default_intersector>(r, *group.accessor, anyHit, setup);
            }

            if (!hr.hit)
                return {};

            HitRecord result = makeHitRecord(r, hr, group.trianglesGeoms[hr.geom_id], OWL_GEOM_TRIANGLES);
            vec3 n = group.normals[group.normalsOffsets[hr.geom_id] + hr.prim_id];
            result.hitKind = dot(n, -r.dir) >= 0.f ? 0xFE : 0xFF;
            return result;
        }
        else if (bvh.asInstanceGroup.accessor)
            return closest_hit(r, bvh.asInstanceGroup.accessor, bvh.asInstanceGroup.accessor + 1);

        return {};
    }

    inline aabb get_bounds(const GroupBVH::Reference::Instance& bvh)
    {
        return bvh.bounds;
    }

    inline void split_primitive(aabb& L, aabb& R, float plane, int axis, GroupBVH::Reference::Instance const& bvh)
    {
        VSNRAY_UNUSED(L);
        VSNRAY_UNUSED(R);
        VSNRAY_UNUSED(plane);
        VSNRAY_UNUSED(axis);
        VSNRAY_UNUSED(bvh);
    
        // TODO: implement this to support SBVHs
    }

    static __forceinline__ HitRecord intersect(Ray r, const GroupBVH::Reference::Instance& bvh)
    {
        unsigned prevInstID = r.payload->instID;
        unsigned prevInstIndex = r.payload->instIndex;
        mat4x3 prevO2w = r.payload->objectToWorldTransform;
        mat4x3 prevW2o = r.payload->worldToObjectTransform;

        r.payload->instID = bvh.instID;
        r.payload->instIndex = bvh.instIndex;
        r.payload->objectToWorldTransform = bvh.objectToWorldTransform;
        r.payload->worldToObjectTransform = bvh.worldToObjectTransform;

        HitRecord hr = closest_hit(r, &bvh.accessor, &bvh.accessor + 1);

        r.payload->instID = prevInstID;
        r.payload->instIndex = prevInstIndex;
        r.payload->objectToWorldTransform = prevO2w;
        r.payload->worldToObjectTransform = prevW2o;

        return hr;
    }

} // fake
