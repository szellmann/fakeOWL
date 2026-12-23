// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <vector>

#include <visionaray/math/forward.h>
#include <visionaray/math/ray.h>
#include <visionaray/aligned_vector.h>

#include "VisionarayParallel.h" // keep on top!
#include "Visionaray.h" // keep on top!
#include "Context.h"
#include "Trace.h"

namespace visionaray
{
    //--- Instance transforms -----------------------------

    // OWL instance transforms are object-to-world: x_world = A x + t, so
    // rays have to go into object space as x_object = A^-1 (x_world - t).
    // Visionaray's bvh_inst gets this wrong in two ways (upstream as of
    // 51bd1f19): it inverts top_left(transform), which for a mat4x3 is the
    // transposed 3x3 part (A^T), and it subtracts the translation after
    // the 3x3 part instead of before (A^-1 x - t). The transform handed to
    // Visionaray compensates for both. Which of the two apply is found out
    // once at run time by sending a test ray through an instance, so that
    // nothing gets compensated twice once they are fixed upstream.
    struct InstanceTransformQuirks
    {
        bool transposes3x3 = false;
        bool translatesLast = false;
    };

    static const InstanceTransformQuirks& instanceTransformQuirks()
    {
        static const InstanceTransformQuirks quirks = []()
        {
            auto nearlyEqual = [](const vec3& a, const vec3& b)
            {
                return length(a - b) < 1e-4f;
            };

            // Non-symmetric A, non-zero t
            mat3 A(vec3(0.f, 2.f, 0.f), vec3(-1.f, 0.5f, 0.f), vec3(0.f, 0.f, 1.f));
            vec3 t(5.f, 3.f, 1.f);

            // Only the instance's ray transform is used, so the BVH stays empty
            bvh<basic_triangle<3, float>> empty;
            auto inst = empty.inst(mat4x3(A.col0, A.col1, A.col2, t));

            basic_ray<float> r;
            r.ori = vec3(0.f);
            r.dir = vec3(1.f, 2.f, 3.f);
            inst.transform_ray(r);

            InstanceTransformQuirks q;
            q.transposes3x3 = !nearlyEqual(r.dir, inverse(A) * vec3(1.f, 2.f, 3.f));
            mat3 applied = q.transposes3x3 ? inverse(transpose(A)) : inverse(A);
            q.translatesLast = nearlyEqual(r.ori, -t) && !nearlyEqual(r.ori, applied * -t);
            return q;
        }();
        return quirks;
    }

    static mat4x3 toInstanceTransform(const mat4x3& objectToWorld)
    {
        const InstanceTransformQuirks& q = instanceTransformQuirks();

        mat3 a(objectToWorld.col0, objectToWorld.col1, objectToWorld.col2);
        vec3 t = objectToWorld.col3;

        // Visionaray applies inverse(top_left(.)): make that A^-1
        mat3 m = q.transposes3x3 ? transpose(a) : a;

        // A^-1 x - t' == A^-1 (x - t) for t' = A^-1 t
        if (q.translatesLast)
            t = inverse(a) * t;

        return mat4x3(m.col0, m.col1, m.col2, t);
    }

    // Bounds of an object-space box under x_world = A x + t
    static aabb transformBounds(const aabb& box, const mat4x3& objectToWorld)
    {
        mat3 a(objectToWorld.col0, objectToWorld.col1, objectToWorld.col2);

        aabb result;
        result.invalidate();

        if (!box.valid())
            return result;

        for (vec3 v : compute_vertices(box))
        {
            result.insert(a * v + objectToWorld.col3);
        }

        return result;
    }

    //--- Geometry BVHs ----------------------------------

    // Builds a binary BVH and collapses it into a wide one. maxLeafSize -1
    // means Visionaray's default (4): right for triangles, which wide BVHs
    // test 4 or 8 at a time; user geometry needs 1, as every primitive in
    // a leaf costs a call of the user's intersection program.
    template <typename P>
    static GeomBVH<P> buildGeomBVH(binned_sah_builder& builder, aligned_vector<P>& prims, int maxLeafSize = -1)
    {
        bvh<P> binary = builder.build(bvh<P>{}, prims.data(), prims.size(), maxLeafSize, maxLeafSize);

        GeomBVH<P> wide;

        if (binary.num_nodes() > 0 && binary.node(0).get_bounds().valid())
        {
            bvh_collapser collapser;
            collapser.collapse(binary, wide, fake::backendThreadPool());
        }

        return wide;
    }

    //--- Traversable -------------------------------------

    fake::TraversableHandle registerTraversable(const GeomBVH<UserGeomPrimitive>::bvh_ref& ref)
    {
        fake::Traversable traversable;
        traversable.accessor = (const void*)&ref;
        return fake::registerTraversable(traversable);
    }

    fake::TraversableHandle registerTraversable(const GroupBVH::Reference& ref)
    {
        fake::Traversable traversable;
        traversable.accessor = (const void*)&ref;
        return fake::registerTraversable(traversable);
    }


    GroupBVH::GroupBVH()
    {
        traversableHandle = registerTraversable(accessor);
    }

    GroupBVH::GroupBVH(fake::UserGeom** userGeoms, std::size_t numUserGeoms)
    {
        reset(userGeoms, numUserGeoms);

        traversableHandle = registerTraversable(accessor);
    }

    GroupBVH::GroupBVH(fake::TrianglesGeom** triGeoms, std::size_t numTrianglesGeoms)
    {
        reset(triGeoms, numTrianglesGeoms);

        traversableHandle = registerTraversable(accessor);
    }

    GroupBVH::GroupBVH(fake::Accel::SP* groupBVHs, unsigned* instIDs, float* transforms, std::size_t numGroupBVHs)
    {
        reset(groupBVHs, instIDs, transforms, numGroupBVHs);

        traversableHandle = registerTraversable(accessor);
    }

    GroupBVH::~GroupBVH()
    {
    }

    void GroupBVH::reset(fake::UserGeom** userGeoms, std::size_t numUserGeoms)
    {
        asUserGeomGroup.data.reset(new GeomBVH<UserGeomPrimitive>);

        asUserGeomGroup.accessor = asUserGeomGroup.data->ref();

        asUserGeomGroup.userGeoms = userGeoms;

        asUserGeomGroup.numUserGeoms = numUserGeoms;
    }

    void GroupBVH::reset(fake::TrianglesGeom** triGeoms, std::size_t numTrianglesGeoms)
    {
        asTrianglesGeomGroup.data.reset(new GeomBVH<TrianglePrimitive>);

        asTrianglesGeomGroup.accessor = asTrianglesGeomGroup.data->ref();

        asTrianglesGeomGroup.trianglesGeoms = triGeoms;

        asTrianglesGeomGroup.numTrianglesGeoms = numTrianglesGeoms;
    }

    void GroupBVH::reset(fake::Accel::SP* groupBVHs, unsigned* instIDs, float* transforms, std::size_t numGroupBVHs)
    {
        asInstanceGroup.bottomLevelBVHs = groupBVHs;
        asInstanceGroup.numBottomLevelBVHs = numGroupBVHs;
        asInstanceGroup.data.reset(new bvh<Reference::Instance>);

        asInstanceGroup.instIDs.resize(numGroupBVHs);
        if (instIDs == nullptr)
        {
            for (std::size_t i = 0; i < numGroupBVHs; ++i)
            {
                asInstanceGroup.instIDs[i] = unsigned(i);
            }
        }
        else
            std::copy(instIDs, instIDs + numGroupBVHs, asInstanceGroup.instIDs.data());

        asInstanceGroup.transforms.resize(numGroupBVHs);
        if (transforms == nullptr)
        {
            for (std::size_t i = 0; i < numGroupBVHs; ++i)
            {
                asInstanceGroup.transforms[i] = { mat3f::identity(), vec3f(0.f) };
            }
        }
        else
            std::copy((mat4x3*)transforms, (mat4x3*)transforms + numGroupBVHs, asInstanceGroup.transforms.data());

        asInstanceGroup.accessor = asInstanceGroup.data->ref();
    }

    void GroupBVH::build()
    {
        if (asUserGeomGroup.data != nullptr) // User Geom BVH
        {
            std::size_t primCount = 0;

            for (std::size_t i = 0; i < asUserGeomGroup.numUserGeoms; ++i)
            {
                fake::UserGeom* userGeom = asUserGeomGroup.userGeoms[i];
                primCount += userGeom->getPrimCount();
            }

            aligned_vector<UserGeomPrimitive> prims(primCount);

            std::size_t primIndex = 0;
            for (std::size_t i = 0; i < asUserGeomGroup.numUserGeoms; ++i)
            {
                fake::UserGeom* userGeom = asUserGeomGroup.userGeoms[i];

                for (std::size_t j = 0; j < userGeom->getPrimCount(); ++j)
                {
                    prims[primIndex].userGeom = userGeom;
                    // Might be duplicate primIDs, but that's ok
                    prims[primIndex].prim_id = (unsigned)j;
                    prims[primIndex].geom_id = (unsigned)i;

                    ++primIndex;
                }
            }

            binned_sah_builder builder;
            // TODO: Support spatial splits / SBVH!
            builder.enable_spatial_splits(false);

            std::cout << "Building BVH...\n";
            *asUserGeomGroup.data = buildGeomBVH(builder, prims, 1);
            std::cout << "Done!\n";

            asUserGeomGroup.accessor = asUserGeomGroup.data->ref();
        }
        else if (asTrianglesGeomGroup.data != nullptr) // Triangles Geom BVH
        {
            std::size_t primCount = 0;

            for (std::size_t i = 0; i < asTrianglesGeomGroup.numTrianglesGeoms; ++i)
            {
                fake::TrianglesGeom* triGeom = asTrianglesGeomGroup.trianglesGeoms[i];
                primCount += triGeom->getIndexCount();
            }

            aligned_vector<TrianglePrimitive> prims(primCount);

            asTrianglesGeomGroup.normals.resize(primCount);
            asTrianglesGeomGroup.normalsOffsets.resize(asTrianglesGeomGroup.numTrianglesGeoms);

            std::size_t primIndex = 0;
            for (std::size_t i = 0; i < asTrianglesGeomGroup.numTrianglesGeoms; ++i)
            {
                fake::TrianglesGeom* triGeom = asTrianglesGeomGroup.trianglesGeoms[i];

                asTrianglesGeomGroup.normalsOffsets[i] = (unsigned)primIndex;

                for (std::size_t j = 0; j < triGeom->getIndexCount(); ++j)
                {
                    owl::vec3i index = triGeom->getIndex(j);
                    owl::vec3f v1 = triGeom->getVertex(index.x);
                    owl::vec3f v2 = triGeom->getVertex(index.y);
                    owl::vec3f v3 = triGeom->getVertex(index.z);

                    // Might be duplicate primIDs, but that's ok
                    prims[primIndex].prim_id = (unsigned)j;
                    prims[primIndex].geom_id = (unsigned)i;
                    prims[primIndex].v1 = { v1.x, v1.y, v1. z };
                    prims[primIndex].e1 = { v2.x-v1.x, v2.y-v1.y, v2.z-v1.z };
                    prims[primIndex].e2 = { v3.x-v1.x, v3.y-v1.y, v3.z-v1.z };
                    // For the hit kind (front or back face)
                    asTrianglesGeomGroup.normals[primIndex] = cross(prims[primIndex].e1, prims[primIndex].e2);
                    ++primIndex;
                }
            }

            binned_sah_builder builder;
            // TODO: Support spatial splits / SBVH!
            builder.enable_spatial_splits(false);

            //std::cout << "Building BVH...\n";
            *asTrianglesGeomGroup.data = buildGeomBVH(builder, prims);
            auto bounds = asTrianglesGeomGroup.data->node(0).get_bounds();
            //std::cout << "Done!\n";

            asTrianglesGeomGroup.accessor = asTrianglesGeomGroup.data->ref();
        }
        else if (asInstanceGroup.data != nullptr) // Instance BVH
        {
            std::cout << "Building this\n";
            aligned_vector<Reference::Instance> prims(asInstanceGroup.numBottomLevelBVHs);

            for (std::size_t i = 0; i < asInstanceGroup.numBottomLevelBVHs; ++i)
            {
                GroupBVH* child = static_cast<GroupBVH*>(asInstanceGroup.bottomLevelBVHs[i].get());

                // Set instance id
                child->instID = asInstanceGroup.instIDs[i];

                // Compute absolute transforms
                mat3 parent(objectToWorldTransform.col0,
                            objectToWorldTransform.col1,
                            objectToWorldTransform.col2);
                mat4x3 m = asInstanceGroup.transforms[i];
                mat3 o2w3 = parent * mat3(m.col0, m.col1, m.col2);
                vec3 t = parent * m.col3 + objectToWorldTransform.col3;
                mat3 w2o3 = inverse(o2w3);
                mat4x3 o2w = { o2w3, t };
                mat4x3 w2o = { w2o3, -(w2o3 * t) };
                child->objectToWorldTransform = o2w;
                child->worldToObjectTransform = w2o;

                // Create visionaray instance
                prims[i] = child->inst(toInstanceTransform(asInstanceGroup.transforms[i]));
                prims[i].instIndex = unsigned(i);
                prims[i].bounds = transformBounds(child->ref().bounds, asInstanceGroup.transforms[i]);
            }

            binned_sah_builder builder;
            // TODO: Support spatial splits / SBVH!
            builder.enable_spatial_splits(false);

            std::cout << "Building BVH...\n";
            // One instance per leaf: each costs a traversal of its own BVH
            *asInstanceGroup.data = builder.build(bvh<Reference::Instance>{}, prims.data(), prims.size(), 1, 1);
            std::cout << "Done!\n";

            asInstanceGroup.accessor = asInstanceGroup.data->ref();
        }

        // One extra level to determine at runtime which type of BVH this really is
        binned_sah_builder builder;
        Reference reference = ref();
        topLevelBVH = builder.build(bvh<GroupBVH::Reference>{}, &reference, 1);

        accessor = reference;

        fake::Traversable& traversable = fake::getTraversable(traversableHandle);
        traversable.accessor = (const void*)&accessor;
    }

    void GroupBVH::refit()
    {
    }

    GroupBVH::Reference::Instance GroupBVH::inst(const mat4x3f& trans)
    {
        Reference::Instance result;
        result.accessor = topLevelBVH.inst(trans);
        result.instID = instID;
        result.objectToWorldTransform = objectToWorldTransform;
        result.worldToObjectTransform = worldToObjectTransform;
        return result;
    }

    GroupBVH::Reference GroupBVH::ref()
    {
        GroupBVH::Reference reference;

        if (asUserGeomGroup.data != nullptr)
        {
            reference.bounds = asUserGeomGroup.data->node(0).get_bounds();
            reference.asUserGeomGroup.accessor = &asUserGeomGroup.accessor;
            reference.asUserGeomGroup.userGeoms = asUserGeomGroup.userGeoms;
            for (std::size_t i = 0; i < asUserGeomGroup.numUserGeoms; ++i)
                reference.asUserGeomGroup.hasAnyHit |= asUserGeomGroup.userGeoms[i]->hasAnyHitProg();
        }
        if (asTrianglesGeomGroup.data != nullptr)
        {
            reference.bounds = asTrianglesGeomGroup.data->node(0).get_bounds();
            reference.asTrianglesGeomGroup.accessor = &asTrianglesGeomGroup.accessor;
            reference.asTrianglesGeomGroup.trianglesGeoms = asTrianglesGeomGroup.trianglesGeoms;
            for (std::size_t i = 0; i < asTrianglesGeomGroup.numTrianglesGeoms; ++i)
                reference.asTrianglesGeomGroup.hasAnyHit |= asTrianglesGeomGroup.trianglesGeoms[i]->hasAnyHitProg();
            reference.asTrianglesGeomGroup.normals = asTrianglesGeomGroup.normals.data();
            reference.asTrianglesGeomGroup.normalsOffsets = asTrianglesGeomGroup.normalsOffsets.data();
        }
        else if (asInstanceGroup.data != nullptr)
        {
            reference.bounds = asInstanceGroup.data->node(0).get_bounds();
            reference.asInstanceGroup.accessor = &asInstanceGroup.accessor;
        }
        return reference;
    }


} // visionaray


namespace fake
{
    Accel::SP createAccel()
    {
        return std::make_shared<visionaray::GroupBVH>();
    }

} // fake
