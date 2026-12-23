// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <vector>

#include <embree4/rtcore.h>

#include "Accel.h"
#include "Trace.h"

#ifdef RTC_NAMESPACE_USE
RTC_NAMESPACE_USE // (Embree built with EMBREE_API_NAMESPACE)
#endif

namespace fake
{
    class Geom;

    namespace embree
    {
        // The Embree device all scenes are created on
        RTCDevice getDevice();

        // Embree backend accel: one Embree scene per group.
        //
        // Supported: groups of triangle or user geometries, and instance
        // groups over those (one level of instancing). Nested instance
        // groups are reported as errors and skipped.
        class GroupAccel : public fake::Accel
        {
        public:
            struct Instance;

            // What traceRay() reads through Traversable::accessor
            struct Reference
            {
                RTCScene scene = nullptr;

                // Geometry groups: the OWL geom by Embree geometry ID
                const Geom* const* geoms = nullptr;

                // Instance groups: the instance by Embree geometry ID
                const Instance* instances = nullptr;

                // Geometry groups: whether the geoms are user geometry
                bool userGeometry = false;

                // Whether any geom (of an instance) has an any-hit program
                bool hasAnyHit = false;
            };

            struct Instance
            {
                // The instanced geometry group
                const Reference* child = nullptr;

                unsigned instID = ~0U;

                // 3x4, column-major
                float objectToWorldTransform[12];
                float worldToObjectTransform[12];
            };

            // What the user geometry callbacks get per Embree geometry
            struct UserGeomData
            {
                const UserGeom* geom = nullptr;
                std::vector<RTCBounds> bounds; // per primitive
            };

            GroupAccel();
           ~GroupAccel();

            void reset(UserGeom** userGeoms, std::size_t numUserGeoms) override;
            void reset(TrianglesGeom** triGeoms, std::size_t numTrianglesGeoms) override;
            void reset(Accel::SP* children, unsigned* instIDs, float* transforms, std::size_t numChildren) override;

            void build() override;
            void refit() override;

            // What traceRay() reads; stays at the same address
            const Reference* reference() const { return &accessor; }

            bool isGeometryGroup() const { return kind == Kind::User || kind == Kind::Triangles; }

        private:
            enum class Kind { Empty, User, Triangles, Instances };

            Kind kind = Kind::Empty;

            TrianglesGeom** trianglesGeoms = nullptr;
            std::size_t numTrianglesGeoms = 0;

            UserGeom** userGeoms = nullptr;
            std::size_t numUserGeoms = 0;

            std::vector<UserGeomData> userGeomData;

            Accel::SP* children = nullptr;
            std::vector<unsigned> instIDs;
            std::vector<float> transforms;

            std::vector<Instance> instances;

            RTCScene scene = nullptr;

            std::vector<const Geom*> geoms;

            Reference accessor;

            void release();

            void buildTriangles(RTCDevice device);
            void buildUserGeoms(RTCDevice device);
            void buildInstances(RTCDevice device);
        };

        // Ray query context handed to Embree callbacks
        struct QueryContext
        {
            RTCRayQueryContext context; // must be first

            const TraceRay* ray = nullptr;

            // The accel traced against, to map Embree instance IDs
            const GroupAccel::Reference* accel = nullptr;

            // Whether to run any-hit programs on candidate hits
            bool anyHit = false;

            // Set when optixTerminateRay() or OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT
            // ended the traversal: the hit accepted last is the result, all
            // candidates found after it are rejected
            bool terminated = false;
        };
    } // embree
} // fake
