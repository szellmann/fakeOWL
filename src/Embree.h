// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <vector>

#include <embree4/rtcore.h>

#include "Accel.h"

namespace fake
{
    class Geom;

    namespace embree
    {
        // The Embree device all scenes are created on
        RTCDevice getDevice();

        // Embree backend accel: one Embree scene per group.
        //
        // Supported so far: groups of triangle geometries, and instance
        // groups over those (one level of instancing). User geometry and
        // nested instance groups are reported as errors and stay empty, so
        // rays traced against them miss.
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
            };

            struct Instance
            {
                // The instanced geometry group
                const Reference* child = nullptr;

                unsigned instID = ~0U;

                // 3x4, column-major
                float worldToObjectTransform[12];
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

            Accel::SP* children = nullptr;
            std::vector<unsigned> instIDs;
            std::vector<float> transforms;

            std::vector<Instance> instances;

            RTCScene scene = nullptr;

            std::vector<const Geom*> geoms;

            Reference accessor;

            void release();

            void buildTriangles(RTCDevice device);
            void buildInstances(RTCDevice device);
        };
    } // embree
} // fake
