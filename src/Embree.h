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
        // Supported so far: groups of triangle geometries. User geometry
        // and instance groups are reported as errors and stay empty, so
        // rays traced against them miss.
        class GroupAccel : public fake::Accel
        {
        public:
            // What traceRay() reads through Traversable::accessor
            struct Reference
            {
                RTCScene scene = nullptr;

                // The OWL geom by Embree geometry ID
                const Geom* const* geoms = nullptr;
            };

            GroupAccel();
           ~GroupAccel();

            void reset(UserGeom** userGeoms, std::size_t numUserGeoms) override;
            void reset(TrianglesGeom** triGeoms, std::size_t numTrianglesGeoms) override;
            void reset(Accel::SP* children, unsigned* instIDs, float* transforms, std::size_t numChildren) override;

            void build() override;
            void refit() override;

        private:
            enum class Kind { Empty, User, Triangles, Instances };

            Kind kind = Kind::Empty;

            TrianglesGeom** trianglesGeoms = nullptr;
            std::size_t numTrianglesGeoms = 0;

            RTCScene scene = nullptr;

            std::vector<const Geom*> geoms;

            Reference accessor;

            void release();
        };
    } // embree
} // fake
