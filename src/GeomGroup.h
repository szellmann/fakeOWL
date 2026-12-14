// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include <owl/owl_host.h>

#include "Geom.h"
#include "Group.h"

namespace fake
{
    class GeomGroup : public Group
    {
    public:
        GeomGroup(OWLGeomKind kind, std::size_t numGeoms, OWLGeom* geoms);
       ~GeomGroup();

        void buildAccel();
        void refitAccel();

        Accel::SP getAccel();

    private:
        OWLGeomKind kind;

        std::vector<Geom*> geoms;

        Accel::SP bvh;
    };

} // fake
