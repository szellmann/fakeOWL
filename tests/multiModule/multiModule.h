// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// A launch whose programs come from three modules: ray generation and miss
// (rayGen.cpp), a user geometry sphere whose closest-hit program traces a
// ray of its own (sphere.cpp), and triangles with closest-hit and any-hit
// programs (triangles.cpp)

#pragma once

#include <owl/owl.h>
#include <owl/common/math/vec.h>

// What a ray returns
enum : uint32_t
{
    ValueMiss = 0x01,
    ValueTriangles = 0x20,
    ValueSphere = 0x10, // plus what its ray returns
};

struct PerRayData
{
    uint32_t value;
};

struct RayGenData
{
    uint32_t *fb;
    owl::vec2i fbSize;
    OptixTraversableHandle world;
};

struct SphereGeom
{
    owl::vec3f center;
    float radius;
    OptixTraversableHandle world;
};

struct TrianglesGeom
{
    owl::vec3f *vertices;
};
