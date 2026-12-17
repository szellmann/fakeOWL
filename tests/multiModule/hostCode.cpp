// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "multiModule.h"

extern "C" char rayGenCode[];
extern "C" char sphereCode[];
extern "C" char trianglesCode[];

using namespace owl;

int main()
{
    const vec2i size(64, 64);
    const vec3f center(-.5f, 0.f, 0.f);
    const float radius = .3f;

    OWLContext context = owlContextCreate(nullptr, 1);
    OWLModule rayGenModule = owlModuleCreate(context, rayGenCode);
    OWLModule sphereModule = owlModuleCreate(context, sphereCode);
    OWLModule trianglesModule = owlModuleCreate(context, trianglesCode);

    // The sphere
    OWLVarDecl sphereVars[] = {
        { "center", OWL_FLOAT3, offsetof(SphereGeom, center) },
        { "radius", OWL_FLOAT, offsetof(SphereGeom, radius) },
        { "world", OWL_GROUP, offsetof(SphereGeom, world) },
        { nullptr },
    };
    OWLGeomType sphereType = owlGeomTypeCreate(context, OWL_GEOM_USER, sizeof(SphereGeom), sphereVars, -1);
    owlGeomTypeSetBoundsProg(sphereType, sphereModule, "sphere");
    owlGeomTypeSetIntersectProg(sphereType, 0, sphereModule, "sphere");
    owlGeomTypeSetClosestHit(sphereType, 0, sphereModule, "sphere");
    OWLGeom sphere = owlGeomCreate(context, sphereType);
    owlGeomSetPrimCount(sphere, 1);
    owlGeomSet3f(sphere, "center", center.x, center.y, center.z);
    owlGeomSet1f(sphere, "radius", radius);

    // A quad behind it, at z = -1
    OWLVarDecl trianglesVars[] = {
        { "vertices", OWL_BUFPTR, offsetof(TrianglesGeom, vertices) },
        { nullptr },
    };
    OWLGeomType trianglesType = owlGeomTypeCreate(context, OWL_GEOM_TRIANGLES, sizeof(TrianglesGeom),
                                                  trianglesVars, -1);
    owlGeomTypeSetClosestHit(trianglesType, 0, trianglesModule, "triangles");
    owlGeomTypeSetAnyHit(trianglesType, 0, trianglesModule, "triangles");
    const vec3f vertices[] = { { -2.f, -2.f, -1.f }, { 2.f, -2.f, -1.f }, { 2.f, 2.f, -1.f }, { -2.f, 2.f, -1.f } };
    const vec3i indices[] = { { 0, 1, 2 }, { 0, 2, 3 } };
    OWLBuffer vertexBuffer = owlDeviceBufferCreate(context, OWL_FLOAT3, 4, vertices);
    OWLBuffer indexBuffer = owlDeviceBufferCreate(context, OWL_INT3, 2, indices);
    OWLGeom triangles = owlGeomCreate(context, trianglesType);
    owlTrianglesSetVertices(triangles, vertexBuffer, 4, sizeof(vec3f), 0);
    owlTrianglesSetIndices(triangles, indexBuffer, 2, sizeof(vec3i), 0);
    owlGeomSetBuffer(triangles, "vertices", vertexBuffer);

    owlBuildPrograms(context);

    OWLGroup sphereGroup = owlUserGeomGroupCreate(context, 1, &sphere);
    owlGroupBuildAccel(sphereGroup);
    OWLGroup trianglesGroup = owlTrianglesGeomGroupCreate(context, 1, &triangles);
    owlGroupBuildAccel(trianglesGroup);
    OWLGroup world = owlInstanceGroupCreate(context, 2);
    owlInstanceGroupSetChild(world, 0, sphereGroup);
    owlInstanceGroupSetChild(world, 1, trianglesGroup);
    owlGroupBuildAccel(world);
    owlGeomSetGroup(sphere, "world", world);

    // Ray generation and miss
    OWLVarDecl rayGenVars[] = {
        { "fb", OWL_BUFPTR, offsetof(RayGenData, fb) },
        { "fbSize", OWL_INT2, offsetof(RayGenData, fbSize) },
        { "world", OWL_GROUP, offsetof(RayGenData, world) },
        { nullptr },
    };
    OWLRayGen rayGen = owlRayGenCreate(context, rayGenModule, "rayGen", sizeof(RayGenData), rayGenVars, -1);
    OWLBuffer fb = owlHostPinnedBufferCreate(context, OWL_INT, size.x * size.y);
    owlRayGenSetBuffer(rayGen, "fb", fb);
    owlRayGenSet2i(rayGen, "fbSize", size.x, size.y);
    owlRayGenSetGroup(rayGen, "world", world);
    OWLMissProg miss = owlMissProgCreate(context, rayGenModule, "miss", 0, nullptr, 0);
    owlMissProgSet(context, 0, miss);

    owlBuildPrograms(context);
    owlBuildPipeline(context);
    owlBuildSBT(context);

    int failed = 0;
    for (int frame = 0; frame < 2; ++frame) // the second one: with what the first one made
    {
        owlRayGenLaunch2D(rayGen, size.x, size.y);
        const uint32_t *pixels = (const uint32_t *)owlBufferGetPointer(fb, 0);
        for (int y = 0; y < size.y; ++y)
        {
            for (int x = 0; x < size.x; ++x)
            {
                const vec2f p = (vec2f(x, y) + vec2f(.5f)) / vec2f(size) * 2.f - vec2f(1.f);
                const float r = std::sqrt((p.x - center.x) * (p.x - center.x) + p.y * p.y);
                if (std::fabs(r - radius) < .05f)
                    continue; // the silhouette
                // value | hits << 8
                uint32_t expected = p.x > 0.f && p.y > 0.f ? ValueMiss : ValueTriangles | 1 << 8;
                if (r < radius)
                    expected = (ValueSphere + ValueTriangles) | 2 << 8;
                const uint32_t value = pixels[y * size.x + x];
                if (value != expected && failed++ < 10)
                    printf("frame %d, pixel (%d,%d): %#x, expected %#x\n", frame, x, y, value, expected);
            }
        }
    }

    owlContextDestroy(context);
    if (failed)
        printf("%d pixels differ\n", failed);
    else
        printf("multi-module launch: OK\n");
    return failed ? 1 : 0;
}
