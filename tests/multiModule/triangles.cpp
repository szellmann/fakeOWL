// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <owl/owl_device.h>

#include "multiModule.h"

using namespace owl;

OPTIX_CLOSEST_HIT_PROGRAM(triangles)()
{
    PerRayData &prd = owl::getPRD<PerRayData>();
    prd.value = ValueTriangles;
    ++*prd.hits;
}

// Cuts away the quadrant x > 0, y > 0
OPTIX_ANY_HIT_PROGRAM(triangles)()
{
    const vec3f org = optixGetWorldRayOrigin();
    const vec3f dir = optixGetWorldRayDirection();
    const vec3f hit = org + optixGetRayTmax() * dir;
    if (hit.x > 0.f && hit.y > 0.f)
        optixIgnoreIntersection();
}
