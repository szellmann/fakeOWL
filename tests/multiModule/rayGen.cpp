// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <owl/owl_device.h>

#include "multiModule.h"

using namespace owl;

// Orthographic, looking down -z at [-1,1]^2
OPTIX_RAYGEN_PROGRAM(rayGen)()
{
    const RayGenData &self = owl::getProgramData<RayGenData>();
    const vec2i pixel = owl::getLaunchIndex();
    const vec2f p = (vec2f(pixel) + vec2f(.5f)) / vec2f(self.fbSize) * 2.f - vec2f(1.f);

    uint32_t hits = 0;
    PerRayData prd = { 0, &hits };
    owl::Ray ray(vec3f(p.x, p.y, 1.f), vec3f(0.f, 0.f, -1.f), 0.f, 1e30f);
    owl::traceRay(self.world, ray, prd);
    self.fb[pixel.y * self.fbSize.x + pixel.x] = prd.value | hits << 8;
}

OPTIX_MISS_PROGRAM(miss)()
{
    owl::getPRD<PerRayData>().value = ValueMiss;
}
