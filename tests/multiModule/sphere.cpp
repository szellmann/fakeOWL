// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include <owl/owl_device.h>

#include "multiModule.h"

using namespace owl;

OPTIX_BOUNDS_PROGRAM(sphere)(const void *geomData, box3f &bounds, const int primID)
{
    const SphereGeom &self = *(const SphereGeom *)geomData;
    bounds = box3f().extend(self.center - self.radius).extend(self.center + self.radius);
}

OPTIX_INTERSECT_PROGRAM(sphere)()
{
    const SphereGeom &self = owl::getProgramData<SphereGeom>();
    const vec3f org = optixGetObjectRayOrigin();
    const vec3f dir = optixGetObjectRayDirection();
    const vec3f oc = org - self.center;
    const float a = dot(dir, dir);
    const float b = dot(oc, dir);
    const float c = dot(oc, oc) - self.radius * self.radius;
    const float d = b * b - a * c;
    if (d < 0.f)
        return;
    const float t = (-b - sqrtf(d)) / a;
    if (t > optixGetRayTmin() && t < optixGetRayTmax())
        optixReportIntersection(t, 0);
}

// Traces on, through the sphere: what that ray returns is added
OPTIX_CLOSEST_HIT_PROGRAM(sphere)()
{
    const SphereGeom &self = owl::getProgramData<SphereGeom>();
    const vec3f org = optixGetWorldRayOrigin();
    const vec3f dir = optixGetWorldRayDirection();
    const vec3f hit = org + optixGetRayTmax() * dir;

    PerRayData &prd = owl::getPRD<PerRayData>();
    ++*prd.hits;
    PerRayData behind = { 0, prd.hits };
    owl::Ray ray(hit, dir, 2.f * self.radius + 1e-3f, 1e30f);
    owl::traceRay(self.world, ray, behind);
    prd.value = ValueSphere + behind.value;
}
