// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// The OptiX device API for device code compiled to IR for a GPU backend
// (FAKE_OWL_DEVICE_IR, see fake_owl_air): implemented with extern "C"
// functions of the backend's runtime, which take and return only scalars
// and pointers, so their IR is the same on every platform. fake_owl_air
// passes the runtime's per-thread state to every fakeOwl* call.

#pragma once

#include <stdint.h>

#include <owl/common/math/LinearSpace.h>
#include <owl/common/math/vec.h>

#include "optix.h"
#include "owl.h"

extern "C"
{
    unsigned fakeOwlLaunchIndex(unsigned dim);
    unsigned fakeOwlLaunchDims(unsigned dim);
    unsigned fakeOwlPrimitiveIndex();
    unsigned fakeOwlInstanceId();
    unsigned fakeOwlInstanceIndex();
    unsigned fakeOwlSbtGASIndex();
    unsigned fakeOwlHitKind();
    unsigned fakeOwlPrimitiveType();
    float fakeOwlTriangleBarycentric(unsigned i);
    float fakeOwlWorldToObject(unsigned i);
    float fakeOwlObjectToWorld(unsigned i);
    float fakeOwlWorldRayOrigin(unsigned dim);
    float fakeOwlWorldRayDirection(unsigned dim);
    float fakeOwlObjectRayOrigin(unsigned dim);
    float fakeOwlObjectRayDirection(unsigned dim);
    float fakeOwlRayTmin();
    float fakeOwlRayTmax();
    unsigned fakeOwlPayload(unsigned i);
    const void* fakeOwlSbtData();
    unsigned fakeOwlReportIntersection(float hitT, unsigned hitKind, unsigned numAttributes,
                                       unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned a4, unsigned a5, unsigned a6, unsigned a7);
    unsigned fakeOwlAttribute(unsigned i);
    void fakeOwlIgnoreIntersection();
    void fakeOwlTerminateRay();
    void fakeOwlTrace(uint64_t traversable,
                      float ox, float oy, float oz, float dx, float dy, float dz,
                      float tmin, float tmax, float time, unsigned visibilityMask,
                      unsigned rayFlags, unsigned sbtOffset, unsigned sbtStride,
                      unsigned missIndex, unsigned* p0, unsigned* p1);
}

inline fake::LaunchIndex optixGetLaunchIndex()
{
    return { fakeOwlLaunchIndex(0), fakeOwlLaunchIndex(1), fakeOwlLaunchIndex(2) };
}

inline fake::LaunchIndex optixGetLaunchDimensions()
{
    return { fakeOwlLaunchDims(0), fakeOwlLaunchDims(1), fakeOwlLaunchDims(2) };
}

inline unsigned optixGetPrimitiveIndex() { return fakeOwlPrimitiveIndex(); }
inline unsigned optixGetInstanceId() { return fakeOwlInstanceId(); }
inline unsigned optixGetInstanceIndex() { return fakeOwlInstanceIndex(); }
inline unsigned optixGetSbtGASIndex() { return fakeOwlSbtGASIndex(); }
inline unsigned optixGetHitKind() { return fakeOwlHitKind(); }
inline OptixPrimitiveType optixGetPrimitiveType() { return OptixPrimitiveType(fakeOwlPrimitiveType()); }
inline bool optixIsFrontFaceHit(unsigned hitKind) { return hitKind == 0xFE; }
inline bool optixIsBackFaceHit(unsigned hitKind) { return hitKind == 0xFF; }

inline owl::vec2f optixGetTriangleBarycentrics()
{
    return { fakeOwlTriangleBarycentric(0), fakeOwlTriangleBarycentric(1) };
}

inline void optixGetWorldToObjectTransformMatrix(float m[12])
{
    for (unsigned i = 0; i < 12; ++i)
        m[i] = fakeOwlWorldToObject(i);
}

inline void optixGetObjectToWorldTransformMatrix(float m[12])
{
    for (unsigned i = 0; i < 12; ++i)
        m[i] = fakeOwlObjectToWorld(i);
}

namespace fake
{
    // 3x4 column-major transform (as optixGetXXXTransformMatrix()) applied
    // to a point (with translation) or a vector (without)
    inline owl::vec3f xfmPoint(const float m[12], owl::vec3f p)
    {
        return { m[0] * p.x + m[3] * p.y + m[6] * p.z + m[9],
                 m[1] * p.x + m[4] * p.y + m[7] * p.z + m[10],
                 m[2] * p.x + m[5] * p.y + m[8] * p.z + m[11] };
    }

    inline owl::vec3f xfmVector(const float m[12], owl::vec3f v)
    {
        return { m[0] * v.x + m[3] * v.y + m[6] * v.z,
                 m[1] * v.x + m[4] * v.y + m[7] * v.z,
                 m[2] * v.x + m[5] * v.y + m[8] * v.z };
    }
}

inline owl::vec3f optixTransformNormalFromObjectToWorldSpace(owl::vec3f normal)
{
    float o2w[12];
    optixGetObjectToWorldTransformMatrix(o2w);
    owl::linear3f l(owl::vec3f(o2w[0], o2w[1], o2w[2]),
                    owl::vec3f(o2w[3], o2w[4], o2w[5]),
                    owl::vec3f(o2w[6], o2w[7], o2w[8]));
    return owl::xfmNormal(l, normal);
}

inline owl::vec3f optixTransformPointFromObjectToWorldSpace(owl::vec3f point)
{
    float m[12];
    optixGetObjectToWorldTransformMatrix(m);
    return fake::xfmPoint(m, point);
}

inline owl::vec3f optixTransformPointFromWorldToObjectSpace(owl::vec3f point)
{
    float m[12];
    optixGetWorldToObjectTransformMatrix(m);
    return fake::xfmPoint(m, point);
}

inline owl::vec3f optixTransformVectorFromObjectToWorldSpace(owl::vec3f vec)
{
    float m[12];
    optixGetObjectToWorldTransformMatrix(m);
    return fake::xfmVector(m, vec);
}

inline owl::vec3f optixTransformVectorFromWorldToObjectSpace(owl::vec3f vec)
{
    float m[12];
    optixGetWorldToObjectTransformMatrix(m);
    return fake::xfmVector(m, vec);
}

inline owl::vec3f optixGetWorldRayOrigin()
{
    return { fakeOwlWorldRayOrigin(0), fakeOwlWorldRayOrigin(1), fakeOwlWorldRayOrigin(2) };
}

inline owl::vec3f optixGetWorldRayDirection()
{
    return { fakeOwlWorldRayDirection(0), fakeOwlWorldRayDirection(1), fakeOwlWorldRayDirection(2) };
}

inline owl::vec3f optixGetObjectRayOrigin()
{
    return { fakeOwlObjectRayOrigin(0), fakeOwlObjectRayOrigin(1), fakeOwlObjectRayOrigin(2) };
}

inline owl::vec3f optixGetObjectRayDirection()
{
    return { fakeOwlObjectRayDirection(0), fakeOwlObjectRayDirection(1), fakeOwlObjectRayDirection(2) };
}

inline float optixGetRayTmin() { return fakeOwlRayTmin(); }
inline float optixGetRayTmax() { return fakeOwlRayTmax(); }
inline unsigned optixGetPayload_0() { return fakeOwlPayload(0); }
inline unsigned optixGetPayload_1() { return fakeOwlPayload(1); }
inline const void* optixGetSbtDataPointer() { return fakeOwlSbtData(); }

inline bool optixReportIntersection(float hitT, unsigned hitKind)
{
    return fakeOwlReportIntersection(hitT, hitKind, 0, 0, 0, 0, 0, 0, 0, 0, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0)
{
    return fakeOwlReportIntersection(hitT, hitKind, 1, a0, 0, 0, 0, 0, 0, 0, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0, unsigned a1)
{
    return fakeOwlReportIntersection(hitT, hitKind, 2, a0, a1, 0, 0, 0, 0, 0, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0, unsigned a1,
                                    unsigned a2)
{
    return fakeOwlReportIntersection(hitT, hitKind, 3, a0, a1, a2, 0, 0, 0, 0, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3)
{
    return fakeOwlReportIntersection(hitT, hitKind, 4, a0, a1, a2, a3, 0, 0, 0, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned a4)
{
    return fakeOwlReportIntersection(hitT, hitKind, 5, a0, a1, a2, a3, a4, 0, 0, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned a4, unsigned a5)
{
    return fakeOwlReportIntersection(hitT, hitKind, 6, a0, a1, a2, a3, a4, a5, 0, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned a4, unsigned a5,
                                    unsigned a6)
{
    return fakeOwlReportIntersection(hitT, hitKind, 7, a0, a1, a2, a3, a4, a5, a6, 0) != 0;
}

inline bool optixReportIntersection(float hitT, unsigned hitKind, unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned a4, unsigned a5,
                                    unsigned a6, unsigned a7)
{
    return fakeOwlReportIntersection(hitT, hitKind, 8, a0, a1, a2, a3, a4, a5, a6, a7) != 0;
}

inline unsigned optixGetAttribute_0() { return fakeOwlAttribute(0); }
inline unsigned optixGetAttribute_1() { return fakeOwlAttribute(1); }
inline unsigned optixGetAttribute_2() { return fakeOwlAttribute(2); }
inline unsigned optixGetAttribute_3() { return fakeOwlAttribute(3); }
inline unsigned optixGetAttribute_4() { return fakeOwlAttribute(4); }
inline unsigned optixGetAttribute_5() { return fakeOwlAttribute(5); }
inline unsigned optixGetAttribute_6() { return fakeOwlAttribute(6); }
inline unsigned optixGetAttribute_7() { return fakeOwlAttribute(7); }

inline void optixIgnoreIntersection() { fakeOwlIgnoreIntersection(); }
inline void optixTerminateRay() { fakeOwlTerminateRay(); }

inline void optixTrace(OptixTraversableHandle handle, float3 rayOrigin, float3 rayDirection,
                       float tmin, float tmax, float rayTime,
                       OptixVisibilityMask visibilityMask, unsigned int rayFlags,
                       unsigned int SBToffset, unsigned int SBTstride, unsigned int missSBTIndex,
                       unsigned int& p0, unsigned int& p1)
{
    // (the backends take the index; that of no traversable is out of range)
    fakeOwlTrace(uint64_t(handle) - 1, rayOrigin.x, rayOrigin.y, rayOrigin.z,
                 rayDirection.x, rayDirection.y, rayDirection.z, tmin, tmax, rayTime,
                 visibilityMask, rayFlags, SBToffset, SBTstride, missSBTIndex, &p0, &p1);
}
