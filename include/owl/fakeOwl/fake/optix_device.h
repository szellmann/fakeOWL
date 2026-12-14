// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string.h>
#include <stdexcept>

#include <owl/common/math/LinearSpace.h>
#include <owl/common/math/vec.h>

#include "optix.h"
#include "owl.h"

namespace fake
{
    // The state of the program that is currently running on this thread
    inline ProgramState& currentProgramState()
    {
        ThreadState& ts = threadState();
        return ts.programStates[ts.stackPtr];
    }
}


inline owl::vec2i optixGetLaunchIndex()
{
    return { fake::threadState().launchIndex[0], fake::threadState().launchIndex[1] };
}

inline owl::vec2i optixGetLaunchDimensions()
{
    return { fake::threadState().launchDims[0], fake::threadState().launchDims[1] };
}

inline unsigned optixGetPrimitiveIndex()
{
    return fake::currentProgramState().primID;
}

/* Returns the user-supplied instID */
inline unsigned optixGetInstanceId()
{
    return fake::currentProgramState().instID;
}

inline unsigned optixGetHitKind()
{
    return fake::currentProgramState().hitKind;
}

inline OptixPrimitiveType optixGetPrimitiveType()
{
    throw std::runtime_error("Not implemented yet");
}

inline bool optixIsFrontFaceHit(unsigned hitKind)
{
    return hitKind == 0xFE;
}

inline bool optixIsBackFaceHit(unsigned hitKind)
{
    return hitKind == 0xFF;
}

inline owl::vec2f optixGetTriangleBarycentrics()
{
    return {
        fake::currentProgramState().triangleBarycentricU,
        fake::currentProgramState().triangleBarycentricV
    };
}

inline void optixGetWorldToObjectTransformMatrix(float m[12])
{
    memcpy(m, fake::currentProgramState().worldToObjectTransform,
           sizeof(float) * 12);
}

inline void optixGetObjectToWorldTransformMatrix(float m[12])
{
    memcpy(m, fake::currentProgramState().objectToWorldTransform,
           sizeof(float) * 12);
}

inline owl::vec3f optixTransformNormalFromObjectToWorldSpace(owl::vec3f normal)
{
    float* o2w
      = fake::currentProgramState().objectToWorldTransform;
        owl::vec3f col1(o2w[0], o2w[1], o2w[2]);
        owl::vec3f col2(o2w[3], o2w[4], o2w[5]);
        owl::vec3f col3(o2w[6], o2w[7], o2w[8]);
        owl::linear3f l(col1, col2, col3);
    return owl::xfmNormal(l, normal);
}

inline owl::vec3f optixGetWorldRayOrigin()
{
    return {
        fake::currentProgramState().worldRayOrigin[0],
        fake::currentProgramState().worldRayOrigin[1],
        fake::currentProgramState().worldRayOrigin[2]
    };
}

inline owl::vec3f optixGetWorldRayDirection()
{
    return {
        fake::currentProgramState().worldRayDirection[0],
        fake::currentProgramState().worldRayDirection[1],
        fake::currentProgramState().worldRayDirection[2]
    };
}

inline owl::vec3f optixGetObjectRayOrigin()
{
    return {
        fake::currentProgramState().objectRayOrigin[0],
        fake::currentProgramState().objectRayOrigin[1],
        fake::currentProgramState().objectRayOrigin[2]
    };
}

inline owl::vec3f optixGetObjectRayDirection()
{
    return {
        fake::currentProgramState().objectRayDirection[0],
        fake::currentProgramState().objectRayDirection[1],
        fake::currentProgramState().objectRayDirection[2]
    };
}

inline float optixGetRayTmin()
{
    return fake::currentProgramState().rayTmin;
}

inline float optixGetRayTmax()
{
    return fake::currentProgramState().rayTmax;
}

inline unsigned optixGetPayload_0()
{
    return fake::currentProgramState().p0;
}

inline unsigned optixGetPayload_1()
{
    return fake::currentProgramState().p1;
}

inline const void* optixGetSbtDataPointer()
{
    return fake::currentProgramState().sbtPointer;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0,
                                          unsigned a1)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
        fake::threadState().intersectionResult.a1 = a1;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0,
                                          unsigned a1,
                                          unsigned a2)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
        fake::threadState().intersectionResult.a1 = a1;
        fake::threadState().intersectionResult.a2 = a2;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0,
                                          unsigned a1,
                                          unsigned a2,
                                          unsigned a3)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
        fake::threadState().intersectionResult.a1 = a1;
        fake::threadState().intersectionResult.a2 = a2;
        fake::threadState().intersectionResult.a3 = a3;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0,
                                          unsigned a1,
                                          unsigned a2,
                                          unsigned a3,
                                          unsigned a4)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
        fake::threadState().intersectionResult.a1 = a1;
        fake::threadState().intersectionResult.a2 = a2;
        fake::threadState().intersectionResult.a3 = a3;
        fake::threadState().intersectionResult.a4 = a4;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0,
                                          unsigned a1,
                                          unsigned a2,
                                          unsigned a3,
                                          unsigned a4,
                                          unsigned a5)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
        fake::threadState().intersectionResult.a1 = a1;
        fake::threadState().intersectionResult.a2 = a2;
        fake::threadState().intersectionResult.a3 = a3;
        fake::threadState().intersectionResult.a4 = a4;
        fake::threadState().intersectionResult.a5 = a5;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0,
                                          unsigned a1,
                                          unsigned a2,
                                          unsigned a3,
                                          unsigned a4,
                                          unsigned a5,
                                          unsigned a6)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
        fake::threadState().intersectionResult.a1 = a1;
        fake::threadState().intersectionResult.a2 = a2;
        fake::threadState().intersectionResult.a3 = a3;
        fake::threadState().intersectionResult.a4 = a4;
        fake::threadState().intersectionResult.a6 = a6;
    }
    return wasIntersection;
}

inline const bool optixReportIntersection(float    hitT,
                                          unsigned hitKind,
                                          unsigned a0,
                                          unsigned a1,
                                          unsigned a2,
                                          unsigned a3,
                                          unsigned a4,
                                          unsigned a5,
                                          unsigned a6,
                                          unsigned a7)
{
    bool wasIntersection = optixGetRayTmin() <= hitT && hitT <= optixGetRayTmax();
    if (wasIntersection)
    {
        fake::threadState().intersectionResult.wasHit = 1;
        fake::threadState().intersectionResult.hitT = hitT;
        fake::threadState().intersectionResult.hitKind = hitKind;
        fake::threadState().intersectionResult.a0 = a0;
        fake::threadState().intersectionResult.a1 = a1;
        fake::threadState().intersectionResult.a2 = a2;
        fake::threadState().intersectionResult.a3 = a3;
        fake::threadState().intersectionResult.a4 = a4;
        fake::threadState().intersectionResult.a6 = a6;
        fake::threadState().intersectionResult.a7 = a7;
    }
    return wasIntersection;
}

inline unsigned optixGetAttribute_0()
{
    return fake::threadState().intersectionResult.a0;
}

inline unsigned optixGetAttribute_1()
{
    return fake::threadState().intersectionResult.a1;
}

inline unsigned optixGetAttribute_2()
{
    return fake::threadState().intersectionResult.a2;
}

inline unsigned optixGetAttribute_3()
{
    return fake::threadState().intersectionResult.a3;
}

inline unsigned optixGetAttribute_4()
{
    return fake::threadState().intersectionResult.a4;
}

inline unsigned optixGetAttribute_5()
{
    return fake::threadState().intersectionResult.a5;
}

inline unsigned optixGetAttribute_6()
{
    return fake::threadState().intersectionResult.a6;
}

inline unsigned optixGetAttribute_7()
{
    return fake::threadState().intersectionResult.a7;
}

inline void optixTerminateRay()
{
    /* TODO */
}
