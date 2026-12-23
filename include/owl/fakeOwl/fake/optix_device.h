// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef FAKE_OWL_DEVICE_IR
// device code compiled to IR for a GPU backend
#include "optix_device_ir.h"
#else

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


inline fake::LaunchIndex optixGetLaunchIndex()
{
    const int* i = fake::threadState().launchIndex;
    return { unsigned(i[0]), unsigned(i[1]), unsigned(i[2]) };
}

inline fake::LaunchIndex optixGetLaunchDimensions()
{
    const int* d = fake::threadState().launchDims;
    return { unsigned(d[0]), unsigned(d[1]), unsigned(d[2]) };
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

/* Returns the index of the instance in its instance group */
inline unsigned optixGetInstanceIndex()
{
    return fake::currentProgramState().instIndex;
}

/* Returns the index of the geometry in its geometry group */
inline unsigned optixGetSbtGASIndex()
{
    return fake::currentProgramState().sbtGASIndex;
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

inline owl::vec3f optixTransformNormalFromWorldToObjectSpace(owl::vec3f normal)
{
    // the inverse transpose of world to object: the transpose of object to world
    const float* m = fake::currentProgramState().objectToWorldTransform;
    return { m[0] * normal.x + m[1] * normal.y + m[2] * normal.z,
             m[3] * normal.x + m[4] * normal.y + m[5] * normal.z,
             m[6] * normal.x + m[7] * normal.y + m[8] * normal.z };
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

inline owl::vec3f optixTransformPointFromObjectToWorldSpace(owl::vec3f point)
{
    return fake::xfmPoint(fake::currentProgramState().objectToWorldTransform, point);
}

inline owl::vec3f optixTransformPointFromWorldToObjectSpace(owl::vec3f point)
{
    return fake::xfmPoint(fake::currentProgramState().worldToObjectTransform, point);
}

inline owl::vec3f optixTransformVectorFromObjectToWorldSpace(owl::vec3f vec)
{
    return fake::xfmVector(fake::currentProgramState().objectToWorldTransform, vec);
}

inline owl::vec3f optixTransformVectorFromWorldToObjectSpace(owl::vec3f vec)
{
    return fake::xfmVector(fake::currentProgramState().worldToObjectTransform, vec);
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

namespace fake
{
    /* Ends the running any-hit program. Intersection programs only record
       the action and continue (without the cost of a setjmp per call; they
       usually end right after optixTerminateRay() anyway). No effect in
       other program types. */
    inline void leaveHitProgram(HitAction action)
    {
        ThreadState& ts = threadState();
        ProgramType type = currentProgramState().type;
        if (type == PtIntersect)
        {
            ts.hitAction = action;
            return;
        }
        if (type != PtAnyHit || ts.hitJumpBuffer == nullptr)
            return;
        ts.hitAction = action;
        FAKE_LONGJMP(*(jmp_buf*)ts.hitJumpBuffer, 1);
    }
}

inline void optixIgnoreIntersection()
{
    fake::leaveHitProgram(fake::HitIgnore);
}

inline void optixTerminateRay()
{
    fake::leaveHitProgram(fake::HitTerminate);
}

#endif // FAKE_OWL_DEVICE_IR
