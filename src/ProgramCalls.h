// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <owl/common/math/vec.h>

#include <fake/owl.h>

#include "AnyHit.h"
#include "ClosestHit.h"
#include "Intersect.h"
#include "Miss.h"

// Calling device programs (intersection, any-hit, closest-hit, miss) from
// the host side. Nothing in here depends on a ray tracing backend: the
// backend collects the ray and hit data into ProgramCallArgs and calls
// one of the callXXX() functions below.

namespace fake
{
    // Converts any type with x/y/z members (float3, visionaray::vec3, ...)
    template <typename V>
    inline owl::vec3f toVec3f(const V& v)
    {
        return owl::vec3f(v.x, v.y, v.z);
    }

    //--- Ray and hit data handed to a program ------------

    struct ProgramCallArgs
    {
        unsigned primID = 0;
        unsigned instID = 0;

        float triangleBarycentricU = 0.f;
        float triangleBarycentricV = 0.f;

        unsigned hitKind = 0;

        // 12 floats each (3x4, column-major), as optixGetXXXTransformMatrix()
        const float* objectToWorldTransform = nullptr;
        const float* worldToObjectTransform = nullptr;

        owl::vec3f worldRayOrigin;
        owl::vec3f worldRayDirection;
        owl::vec3f objectRayOrigin;
        owl::vec3f objectRayDirection;

        float rayTmin = 0.f;
        float rayTmax = 0.f;

        // Payload registers
        unsigned p0 = 0;
        unsigned p1 = 0;
    };

    namespace detail
    {
        // Each program type only gets the state fields it got before these
        // helpers existed; the remaining fields keep whatever value the
        // program state slot had before.

        inline void setRayState(ProgramState* state, const ProgramCallArgs& args)
        {
            state->worldRayOrigin[0] = args.worldRayOrigin.x;
            state->worldRayOrigin[1] = args.worldRayOrigin.y;
            state->worldRayOrigin[2] = args.worldRayOrigin.z;
            state->worldRayDirection[0] = args.worldRayDirection.x;
            state->worldRayDirection[1] = args.worldRayDirection.y;
            state->worldRayDirection[2] = args.worldRayDirection.z;
            state->objectRayOrigin[0] = args.objectRayOrigin.x;
            state->objectRayOrigin[1] = args.objectRayOrigin.y;
            state->objectRayOrigin[2] = args.objectRayOrigin.z;
            state->objectRayDirection[0] = args.objectRayDirection.x;
            state->objectRayDirection[1] = args.objectRayDirection.y;
            state->objectRayDirection[2] = args.objectRayDirection.z;
            state->rayTmin = args.rayTmin;
            state->rayTmax = args.rayTmax;
            state->p0 = args.p0;
            state->p1 = args.p1;
        }

        inline void setPrimState(ProgramState* state, const ProgramCallArgs& args)
        {
            state->primID = args.primID;
            state->instID = args.instID;
            for (int i = 0; i < 12; ++i)
            {
                state->objectToWorldTransform[i] = args.objectToWorldTransform[i];
                state->worldToObjectTransform[i] = args.worldToObjectTransform[i];
            }
        }

        inline void setHitState(ProgramState* state, const ProgramCallArgs& args)
        {
            state->triangleBarycentricU = args.triangleBarycentricU;
            state->triangleBarycentricV = args.triangleBarycentricV;
            state->hitKind = args.hitKind;
        }
    } // detail

    //--- Program calls -----------------------------------

    // Runs a user geometry's intersection program and returns its result
    inline IntersectionResult* callIntersect(const Intersect* prog,
                                             void* sbtPointer,
                                             const ProgramCallArgs& args)
    {
        void (*entryPoint)();
        entryPoint = (void (*)())prog->entryPointSym;

        ProgramState* (*fakePrepareIntersection)();
        fakePrepareIntersection
                = (ProgramState* (*)())prog->fakePrepareIntersectionSym;

        IntersectionResult* (*fakeGetIntersectionResult)();
        fakeGetIntersectionResult
                = (IntersectionResult* (*)())prog->fakeGetIntersectionResultSym;

        ProgramState* state = fakePrepareIntersection();
        detail::setPrimState(state, args);
        detail::setRayState(state, args);
        state->sbtPointer = sbtPointer;

        entryPoint();

        // Side effect: pops the program state
        return fakeGetIntersectionResult();
    }

    inline void callAnyHit(const AnyHit* prog,
                           void* sbtPointer,
                           const ProgramCallArgs& args)
    {
        if (!prog->fakePrepareAnyHitSym)
            return;

        void (*entryPoint)();
        entryPoint = (void (*)())prog->entryPointSym;

        ProgramState* (*fakePrepareAnyHit)();
        fakePrepareAnyHit
                = (ProgramState* (*)())prog->fakePrepareAnyHitSym;

        void (*fakeResetPreviousProgramState)();
        fakeResetPreviousProgramState
                = (void (*)())prog->fakeResetPreviousProgramStateSym;

        ProgramState* state = fakePrepareAnyHit();
        detail::setPrimState(state, args);
        detail::setHitState(state, args);
        detail::setRayState(state, args);
        state->sbtPointer = sbtPointer;

        entryPoint();

        fakeResetPreviousProgramState();
    }

    inline void callClosestHit(const ClosestHit* prog,
                               void* sbtPointer,
                               const ProgramCallArgs& args)
    {
        void (*entryPoint)();
        entryPoint = (void (*)())prog->entryPointSym;

        ProgramState* (*fakePrepareClosestHit)();
        fakePrepareClosestHit
                = (ProgramState* (*)())prog->fakePrepareClosestHitSym;

        void (*fakeResetPreviousProgramState)();
        fakeResetPreviousProgramState
                = (void (*)())prog->fakeResetPreviousProgramStateSym;

        ProgramState* state = fakePrepareClosestHit();
        detail::setPrimState(state, args);
        detail::setHitState(state, args);
        detail::setRayState(state, args);
        state->sbtPointer = sbtPointer;

        entryPoint();

        fakeResetPreviousProgramState();
    }

    // Miss programs only see the ray, not the prim/hit fields
    inline void callMiss(const Miss* prog,
                         const ProgramCallArgs& args)
    {
        void (*entryPoint)();
        entryPoint = (void (*)())prog->entryPointSym;

        ProgramState* (*fakePrepareMiss)();
        fakePrepareMiss
                = (ProgramState* (*)())prog->fakePrepareMissSym;

        void (*fakeResetPreviousProgramState)();
        fakeResetPreviousProgramState
                = (void (*)())prog->fakeResetPreviousProgramStateSym;

        ProgramState* state = fakePrepareMiss();
        detail::setRayState(state, args);
        state->sbtPointer = prog->dataPtr;

        entryPoint();

        fakeResetPreviousProgramState();
    }

} // fake
