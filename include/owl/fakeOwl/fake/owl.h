// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <setjmp.h>

// Non-local jumps that do not save and restore the signal mask
#ifdef _WIN32
#define FAKE_SETJMP(buf) setjmp(buf)
#define FAKE_LONGJMP(buf, val) longjmp(buf, val)
#else
#define FAKE_SETJMP(buf) _setjmp(buf)
#define FAKE_LONGJMP(buf, val) _longjmp(buf, val)
#endif

namespace fake
{
    typedef enum
    {
        PtBounds,
        PtAnyHit,
        PtClosestHit,
        PtMiss,
        PtIntersect,
        PtRayGen,
        PtCount = 6, // Keep last!
    } ProgramType;

    /* state variables for intersection programs */
    typedef struct
    {
        ProgramType type;
        unsigned primID;
        unsigned instID;
        unsigned instIndex;
        unsigned sbtGASIndex;
        float triangleBarycentricU;
        float triangleBarycentricV;
        unsigned hitKind;
        float objectToWorldTransform[12];
        float worldToObjectTransform[12];
        float worldRayOrigin[3];
        float worldRayDirection[3];
        float objectRayOrigin[3];
        float objectRayDirection[3];
        float rayTmin;
        float rayTmax;
        unsigned p0;
        unsigned p1;
        void* sbtPointer;
    } ProgramState;

    typedef struct
    {
        unsigned wasHit;
        float hitT;
        unsigned hitKind;
        unsigned a0;
        unsigned a1;
        unsigned a2;
        unsigned a3;
        unsigned a4;
        unsigned a5;
        unsigned a6;
        unsigned a7;
    } IntersectionResult;

    /* What an any-hit or intersection program asked for, by calling
       optixIgnoreIntersection() or optixTerminateRay() */
    typedef enum
    {
        HitAccept,
        HitIgnore,
        HitTerminate,
    } HitAction;

    /* Per-thread state shared by the host and the device programs. It is
       owned by libowl (one per thread, for all modules); the host pushes
       and pops program states, device programs read the top of the stack. */
    typedef struct
    {
        int launchIndex[3];
        int launchDims[3];
        unsigned stackPtr;
        IntersectionResult intersectionResult;
        ProgramState programStates[128];
        /* Set while an any-hit program runs: the jmp_buf
           optixIgnoreIntersection() and optixTerminateRay() return to.
           hitAction is what an any-hit or intersection program asked for. */
        void* hitJumpBuffer;
        HitAction hitAction;
    } ThreadState;

#ifdef _WIN32
    // MSVC cannot import thread-local data from a DLL, so device programs
    // reach the state through a function exported from libowl
    ThreadState* getThreadState();

    inline ThreadState& threadState()
    {
        return *getThreadState();
    }
#else
    // Plain __thread (no C++ thread_local): the state is trivially
    // constructible, so accesses need no initialization wrapper call
    extern __thread ThreadState threadStateStorage;

    inline ThreadState& threadState()
    {
        return threadStateStorage;
    }
#endif

    /* A handle as OptiX' (an integer; 0: no traversable), the traversable's
       index + 1. Of pointer size: programs also keep handles in pointers. */
#ifdef __wasm32__
    typedef uintptr_t TraversableHandle;
#else
    typedef unsigned long long TraversableHandle;
#endif
} // fake

#define OPTIX_BOUNDS_PROGRAM(programName) \
  extern "C" __global__ \
  void __boundsFunc__##programName

