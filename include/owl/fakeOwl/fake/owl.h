// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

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

    typedef struct
    {
        void* currentModule;
        void* traversables;
        uint64_t index;
    } TraversableHandle;
} // fake

#define OPTIX_BOUNDS_PROGRAM(programName) \
  extern "C" __global__ \
  void __boundsFunc__##programName

