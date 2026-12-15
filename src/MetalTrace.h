// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Metal backend traces on the GPU (MetalRuntime.metal); device code
// never runs on the CPU

#include <cstdio>
#include <cstdlib>

#include "Trace.h"

namespace fake
{
    inline void traceRay(const Traversable&, const TraceRay&, TraceHit&)
    {
        fprintf(stderr, "fakeOwl: the Metal backend does not run device code on the CPU\n");
        abort();
    }
} // fake
