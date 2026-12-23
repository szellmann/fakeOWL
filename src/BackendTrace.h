// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pulls in the trace implementation of the backend this library is built
// with (FAKE_OWL_BACKEND). Each backend provides, in namespace fake:
//
//   inline __forceinline__ void traceRay(const Traversable& traversable,
//                                        const TraceRay& ray,
//                                        TraceHit& hit);
//
// It traverses the traversable's accel, calls intersection and any-hit
// programs on the way, and reports the closest hit (TraceRay and TraceHit
// are declared in Trace.h). It must be force-inlined into optixTrace(),
// see VisionarayTrace.h.

#if defined(FAKE_OWL_BACKEND_VISIONARAY)
#include "VisionarayTrace.h"
#elif defined(FAKE_OWL_BACKEND_EMBREE)
#include "EmbreeTrace.h"
#elif defined(FAKE_OWL_BACKEND_METAL)
#include "MetalTrace.h"
#elif defined(FAKE_OWL_BACKEND_WEBGPU)
#include "WebGPUTrace.h"
#else
#error "No backend selected, set FAKE_OWL_BACKEND in CMake"
#endif
