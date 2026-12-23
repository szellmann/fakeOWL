// Copyright 2021-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pulls in the parallel loop of the backend this library is built with
// (FAKE_OWL_BACKEND). Each backend provides, in namespace fake, a class
// Executor that the Context owns, with
//
//   template <typename Func>
//   void for_each(int32_t xmin, int32_t xmax, Func func);    // func(x)
//
//   template <typename Func>
//   void for_each(int32_t xmin, int32_t xmax,
//                 int32_t ymin, int32_t ymax, Func func);    // func(x, y)
//
// Both return when all calls have finished. The wrappers in for_each.h
// can be used to implement them.

#if defined(FAKE_OWL_BACKEND_VISIONARAY)
#include "VisionarayParallel.h"
#elif defined(FAKE_OWL_BACKEND_EMBREE)
#include "EmbreeParallel.h"
#elif defined(FAKE_OWL_BACKEND_METAL)
#include "MetalParallel.h"
#elif defined(FAKE_OWL_BACKEND_WEBGPU)
#include "WebGPUParallel.h"
#else
#error "No backend selected, set FAKE_OWL_BACKEND in CMake"
#endif
