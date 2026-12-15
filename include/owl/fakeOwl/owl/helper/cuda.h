// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// Stands in for OWL's internal owl/helper/cuda.h, which some OWL
// applications include: the same error checking macros, on top of the
// public OWL headers and fakeOwl's CUDA runtime.

#pragma once

#include <stdio.h>
#include <stdlib.h>

#include <cuda_runtime.h>
#include <owl/common/owl-common.h>

#define OWL_CUDA_CHECK(call)                                            \
  {                                                                     \
    cudaError_t rc = call;                                              \
    if (rc != cudaSuccess) {                                            \
      fprintf(stderr,                                                   \
              "CUDA call (%s) failed with code %d (line %d): %s\n",     \
              #call, rc, __LINE__, cudaGetErrorString(rc));             \
      OWL_RAISE("fatal cuda error");                                    \
    }                                                                   \
  }

#define OWL_CUDA_CALL(call) OWL_CUDA_CHECK(cuda##call)

#define OWL_CUDA_CHECK2(where, call)                                    \
  {                                                                     \
    cudaError_t rc = call;                                              \
    if (rc != cudaSuccess) {                                            \
      if (where)                                                        \
        fprintf(stderr, "at %s: ", where);                              \
      fprintf(stderr,                                                   \
              "CUDA call (%s) failed with code %d (line %d): %s\n",     \
              #call, rc, __LINE__, cudaGetErrorString(rc));             \
      OWL_RAISE("fatal cuda error");                                    \
    }                                                                   \
  }

#define OWL_CUDA_SYNC_CHECK()                                           \
  {                                                                     \
    cudaDeviceSynchronize();                                            \
    cudaError_t rc = cudaGetLastError();                                \
    if (rc != cudaSuccess) {                                            \
      fprintf(stderr, "error (%s: line %d): %s\n",                      \
              __FILE__, __LINE__, cudaGetErrorString(rc));              \
      OWL_RAISE("fatal cuda error");                                    \
    }                                                                   \
  }

#define OWL_CUDA_CHECK_NOTHROW(call)                                    \
  {                                                                     \
    cudaError_t rc = call;                                              \
    if (rc != cudaSuccess) {                                            \
      fprintf(stderr,                                                   \
              "CUDA call (%s) failed with code %d (line %d): %s\n",     \
              #call, rc, __LINE__, cudaGetErrorString(rc));             \
      exit(2);                                                          \
    }                                                                   \
  }

#define OWL_CUDA_CALL_NOTHROW(call) OWL_CUDA_CHECK_NOTHROW(cuda##call)
