// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// OWL's access to the CUDA driver: there are no modules to load, all
// functions fail

#pragma once

#include <cuda_runtime.h>
#include <cuda.h>

typedef enum
{
    CUDA_SUCCESS = 0,
    CUDA_ERROR_NOT_SUPPORTED = 801,
} CUresult;

typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef int CUjit_option;

namespace owl
{
    inline CUresult _cuGetErrorName(CUresult error, const char** name)
    {
        *name = error == CUDA_SUCCESS ? "CUDA_SUCCESS" : "CUDA_ERROR_NOT_SUPPORTED";
        return CUDA_SUCCESS;
    }

    inline CUresult _cuModuleLoadDataEx(CUmodule*, const void*, unsigned, CUjit_option*, void**)
    {
        return CUDA_ERROR_NOT_SUPPORTED;
    }

    inline CUresult _cuModuleGetFunction(CUfunction*, CUmodule, const char*)
    {
        return CUDA_ERROR_NOT_SUPPORTED;
    }

    inline CUresult _cuModuleUnload(CUmodule)
    {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
}
