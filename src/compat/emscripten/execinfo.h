// Copyright 2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Emscripten has no execinfo.h, which owl/common/owl-common.h (from OWL)
// includes with GCC-compatible compilers. On the include path of WebGPU
// backend builds only: no backtraces.

#ifdef __cplusplus
extern "C" {
#endif

static inline int backtrace(void** buffer, int size)
{
    (void)buffer;
    (void)size;
    return 0;
}

static inline char** backtrace_symbols(void* const* buffer, int size)
{
    (void)buffer;
    (void)size;
    return 0;
}

#ifdef __cplusplus
}
#endif
