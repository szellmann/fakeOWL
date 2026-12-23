# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# Writes the FakeOwlKernelModule (see fake/cuda.h) of a shared library made
# of a .cu file's device code: its path, and the kernels it exports
#
# Usage: cmake -DLIBRARY=<file> -DSYMBOL=<name> -DOUTPUT=<file.c> -DNM=<nm>
#              -DCXXFILT=<c++filt> -P fake_owl_embed_kernels.cmake

cmake_minimum_required(VERSION 3.24)

if (APPLE_NM)
  set(nmArgs -gU)
else()
  set(nmArgs -g --defined-only)
endif()
execute_process(COMMAND ${NM} ${nmArgs} ${LIBRARY} OUTPUT_VARIABLE symbols COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL " [TW] [^\n]+" symbols "${symbols}")

set(kernels)
set(numKernels 0)
foreach(symbol ${symbols})
  string(SUBSTRING "${symbol}" 3 -1 symbol)
  execute_process(COMMAND ${CXXFILT} "${symbol}" OUTPUT_VARIABLE demangled
    OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  if (APPLE_NM)
    # dlsym() adds the underscore itself
    string(SUBSTRING "${symbol}" 1 -1 symbol)
  endif()
  string(APPEND kernels "    { \"${demangled}\", \"${symbol}\" },\n")
  math(EXPR numKernels "${numKernels} + 1")
endforeach()

file(WRITE "${OUTPUT}" "#include <stddef.h>

typedef struct { const char* demangled; const char* symbol; } FakeOwlKernelName;
typedef struct { const char* code; const FakeOwlKernelName* kernels; int numKernels; } FakeOwlKernelModule;

static const FakeOwlKernelName kernels[] = {
${kernels}    { NULL, NULL }
};

const FakeOwlKernelModule ${SYMBOL} = { \"${LIBRARY}\", kernels, ${numKernels} };
")
