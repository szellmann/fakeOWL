# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# Stands in for CMake's FindCUDAToolkit (see nvidia_owl_compat.cmake): the
# CUDA runtime is part of fakeOwl

set(CUDAToolkit_FOUND TRUE)
set(CUDAToolkit_VERSION 12.0)

foreach(lib cudart cudart_static cuda_driver)
  if (NOT TARGET CUDA::${lib})
    add_library(CUDA::${lib} INTERFACE IMPORTED GLOBAL)
    target_link_libraries(CUDA::${lib} INTERFACE owl::owl)
  endif()
endforeach()
