# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# fake_owl_wgsl runs on the build machine, so it is its own project: build
# it with the build machine's compiler, then pass it to the Emscripten build
# of fakeOwl as FAKE_OWL_WGSL_EXECUTABLE:
#
#   cmake -S tools/fake_owl_wgsl -B build-wgsl && cmake --build build-wgsl
#   emcmake cmake -S . -B build-webgpu -DFAKE_OWL_BACKEND=webgpu \
#       -DFAKE_OWL_WGSL_EXECUTABLE=$PWD/build-wgsl/fake_owl_wgsl

cmake_minimum_required(VERSION 3.5)
project(fake_owl_wgsl CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(fake_owl_wgsl main.cpp)
install(TARGETS fake_owl_wgsl RUNTIME DESTINATION bin)
