# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# Sample device code rendered by the WebGPU backend into pages (serve the
# build directory over http and open webgpu-int01.html in a browser with
# WebGPU and JSPI)

include_directories(${PROJECT_SOURCE_DIR}/samples/int01-simpleTriangles)

fake_owl_compile_and_embed(int01Code ${PROJECT_SOURCE_DIR}/samples/int01-simpleTriangles/deviceCode.cpp)
add_executable(webgpu-int01 int01.cpp ${int01Code})
target_link_libraries(webgpu-int01 ${fakeOwl_LIBRARY})
set_target_properties(webgpu-int01 PROPERTIES SUFFIX ".html")
target_link_options(webgpu-int01 PRIVATE "SHELL:--shell-file ${CMAKE_CURRENT_SOURCE_DIR}/shell.html")
set_property(TARGET webgpu-int01 APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shell.html)

# A launch with programs of several modules (tests/multiModule, which checks
# the pixels itself and prints "multi-module launch: OK")
add_subdirectory(${PROJECT_SOURCE_DIR}/tests/multiModule multiModule)
set_target_properties(fake_owl_multi_module PROPERTIES SUFFIX ".html")
