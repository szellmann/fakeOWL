# Copyright 2021-2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

find_package(Threads)

set(HEADERS
    Accel.h
    AnyHit.h
    BackendParallel.h
    BackendTrace.h
    Bounds.h
    Buffer.h
    ClosestHit.h
    Context.h
    DataType.h
    Geom.h
    GeomGroup.h
    GeomType.h
    Group.h
    InstanceGroup.h
    Intersect.h
    Logging.h
    Memory.h
    Miss.h
    Module.h
    Params.h
    Program.h
    ProgramCalls.h
    RayGen.h
    Resource.h
    Texture.h
    TextureBackend.h
    TextureSampler.h
    Trace.h
    VarDecl.h
    for_each.h
)

set(SOURCES
    AnyHit.cpp
    Bounds.cpp
    Buffer.cpp
    ClosestHit.cpp
    Context.cpp
    Geom.cpp
    GeomGroup.cpp
    GeomType.cpp
    Group.cpp
    InstanceGroup.cpp
    Intersect.cpp
    KernelLaunch.cpp
    KernelModules.cpp
    Logging.cpp
    Miss.cpp
    Module.cpp
    Params.cpp
    Program.cpp
    RayGen.cpp
    ThreadState.cpp
    Resource.cpp
    Texture.cpp
    Trace.cpp
    VarDecl.cpp
)

set(SOURCES
    ${SOURCES}
    fake_cuda.cpp
    owl_ext.cpp
    owl_host.cpp
)

# Backend: tracing, textures and the parallel loop
if (FAKE_OWL_BACKEND STREQUAL "visionaray")
    set(BACKEND_HEADERS
        Visionaray.h
        VisionarayParallel.h
        VisionarayTexture.h
        VisionarayTrace.h
    )
    set(BACKEND_SOURCES
        Visionaray.cpp
        VisionarayTexture.cpp
    )
    set(BACKEND_DEFINITIONS FAKE_OWL_BACKEND_VISIONARAY)
    set(BACKEND_INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/submodules/visionaray/include)
elseif (FAKE_OWL_BACKEND STREQUAL "embree")
    find_package(embree 4 REQUIRED)
    find_package(TBB REQUIRED)
    set(BACKEND_HEADERS
        Embree.h
        EmbreeParallel.h
        EmbreeTrace.h
    )
    set(BACKEND_SOURCES
        Embree.cpp
        EmbreeTexture.cpp
    )
    set(BACKEND_DEFINITIONS FAKE_OWL_BACKEND_EMBREE FAKE_OWL_HAVE_TBB)
    set(BACKEND_LIBRARIES embree TBB::tbb)
elseif (FAKE_OWL_BACKEND STREQUAL "metal")
    if (NOT APPLE)
        message(FATAL_ERROR "The Metal backend needs macOS")
    endif()
    set(BACKEND_HEADERS
        Metal.h
        MetalParallel.h
        MetalShared.h
        MetalTrace.h
    )
    set(BACKEND_SOURCES
        Metal.mm
    )
    # (ARC releases the Metal objects)
    set_source_files_properties(Metal.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    set(BACKEND_DEFINITIONS FAKE_OWL_BACKEND_METAL)
    set(BACKEND_LIBRARIES "-framework Metal" "-framework Foundation")

    # The GPU runtime, linked with every module's programs (see
    # fake_owl_compile_and_embed)
    set(FAKE_OWL_METAL_RUNTIME ${PROJECT_BINARY_DIR}/fakeOwlMetalRuntime.air CACHE INTERNAL "")
    # Deployment target of every metal compile and link step: the runtime,
    # the device code and the link that joins them must all build the same
    # AIR version. It must match the target triple and !air.version (2.6,
    # macOS 14) that tools/fake_owl_air writes: metal -c otherwise retargets
    # the device code to the SDK's default, whose AIR version (2.7 with the
    # macOS 15 SDK) disagrees with the IR's !air.version, and air-lld fails
    # with "Cannot link symbol" on every call into the runtime
    set(FAKE_OWL_METAL_TARGET -mmacosx-version-min=14.0 CACHE INTERNAL "")
    add_custom_command(
        OUTPUT ${FAKE_OWL_METAL_RUNTIME}
        COMMAND xcrun -sdk macosx metal -c ${FAKE_OWL_METAL_TARGET} ${CMAKE_CURRENT_SOURCE_DIR}/MetalRuntime.metal
                -o ${FAKE_OWL_METAL_RUNTIME}
        DEPENDS MetalRuntime.metal MetalShared.h
        VERBATIM
    )
    add_custom_target(fakeOwlMetalRuntime ALL DEPENDS ${FAKE_OWL_METAL_RUNTIME})
elseif (FAKE_OWL_BACKEND STREQUAL "webgpu")
    if (NOT EMSCRIPTEN)
        message(FATAL_ERROR "The WebGPU backend needs an Emscripten build (emcmake cmake ...)")
    endif()
    set(BACKEND_HEADERS
        WebGPU.h
        WebGPUParallel.h
        WebGPUShared.h
        WebGPUTrace.h
    )
    set(BACKEND_SOURCES
        WebGPU.cpp
        compat/emscripten/semaphore.cpp
    )
    set(BACKEND_DEFINITIONS FAKE_OWL_BACKEND_WEBGPU)
    set(BACKEND_INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/submodules/visionaray/include)
    # The WGSL runtime, which fake_owl_wgsl puts in front of every module
    set(FAKE_OWL_WEBGPU_RUNTIME ${CMAKE_CURRENT_SOURCE_DIR}/WebGPURuntime.wgsl CACHE INTERNAL "")
    # The device runtime (tracing with Visionaray's BVHs, the OptiX
    # queries), linked with every module's device code (see
    # fake_owl_compile_and_embed)
    set(FAKE_OWL_WEBGPU_DEVICE_RUNTIME ${PROJECT_BINARY_DIR}/fakeOwlWebGPUDevice.o CACHE INTERNAL "")
    # (as device code, see configure_fake_owl.cmake)
    if (NOT DEFINED FAKE_OWL_WEBGPU_INLINE_THRESHOLD)
        set(FAKE_OWL_WEBGPU_INLINE_THRESHOLD 5000)
    endif()
    add_custom_command(
        OUTPUT ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME} ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}.frames.yaml
        COMMAND ${CMAKE_COMMAND} -DRECORD=${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}.frames.yaml
                -P ${PROJECT_SOURCE_DIR}/cmake/fake_owl_compile_frames.cmake --
                ${CMAKE_CXX_COMPILER} -x c++ -std=c++17 -O2 -fno-exceptions -fno-rtti -DNDEBUG -DVSNRAY_BVH_FULL_STACK_TRAVERSAL=0 -DVSNRAY_CWBVH_VECTOR_NODE_LOADS=1
                -mllvm -inline-threshold=${FAKE_OWL_WEBGPU_INLINE_THRESHOLD}
                -I${PROJECT_SOURCE_DIR}/submodules/visionaray/include -I${CMAKE_CURRENT_SOURCE_DIR}
                -MD -MF ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}.d -MT ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/WebGPUDevice.cpp -o ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}
        DEPENDS WebGPUDevice.cpp WebGPUShared.h ${PROJECT_SOURCE_DIR}/cmake/fake_owl_compile_frames.cmake
        DEPFILE ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}.d
        COMMENT "Compiling the WebGPU device runtime"
        VERBATIM
    )
    add_custom_target(fakeOwlWebGPUDevice ALL DEPENDS ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME})
else()
    message(FATAL_ERROR "Unknown FAKE_OWL_BACKEND: ${FAKE_OWL_BACKEND} (supported: visionaray, embree, metal, webgpu)")
endif()

set(HEADERS ${HEADERS} ${BACKEND_HEADERS})
set(SOURCES ${SOURCES} ${BACKEND_SOURCES})

set(fakeOwl_LIBRARY owl PARENT_SCOPE)
add_library(owl ${HEADERS} ${SOURCES})
set_target_properties(owl PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
# (another name lets one process load fakeOwls with different backends)
set(FAKE_OWL_LIBRARY_NAME owl CACHE STRING "File name of the library, without prefix and suffix")
set_target_properties(owl PROPERTIES OUTPUT_NAME ${FAKE_OWL_LIBRARY_NAME})
target_link_libraries(owl PUBLIC ${CMAKE_DL_LIBS} ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(owl INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/owl>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/owl/fakeOwl>
  $<INSTALL_INTERFACE:include>
  $<INSTALL_INTERFACE:include/owl>
  $<INSTALL_INTERFACE:include/owl/fakeOwl>
)
target_compile_definitions(owl PRIVATE ${BACKEND_DEFINITIONS})
target_include_directories(owl PRIVATE ${BACKEND_INCLUDE_DIRS})
target_link_libraries(owl PRIVATE ${BACKEND_LIBRARIES})
if (FAKE_OWL_BACKEND STREQUAL "webgpu")
    # Headers Emscripten lacks (for OWL's headers)
    target_include_directories(owl SYSTEM PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/compat/emscripten>
        $<INSTALL_INTERFACE:include/owl/fakeOwl/compat/emscripten>)
    # The backend's WebGPU calls (async: programs that launch are built
    # with JSPI, which lets C++ wait for them)
    # Host memory is mirrored to one GPU buffer (at most 4 GB, and device
    # addresses from 0xE0000000 up are the module's data). Files programs
    # write become downloads on the page (WebGPUPost.js).
    # (installed: owlConfig.cmake sets them, with the installed files;
    # FAKE_OWL_WEBGPU_LINK_OPTIONS lists them for executables that load
    # fakeOwl in side modules, see there)
    target_link_options(owl INTERFACE
        "$<BUILD_INTERFACE:SHELL:--js-library ${CMAKE_CURRENT_SOURCE_DIR}/WebGPULibrary.js>"
        "$<BUILD_INTERFACE:SHELL:--post-js ${CMAKE_CURRENT_SOURCE_DIR}/WebGPUPost.js>"
        "$<BUILD_INTERFACE:-sJSPI>" "$<BUILD_INTERFACE:-sALLOW_MEMORY_GROWTH=1>"
        "$<BUILD_INTERFACE:-sMAXIMUM_MEMORY=2GB>" "$<BUILD_INTERFACE:-sSTACK_SIZE=1MB>"
        "$<BUILD_INTERFACE:-sEXIT_RUNTIME=1>")
    set_property(TARGET owl APPEND PROPERTY INTERFACE_LINK_DEPENDS
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/WebGPULibrary.js>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/WebGPUPost.js>)
endif()

# SIMD instruction set (compiler flags and FAKE_OWL_WITH_xxx definitions)
# (not with WebGPU: the host is wasm32, device code runs on the GPU)
if (NOT FAKE_OWL_BACKEND STREQUAL "webgpu")
    include(SetTargetArch)
    fake_owl_set_target_arch(owl)
    message(STATUS "fakeOwl SIMD instruction set: ${FAKE_OWL_SIMD_ISA}")
endif()

if (FAKE_OWL_BACKEND STREQUAL "visionaray")
    if (FAKE_OWL_VISIONARAY_BVH_WIDTH STREQUAL "auto")
        if (FAKE_OWL_SIMD_ISA STREQUAL "AVX2")
            set(BVH_WIDTH 8)
        else()
            set(BVH_WIDTH 4)
        endif()
    elseif (FAKE_OWL_VISIONARAY_BVH_WIDTH MATCHES "^(4|8)$")
        set(BVH_WIDTH ${FAKE_OWL_VISIONARAY_BVH_WIDTH})
    else()
        message(FATAL_ERROR "Unknown FAKE_OWL_VISIONARAY_BVH_WIDTH: ${FAKE_OWL_VISIONARAY_BVH_WIDTH} (supported: auto, 4, 8)")
    endif()
    target_compile_definitions(owl PRIVATE FAKE_OWL_VISIONARAY_BVH_WIDTH=${BVH_WIDTH})
    message(STATUS "fakeOwl Visionaray backend BVH width: ${BVH_WIDTH}")
endif()
add_library(owl::owl ALIAS owl)
# NVIDIA's OWL has both (projects that add fakeOwl with add_subdirectory())
add_library(owl::owl_static ALIAS owl)

# =========================================================
# Install
# =========================================================

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/owlConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/owlConfig.cmake"
  INSTALL_DESTINATION
    ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}-${PROJECT_VERSION}
)

write_basic_package_version_file(
    "owlConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(TARGETS owl
    EXPORT owl_Exports
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT libraries
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT libraries
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT libraries
)

install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/owl
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT headers
    FILES_MATCHING
        PATTERN "*.h"
        PATTERN "*.hh"
        PATTERN "*.hpp"
        PATTERN "*.hxx"
        PATTERN "*.inl"
        PATTERN "*.inc"
        PATTERN "*.cuh"
        REGEX "^[^.]+$" # include files w/o ending (e.g., limits)
)

install(EXPORT owl_Exports
    NAMESPACE owl::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/owl
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/owlConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/owlConfigVersion.cmake
    ${PROJECT_SOURCE_DIR}/cmake/configure_fake_owl.cmake
    ${PROJECT_SOURCE_DIR}/cmake/optix_launch_params_shim.cpp
    ${PROJECT_SOURCE_DIR}/cmake/nvidia_owl_compat.cmake
    ${PROJECT_SOURCE_DIR}/cmake/fake_owl_rewrite_launches.cmake
    ${PROJECT_SOURCE_DIR}/cmake/fake_owl_embed_kernels.cmake
    ${PROJECT_SOURCE_DIR}/cmake/anari_library_name.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/owl
)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/cmake/nvidia_compat DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/owl)

if (FAKE_OWL_BACKEND STREQUAL "webgpu")
    # what fake_owl_compile_and_embed() needs (the translator, built for
    # the build machine), and the JavaScript side programs link
    install(PROGRAMS ${FAKE_OWL_WGSL_EXECUTABLE} DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES ${FAKE_OWL_WEBGPU_RUNTIME} ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}
                  ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}.frames.yaml ${PROJECT_SOURCE_DIR}/cmake/fake_owl_compile_frames.cmake
                  ${CMAKE_CURRENT_SOURCE_DIR}/WebGPULibrary.js ${CMAKE_CURRENT_SOURCE_DIR}/WebGPUPost.js
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/owl)
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/compat/emscripten
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/owl/fakeOwl/compat)
endif()

if (FAKE_OWL_BACKEND STREQUAL "metal")
    install(PROGRAMS $<TARGET_FILE:fake_owl_air> DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES ${FAKE_OWL_METAL_RUNTIME} DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/owl)
endif()

set(CPACK_PACKAGE_NAME "fakeOWL")
set(CPACK_PACKAGE_VENDOR "Stefan Zellmann")
set(CPACK_PACKAGE_CONTACT "Stefan Zellmann")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "fakeOWL, CPU emulation layer for OptiX and OWL")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
include(CPack)


