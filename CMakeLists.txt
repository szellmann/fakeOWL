
cmake_minimum_required(VERSION 3.5)

project(fakeOwl VERSION 0.2.0)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${PROJECT_SOURCE_DIR}/cmake)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Added to another project with add_subdirectory() (e.g. as its OWL
# submodule): a shared library as well, without changing the project's
# default
if (CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  option(BUILD_SHARED_LIBS "Build all libraries as shared libraries instead of static" ON)
elseif (NOT DEFINED BUILD_SHARED_LIBS)
  set(BUILD_SHARED_LIBS ON)
endif()
option(FAKE_OWL_BUILD_SAMPLES "Build the Samples?" OFF)
option(FAKE_OWL_BUILD_TESTS "Build the image tests? (needs the samples)" OFF)

# Ray tracing backend: decides tracing, textures and the parallel loop
set(FAKE_OWL_BACKEND "visionaray" CACHE STRING "Ray tracing backend (visionaray|embree|metal|webgpu)")
set_property(CACHE FAKE_OWL_BACKEND PROPERTY STRINGS visionaray embree metal webgpu)

# Visionaray backend: branching factor of the BVHs over geometry. "auto"
# uses 8-wide BVHs with AVX2, 4-wide ones otherwise (SSE4.1, NEON, none).
set(FAKE_OWL_VISIONARAY_BVH_WIDTH "auto" CACHE STRING "Visionaray backend BVH width (auto|4|8)")
set_property(CACHE FAKE_OWL_VISIONARAY_BVH_WIDTH PROPERTY STRINGS auto 4 8)

include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/include/owl)
include_directories(${PROJECT_SOURCE_DIR}/include/owl/fakeOwl)

# Metal backend: device code is converted for the GPU with fake_owl_air
if (FAKE_OWL_BACKEND STREQUAL "metal")
  enable_language(OBJC OBJCXX)
  add_subdirectory(tools/fake_owl_air)
endif()

# WebGPU backend (Emscripten builds): device code is converted for the GPU
# with fake_owl_wgsl, a tool for the build machine (tools/fake_owl_wgsl,
# built separately)
if (FAKE_OWL_BACKEND STREQUAL "webgpu")
  # Headers Emscripten lacks, for OWL's headers (also for targets that use
  # them without linking owl, such as the samples' viewer)
  include_directories(SYSTEM ${PROJECT_SOURCE_DIR}/src/compat/emscripten)
  set(FAKE_OWL_WGSL_EXECUTABLE "" CACHE FILEPATH "fake_owl_wgsl, built for the build machine from tools/fake_owl_wgsl")
  if (NOT EXISTS "${FAKE_OWL_WGSL_EXECUTABLE}")
    message(FATAL_ERROR "The WebGPU backend needs FAKE_OWL_WGSL_EXECUTABLE (build tools/fake_owl_wgsl for the build machine first)")
  endif()
endif()

add_subdirectory(src)

set(fakeOwl_LIBRARY ${fakeOwl_LIBRARY} PARENT_SCOPE)

# fake_owl_compile_and_embed() and friends, for the samples and for projects
# that add fakeOwl with add_subdirectory()
if (FAKE_OWL_BUILD_SAMPLES OR FAKE_OWL_BACKEND STREQUAL "webgpu" OR NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(cmake/configure_fake_owl.cmake)
endif()

# WebGPU backend: tests/webgpu renders int01's device code into a page
# without a window (the samples are built as pages too, see below)
if (FAKE_OWL_BACKEND STREQUAL "webgpu" AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  add_subdirectory(tests/webgpu)
endif()

#--- test application -------------------------------------



#--- samples ----------------------------------------------
if (FAKE_OWL_BUILD_SAMPLES)
  include_directories(${QT_OWL_INCLUDES})
  include_directories(${PROJECT_SOURCE_DIR})
  if (EMSCRIPTEN)
    # Browser builds (WebGPU backend): samples are pages, and windows are
    # Emscripten's GLFW with its OpenGL emulation (for OWLViewer's
    # immediate-mode drawing); cmake/configure_glfw.cmake uses this target
    add_library(glfw INTERFACE)
    target_compile_options(glfw INTERFACE -sUSE_GLFW=3)
    target_link_options(glfw INTERFACE -sUSE_GLFW=3 -sLEGACY_GL_EMULATION=1
      "SHELL:--post-js ${PROJECT_SOURCE_DIR}/src/WebGPUSamplesGL.js")
    set_property(TARGET glfw APPEND PROPERTY INTERFACE_LINK_DEPENDS
      ${PROJECT_SOURCE_DIR}/src/WebGPUSamplesGL.js)
    set(CMAKE_EXECUTABLE_SUFFIX ".html")
  else()
    add_subdirectory(submodules/glfw)
  endif()
  include_directories(samples/common)
  include_directories(samples/common/3rdParty)
  add_subdirectory(samples)
  add_subdirectory(samples/fake01-rayCasting)
  add_subdirectory(samples/int01-simpleTriangles)
  add_subdirectory(samples/int06-mixedGeometries)
  add_subdirectory(samples/int07-whitted)
  add_subdirectory(samples/int10-texturedTriangles)
  add_subdirectory(samples/int11-rotatingBoxes)
  add_subdirectory(samples/int15-cookBilliardScene)
  add_subdirectory(samples/s05-rtow)
  add_subdirectory(samples/s08-sierpinski)
  add_subdirectory(samples/optix7course)
  if (EMSCRIPTEN)
    # Pages have no file system: files samples read are packaged into them,
    # at the paths the samples read them from
    set(int15Data ${PROJECT_SOURCE_DIR}/samples/int15-cookBilliardScene/data)
    target_link_options(int15-cookBilliardScene PRIVATE "SHELL:--preload-file ${int15Data}@${int15Data}")
  endif()
  # add_subdirectory(samples/owlDVR)
  # add_subdirectory(samples/owlPhotonMapping)
  # add_subdirectory(samples/owlptdvr)
endif()

#--- tests ------------------------------------------------
if (FAKE_OWL_BUILD_TESTS)
  if (NOT FAKE_OWL_BUILD_SAMPLES)
    message(FATAL_ERROR "FAKE_OWL_BUILD_TESTS needs FAKE_OWL_BUILD_SAMPLES=ON")
  endif()
  add_subdirectory(tests)
endif()
