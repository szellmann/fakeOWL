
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
set(FAKE_OWL_BACKEND "visionaray" CACHE STRING "Ray tracing backend (visionaray|embree|metal)")
set_property(CACHE FAKE_OWL_BACKEND PROPERTY STRINGS visionaray embree metal)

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

add_subdirectory(src)

set(fakeOwl_LIBRARY ${fakeOwl_LIBRARY} PARENT_SCOPE)

# fake_owl_compile_and_embed() and friends, for the samples and for projects
# that add fakeOwl with add_subdirectory()
if (FAKE_OWL_BUILD_SAMPLES OR NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(cmake/configure_fake_owl.cmake)
endif()

#--- test application -------------------------------------



#--- samples ----------------------------------------------
if (FAKE_OWL_BUILD_SAMPLES)
  include_directories(${QT_OWL_INCLUDES})
  include_directories(${PROJECT_SOURCE_DIR})
  add_subdirectory(submodules/glfw)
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
