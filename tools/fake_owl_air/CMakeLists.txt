# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# fake_owl_air: converts LLVM IR of device code (from clang 15 or newer,
# opaque pointers) into typed-pointer AIR text for Apple's metal compiler.
#
# Builds against the LLVM it finds (LLVM_DIR, e.g. a Homebrew llvm@N): use
# the same LLVM version as the clang that compiles the device code, as
# older LLVMs cannot read newer IR.

cmake_minimum_required(VERSION 3.20)
project(fake_owl_air LANGUAGES C CXX)

# Homebrew's LLVM is keg-only (not linked into the Homebrew prefix)
set(llvmHints)
if (APPLE AND NOT LLVM_DIR)
  find_program(FAKE_OWL_BREW brew)
  mark_as_advanced(FAKE_OWL_BREW)
  if (FAKE_OWL_BREW)
    execute_process(COMMAND ${FAKE_OWL_BREW} --prefix llvm
                    OUTPUT_VARIABLE brewLlvm OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE brewResult ERROR_QUIET)
    if (brewResult EQUAL 0 AND IS_DIRECTORY "${brewLlvm}/lib/cmake/llvm")
      list(APPEND llvmHints "${brewLlvm}/lib/cmake/llvm")
    endif()
  endif()
endif()
find_package(LLVM REQUIRED CONFIG HINTS ${llvmHints})
if (LLVM_VERSION_MAJOR VERSION_LESS 15)
  message(FATAL_ERROR "fake_owl_air needs LLVM 15 or newer (found ${LLVM_PACKAGE_VERSION})")
endif()
message(STATUS "fake_owl_air: using LLVM ${LLVM_PACKAGE_VERSION} from ${LLVM_DIR}")

# The clang of the same LLVM, for compiling device code to IR (fakeOwl's
# Metal backend)
set(FAKE_OWL_AIR_CLANG "${LLVM_TOOLS_BINARY_DIR}/clang++" CACHE FILEPATH
    "clang that compiles device code to IR for fake_owl_air (LLVM ${LLVM_PACKAGE_VERSION} or older)")

add_executable(fake_owl_air
  main.cpp
  Prepare.cpp
  AddressSpaces.cpp
  AirWriter.cpp
)
target_include_directories(fake_owl_air SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
separate_arguments(llvmDefinitions NATIVE_COMMAND ${LLVM_DEFINITIONS})
target_compile_definitions(fake_owl_air PRIVATE ${llvmDefinitions})
target_compile_features(fake_owl_air PRIVATE cxx_std_17)
if (NOT LLVM_ENABLE_RTTI)
  target_compile_options(fake_owl_air PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/GR-> $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fno-rtti>)
endif()

if (LLVM_LINK_LLVM_DYLIB)
  target_link_libraries(fake_owl_air PRIVATE LLVM)
else()
  llvm_map_components_to_libnames(llvmLibs core demangle irreader passes support)
  target_link_libraries(fake_owl_air PRIVATE ${llvmLibs})
endif()
