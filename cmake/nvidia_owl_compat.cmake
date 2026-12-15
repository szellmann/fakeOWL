# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# Builds projects written for NVIDIA's OWL against fakeOwl, without changing
# them. Load it with the project's first project() call:
#
#   cmake -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<fakeOwl>/lib/cmake/owl/nvidia_owl_compat.cmake ...
#
# (CMake 3.24 or newer; it uses CMAKE_PROJECT_INCLUDE itself, use
# CMAKE_PROJECT_<name>_INCLUDE for further includes.) It provides what such
# projects get from OWL's own CMake code:
#
#   - the targets owl::owl and owl::owl_static (projects that add OWL with
#     add_subdirectory() only if owl::owl does not exist yet skip that);
#   - embed_ptx(), with OWL's signature: compiles the device code with the
#     host compiler, as fake_owl_compile_and_embed() does, and provides
#     the embedded symbols (<source name>_ptx by default) in OUTPUT_TARGET.
#
# It also makes project(... LANGUAGES ... CUDA) work without a CUDA
# compiler: CUDA is dropped from the languages, and the project's .cu
# files are compiled as C++.

cmake_minimum_required(VERSION 3.24)

# Loaded twice: as a top-level include, before the first project() has enabled
# any language, and again as CMAKE_PROJECT_INCLUDE after it, to import the
# package
get_property(_fake_owl_compat_loaded GLOBAL PROPERTY FAKE_OWL_NVIDIA_COMPAT_LOADED)
if (_fake_owl_compat_loaded)
  if (NOT TARGET owl::owl)
    find_package(owl REQUIRED CONFIG HINTS "${CMAKE_CURRENT_LIST_DIR}")
    if (NOT OWL_IS_FAKE)
      message(FATAL_ERROR "nvidia_owl_compat.cmake: the owl package found is not fakeOwl")
    endif()
  endif()
  if (NOT TARGET owl::owl_static)
    add_library(owl::owl_static ALIAS owl::owl)
  endif()
  return()
endif()
set_property(GLOBAL PROPERTY FAKE_OWL_NVIDIA_COMPAT_LOADED TRUE)
set(CMAKE_PROJECT_INCLUDE "${CMAKE_CURRENT_LIST_FILE}")

# Compile a .cu file as C++ (fakeOwl's CUDA headers stand in for CUDA's)
function(fake_owl_compile_cu_as_cxx file)
  set_source_files_properties(${file} PROPERTIES LANGUAGE CXX)
  if (MSVC)
    set_property(SOURCE ${file} APPEND PROPERTY COMPILE_OPTIONS /TP)
  else()
    set_property(SOURCE ${file} APPEND PROPERTY COMPILE_OPTIONS -x c++)
  endif()
endfunction()

function(embed_ptx)
  set(oneArgs OUTPUT_TARGET PTX_TARGET)
  set(multiArgs PTX_LINK_LIBRARIES SOURCES EMBEDDED_SYMBOL_NAMES)
  cmake_parse_arguments(EMBED_PTX "" "${oneArgs}" "${multiArgs}" ${ARGN})

  if (EMBED_PTX_EMBEDDED_SYMBOL_NAMES)
    list(LENGTH EMBED_PTX_EMBEDDED_SYMBOL_NAMES numNames)
    list(LENGTH EMBED_PTX_SOURCES numSources)
    if (NOT numNames EQUAL numSources)
      message(FATAL_ERROR
        "embed_ptx(): the number of names passed as EMBEDDED_SYMBOL_NAMES must "
        "match the number of files in SOURCES.")
    endif()
  else()
    set(EMBED_PTX_EMBEDDED_SYMBOL_NAMES)
    foreach(source ${EMBED_PTX_SOURCES})
      get_filename_component(name ${source} NAME_WE)
      list(APPEND EMBED_PTX_EMBEDDED_SYMBOL_NAMES ${name}_ptx)
    endforeach()
  endif()

  set(embeddedFiles)
  set(deviceTargets)
  foreach(source symbol IN ZIP_LISTS EMBED_PTX_SOURCES EMBED_PTX_EMBEDDED_SYMBOL_NAMES)
    get_filename_component(ext ${source} LAST_EXT)
    if (ext STREQUAL ".cu")
      fake_owl_compile_cu_as_cxx(${source})
    endif()
    # a macro: sets targetName to the device code library it creates
    fake_owl_compile_and_embed(${symbol} ${source}
      LINK_LIBRARIES ${EMBED_PTX_PTX_LINK_LIBRARIES})
    list(APPEND embeddedFiles ${${symbol}})
    list(APPEND deviceTargets ${targetName})
  endforeach()

  # The embedded symbols only hold the device libraries' paths: depend on
  # them, so they are built (and their errors fail the build) first
  add_library(${EMBED_PTX_OUTPUT_TARGET} STATIC ${embeddedFiles})
  add_dependencies(${EMBED_PTX_OUTPUT_TARGET} ${deviceTargets})
endfunction()

# project(): drop CUDA from the languages; at the end of the directory, compile
# the .cu files of its targets as C++
function(_fake_owl_compile_directory_cu_as_cxx)
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target ${targets})
    get_target_property(type ${target} TYPE)
    if (type STREQUAL "INTERFACE_LIBRARY")
      continue()
    endif()
    get_target_property(sources ${target} SOURCES)
    foreach(source ${sources})
      get_filename_component(ext "${source}" LAST_EXT)
      if (ext STREQUAL ".cu")
        get_source_file_property(lang "${source}" LANGUAGE)
        if (NOT lang STREQUAL "CXX")
          fake_owl_compile_cu_as_cxx("${source}")
        endif()
      endif()
    endforeach()
  endforeach()
endfunction()

macro(project)
  set(_fake_owl_project_args ${ARGV})
  list(FIND _fake_owl_project_args CUDA _fake_owl_cuda_index)
  if (NOT _fake_owl_cuda_index EQUAL -1)
    list(REMOVE_AT _fake_owl_project_args ${_fake_owl_cuda_index})
    cmake_language(DEFER CALL _fake_owl_compile_directory_cu_as_cxx)
  endif()
  _project(${_fake_owl_project_args})
endmacro()
