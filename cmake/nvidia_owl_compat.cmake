# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# Builds projects written for NVIDIA's OWL against fakeOwl, without changing
# them. Load it with the project's first project() call, from an installed
# fakeOwl:
#
#   cmake -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<fakeOwl>/lib/cmake/owl/nvidia_owl_compat.cmake ...
#
# or from a fakeOwl source tree that the project adds with add_subdirectory()
# (e.g. in place of its OWL submodule):
#
#   cmake -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<fakeOwl source>/cmake/nvidia_owl_compat.cmake ...
#
# (CMake 3.24 or newer; it uses CMAKE_PROJECT_INCLUDE itself, use
# CMAKE_PROJECT_<name>_INCLUDE for further includes.) It provides what such
# projects get from OWL's own CMake code:
#
#   - the targets owl::owl and owl::owl_static (projects that add OWL with
#     add_subdirectory() only if owl::owl does not exist yet skip that;
#     from a source tree, they come from that add_subdirectory());
#   - embed_ptx(), with OWL's signature: compiles the device code with the
#     host compiler, as fake_owl_compile_and_embed() does, and provides
#     the embedded symbols (<source name>_ptx by default) in OUTPUT_TARGET.
#
# It also makes project(... LANGUAGES ... CUDA) work without a CUDA
# compiler: CUDA is dropped from the languages, and the project's .cu
# files are compiled as C++. Host code .cu files are compiled from a copy
# in which fake_owl_rewrite_launches.cmake has turned kernel launches
# (kernel<<<grid, block>>>(args)) into C++ that runs them on the CPU.

cmake_minimum_required(VERSION 3.24)

# Loaded twice: as a top-level include, before the first project() has enabled
# any language, and again as CMAKE_PROJECT_INCLUDE after it, to import the
# package
get_property(_fake_owl_compat_loaded GLOBAL PROPERTY FAKE_OWL_NVIDIA_COMPAT_LOADED)
if (_fake_owl_compat_loaded)
  # Installed (next to owlConfig.cmake): import the package
  if (NOT TARGET owl::owl AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/owlConfig.cmake")
    find_package(owl REQUIRED CONFIG HINTS "${CMAKE_CURRENT_LIST_DIR}")
    if (NOT OWL_IS_FAKE)
      message(FATAL_ERROR "nvidia_owl_compat.cmake: the owl package found is not fakeOwl")
    endif()
  endif()
  if (TARGET owl::owl AND NOT TARGET owl::owl_static)
    add_library(owl::owl_static ALIAS owl::owl)
  endif()
  return()
endif()
set_property(GLOBAL PROPERTY FAKE_OWL_NVIDIA_COMPAT_LOADED TRUE)
set_property(GLOBAL PROPERTY FAKE_OWL_REWRITE_LAUNCHES
  "${CMAKE_CURRENT_LIST_DIR}/fake_owl_rewrite_launches.cmake")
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

# Host code .cu file: generate the C++ file to compile in its place, with
# the kernel launches rewritten, and set result to its path
function(_fake_owl_rewrite_launches source result)
  get_filename_component(input "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  file(RELATIVE_PATH rel "${CMAKE_CURRENT_SOURCE_DIR}" "${input}")
  if (rel MATCHES "^\\.\\./" OR IS_ABSOLUTE "${rel}")
    string(MD5 hash "${input}")
    get_filename_component(name "${input}" NAME)
    set(rel "${hash}/${name}")
  endif()
  set(output "${CMAKE_CURRENT_BINARY_DIR}/fakeOwlHostCode/${rel}.cpp")
  set(${result} "${output}" PARENT_SCOPE)

  # once per directory (the file may be in several targets)
  get_property(done DIRECTORY PROPERTY FAKE_OWL_REWRITTEN_SOURCES)
  if ("${output}" IN_LIST done)
    return()
  endif()
  set_property(DIRECTORY APPEND PROPERTY FAKE_OWL_REWRITTEN_SOURCES "${output}")

  get_property(script GLOBAL PROPERTY FAKE_OWL_REWRITE_LAUNCHES)
  add_custom_command(OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND} -DINPUT=${input} -DOUTPUT=${output} -P ${script}
    DEPENDS "${input}" "${script}"
    COMMENT "Rewriting kernel launches in ${rel}"
    VERBATIM)

  foreach(property COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FLAGS INCLUDE_DIRECTORIES)
    get_source_file_property(value "${input}" ${property})
    if (NOT value STREQUAL "NOTFOUND")
      set_property(SOURCE "${output}" PROPERTY ${property} "${value}")
    endif()
  endforeach()
  # #include "file" from the original's directory, before other directories
  get_filename_component(dir "${input}" DIRECTORY)
  if (MSVC)
    set_property(SOURCE "${output}" APPEND PROPERTY INCLUDE_DIRECTORIES "${dir}")
  else()
    set_property(SOURCE "${output}" APPEND PROPERTY COMPILE_OPTIONS "-iquote${dir}")
  endif()
endfunction()

# project(): drop CUDA from the languages; at the end of the directory,
# compile the .cu files of its targets as C++. Device code .cu files are
# already C++ then (embed_ptx() made them), host code .cu files are
# replaced with the C++ files _fake_owl_rewrite_launches() generates.
function(_fake_owl_compile_directory_cu)
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target ${targets})
    get_target_property(type ${target} TYPE)
    if (NOT type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY)$")
      continue()
    endif()
    get_target_property(sources ${target} SOURCES)
    set(newSources)
    set(changed FALSE)
    foreach(source ${sources})
      get_filename_component(ext "${source}" LAST_EXT)
      if (ext STREQUAL ".cu" AND NOT source MATCHES "\\$<")
        get_source_file_property(lang "${source}" LANGUAGE)
        if (NOT lang STREQUAL "CXX")
          _fake_owl_rewrite_launches("${source}" source)
          set(changed TRUE)
        endif()
      endif()
      list(APPEND newSources "${source}")
    endforeach()
    if (changed)
      set_property(TARGET ${target} PROPERTY SOURCES "${newSources}")
    endif()
  endforeach()
endfunction()

macro(project)
  set(_fake_owl_project_args ${ARGV})
  list(FIND _fake_owl_project_args CUDA _fake_owl_cuda_index)
  if (NOT _fake_owl_cuda_index EQUAL -1)
    list(REMOVE_AT _fake_owl_project_args ${_fake_owl_cuda_index})
    cmake_language(DEFER CALL _fake_owl_compile_directory_cu)
  endif()
  _project(${_fake_owl_project_args})
endmacro()
