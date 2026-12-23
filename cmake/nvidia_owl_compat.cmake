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
#
# With -DFAKE_OWL_CUDA=ON, it stands in for the CUDA toolkit, for projects
# that look for it (needs clang or Emscripten):
#
#   - check_language(CUDA) and enable_language(CUDA) succeed, and
#     find_package(CUDAToolkit) provides (empty) runtime libraries;
#   - .cu files are compiled as nvcc does: once as host code, and once with
#     __CUDA_ARCH__ defined, as device code. Kernel launches run the kernels
#     of the latter (see launchDeviceKernel() in fake/cuda.h), on the GPU
#     with the WebGPU backend. Host code may declare kernels only, and the
#     device code need not compile as host code;
#   - kernel launches in headers (macros) are rewritten, too: in headers next
#     to .cu files, and those listed in FAKE_OWL_KERNEL_HEADERS;
#   - if the project adds NVIDIA's OWL with add_subdirectory(), the package
#     is used in its place, also where OWL's include directory is used.

cmake_minimum_required(VERSION 3.24)

# Loaded twice: as a top-level include, before the first project() has enabled
# any language, and again as CMAKE_PROJECT_INCLUDE after it, to import the
# package
get_property(_fake_owl_compat_loaded GLOBAL PROPERTY FAKE_OWL_NVIDIA_COMPAT_LOADED)
if (_fake_owl_compat_loaded)
  # Installed (next to owlConfig.cmake): import the package
  if (NOT TARGET owl::owl AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/owlConfig.cmake")
    # (this one, not another in CMAKE_PREFIX_PATH)
    find_package(owl REQUIRED CONFIG PATHS "${CMAKE_CURRENT_LIST_DIR}" NO_DEFAULT_PATH)
    if (NOT OWL_IS_FAKE)
      message(FATAL_ERROR "nvidia_owl_compat.cmake: the owl package found is not fakeOwl")
    endif()
  endif()
  if (TARGET owl::owl AND NOT TARGET owl::owl_static)
    add_library(owl::owl_static ALIAS owl::owl)
  endif()
  if (FAKE_OWL_CUDA)
    list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/nvidia_compat")
    list(REMOVE_DUPLICATES CMAKE_MODULE_PATH)
  endif()
  return()
endif()
set_property(GLOBAL PROPERTY FAKE_OWL_NVIDIA_COMPAT_LOADED TRUE)
set_property(GLOBAL PROPERTY FAKE_OWL_REWRITE_LAUNCHES
  "${CMAKE_CURRENT_LIST_DIR}/fake_owl_rewrite_launches.cmake")
set(CMAKE_PROJECT_INCLUDE "${CMAKE_CURRENT_LIST_FILE}")

option(FAKE_OWL_CUDA "Stand in for the CUDA toolkit, and run kernels' device code" OFF)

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
    if (FAKE_OWL_CUDA)
      # A C++ file that includes the source, whose properties (LANGUAGE
      # CUDA, nvcc's options) the project may set at any time
      get_filename_component(input ${source} ABSOLUTE)
      get_filename_component(name ${source} NAME)
      set(source "${CMAKE_CURRENT_BINARY_DIR}/fakeOwlDevicePrograms/${name}.cpp")
      file(CONFIGURE OUTPUT "${source}" CONTENT "#include \"${input}\"\n")
    elseif (ext STREQUAL ".cu")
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

  set(scriptArgs)
  if (FAKE_OWL_CUDA)
    string(MD5 hash "${output}")
    set(kernelModule fakeOwlKernels_${hash})
    set_source_files_properties("${output}" PROPERTIES FAKE_OWL_KERNEL_MODULE ${kernelModule})
    set(scriptArgs -DDEVICE_KERNELS=ON -DKERNEL_MODULE=${kernelModule})
  endif()
  if (CMAKE_SIZEOF_VOID_P EQUAL 4)
    list(APPEND scriptArgs -DHOST_32BIT=ON)
  endif()

  get_property(script GLOBAL PROPERTY FAKE_OWL_REWRITE_LAUNCHES)
  add_custom_command(OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND} -DINPUT=${input} -DOUTPUT=${output} ${scriptArgs} -P ${script}
    DEPENDS "${input}" "${script}"
    COMMENT "Rewriting kernel launches in ${rel}"
    VERBATIM)

  foreach(property COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FLAGS INCLUDE_DIRECTORIES)
    get_source_file_property(value "${input}" ${property})
    if (NOT value STREQUAL "NOTFOUND")
      if (property STREQUAL "COMPILE_OPTIONS")
        # (nvcc's own options)
        list(FILTER value EXCLUDE REGEX "^(-|--)(expt-|extended-lambda|rdc|cuda|Xcudafe|gpu-)")
      endif()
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
  if (FAKE_OWL_CUDA)
    # As nvcc: CUDA's headers are found, and the runtime's comes first.
    # (compat/cuda: replacements of headers of CUDA libraries)
    set_property(SOURCE "${output}" APPEND PROPERTY COMPILE_OPTIONS
      -include cuda_runtime.h -ivfsoverlay "${CMAKE_BINARY_DIR}/fakeOwlKernelHeaders/overlay.yaml")
    _fake_owl_include_dirs(includeDirs)
    set_property(SOURCE "${output}" APPEND PROPERTY INCLUDE_DIRECTORIES
      ${includeDirs})
  endif()
endfunction()

# fakeOwl's include directories (compat/cuda first)
function(_fake_owl_include_dirs result)
  get_target_property(dirs owl::owl INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(aliased owl::owl ALIASED_TARGET)
  if (aliased)
    set(dirs "$<TARGET_PROPERTY:owl::owl,INTERFACE_INCLUDE_DIRECTORIES>")
    get_target_property(sourceDir ${aliased} SOURCE_DIR)
    get_filename_component(compat "${sourceDir}/../include/owl/fakeOwl/compat/cuda" ABSOLUTE)
  else()
    foreach(dir ${dirs})
      if (EXISTS "${dir}/compat/cuda")
        set(compat "${dir}/compat/cuda")
      endif()
    endforeach()
  endif()
  set(${result} "${compat}" ${dirs} PARENT_SCOPE)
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
          get_filename_component(input "${source}" ABSOLUTE)
          _fake_owl_rewrite_launches("${source}" source)
          set(changed TRUE)
          if (FAKE_OWL_CUDA)
            # The file's device code
            get_source_file_property(kernelModule "${source}" FAKE_OWL_KERNEL_MODULE)
            fake_owl_compile_kernels(${target} "${source}" ${kernelModule} kernels)
            list(APPEND newSources "${kernels}")
            get_filename_component(dir "${input}" DIRECTORY)
            set_property(GLOBAL APPEND PROPERTY FAKE_OWL_KERNEL_DIRS "${dir}")
          endif()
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
    if (FAKE_OWL_CUDA)
      _fake_owl_enable_cuda()
    else()
      cmake_language(DEFER CALL _fake_owl_compile_directory_cu)
    endif()
  endif()
  _project(${_fake_owl_project_args})
endmacro()

if (NOT FAKE_OWL_CUDA)
  return()
endif()

#--- the CUDA toolkit ------------------------------------------------------

# (values projects check)
set(CMAKE_CUDA_COMPILER fakeOwl CACHE INTERNAL "")
set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "")
set_property(GLOBAL PROPERTY FAKE_OWL_COMPAT_DIR "${CMAKE_CURRENT_LIST_DIR}")

# From now on, .cu files of every directory are compiled (targets may be
# created before their files are declared CUDA files)
macro(_fake_owl_enable_cuda)
  get_property(_fake_owl_cuda_enabled GLOBAL PROPERTY FAKE_OWL_CUDA_ENABLED)
  if (NOT _fake_owl_cuda_enabled)
    set_property(GLOBAL PROPERTY FAKE_OWL_CUDA_ENABLED TRUE)
    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _fake_owl_finish_cuda)
  endif()
endmacro()

macro(_fake_owl_defer_directory)
  get_property(_fake_owl_cuda_enabled GLOBAL PROPERTY FAKE_OWL_CUDA_ENABLED)
  get_property(_fake_owl_deferred DIRECTORY PROPERTY FAKE_OWL_DEFERRED)
  if (_fake_owl_cuda_enabled AND NOT _fake_owl_deferred)
    set_property(DIRECTORY PROPERTY FAKE_OWL_DEFERRED TRUE)
    cmake_language(DEFER CALL _fake_owl_compile_directory_cu)
  endif()
endmacro()

macro(enable_language)
  set(_fake_owl_languages ${ARGV})
  if ("CUDA" IN_LIST _fake_owl_languages)
    list(REMOVE_ITEM _fake_owl_languages CUDA)
    _fake_owl_enable_cuda()
  endif()
  if (_fake_owl_languages AND NOT _fake_owl_languages STREQUAL "OPTIONAL")
    _enable_language(${_fake_owl_languages})
  endif()
endmacro()

macro(add_library)
  _add_library(${ARGV})
  _fake_owl_defer_directory()
endmacro()

macro(add_executable)
  _add_executable(${ARGV})
  _fake_owl_defer_directory()
endmacro()

# NVIDIA's OWL: the package instead
macro(add_subdirectory)
  get_filename_component(_fake_owl_subdir "${ARGV0}" ABSOLUTE)
  if (TARGET owl::owl AND EXISTS "${_fake_owl_subdir}/owl/cmake/embed_ptx.cmake")
    message(STATUS "Using fakeOwl in place of ${_fake_owl_subdir}")
    set_property(GLOBAL APPEND PROPERTY FAKE_OWL_REPLACED_DIRS "${_fake_owl_subdir}")
    # The version of OWL that fakeOwl's headers are based on
    _fake_owl_base_version(OWL_VERSION)
  else()
    _add_subdirectory(${ARGV})
  endif()
endmacro()

function(_fake_owl_base_version result)
  _fake_owl_include_dirs(dirs)
  foreach(dir ${dirs})
    if (EXISTS "${dir}/fake/version.h")
      file(STRINGS "${dir}/fake/version.h" lines REGEX "FAKE_OWL_BASE_OWL_VERSION_(MAJOR|MINOR|PATCH) ")
      string(REGEX REPLACE "[^;]* ([0-9]+)" "\\1" version "${lines}")
      string(REPLACE ";" "." version "${version}")
      set(${result} "${version}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
endfunction()

function(_fake_owl_all_targets dir result)
  get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(subdir ${subdirs})
    _fake_owl_all_targets("${subdir}" more)
    list(APPEND targets ${more})
  endforeach()
  set(${result} "${targets}" PARENT_SCOPE)
endfunction()

# At the end of the project
function(_fake_owl_finish_cuda)
  # Uses of the include directory of the OWL that was replaced
  get_property(replacedDirs GLOBAL PROPERTY FAKE_OWL_REPLACED_DIRS)
  if (replacedDirs)
    _fake_owl_all_targets("${CMAKE_SOURCE_DIR}" targets)
    _fake_owl_include_dirs(owlDirs)
    foreach(target ${targets})
      foreach(property INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES)
        get_target_property(dirs ${target} ${property})
        set(newDirs)
        set(changed FALSE)
        foreach(dir ${dirs})
          string(REGEX REPLACE "/+$" "" plain "${dir}")
          foreach(replaced ${replacedDirs})
            if (plain STREQUAL "${replaced}/include")
              set(dir ${owlDirs})
              set(changed TRUE)
            endif()
          endforeach()
          list(APPEND newDirs ${dir})
        endforeach()
        if (changed)
          set_property(TARGET ${target} PROPERTY ${property} "${newDirs}")
        endif()
      endforeach()
    endforeach()
  endif()

  # Headers with kernel launches (in macros), next to .cu files: the .cu files
  # are compiled with an overlay that has rewritten ones in their place
  get_property(dirs GLOBAL PROPERTY FAKE_OWL_KERNEL_DIRS)
  list(REMOVE_DUPLICATES dirs)
  set(headers ${FAKE_OWL_KERNEL_HEADERS})
  foreach(dir ${dirs})
    file(GLOB candidates "${dir}/*.h" "${dir}/*.hpp" "${dir}/*.cuh")
    foreach(header ${candidates})
      file(STRINGS "${header}" launches REGEX "<<<" LIMIT_COUNT 1)
      if (launches)
        list(APPEND headers "${header}")
      endif()
    endforeach()
  endforeach()
  get_property(script GLOBAL PROPERTY FAKE_OWL_REWRITE_LAUNCHES)
  set(overlayDir "${CMAKE_BINARY_DIR}/fakeOwlKernelHeaders")
  set(entries)
  foreach(header ${headers})
    set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
    string(MD5 hash "${header}")
    get_filename_component(name "${header}" NAME)
    set(output "${overlayDir}/${hash}/${name}")
    execute_process(COMMAND ${CMAKE_COMMAND} -DINPUT=${header} -DOUTPUT=${output}.new -DDEVICE_KERNELS=ON -P ${script}
      COMMAND_ERROR_IS_FATAL ANY)
    file(COPY_FILE "${output}.new" "${output}" ONLY_IF_DIFFERENT)
    if (entries)
      string(APPEND entries ",")
    endif()
    string(APPEND entries "\n  { \"type\": \"file\", \"name\": \"${header}\", \"external-contents\": \"${output}\" }")
  endforeach()
  # (dependency files name the original headers, on which the rewritten
  # ones depend: see CMAKE_CONFIGURE_DEPENDS)
  file(CONFIGURE OUTPUT "${overlayDir}/overlay.yaml" CONTENT
"{ \"version\": 0, \"use-external-names\": false, \"roots\": [${entries}
] }
" @ONLY)
endfunction()
