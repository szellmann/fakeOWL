# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# Builds and installs one of a project's ANARI libraries under another name,
# without changing the project; e.g. barney_optix as barney_owl_metal, so
# that builds with different fakeOwl backends can be loaded side by side:
#
#   cmake "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<fakeOwl>/lib/cmake/owl/nvidia_owl_compat.cmake;<fakeOwl>/lib/cmake/owl/anari_library_name.cmake"
#         -DANARI_LIBRARY_FROM=barney_optix -DANARI_LIBRARY_TO=barney_owl_metal ...
#
# The target anari_library_<from> then makes libanari_library_<to>, with the
# entry point ANARI looks for. It is the only thing that gets installed: the
# project's own install() calls are ignored. (Give each fakeOwl its own
# library name, too: -DFAKE_OWL_LIBRARY_NAME=owl_metal)

get_property(_anari_library_name_loaded GLOBAL PROPERTY ANARI_LIBRARY_NAME_LOADED)
if (_anari_library_name_loaded)
  return()
endif()
set_property(GLOBAL PROPERTY ANARI_LIBRARY_NAME_LOADED TRUE)

if (NOT ANARI_LIBRARY_FROM OR NOT ANARI_LIBRARY_TO)
  message(FATAL_ERROR "anari_library_name.cmake: set ANARI_LIBRARY_FROM and ANARI_LIBRARY_TO")
endif()

macro(install)
endmacro()

function(_anari_library_rename)
  set(target anari_library_${ANARI_LIBRARY_FROM})
  if (NOT TARGET ${target})
    message(FATAL_ERROR "anari_library_name.cmake: the project has no target ${target}")
  endif()
  set(source "${CMAKE_BINARY_DIR}/${ANARI_LIBRARY_TO}_entrypoint.cpp")
  file(CONFIGURE OUTPUT "${source}" @ONLY CONTENT [[
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
extern "C" void* anari_library_@ANARI_LIBRARY_FROM@_new_library(void*, void*, const void*);
extern "C" EXPORT void* anari_library_@ANARI_LIBRARY_TO@_new_library(void* library, void* callback, const void* user)
{
    return anari_library_@ANARI_LIBRARY_FROM@_new_library(library, callback, user);
}
]])
  target_sources(${target} PRIVATE "${source}")
  include(GNUInstallDirs)
  # Installed, it finds ANARI in the prefix, and this fakeOwl where it is
  # (CMake does not add directories in the build tree itself)
  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME anari_library_${ANARI_LIBRARY_TO}
    INSTALL_RPATH "${CMAKE_INSTALL_FULL_LIBDIR};$<TARGET_FILE_DIR:owl::owl>")
  _install(TARGETS ${target}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _anari_library_rename)
