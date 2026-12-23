# Copyright 2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# Rewrites the CUDA kernel launches of a source file into C++ that
# fakeOwl's fake/cuda.h runs on the CPU:
#
#   kernel<<<config>>>(args)
#     -> fake::launchKernel(fake::LaunchConfig(config),
#                           [&](auto&... a) { kernel(a...); }, args)
#
# or, with -DDEVICE_KERNELS=ON, into C++ that runs the kernel's device code:
#
#     -> fake::launchDeviceKernel<&kernel>(fake::LaunchConfig(config), args)
#
# Usage: cmake -DINPUT=<file.cu> -DOUTPUT=<file> [-DDEVICE_KERNELS=ON]
#              [-DKERNEL_MODULE=<symbol>] -P fake_owl_rewrite_launches.cmake
#
# - KERNEL_MODULE: the FakeOwlKernelModule generated from the file's device
#   code, which the host code then registers;
# - "<<<" and ">>>" may contain whitespace (e.g. "< << >> >"), line breaks
#   included;
# - the kernel is a (qualified, templated) name, e.g. ns::kernel<float>; in
#   macros also one with pasted tokens, and lines may be continued with "\\";
# - ">>>" closes the configuration only outside parentheses, brackets and
#   braces;
# - line numbers stay the same, and a #line directive makes the compiler
#   report the original file;
# - with -DHOST_32BIT=ON (Emscripten's wasm32), static_assert()s that size_t
#   or pointers have 8 bytes are dropped: CUDA has no 32 bit hosts, with
#   fakeOwl's WebGPU backend host and device both are;
# - anything else, e.g. "<<<" in a string, is kept as it is.

cmake_minimum_required(VERSION 3.24)

if (NOT DEFINED INPUT OR NOT DEFINED OUTPUT)
  message(FATAL_ERROR "usage: cmake -DINPUT=<file> -DOUTPUT=<file> -P ${CMAKE_CURRENT_LIST_FILE}")
endif()

# (whitespace includes "\\", which outside of literals only continues lines)
set(ws "[ \t\r\n\\]*")
set(ident "[A-Za-z_][A-Za-z0-9_]*(##[A-Za-z0-9_]+)*")
set(kernelRegex "((::${ws})?${ident}(${ws}::${ws}${ident})*(${ws}<[^<>;(){}]*>)?)(${ws})$")

# The newlines in a string
function(newlines_of str result)
  string(REGEX REPLACE "[^\n]" "" nl "${str}")
  set(${result} "${nl}" PARENT_SCOPE)
endfunction()

# Whether str has as many closing as opening parentheses, brackets, braces
# (in a bracket expression, "]" is literal only right after "[^")
function(balanced str result)
  set(${result} TRUE PARENT_SCOPE)
  string(REGEX REPLACE "[^(]" "" open0 "${str}")
  string(REGEX REPLACE "[^)]" "" close0 "${str}")
  string(REGEX REPLACE "[^[]" "" open1 "${str}")
  string(REGEX REPLACE "[^]]" "" close1 "${str}")
  string(REGEX REPLACE "[^{]" "" open2 "${str}")
  string(REGEX REPLACE "[^}]" "" close2 "${str}")
  foreach(i 0 1 2)
    string(LENGTH "${open${i}}" numOpen)
    string(LENGTH "${close${i}}" numClose)
    if (NOT numOpen EQUAL numClose)
      set(${result} FALSE PARENT_SCOPE)
      return()
    endif()
  endforeach()
endfunction()

file(READ "${INPUT}" rest)
if (HOST_32BIT)
  string(REGEX REPLACE
    "static_assert${ws}\\(${ws}sizeof${ws}\\(${ws}(std::)?(size_t|void${ws}\\*)${ws}\\)${ws}==${ws}8${ws}(,${ws}\"[^\"\n]*\")?${ws}\\)"
    "static_assert(true, \"\")" rest "${rest}")
endif()
set(out "#line 1 \"${INPUT}\"\n")

while (TRUE)
  string(REGEX MATCH "<${ws}<${ws}<" opener "${rest}")
  if (opener STREQUAL "")
    break()
  endif()
  # the leftmost occurrence of the matched text is the match
  string(FIND "${rest}" "${opener}" pos)
  string(LENGTH "${opener}" openerLength)
  string(SUBSTRING "${rest}" 0 ${pos} prefix)
  math(EXPR afterOpener "${pos} + ${openerLength}")
  string(SUBSTRING "${rest}" ${afterOpener} -1 tail)

  set(ok FALSE)

  # The kernel: the name right before "<<<"
  string(REGEX MATCH "${kernelRegex}" kernelMatch "${prefix}")
  set(kernel "${CMAKE_MATCH_1}")
  set(wsBefore "${CMAKE_MATCH_7}")
  if (NOT kernelMatch STREQUAL "" AND NOT kernel MATCHES "(^|[^A-Za-z0-9_])operator$")

    # The configuration: up to the first ">>>" outside of (), [] and {}
    set(searched 0)
    set(config "")
    while (TRUE)
      string(SUBSTRING "${tail}" ${searched} -1 window)
      string(REGEX MATCH ">${ws}>${ws}>" closer "${window}")
      if (closer STREQUAL "")
        break()
      endif()
      string(FIND "${window}" "${closer}" closePos)
      math(EXPR closePos "${searched} + ${closePos}")
      string(SUBSTRING "${tail}" 0 ${closePos} candidate)
      balanced("${candidate}" isBalanced)
      if (isBalanced)
        set(config "${candidate}")
        string(LENGTH "${closer}" closerLength)
        math(EXPR afterCloser "${closePos} + ${closerLength}")
        string(SUBSTRING "${tail}" ${afterCloser} -1 args)
        # the argument list must follow
        if (args MATCHES "^(${ws})\\((${ws})(\\)?)")
          set(ok TRUE)
          set(wsAfter "${CMAKE_MATCH_1}")
          set(wsInside "${CMAKE_MATCH_2}")
          set(emptyArgs "${CMAKE_MATCH_3}")
          string(LENGTH "${CMAKE_MATCH_1}(${CMAKE_MATCH_2}" skip)
          string(SUBSTRING "${args}" ${skip} -1 args)
        endif()
        break()
      endif()
      math(EXPR searched "${closePos} + 1")
    endwhile()
  endif()

  if (NOT ok)
    # Not a launch: keep the first "<" and search on after it
    math(EXPR keep "${pos} + 1")
    string(SUBSTRING "${rest}" 0 ${keep} kept)
    string(APPEND out "${kept}")
    string(SUBSTRING "${rest}" ${keep} -1 rest)
    continue()
  endif()

  string(LENGTH "${prefix}" prefixLength)
  string(LENGTH "${kernelMatch}" kernelMatchLength)
  math(EXPR keep "${prefixLength} - ${kernelMatchLength}")
  string(SUBSTRING "${prefix}" 0 ${keep} prefix)

  if (DEVICE_KERNELS)
    # Whitespace stays where it is (in macros, with its backslashes)
    string(APPEND out "${prefix}fake::launchDeviceKernel<&${kernel}${wsBefore}>(fake::LaunchConfig(${config})")
    if (emptyArgs STREQUAL "")
      string(APPEND out ", ")
    endif()
    string(APPEND out "${wsAfter}${wsInside}")
    set(rest "${args}")
    continue()
  endif()

  # Keep the line numbers: the newlines of everything dropped go after
  # the rewritten text
  newlines_of("${kernel}${wsBefore}${opener}${closer}${wsAfter}${wsInside}" nl)
  string(APPEND out "${prefix}fake::launchKernel(fake::LaunchConfig(${config}), "
                    "[&](auto&... fakeOwlArgs) { ${kernel}(fakeOwlArgs...); }")
  if (emptyArgs STREQUAL "")
    string(APPEND out ", ")
  endif()
  string(APPEND out "${nl}")
  set(rest "${args}")
endwhile()

string(APPEND out "${rest}")
if (KERNEL_MODULE)
  string(APPEND out "
#ifndef __CUDA_ARCH__
extern \"C\" const FakeOwlKernelModule ${KERNEL_MODULE};
static const int ${KERNEL_MODULE}_registered = fakeOwlRegisterKernels(&${KERNEL_MODULE});
#endif
")
endif()
file(WRITE "${OUTPUT}" "${out}")
