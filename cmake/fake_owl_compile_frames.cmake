## Runs a WebGPU device compile that also records the stack frame layout
## (LLVM's stack-frame-layout analysis: each function's frame objects, by
## offset and size) for fake_owl_wgsl (see --frame-layout): the record is
## only written with the analysis' remarks on, which this drops from the
## compiler's output (other diagnostics are passed on).
##
## Usage: cmake -DRECORD=<file.yaml> -P fake_owl_compile_frames.cmake -- <compiler> <arguments>...

set(command)
set(started OFF)
math(EXPR last "${CMAKE_ARGC} - 1")
foreach(i RANGE 1 ${last})
  if (started)
    list(APPEND command "${CMAKE_ARGV${i}}")
  elseif ("${CMAKE_ARGV${i}}" STREQUAL "--")
    set(started ON)
  endif()
endforeach()
if (NOT command OR NOT RECORD)
  message(FATAL_ERROR "Usage: cmake -DRECORD=<file.yaml> -P fake_owl_compile_frames.cmake -- <compiler> <arguments>...")
endif()

execute_process(
  COMMAND ${command} -fsave-optimization-record -foptimization-record-file=${RECORD}
          -foptimization-record-passes=stack-frame-layout -Rpass-analysis=stack-frame-layout
  RESULT_VARIABLE result
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err)

# Diagnostics start with "<file>:<line>:<column>: <kind>:" (or "<file>: <kind>:"):
# the lines of remarks, up to the next diagnostic, are dropped
string(REPLACE ";" "\\;" err "${err}")
string(REPLACE "\n" ";" lines "${err}")
set(kept "")
set(dropping OFF)
foreach(line IN LISTS lines)
  if (line MATCHES "^[^ ].*: (remark|warning|error|fatal error|note): ")
    if (CMAKE_MATCH_1 STREQUAL "remark")
      set(dropping ON)
    else()
      set(dropping OFF)
    endif()
  elseif (line MATCHES "^[0-9]+ (remark|warning|error)s? generated")
    set(line "")
  endif()
  if (NOT dropping AND NOT line STREQUAL "")
    string(APPEND kept "${line}\n")
  endif()
endforeach()
if (out)
  message("${out}")
endif()
if (kept)
  message("${kept}")
endif()
if (NOT result EQUAL 0)
  message(FATAL_ERROR "The compiler failed (${result})")
endif()
