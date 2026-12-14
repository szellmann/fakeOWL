# Detects the SIMD instruction set the compiler can target and enables it
# for a target: AVX2, else SSE4.1 (x86-64), else NEON (64-bit ARM, where it
# is on by default). Modeled on anari-visionaray's SetTargetArch.cmake.
#
# Sets FAKE_OWL_WITH_AVX2, FAKE_OWL_WITH_SSE4_1 or FAKE_OWL_WITH_ARM_NEON on
# the target, and FAKE_OWL_SIMD_ISA (AVX2|SSE4_1|ARM_NEON|none) in the
# caller's scope.

include(CheckCXXSourceCompiles)

function(fake_owl_check_cxx_source_compiles_with_flags SRC FLGS OUT_VAR)
  set(prev_flags "${CMAKE_REQUIRED_FLAGS}")
  set(CMAKE_REQUIRED_FLAGS "${FLGS}")
  check_cxx_source_compiles("${SRC}" ${OUT_VAR})
  set(CMAKE_REQUIRED_FLAGS "${prev_flags}")
endfunction()

function(fake_owl_set_target_arch TARGET)
  if (MSVC)
    set(SSE4_1_FLAGS "/arch:AVX2") # also enables SSE4.1
    set(AVX2_FLAGS "/arch:AVX2")
  else()
    set(SSE4_1_FLAGS "-msse4.1")
    set(AVX2_FLAGS "-mavx2")
  endif()

  # The checks only compile on the matching architecture (no main() otherwise)
  fake_owl_check_cxx_source_compiles_with_flags("
    #if defined(__x86_64__) || defined(_M_X64)
    #include <smmintrin.h>
    int main() {
      __m128i a = _mm_set1_epi32(1);
      __m128i b = _mm_set1_epi32(1);
      __m128i c = _mm_mullo_epi32(a, b);
      return 0;
    }
    #endif
    " ${SSE4_1_FLAGS} FAKE_OWL_SSE4_1_SUPPORTED)

  fake_owl_check_cxx_source_compiles_with_flags("
    #if defined(__x86_64__) || defined(_M_X64)
    #include <immintrin.h>
    int main() {
      __m256 v = _mm256_set1_ps(1.f);
      return 0;
    }
    #endif
    " ${AVX2_FLAGS} FAKE_OWL_AVX2_SUPPORTED)

  # NEON is enabled by default on 64-bit ARM
  check_cxx_source_compiles("
    #if defined(__ARM_NEON) || defined(__ARM_NEON__)
    #include <arm_neon.h>
    int main() {
      float32x4_t v = vdupq_n_f32(1.f);
      return 0;
    }
    #endif
    " FAKE_OWL_ARM_NEON_SUPPORTED)

  if (FAKE_OWL_AVX2_SUPPORTED)
    target_compile_options(${TARGET} PRIVATE ${AVX2_FLAGS})
    target_compile_definitions(${TARGET} PRIVATE FAKE_OWL_WITH_AVX2=1)
    set(FAKE_OWL_SIMD_ISA AVX2 PARENT_SCOPE)
  elseif (FAKE_OWL_SSE4_1_SUPPORTED)
    target_compile_options(${TARGET} PRIVATE ${SSE4_1_FLAGS})
    target_compile_definitions(${TARGET} PRIVATE FAKE_OWL_WITH_SSE4_1=1)
    set(FAKE_OWL_SIMD_ISA SSE4_1 PARENT_SCOPE)
  elseif (FAKE_OWL_ARM_NEON_SUPPORTED)
    target_compile_definitions(${TARGET} PRIVATE FAKE_OWL_WITH_ARM_NEON=1)
    set(FAKE_OWL_SIMD_ISA ARM_NEON PARENT_SCOPE)
  else()
    set(FAKE_OWL_SIMD_ISA none PARENT_SCOPE)
  endif()
endfunction()
