# Image tests: samples that render without a window are run and their
# PNGs compared against reference images (references/), with a tolerance
# for noise, see imgcmp.cpp. Run with ctest --test-dir <build>/tests (in
# Release builds; the path tracing samples are slow in Debug).

# Only here: some samples have add_test() calls of their own (from OWL),
# which would be enabled otherwise (and fail with CMake 4)
enable_testing()

add_executable(fake_owl_imgcmp imgcmp.cpp)
target_include_directories(fake_owl_imgcmp PRIVATE ${PROJECT_SOURCE_DIR}/samples/common/3rdParty)
if (MSVC)
    target_compile_definitions(fake_owl_imgcmp PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# Samples that build their scene with <random> distributions get different
# scenes with different standard libraries: references/ has the scenes of
# libstdc++ and MSVC's STL (they agree), references/libc++/ those of libc++
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
    #include <cstddef>
    #ifndef _LIBCPP_VERSION
    #error not libc++
    #endif
    int main() { return 0; }
    " FAKE_OWL_HAVE_LIBCXX)

function(fake_owl_add_image_test sample_target output_file)
    get_filename_component(name ${output_file} NAME_WE)
    set(reference ${CMAKE_CURRENT_SOURCE_DIR}/references/${output_file})
    if (FAKE_OWL_HAVE_LIBCXX AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/references/libc++/${output_file})
        set(reference ${CMAKE_CURRENT_SOURCE_DIR}/references/libc++/${output_file})
    endif()
    add_test(NAME image_${name}
        COMMAND ${CMAKE_COMMAND}
            -DSAMPLE=$<TARGET_FILE:${sample_target}>
            -DOUTPUT=${output_file}
            -DREFERENCE=${reference}
            -DIMGCMP=$<TARGET_FILE:fake_owl_imgcmp>
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/${name}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_image_test.cmake)
    set_tests_properties(image_${name} PROPERTIES LABELS image TIMEOUT 1800)
    if (WIN32)
        # Samples and device code need owl.dll
        set_tests_properties(image_${name} PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:owl>")
    endif()
endfunction()

fake_owl_add_image_test(sample05-rtow s05-rtow.png)

# Nested instances, which the Embree backend does not support yet
if (FAKE_OWL_BACKEND STREQUAL "visionaray")
    fake_owl_add_image_test(sample08-sierpinski s08-sierpinski.png)
endif()

# Not an image test: checks the pixels of a launch with programs of
# several modules itself
add_subdirectory(multiModule)
