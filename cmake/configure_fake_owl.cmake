set(CONFIGURE_FAKE_OWL_DIR ${CMAKE_CURRENT_LIST_DIR} CACHE INTERNAL "")

# Metal backend: compiles device code to a metallib (clang to IR with the
# OptiX API on runtime calls, fake_owl_air, Apple's metal), linked with
# fakeOwl's GPU runtime; returns its path in resultVar
function(fake_owl_compile_metal targetName file resultVar linkLibraries)
    get_filename_component(source ${file} ABSOLUTE)
    set(base ${CMAKE_CURRENT_BINARY_DIR}/${targetName})

    set(includes "$<TARGET_PROPERTY:owl,INTERFACE_INCLUDE_DIRECTORIES>")
    get_directory_property(dirIncludes INCLUDE_DIRECTORIES)
    list(APPEND includes ${dirIncludes})
    foreach(lib ${linkLibraries})
        if (TARGET ${lib})
            list(APPEND includes "$<TARGET_PROPERTY:${lib},INTERFACE_INCLUDE_DIRECTORIES>")
        endif()
    endforeach()

    set(fakeOwlCudaArch 600)
    if (DEFINED FAKE_OWL_CUDA_ARCH)
        set(fakeOwlCudaArch ${FAKE_OWL_CUDA_ARCH})
    endif()
    execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE sdk OUTPUT_STRIP_TRAILING_WHITESPACE)

    add_custom_command(
        OUTPUT ${base}.metallib
        COMMAND ${FAKE_OWL_AIR_CLANG} -std=c++17 -O2 -fno-exceptions -fno-rtti -isysroot ${sdk}
                -D__CUDA_ARCH__=${fakeOwlCudaArch} -DFAKE_OWL_DEVICE_IR -include cuda_runtime.h
                "-I$<JOIN:${includes},;-I>" -S -emit-llvm ${source} -o ${base}.ll
        COMMAND fake_owl_air ${base}.ll -o ${base}.air.ll --optix
        COMMAND xcrun -sdk macosx metal -c -Wno-override-module ${base}.air.ll -o ${base}.air
        COMMAND xcrun -sdk macosx metal ${FAKE_OWL_METAL_RUNTIME} ${base}.air -o ${base}.metallib
        DEPENDS ${source} fake_owl_air ${FAKE_OWL_METAL_RUNTIME}
        IMPLICIT_DEPENDS CXX ${source}
        COMMENT "Compiling ${file} for Metal"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
    add_custom_target(${targetName} ALL DEPENDS ${base}.metallib)
    add_dependencies(${targetName} fakeOwlMetalRuntime)
    set(${resultVar} ${base}.metallib PARENT_SCOPE)
endfunction()

macro(fake_owl_compile_and_embed output_var file)

    set(multiArgs LINK_LIBRARIES)
    cmake_parse_arguments(ARG "" "" "${multiArgs}" ${ARGN})

    get_filename_component(basefile ${file} NAME)
    set(targetName ${basefile})

    if (TARGET ${targetName})
        message("Target ${targetName} exists. Creating unique name to satisfy cmake...")
    endif()

    while (TARGET ${targetName})
        set(targetName ${targetName}X)
    endwhile()
    message("Adding target: ${targetName}")

    if (FAKE_OWL_BACKEND STREQUAL "metal")
        fake_owl_compile_metal(${targetName} ${file} embedded_lib "${ARG_LINK_LIBRARIES}")
    else()
        add_library(${targetName} SHARED ${file})
        set_target_properties(${targetName} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
        # Compile like nvcc's device pass: with __CUDA_ARCH__ defined, and with
        # (fakeOwl's) cuda_runtime.h included first, so that it comes before
        # any header that checks __CUDACC__ or __CUDA_ARCH__
        set(fakeOwlCudaArch 600)
        if (DEFINED FAKE_OWL_CUDA_ARCH)
            set(fakeOwlCudaArch ${FAKE_OWL_CUDA_ARCH})
        endif()
        target_compile_definitions(${targetName} PRIVATE __CUDA_ARCH__=${fakeOwlCudaArch})
        if (MSVC)
            target_compile_options(${targetName} PRIVATE /FIcuda_runtime.h)
        else()
            target_compile_options(${targetName} PRIVATE "SHELL:-include cuda_runtime.h")
        endif()
        set_target_properties(${targetName} PROPERTIES LINKER_LANGUAGE "CXX")
        set_source_files_properties(${targetName} PROPERTIES LANGUAGE "CXX")
        target_link_libraries(${targetName} ${fakeOwl_LIBRARY} ${ARG_LINK_LIBRARIES})
        if (MSVC)
            target_sources(${targetName} PRIVATE "${CONFIGURE_FAKE_OWL_DIR}/optix_launch_params_shim.cpp")
        endif()
        #set_property(TARGET ${targetName} PROPERTY INTERPROCEDURAL_OPTIMIZATION True)
        #set_property(TARGET ${targetName} PROPERTY COMPILE_FLAGS "-lto")
        set(embedded_lib "$<TARGET_FILE:${targetName}>")
    endif()

    # One file per configuration only where there are several (Visual
    # Studio, Xcode): with $<CONFIG> in the path, CMake 4 fails to find the
    # file when another target's TARGET_FILE (e.g. in add_test()) is
    # evaluated
    get_property(multiConfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if (multiConfig)
        set(embedded_file ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/fakeOwl_${targetName}_embedded.c)
    else()
        set(embedded_file ${CMAKE_CURRENT_BINARY_DIR}/fakeOwl_${targetName}_embedded.c)
    endif()

    file(
        GENERATE OUTPUT ${embedded_file}
        CONTENT
"#ifdef __cplusplus
extern \"C\" {
#endif

const unsigned char ${output_var}[] = \"${embedded_lib}\";

#ifdef __cplusplus
}
#endif"
    )

    set(${output_var} ${embedded_file})

endmacro()
