set(CONFIGURE_FAKE_OWL_DIR ${CMAKE_CURRENT_LIST_DIR} CACHE INTERNAL "")

# Metal backend: compiles device code to a metallib (clang to IR with the
# OptiX API on runtime calls, fake_owl_air, Apple's metal), linked with
# fakeOwl's GPU runtime; returns its path in resultVar
function(fake_owl_compile_metal targetName file resultVar linkLibraries)
    get_filename_component(source ${file} ABSOLUTE)
    set(base ${CMAKE_CURRENT_BINARY_DIR}/${targetName})

    # fakeOwl's own build, or an installed fakeOwl (owlConfig.cmake)
    if (TARGET fake_owl_air)
        set(airTool $<TARGET_FILE:fake_owl_air>)
        set(airDepends fake_owl_air)
    else()
        set(airTool ${FAKE_OWL_AIR_EXECUTABLE})
        set(airDepends ${FAKE_OWL_AIR_EXECUTABLE})
    endif()
    if (TARGET owl)
        set(includes "$<TARGET_PROPERTY:owl,INTERFACE_INCLUDE_DIRECTORIES>")
    else()
        set(includes ${FAKE_OWL_INCLUDE_DIRS})
    endif()
    get_directory_property(dirIncludes INCLUDE_DIRECTORIES)
    list(APPEND includes ${dirIncludes})
    # Compile definitions as for the CPU backends' device code targets:
    # the directory's and those the link libraries pass on
    set(defines)
    get_directory_property(dirDefines COMPILE_DEFINITIONS)
    foreach(d ${dirDefines})
        list(APPEND defines -D${d})
    endforeach()
    foreach(lib ${linkLibraries})
        if (TARGET ${lib})
            list(APPEND includes "$<TARGET_PROPERTY:${lib},INTERFACE_INCLUDE_DIRECTORIES>")
            set(libDefines "$<TARGET_PROPERTY:${lib},INTERFACE_COMPILE_DEFINITIONS>")
            list(APPEND defines "$<$<BOOL:${libDefines}>:-D$<JOIN:${libDefines},$<SEMICOLON>-D>>")
        endif()
    endforeach()

    # NDEBUG as CMake's build types give it to host code (asserts
    # would need a runtime function Metal doesn't have)
    list(APPEND defines "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-DNDEBUG>")

    set(fakeOwlCudaArch 600)
    if (DEFINED FAKE_OWL_CUDA_ARCH)
        set(fakeOwlCudaArch ${FAKE_OWL_CUDA_ARCH})
    endif()
    execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE sdk OUTPUT_STRIP_TRAILING_WHITESPACE)

    # The headers the device code includes: from clang's dependency file
    # (IMPLICIT_DEPENDS misses them, e.g. with -include)
    set(depfileArgs IMPLICIT_DEPENDS CXX ${source})
    set(depfileFlags)
    if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.20)
        set(depfileArgs DEPFILE ${base}.d)
        set(depfileFlags -MD -MF ${base}.d -MT ${base}.metallib)
    endif()

    add_custom_command(
        OUTPUT ${base}.metallib
        COMMAND ${FAKE_OWL_AIR_CLANG} -x c++ -std=c++17 -O2 -fexceptions -fno-rtti -isysroot ${sdk}
                -D__CUDA_ARCH__=${fakeOwlCudaArch} -DFAKE_OWL_DEVICE_IR ${defines} -include cuda_runtime.h
                "-I$<JOIN:${includes},;-I>" ${depfileFlags} -S -emit-llvm ${source} -o ${base}.ll
        COMMAND ${airTool} ${base}.ll -o ${base}.air.ll --optix
        COMMAND xcrun -sdk macosx metal -c ${FAKE_OWL_METAL_TARGET} -Wno-override-module ${base}.air.ll -o ${base}.air
        COMMAND xcrun -sdk macosx metal ${FAKE_OWL_METAL_TARGET} ${FAKE_OWL_METAL_RUNTIME} ${base}.air -o ${base}.metallib
        DEPENDS ${source} ${airDepends} ${FAKE_OWL_METAL_RUNTIME}
        ${depfileArgs}
        COMMENT "Compiling ${file} for Metal"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
    add_custom_target(${targetName} ALL DEPENDS ${base}.metallib)
    if (TARGET fakeOwlMetalRuntime)
        add_dependencies(${targetName} fakeOwlMetalRuntime)
    endif()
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

    # The embedded file names the device code; with one configuration,
    # it is copied by a command that depends on the device code target,
    # so that targets using it build the device code first
    if (multiConfig)
        set(generated_file ${embedded_file})
    else()
        set(generated_file ${embedded_file}.in)
    endif()

    file(
        GENERATE OUTPUT ${generated_file}
        CONTENT
"#ifdef __cplusplus
extern \"C\" {
#endif

const unsigned char ${output_var}[] = \"${embedded_lib}\";

#ifdef __cplusplus
}
#endif"
    )

    if (NOT multiConfig)
        add_custom_command(
            OUTPUT ${embedded_file}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${generated_file} ${embedded_file}
            DEPENDS ${generated_file} ${targetName}
            VERBATIM
        )
    endif()

    set(${output_var} ${embedded_file})

endmacro()
