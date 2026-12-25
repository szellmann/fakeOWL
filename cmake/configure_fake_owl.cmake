set(CONFIGURE_FAKE_OWL_DIR ${CMAKE_CURRENT_LIST_DIR} CACHE INTERNAL "")

# FAKE_OWL_METAL_DEVICE_PAYLOAD (default: FAKE_OWL_CUDA): pointers that
# programs pass in ray payloads may point to buffers, not only to the stack
# of the ray generation program (Metal has different pointers for the two)

# FAKE_OWL_METAL_RELAXED_MATH (default: OFF): device code may reorder
# floating point operations and use approximate division and math functions,
# similar to nvcc's --use_fast_math (but infinities and NaNs still work).
# Results change slightly

# Metal backend: how clang may optimize device code's math. Fused
# multiply-adds are always on, also across statements, as with nvcc (-fmad)
function(_fake_owl_metal_math_flags result)
    set(flags -ffp-contract=fast)
    if (FAKE_OWL_METAL_RELAXED_MATH)
        list(APPEND flags -fno-math-errno -fno-trapping-math -fno-signed-zeros
                          -fassociative-math -freciprocal-math -fapprox-func)
    endif()
    set(${result} ${flags} PARENT_SCOPE)
endfunction()

# The C++ standard of device code: the project's, but at least C++17
function(_fake_owl_device_std result target)
    set(std ${CMAKE_CXX_STANDARD})
    if (target)
        get_target_property(targetStd ${target} CXX_STANDARD)
        if (targetStd)
            set(std ${targetStd})
        endif()
    endif()
    if (NOT std OR std LESS 17 OR std EQUAL 98)
        set(std 17)
    endif()
    set(${result} ${std} PARENT_SCOPE)
endfunction()

# (the tool, from fakeOwl's own build or an installed fakeOwl)
macro(_fake_owl_air_tool)
    if (TARGET fake_owl_air)
        set(airTool $<TARGET_FILE:fake_owl_air>)
        set(airDepends fake_owl_air)
    else()
        set(airTool ${FAKE_OWL_AIR_EXECUTABLE})
        set(airDepends ${FAKE_OWL_AIR_EXECUTABLE})
    endif()
endmacro()

# Metal backend: the kernels of a .cu file (host code, see
# fake_owl_compile_kernels), a metallib as device programs' are
function(fake_owl_compile_kernels_metal target file symbol base arch)
    _fake_owl_air_tool()
    set(payload)
    if (FAKE_OWL_METAL_DEVICE_PAYLOAD OR (FAKE_OWL_CUDA AND NOT DEFINED FAKE_OWL_METAL_DEVICE_PAYLOAD))
        set(payload --device-payload)
    endif()
    _fake_owl_device_std(std ${target})
    _fake_owl_metal_math_flags(mathFlags)
    execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE sdk OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(includes "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>")
    set(defines "$<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS>")
    get_source_file_property(options ${file} COMPILE_OPTIONS)
    get_source_file_property(fileIncludes ${file} INCLUDE_DIRECTORIES)
    if (NOT options)
        set(options)
    endif()
    set(fileFlags)
    if (fileIncludes)
        foreach(dir ${fileIncludes})
            list(APPEND fileFlags "$<$<BOOL:${dir}>:-I$<JOIN:${dir},$<SEMICOLON>-I>>")
        endforeach()
    endif()
    # (the file's host code is compiled, too, with the C++ library that the
    # host compiler uses)
    add_custom_command(
        OUTPUT ${base}.c
        BYPRODUCTS ${base}.metallib
        COMMAND ${FAKE_OWL_AIR_CLANG} -x c++ -std=c++${std} -O2 ${mathFlags} -fexceptions -fdeclspec
                -isysroot ${sdk} -nostdinc++ -isystem ${sdk}/usr/include/c++/v1
                -D__CUDA_ARCH__=${arch} -DFAKE_OWL_DEVICE_IR "$<$<BOOL:${defines}>:-D$<JOIN:${defines},$<SEMICOLON>-D>>"
                "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-DNDEBUG>"
                ${options} ${fileFlags} "$<$<BOOL:${includes}>:-I$<JOIN:${includes},$<SEMICOLON>-I>>"
                -w -MD -MF ${base}.d -MT ${base}.c -S -emit-llvm ${file} -o ${base}.ll
        COMMAND ${airTool} ${base}.ll -o ${base}.air.ll --optix ${payload} --kernels ${base}.c ${symbol} ${base}.metallib
        COMMAND xcrun -sdk macosx metal -c ${FAKE_OWL_METAL_TARGET} -Wno-override-module ${base}.air.ll -o ${base}.air
        COMMAND xcrun -sdk macosx metal ${FAKE_OWL_METAL_TARGET} ${FAKE_OWL_METAL_RUNTIME} ${base}.air -o ${base}.metallib
        DEPENDS ${file} ${airDepends} ${FAKE_OWL_METAL_RUNTIME}
        DEPFILE ${base}.d
        COMMENT "Compiling the kernels of ${file} for Metal"
        COMMAND_EXPAND_LISTS
        VERBATIM)
endfunction()

# Metal backend: compiles device code to a metallib (clang to IR with the
# OptiX API on runtime calls, fake_owl_air, Apple's metal), linked with
# fakeOwl's GPU runtime; returns its path in resultVar
function(fake_owl_compile_metal targetName file resultVar linkLibraries)
    get_filename_component(source ${file} ABSOLUTE)
    set(base ${CMAKE_CURRENT_BINARY_DIR}/${targetName})

    _fake_owl_air_tool()
    set(payload)
    if (FAKE_OWL_METAL_DEVICE_PAYLOAD OR (FAKE_OWL_CUDA AND NOT DEFINED FAKE_OWL_METAL_DEVICE_PAYLOAD))
        set(payload --device-payload)
    endif()
    _fake_owl_device_std(std "")
    _fake_owl_metal_math_flags(mathFlags)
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
        COMMAND ${FAKE_OWL_AIR_CLANG} -x c++ -std=c++${std} -O2 ${mathFlags} -fexceptions -fno-rtti -fdeclspec -isysroot ${sdk}
                -D__CUDA_ARCH__=${fakeOwlCudaArch} -DFAKE_OWL_DEVICE_IR ${defines} -include cuda_runtime.h
                "-I$<JOIN:${includes},;-I>" ${depfileFlags} -S -emit-llvm ${source} -o ${base}.ll
        COMMAND ${airTool} ${base}.ll -o ${base}.air.ll --optix ${payload}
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

# (what compiles of device code for WebGPU use)
macro(_fake_owl_webgpu_options)
    # Levels of traces in programs that run in a trace (WGSL has no
    # recursion: the functions involved are copied per level)
    if (NOT DEFINED FAKE_OWL_WEBGPU_MAX_TRACE_DEPTH)
        set(FAKE_OWL_WEBGPU_MAX_TRACE_DEPTH 2)
    endif()
    # Device code is inlined more than clang's own threshold (225) does,
    # which leaves larger functions as calls whose arguments go through the
    # stack (private memory, slow on GPUs); what __noinline__ marks stays
    # out of line. (Inlining all of it, as CUDA's compiler does, makes
    # large kernels too big to compile: Visionaray's path tracer takes 35
    # MB of WGSL with 100000, 3.7 MB with 5000, which traces as fast.)
    # CUDA projects' programs may be much larger (barney's hit programs
    # sample textures in about a hundred places): clang's threshold, and
    # functions shared from a smaller size on (--outline-budget), without
    # which the GPU's compiler takes minutes
    if (NOT DEFINED FAKE_OWL_WEBGPU_INLINE_THRESHOLD)
        if (FAKE_OWL_CUDA)
            set(FAKE_OWL_WEBGPU_INLINE_THRESHOLD 225)
        else()
            set(FAKE_OWL_WEBGPU_INLINE_THRESHOLD 5000)
        endif()
    endif()
    if (NOT DEFINED FAKE_OWL_WEBGPU_OUTLINE_BUDGET)
        if (FAKE_OWL_CUDA)
            set(FAKE_OWL_WEBGPU_OUTLINE_BUDGET 10000)
        else()
            set(FAKE_OWL_WEBGPU_OUTLINE_BUDGET 40000)
        endif()
    endif()
    # (compiles that record the stack frame layout, see the script)
    set(_fakeOwlFramesCompile ${CONFIGURE_FAKE_OWL_DIR}/fake_owl_compile_frames.cmake)

    find_program(FAKE_OWL_WASM_LD wasm-ld
        HINTS "${EMSCRIPTEN_ROOT_PATH}/../llvm/bin" "${EMSCRIPTEN_ROOT_PATH}/llvm/bin" "${EMSCRIPTEN_ROOT_PATH}/../bin")
    if (NOT FAKE_OWL_WASM_LD)
        message(FATAL_ERROR "wasm-ld not found (set FAKE_OWL_WASM_LD)")
    endif()
endmacro()

# WebGPU backend: the kernels of a .cu file (host code, see
# fake_owl_compile_kernels), as WGSL
function(fake_owl_compile_kernels_webgpu target file symbol base arch)
    _fake_owl_webgpu_options()
    _fake_owl_device_std(std ${target})
    set(includes "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>")
    set(defines "$<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS>")
    get_source_file_property(options ${file} COMPILE_OPTIONS)
    get_source_file_property(fileIncludes ${file} INCLUDE_DIRECTORIES)
    if (NOT options)
        set(options)
    endif()
    set(fileFlags)
    if (fileIncludes)
        foreach(dir ${fileIncludes})
            list(APPEND fileFlags "$<$<BOOL:${dir}>:-I$<JOIN:${dir},$<SEMICOLON>-I>>")
        endforeach()
    endif()
    # (the file's host code is compiled, too: with exceptions, which
    # Emscripten ignores by default. The linker drops it.)
    add_custom_command(
        OUTPUT ${base}.c
        COMMAND ${CMAKE_COMMAND} -DRECORD=${base}.frames.yaml -P ${_fakeOwlFramesCompile} --
                ${CMAKE_CXX_COMPILER} -x c++ -std=c++${std} -O2 -fdeclspec
                -mllvm -inline-threshold=${FAKE_OWL_WEBGPU_INLINE_THRESHOLD}
                -D__CUDA_ARCH__=${arch} -DFAKE_OWL_DEVICE_IR "$<$<BOOL:${defines}>:-D$<JOIN:${defines},$<SEMICOLON>-D>>"
                "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-DNDEBUG>"
                ${options} ${fileFlags} "$<$<BOOL:${includes}>:-I$<JOIN:${includes},$<SEMICOLON>-I>>"
                -w -MD -MF ${base}.d -MT ${base}.c -c ${file} -o ${base}.o
        COMMAND ${FAKE_OWL_WASM_LD} ${base}.o ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME} -o ${base}.wasm
                --no-entry --export-if-defined=__heap_base --allow-undefined --global-base=3758096384 -z stack-size=0
        COMMAND ${FAKE_OWL_WGSL_EXECUTABLE} ${base}.wasm --runtime ${FAKE_OWL_WEBGPU_RUNTIME}
                --frame-layout ${base}.frames.yaml --frame-layout ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}.frames.yaml
                --outline-budget ${FAKE_OWL_WEBGPU_OUTLINE_BUDGET} ${FAKE_OWL_WEBGPU_TRANSLATOR_FLAGS} -o ${base}.wgsl --kernels ${symbol} ${base}.c
        DEPENDS ${file} ${FAKE_OWL_WGSL_EXECUTABLE} ${FAKE_OWL_WEBGPU_RUNTIME} ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}
        DEPFILE ${base}.d
        COMMENT "Compiling the kernels of ${file} for WebGPU"
        COMMAND_EXPAND_LISTS
        VERBATIM)
endfunction()

# WebGPU backend: compiles device code to WGSL (em++ to a wasm32 object,
# wasm-ld with the module's data at the device data base, fake_owl_wgsl
# with the GPU runtime); the result, in resultVar, is a C file that defines
# varName as the module's text
function(fake_owl_compile_webgpu targetName file varName resultVar linkLibraries)
    _fake_owl_webgpu_options()
    _fake_owl_device_std(std "")
    # (CUDA projects' headers may throw in host code)
    set(languageFlags -fdeclspec)
    if (NOT FAKE_OWL_CUDA)
        list(APPEND languageFlags -fno-exceptions -fno-rtti)
    endif()
    get_filename_component(source ${file} ABSOLUTE)
    set(base ${CMAKE_CURRENT_BINARY_DIR}/${targetName})

    if (TARGET owl)
        set(includes "$<TARGET_PROPERTY:owl,INTERFACE_INCLUDE_DIRECTORIES>")
    else()
        set(includes ${FAKE_OWL_INCLUDE_DIRS})
    endif()
    get_directory_property(dirIncludes INCLUDE_DIRECTORIES)
    list(APPEND includes ${dirIncludes})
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
    list(APPEND defines "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-DNDEBUG>")

    set(fakeOwlCudaArch 600)
    if (DEFINED FAKE_OWL_CUDA_ARCH)
        set(fakeOwlCudaArch ${FAKE_OWL_CUDA_ARCH})
    endif()
    set(depfileArgs IMPLICIT_DEPENDS CXX ${source})
    set(depfileFlags)
    if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.20)
        set(depfileArgs DEPFILE ${base}.d)
        set(depfileFlags -MD -MF ${base}.d -MT ${base}_embedded.c)
    endif()

    # 3758096384: the device data base (0xE0000000, see fake_owl_wgsl)
    add_custom_command(
        OUTPUT ${base}_embedded.c
        COMMAND ${CMAKE_COMMAND} -DRECORD=${base}.frames.yaml -P ${_fakeOwlFramesCompile} --
                ${CMAKE_CXX_COMPILER} -x c++ -std=c++${std} -O2 ${languageFlags}
                -mllvm -inline-threshold=${FAKE_OWL_WEBGPU_INLINE_THRESHOLD}
                -D__CUDA_ARCH__=${fakeOwlCudaArch} -DFAKE_OWL_DEVICE_IR ${defines} -include cuda_runtime.h
                "-I$<JOIN:${includes},;-I>" ${depfileFlags} -c ${source} -o ${base}.o
        COMMAND ${FAKE_OWL_WASM_LD} ${base}.o ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME} -o ${base}.wasm
                --no-entry --export-all --allow-undefined --global-base=3758096384 -z stack-size=0
        COMMAND ${FAKE_OWL_WGSL_EXECUTABLE} ${base}.wasm --runtime ${FAKE_OWL_WEBGPU_RUNTIME}
                --frame-layout ${base}.frames.yaml --frame-layout ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}.frames.yaml
                --max-trace-depth ${FAKE_OWL_WEBGPU_MAX_TRACE_DEPTH} --outline-budget ${FAKE_OWL_WEBGPU_OUTLINE_BUDGET} ${FAKE_OWL_WEBGPU_TRANSLATOR_FLAGS}
                -o ${base}.wgsl --embed ${varName} ${base}_embedded.c
        DEPENDS ${source} ${FAKE_OWL_WGSL_EXECUTABLE} ${FAKE_OWL_WEBGPU_RUNTIME} ${FAKE_OWL_WEBGPU_DEVICE_RUNTIME}
        ${depfileArgs}
        COMMENT "Compiling ${file} for WebGPU"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
    add_custom_target(${targetName} ALL DEPENDS ${base}_embedded.c)
    set(${resultVar} ${base}_embedded.c PARENT_SCOPE)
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

    if (FAKE_OWL_BACKEND STREQUAL "webgpu")
        # embeds the module's text itself (below: its path otherwise)
        fake_owl_compile_webgpu(${targetName} ${file} ${output_var} embedded_wgsl "${ARG_LINK_LIBRARIES}")
    elseif (FAKE_OWL_BACKEND STREQUAL "metal")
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

    if (FAKE_OWL_BACKEND STREQUAL "webgpu")
        set(${output_var} ${embedded_wgsl})
    else()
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
    endif()

endmacro()

# Compiles the device code of a .cu file of a target (its generated C++ file,
# see nvidia_owl_compat.cmake) to a kernel module; resultVar is set to a C
# file that defines symbol as its FakeOwlKernelModule (see fake/cuda.h). Uses
# the target's include directories, definitions and options.
function(fake_owl_compile_kernels target file symbol resultVar)
    get_filename_component(name ${file} NAME_WE)
    set(kernelsTarget ${target}_${name}_kernels)
    set(base ${CMAKE_CURRENT_BINARY_DIR}/${kernelsTarget})
    set(${resultVar} ${base}.c PARENT_SCOPE)

    set(fakeOwlCudaArch 600)
    if (DEFINED FAKE_OWL_CUDA_ARCH)
        set(fakeOwlCudaArch ${FAKE_OWL_CUDA_ARCH})
    endif()

    if (FAKE_OWL_BACKEND STREQUAL "webgpu")
        fake_owl_compile_kernels_webgpu(${target} ${file} ${symbol} ${base} ${fakeOwlCudaArch})
        return()
    elseif (FAKE_OWL_BACKEND STREQUAL "metal")
        fake_owl_compile_kernels_metal(${target} ${file} ${symbol} ${base} ${fakeOwlCudaArch})
        return()
    endif()

    add_library(${kernelsTarget} SHARED EXCLUDE_FROM_ALL ${file})
    target_include_directories(${kernelsTarget} PRIVATE $<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>)
    target_compile_definitions(${kernelsTarget} PRIVATE
        $<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS> __CUDA_ARCH__=${fakeOwlCudaArch})
    target_compile_options(${kernelsTarget} PRIVATE $<TARGET_PROPERTY:${target},COMPILE_OPTIONS>
        -ffunction-sections -fdata-sections)
    get_target_property(std ${target} CXX_STANDARD)
    if (std)
        set_target_properties(${kernelsTarget} PROPERTIES CXX_STANDARD ${std} CXX_STANDARD_REQUIRED ON)
    endif()
    # Only kernels are exported (__global__): the host code of the file, and
    # what it needs from elsewhere, is dropped
    set_target_properties(${kernelsTarget} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    if (APPLE)
        target_link_options(${kernelsTarget} PRIVATE -Wl,-undefined,dynamic_lookup -Wl,-dead_strip)
        set(appleNm -DAPPLE_NM=ON)
    else()
        target_link_options(${kernelsTarget} PRIVATE -Wl,--gc-sections)
    endif()
    target_link_libraries(${kernelsTarget} PRIVATE owl::owl)

    find_program(FAKE_OWL_CXXFILT NAMES c++filt llvm-cxxfilt REQUIRED)
    add_custom_command(OUTPUT ${base}.c
        COMMAND ${CMAKE_COMMAND} -DLIBRARY=$<TARGET_FILE:${kernelsTarget}> -DSYMBOL=${symbol} -DOUTPUT=${base}.c
                -DNM=${CMAKE_NM} -DCXXFILT=${FAKE_OWL_CXXFILT} ${appleNm}
                -P ${CONFIGURE_FAKE_OWL_DIR}/fake_owl_embed_kernels.cmake
        DEPENDS ${kernelsTarget} ${CONFIGURE_FAKE_OWL_DIR}/fake_owl_embed_kernels.cmake
        COMMENT "Embedding the kernels of ${name}"
        VERBATIM)
endfunction()
