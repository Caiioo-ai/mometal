cmake_minimum_required(VERSION 3.24)

# Target macOS 15.0 unless the caller chooses otherwise. Without this the host SDK's version becomes the
# minimum, which breaks older systems and folds @available guards. Must be set before project().
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS deployment version" FORCE)
endif()

project(mometal VERSION 0.1.0 LANGUAGES C CXX OBJCXX ASM)

execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE MOMETAL_GIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT MOMETAL_GIT_HASH)
    set(MOMETAL_GIT_HASH "unknown")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(MOMETAL_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cli
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ane
    ${CMAKE_CURRENT_SOURCE_DIR}/src/server
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen4
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen38
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/inkling2
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/lfm3
    ${CMAKE_CURRENT_SOURCE_DIR}/src/spec
    ${CMAKE_CURRENT_SOURCE_DIR}/src/blocks
    ${CMAKE_CURRENT_SOURCE_DIR}/src/text
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders
)

# ------------------------------------------------------------------------------
# Strict 4-target library DAG:
#   1. mometal_host    (100% pure C++20: sampler, tokenizer, chat templates, server; zero ObjC++/Metal)
#   2. mometal_runtime (ObjC++ Apple framework bridge: Metal HAL, safetensors, vision, ANE, blocks, spec)
#   3. mometal_models  (model backends & DFlash 2 drafter)
#   4. mometal         (CLI executable)
# Plus an INTERFACE `mometal_core` alias so existing tests/tools linking `mometal_core` remain seamless.
# ------------------------------------------------------------------------------
add_library(mometal_host STATIC
    src/core/quant_spec.cpp
    src/core/sampler.cpp
    src/text/tokenizer.cpp
    src/text/chat_templates.cpp
    src/server/server.cpp
)

add_library(mometal_runtime STATIC
    src/core/safetensors.mm
    src/core/tile_cache.mm
    src/core/metal_ctx.mm
    src/core/vision.mm
    src/ane/ane_runtime.mm
    src/ane/ane_mlp.mm
    src/ane/ane_share.mm
    src/ane/ane_builder.mm
    src/spec/bitscreen_head.mm
    src/spec/logit_compact.mm
    src/blocks/linear_exec.mm
    src/blocks/gdn_exec.mm
    src/blocks/attn_exec.mm
)

add_library(mometal_models STATIC
    src/core/runtime.mm
    src/models/dflash.mm
    src/models/qwen4/qwen4_branches.mm
    src/models/qwen4/qwen4_load.mm
    src/models/qwen4/qwen4_forward.mm
    src/models/qwen4/qwen4_spec.mm
    src/models/qwen4/qwen4_state.mm
    src/models/qwen4/qwen4_hc.mm
    src/models/qwen4/qwen4_loop.mm
    src/models/qwen4/qwen4_moe.mm
    src/models/qwen4/qwen4_ple.mm
    src/models/qwen4/qwen4_qsa.mm
    src/models/qwen4/qwen4_ane.mm
    src/models/qwen38/qwen38_load.mm
    src/models/qwen38/qwen38_forward.mm
    src/models/qwen38/qwen38_spec.mm
    src/models/qwen38/qwen38_state.mm
    src/models/inkling2/inkling2.mm
    src/models/lfm3/lfm3.mm
)

target_include_directories(mometal_host PUBLIC ${MOMETAL_INCLUDE_DIRS})
target_include_directories(mometal_runtime PUBLIC ${MOMETAL_INCLUDE_DIRS})
target_include_directories(mometal_models PUBLIC ${MOMETAL_INCLUDE_DIRS})

target_compile_definitions(mometal_runtime PUBLIC
    MOMETAL_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    MOMETAL_METALLIB_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)

option(MOMETAL_ENABLE_LTO "Enable ThinLTO in Release builds (AppleClang)" ON)
option(MOMETAL_PUBLIC_FRAMEWORKS_ONLY "Exclude all Apple PrivateFrameworks dlopen calls (Mac App Store safe)" OFF)
if(MOMETAL_PUBLIC_FRAMEWORKS_ONLY)
    target_compile_definitions(mometal_host PUBLIC MOMETAL_PUBLIC_FRAMEWORKS_ONLY=1)
endif()

# Optimization, warnings and ARC shared by every target in this file.
function(mometal_target_defaults TARGET)
    target_compile_options(${TARGET} PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release,RelWithDebInfo>:-fno-math-errno>
        -Wall
        -Wextra
        -Werror
        $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    )
    if(MOMETAL_ENABLE_LTO AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${TARGET} PRIVATE $<$<CONFIG:Release>:-flto=thin>)
        get_target_property(_type ${TARGET} TYPE)
        if(_type STREQUAL "EXECUTABLE")
            target_link_options(${TARGET} PRIVATE $<$<CONFIG:Release>:-flto=thin>)
        endif()
    endif()
endfunction()

mometal_target_defaults(mometal_host)
mometal_target_defaults(mometal_runtime)
mometal_target_defaults(mometal_models)

target_link_libraries(mometal_runtime PUBLIC
    mometal_host
    "-framework Foundation"
    "-framework Metal"
    "-framework CoreFoundation"
    "-framework CoreGraphics"
    "-framework ImageIO"
    "-framework CoreML"
    "-framework CoreVideo"
    "-framework IOSurface"
)
target_link_libraries(mometal_models PUBLIC mometal_runtime)

add_library(mometal_core INTERFACE)
target_link_libraries(mometal_core INTERFACE mometal_models)

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/version.cpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/version.cpp"
    @ONLY
)

add_executable(mometal
    src/cli/main.cpp
    src/cli/cli_eval.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/generated/version.cpp"
)

target_link_libraries(mometal PRIVATE mometal_core)
mometal_target_defaults(mometal)

if(APPLE)
    target_link_options(mometal PRIVATE $<$<CONFIG:Release>:-Wl,-dead_strip>)
endif()

# Precompile the shaders to .metallib when the Metal offline toolchain is installed. Without it the shaders are
# compiled on first launch and cached.
execute_process(
    COMMAND xcrun -sdk macosx metal --version
    RESULT_VARIABLE MOMETAL_HAS_METAL_RC
    OUTPUT_QUIET ERROR_QUIET
)
execute_process(
    COMMAND xcrun -sdk macosx --find metallib
    RESULT_VARIABLE MOMETAL_HAS_METALLIB_RC
    OUTPUT_QUIET ERROR_QUIET
)

if(MOMETAL_HAS_METAL_RC EQUAL 0 AND MOMETAL_HAS_METALLIB_RC EQUAL 0)
    message(STATUS "mometal: Metal offline toolchain detected; precompiling .metallib shaders into ${CMAKE_CURRENT_BINARY_DIR}")

    # Find the relaxed-math and optimization flags this toolchain accepts. The kernels rely on -INFINITY and
    # isfinite(), so a flag set that assumes finite math (-ffast-math, -ffinite-math-only) must not be used.
    set(_MOMETAL_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_flag_probe.metal")
    set(_MOMETAL_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_flag_probe.air")
    file(WRITE "${_MOMETAL_PROBE_SRC}" "#include <metal_stdlib>\nusing namespace metal;\nkernel void _probe(device float* x [[buffer(0)]]) { x[0] = isfinite(x[0]) ? x[0] : -INFINITY; }\n")

    set(_MOMETAL_MIN_OS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    if(NOT _MOMETAL_MIN_OS)
        set(_MOMETAL_MIN_OS "15.0")
    endif()
    set(_MOMETAL_MIN_OS_FLAG "-mmacosx-version-min=${_MOMETAL_MIN_OS}")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal3.0 "${_MOMETAL_MIN_OS_FLAG}" "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_MIN_OS_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(NOT _MOMETAL_MIN_OS_RC EQUAL 0)
        set(_MOMETAL_MIN_OS_FLAG "")
    endif()

    set(_MOMETAL_OPT_FLAG "-O2")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal3.0 ${_MOMETAL_MIN_OS_FLAG} -O3 "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_O3_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(_MOMETAL_O3_RC EQUAL 0)
        set(_MOMETAL_OPT_FLAG "-O3")
    endif()

    set(_MOMETAL_MATH_FLAGS "-fno-fast-math")
    foreach(_CAND IN ITEMS
        "-fmetal-math-mode=relaxed -fmetal-math-fp32-functions=fast"
        "-fmath-mode=relaxed -fmath-floating-point-functions=fast"
        "-fmetal-math-mode=relaxed"
        "-fmath-mode=relaxed"
        "-ffast-math -fno-finite-math-only"
    )
        separate_arguments(_CAND_ARGS UNIX_COMMAND "${_CAND}")
        execute_process(
            COMMAND xcrun -sdk macosx metal -c -std=metal3.0 ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_CAND_ARGS} "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
            RESULT_VARIABLE _CAND_RC
            OUTPUT_QUIET ERROR_QUIET
        )
        if(_CAND_RC EQUAL 0)
            set(_MOMETAL_MATH_FLAGS ${_CAND_ARGS})
            break()
        endif()
    endforeach()
    file(REMOVE "${_MOMETAL_PROBE_SRC}" "${_MOMETAL_PROBE_AIR}")
    message(STATUS "mometal: Metal offline compiler flags: ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS}")

    set(MOMETAL_METALLIBS "")
    set(MOMETAL_METALLIB_NAMES "")
    file(GLOB MOMETAL_SHADER_HEADERS CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/core/*.h"
    )
    function(mometal_add_metallib TAG SRC_NAME STD_VER OUT_SUFFIX)
        set(SRC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SRC_NAME}")
        set(AIR_PATH "${CMAKE_CURRENT_BINARY_DIR}/${TAG}_${OUT_SUFFIX}.air")
        set(LIB_NAME "${TAG}_${OUT_SUFFIX}.metallib")
        set(LIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/${LIB_NAME}")
        add_custom_command(
            OUTPUT "${LIB_PATH}"
            BYPRODUCTS "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metal -c -std=${STD_VER} -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS} "${SRC_PATH}" -o "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metallib "${AIR_PATH}" -o "${LIB_PATH}"
            DEPENDS "${SRC_PATH}" ${MOMETAL_SHADER_HEADERS}
            COMMENT "Precompiling Metal shader ${SRC_NAME} (${STD_VER}) -> ${LIB_NAME}"
            VERBATIM
        )
        list(APPEND MOMETAL_METALLIBS "${LIB_PATH}")
        list(APPEND MOMETAL_METALLIB_NAMES "${LIB_NAME}")
        set(MOMETAL_METALLIBS "${MOMETAL_METALLIBS}" PARENT_SCOPE)
        set(MOMETAL_METALLIB_NAMES "${MOMETAL_METALLIB_NAMES}" PARENT_SCOPE)
    endfunction()

    mometal_add_metallib("common"       "common.metal"       "metal3.0" "m30")
    mometal_add_metallib("ane_mlp"      "ane_mlp.metal"      "metal3.0" "m30")
    mometal_add_metallib("unified_attn" "unified_attn.metal" "metal3.0" "m30")
    mometal_add_metallib("qwen38"       "qwen38.metal"       "metal3.0" "m30")
    mometal_add_metallib("dflash"       "dflash.metal"       "metal3.0" "m30")
    mometal_add_metallib("inkling2"     "inkling2.metal"     "metal3.0" "m30")
    mometal_add_metallib("lfm3"         "lfm3.metal"         "metal3.0" "m30")
    mometal_add_metallib("vision"       "vision.metal"       "metal3.0" "m30")
    mometal_add_metallib("vision"       "vision.metal"       "metal3.1" "m31")
    mometal_add_metallib("tfc_ops"      "tfc/tfc_ops.metal"  "metal3.0" "m30")
    mometal_add_metallib("tfc_head"     "tfc/tfc_head.metal" "metal3.0" "m30")
    mometal_add_metallib("tfc_loop"     "tfc/tfc_loop.metal" "metal3.0" "m30")
    mometal_add_metallib("tfc_loop"     "tfc/tfc_loop.metal" "metal3.1" "m31")
    mometal_add_metallib("tfc_qsa"      "tfc/tfc_qsa.metal"    "metal3.0" "m30")
    mometal_add_metallib("tfc_hc_ple"   "tfc/tfc_hc_ple.metal" "metal3.0" "m30")
    mometal_add_metallib("tfc_moe"      "tfc/tfc_moe.metal"    "metal3.0" "m30")
    mometal_add_metallib("tfc_gdn"      "tfc/tfc_gdn.metal"    "metal3.0" "m30")
    mometal_add_metallib("tfc_q4dec"    "tfc/tfc_q4dec.metal"  "metal3.0" "m30")
    mometal_add_metallib("tfc_linear"   "tfc/tfc_linear.metal" "metal3.0" "m30")

    # Probe offline Metal 4.0 support (Xcode 26+ SDK) to precompile m4_matmul_m40.metallib when available.
    set(_MOMETAL_M4_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_m4_probe.metal")
    set(_MOMETAL_M4_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_m4_probe.air")
    file(WRITE "${_MOMETAL_M4_PROBE_SRC}" "#include <metal_stdlib>\nusing namespace metal;\nkernel void _m4probe(device float* x [[buffer(0)]]) { x[0] += 1.0f; }\n")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal4.0 -mmacosx-version-min=26.0 "${_MOMETAL_M4_PROBE_SRC}" -o "${_MOMETAL_M4_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_HAS_M4_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    file(REMOVE "${_MOMETAL_M4_PROBE_SRC}" "${_MOMETAL_M4_PROBE_AIR}")
    if(_MOMETAL_HAS_M4_RC EQUAL 0 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/m4_matmul.metal")
        set(_M4_AIR "${CMAKE_CURRENT_BINARY_DIR}/m4_matmul_m40.air")
        set(_M4_LIB "${CMAKE_CURRENT_BINARY_DIR}/m4_matmul_m40.metallib")
        add_custom_command(
            OUTPUT "${_M4_LIB}"
            BYPRODUCTS "${_M4_AIR}"
            COMMAND xcrun -sdk macosx metal -c -std=metal4.0 -mmacosx-version-min=26.0 -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/m4_matmul.metal" -o "${_M4_AIR}"
            COMMAND xcrun -sdk macosx metallib "${_M4_AIR}" -o "${_M4_LIB}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/m4_matmul.metal" ${MOMETAL_SHADER_HEADERS}
            COMMENT "Precompiling Metal 4.0 NAX shader m4_matmul.metal -> m4_matmul_m40.metallib"
            VERBATIM
        )
        list(APPEND MOMETAL_METALLIBS "${_M4_LIB}")
        list(APPEND MOMETAL_METALLIB_NAMES "m4_matmul_m40.metallib")
    endif()

    add_custom_target(mometal_shaders ALL DEPENDS ${MOMETAL_METALLIBS})
    add_dependencies(mometal mometal_shaders)

    # Embed all offline-compiled .metallib binaries into __DATA,__const via .incbin for standalone relocatable execution.
    set(_EMB_ASM "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_metallibs.S")
    set(_EMB_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_metallibs_table.cpp")
    set(_ASM_CONTENT "// Auto-generated by CMake: embedded offline .metallib shader blobs\n.section __DATA,__const\n")
    set(_CPP_DECLS "#include \"embedded_metallib.hpp\"\nextern \"C\" {\n")
    set(_CPP_ENTRIES "namespace mi {\nstatic const EmbeddedMetallib kEmbeddedMetallibs[] = {\n")
    list(LENGTH MOMETAL_METALLIBS _N_LIBS)
    math(EXPR _LAST_IDX "${_N_LIBS} - 1")
    foreach(_IDX RANGE 0 ${_LAST_IDX})
        list(GET MOMETAL_METALLIBS ${_IDX} _LPATH)
        list(GET MOMETAL_METALLIB_NAMES ${_IDX} _LNAME)
        string(REGEX REPLACE "[^a-zA-Z0-9]" "_" _SYM "${_LNAME}")
        string(APPEND _ASM_CONTENT
            ".balign 16\n"
            ".globl _mometal_emb_${_SYM}_start\n"
            "_mometal_emb_${_SYM}_start:\n"
            ".incbin \"${_LPATH}\"\n"
            ".globl _mometal_emb_${_SYM}_end\n"
            "_mometal_emb_${_SYM}_end:\n"
        )
        string(APPEND _CPP_DECLS
            "extern const uint8_t mometal_emb_${_SYM}_start[];\n"
            "extern const uint8_t mometal_emb_${_SYM}_end[];\n"
        )
        string(APPEND _CPP_ENTRIES
            "    {\"${_LNAME}\", mometal_emb_${_SYM}_start, static_cast<size_t>(mometal_emb_${_SYM}_end - mometal_emb_${_SYM}_start)},\n"
        )
    endforeach()
    string(APPEND _CPP_DECLS "}\n")
    string(APPEND _CPP_ENTRIES
        "};\n"
        "const EmbeddedMetallib* embedded_metallibs_begin() noexcept { return kEmbeddedMetallibs; }\n"
        "const EmbeddedMetallib* embedded_metallibs_end() noexcept { return kEmbeddedMetallibs + (sizeof(kEmbeddedMetallibs) / sizeof(kEmbeddedMetallibs[0])); }\n"
        "} // namespace mi\n"
    )
    file(WRITE "${_EMB_ASM}" "${_ASM_CONTENT}")
    file(WRITE "${_EMB_CPP}" "${_CPP_DECLS}${_CPP_ENTRIES}")
    set_source_files_properties("${_EMB_ASM}" PROPERTIES OBJECT_DEPENDS "${MOMETAL_METALLIBS}")
    add_library(mometal_embedded_shaders STATIC "${_EMB_ASM}" "${_EMB_CPP}")
    target_include_directories(mometal_embedded_shaders PRIVATE ${MOMETAL_INCLUDE_DIRS})
    add_dependencies(mometal_embedded_shaders mometal_shaders)
    target_link_libraries(mometal_runtime PRIVATE mometal_embedded_shaders)
else()
    message(STATUS "mometal: Metal offline toolchain unavailable (install via 'xcodebuild -downloadComponent MetalToolchain' to enable .metallib precompile); using runtime Metal shader cache")
    set(_EMB_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_metallibs_table.cpp")
    file(WRITE "${_EMB_CPP}"
        "#include \"embedded_metallib.hpp\"\n"
        "namespace mi {\n"
        "const EmbeddedMetallib* embedded_metallibs_begin() noexcept { return nullptr; }\n"
        "const EmbeddedMetallib* embedded_metallibs_end() noexcept { return nullptr; }\n"
        "} // namespace mi\n"
    )
    add_library(mometal_embedded_shaders STATIC "${_EMB_CPP}")
    target_include_directories(mometal_embedded_shaders PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(mometal_runtime PRIVATE mometal_embedded_shaders)
endif()

install(TARGETS mometal RUNTIME DESTINATION bin)
# Install .metal sources BEFORE precompiled .metallib files so installed .metallib mtime >= .metal mtime
install(DIRECTORY shaders/ DESTINATION share/mometal/shaders FILES_MATCHING PATTERN "*.metal" PATTERN "*.h")
if(MOMETAL_HAS_METAL_RC EQUAL 0 AND MOMETAL_HAS_METALLIB_RC EQUAL 0)
    install(FILES ${MOMETAL_METALLIBS} DESTINATION share/mometal/shaders)
endif()

include(CTest)
if(BUILD_TESTING)
    # Host tests: headers plus the sampler. No model weights, no GPU.
    foreach(_test IN ITEMS test_host_core test_host_speculation)
        add_executable(${_test} tests/${_test}.mm src/core/sampler.cpp)
        target_include_directories(${_test} PRIVATE ${MOMETAL_INCLUDE_DIRS})
        mometal_target_defaults(${_test})
        target_compile_options(${_test} PRIVATE -Werror)
        add_test(NAME ${_test} COMMAND ${_test})
    endforeach()

    # Phase 0 v2 pure-C++20 invariants: links ONLY mometal_host (zero ObjC++ / zero Metal).
    add_executable(test_v2_invariants tests/test_v2_invariants.cpp)
    target_link_libraries(test_v2_invariants PRIVATE mometal_host)
    target_compile_definitions(test_v2_invariants PRIVATE MOMETAL_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    mometal_target_defaults(test_v2_invariants)
    target_compile_options(test_v2_invariants PRIVATE -Werror)
    add_test(NAME test_v2_invariants COMMAND test_v2_invariants)

    # Pure-CPU dynamic/mixed-bit affine quantization tests + reference checkpoint dry-load (links ONLY mometal_host).
    add_executable(test_dynamic_quant_cpu tests/test_dynamic_quant_cpu.cpp)
    target_link_libraries(test_dynamic_quant_cpu PRIVATE mometal_host)
    target_compile_definitions(test_dynamic_quant_cpu PRIVATE MOMETAL_REF_CONFIGS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/docs/reference-configs")
    mometal_target_defaults(test_dynamic_quant_cpu)
    target_compile_options(test_dynamic_quant_cpu PRIVATE -Werror)
    add_test(NAME test_dynamic_quant_cpu COMMAND test_dynamic_quant_cpu)

    # Phase 0 v2 GPU & hardware gates: archive stress, AGX occupancy, SIP fallback, zero-swap guard.
    add_executable(test_v2_gpu_gates tests/test_v2_gpu_gates.mm)
    target_link_libraries(test_v2_gpu_gates PRIVATE mometal_core)
    mometal_target_defaults(test_v2_gpu_gates)
    target_compile_options(test_v2_gpu_gates PRIVATE -Werror)
    if(TARGET mometal_shaders)
        add_dependencies(test_v2_gpu_gates mometal_shaders)
    endif()
    add_test(NAME test_v2_gpu_gates COMMAND test_v2_gpu_gates "${CMAKE_CURRENT_SOURCE_DIR}/shaders")

    # Offline TFC shader suite: embedded .metallib loading, FC specialization, shape predicates, SRAM gates.
    add_executable(test_tfc_shaders tests/test_tfc_shaders.mm)
    target_link_libraries(test_tfc_shaders PRIVATE mometal_core)
    mometal_target_defaults(test_tfc_shaders)
    target_compile_options(test_tfc_shaders PRIVATE -Werror)
    if(TARGET mometal_shaders)
        add_dependencies(test_tfc_shaders mometal_shaders)
    endif()
    add_test(NAME test_tfc_shaders COMMAND test_tfc_shaders)

    # Synthetic Metal 4.0 NAX dynamic-quant parity suite (dense linear, SwiGLU, LM head, routed+shared MoE).
    add_executable(test_m4_dynamic_nax tests/test_m4_dynamic_nax.mm)
    target_link_libraries(test_m4_dynamic_nax PRIVATE mometal_core)
    mometal_target_defaults(test_m4_dynamic_nax)
    target_compile_options(test_m4_dynamic_nax PRIVATE -Werror)
    if(TARGET mometal_shaders)
        add_dependencies(test_m4_dynamic_nax mometal_shaders)
    endif()
    add_test(NAME test_m4_dynamic_nax COMMAND test_m4_dynamic_nax)

    # Inkling-2 dynamic-quant, dual native/oMLX loader, Metal 4.0 NAX MoE, and hot RAM snapshot parity suite.
    add_executable(test_inkling2_dynamic tests/test_inkling2_dynamic.mm)
    target_link_libraries(test_inkling2_dynamic PRIVATE mometal_core)
    mometal_target_defaults(test_inkling2_dynamic)
    target_compile_options(test_inkling2_dynamic PRIVATE -Werror)
    if(TARGET mometal_shaders)
        add_dependencies(test_inkling2_dynamic mometal_shaders)
    endif()
    add_test(NAME test_inkling2_dynamic COMMAND test_inkling2_dynamic)

    # Kernel tests: compile the shaders from source and compare kernels with CPU references. No model weights.
    foreach(_test IN ITEMS test_kernels_core test_kernels_parity)
        add_executable(${_test} tests/${_test}.mm)
        target_include_directories(${_test} PRIVATE ${MOMETAL_INCLUDE_DIRS})
        target_link_libraries(${_test} PRIVATE "-framework Metal" "-framework Foundation")
        mometal_target_defaults(${_test})
        target_compile_options(${_test} PRIVATE -Werror)
        add_test(NAME ${_test} COMMAND ${_test} "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    endforeach()

    # Qwen4-35B-A3B parts against mlx-lm reference activations (single layers of the real model). They run only when
    # MOMETAL_QWEN4_REF names a directory holding refdump_f32/ and refdump/; otherwise they report Skipped. See
    # tests/qwen4_ref_test.sh for the variables.
    foreach(_test IN ITEMS test_qwen4_hc test_qwen4_ple test_qwen4_layers test_qwen4_ane test_qwen4_model)
        add_executable(${_test} tests/${_test}.mm)
        target_link_libraries(${_test} PRIVATE mometal_core)
        mometal_target_defaults(${_test})
        target_compile_options(${_test} PRIVATE -Werror)
    endforeach()
    target_compile_definitions(test_qwen4_layers PRIVATE QWEN4_TEST_LINK_PARTS)
    # The MoE test compiles src/models/qwen4/qwen4_moe.mm into itself to read the block's intermediate buffers.
    add_executable(test_qwen4_moe tests/test_qwen4_moe.mm src/core/safetensors.mm src/core/metal_ctx.mm)
    target_include_directories(test_qwen4_moe PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_qwen4_moe PRIVATE mometal_host mometal_embedded_shaders "-framework Metal" "-framework Foundation")
    mometal_target_defaults(test_qwen4_moe)
    target_compile_options(test_qwen4_moe PRIVATE -Werror)
    foreach(_test IN ITEMS test_qwen4_hc test_qwen4_moe test_qwen4_ple test_qwen4_layers test_qwen4_ane)
        add_test(NAME ${_test}
                 COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_ref_test.sh" ${_test} $<TARGET_FILE:${_test}> "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(${_test} PROPERTIES SKIP_REGULAR_EXPRESSION ": skipped ")
    endforeach()
    # The whole model in the default setup (ANE prefill and MTP) against the GPU-only model: follow-up turns after MTP
    # rounds, ANE pair splits, the MTP head's effect on prefill, and failed calls (see tests/test_qwen4_model.mm).
    foreach(_mode IN ITEMS turns pairs mtphead abort cache)
        add_test(NAME test_qwen4_model_${_mode}
                 COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_ref_test.sh" test_qwen4_model_${_mode} $<TARGET_FILE:test_qwen4_model>
                         "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(test_qwen4_model_${_mode} PROPERTIES SKIP_REGULAR_EXPRESSION ": skipped ")
    endforeach()

    # Qwen4 QSA indexer and sparse attention: the kernels against a CPU reference on random data (no model weights), and
    # one attention layer of the real model against mlx-lm when MOMETAL_QWEN4_QSA_REF is set (tests/qwen4_qsa_test.sh).
    add_executable(test_qwen4_qsa tests/test_qwen4_qsa.mm)
    target_link_libraries(test_qwen4_qsa PRIVATE mometal_core)
    mometal_target_defaults(test_qwen4_qsa)
    target_compile_options(test_qwen4_qsa PRIVATE -Werror)
    add_test(NAME test_qwen4_qsa COMMAND test_qwen4_qsa --synthetic)
    add_test(NAME test_qwen4_qsa_layer COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_qsa_test.sh" $<TARGET_FILE:test_qwen4_qsa>)
    set_tests_properties(test_qwen4_qsa_layer PROPERTIES SKIP_REGULAR_EXPRESSION ": skipped ")

    # Qwen4 hyper-connection small path on every row-block width (a GPU that cannot run the 2..4-row kernels at their
    # threadgroup size takes narrower blocks) against a CPU float64 reference; synthetic weights, no model needed.
    add_executable(test_qwen4_hc_small tests/test_qwen4_hc_small.mm)
    target_link_libraries(test_qwen4_hc_small PRIVATE mometal_core)
    mometal_target_defaults(test_qwen4_hc_small)
    target_compile_options(test_qwen4_hc_small PRIVATE -Werror)
    add_test(NAME test_qwen4_hc_small COMMAND test_qwen4_hc_small)

    add_executable(test_qwen4_loop tests/test_qwen4_loop.mm)
    target_link_libraries(test_qwen4_loop PRIVATE mometal_core)
    mometal_target_defaults(test_qwen4_loop)
    target_compile_options(test_qwen4_loop PRIVATE -Werror)
    add_test(NAME test_qwen4_loop COMMAND test_qwen4_loop)

    # Qwen4 multimodal vision suite: vision tower prefix/2D-vs-5D parity, interleaved 3D M-RoPE parity
    # across AttnExec / QSA / decode prep, and synthetic end-to-end Qwen4 multimodal forward/state tests.
    add_executable(test_qwen4_vision tests/test_qwen4_vision.mm)
    target_link_libraries(test_qwen4_vision PRIVATE mometal_core)
    mometal_target_defaults(test_qwen4_vision)
    target_compile_options(test_qwen4_vision PRIVATE -Werror)
    if(TARGET mometal_shaders)
        add_dependencies(test_qwen4_vision mometal_shaders)
    endif()
    add_test(NAME test_qwen4_vision COMMAND test_qwen4_vision)

    # Qwen4 end-to-end harness (not a test): prefill logits, teacher-forced and greedy decode, and perplexity on the full
    # model, written to files for comparison with mlx-lm. See the header of tests/qwen4_e2e.mm.
    add_executable(qwen4_e2e tests/qwen4_e2e.mm)
    target_link_libraries(qwen4_e2e PRIVATE mometal_core)
    mometal_target_defaults(qwen4_e2e)
    # Qwen4 MTP speculative decoding harness (not a test): greedy ids with and without the MTP head. See its header.
    add_executable(qwen4_mtp_e2e tests/qwen4_mtp_e2e.mm)
    target_link_libraries(qwen4_mtp_e2e PRIVATE mometal_core)
    mometal_target_defaults(qwen4_mtp_e2e)

    # End-to-end test: a small synthetic model through load, prefill, decode, the tokenizer and the HTTP server.
    add_executable(test_e2e_synthetic tests/test_e2e_synthetic.mm)
    target_link_libraries(test_e2e_synthetic PRIVATE mometal_core)
    mometal_target_defaults(test_e2e_synthetic)
    if(TARGET mometal_shaders)
        add_dependencies(test_e2e_synthetic mometal_shaders)
    endif()
    add_test(
        NAME test_e2e_synthetic
        COMMAND test_e2e_synthetic
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        file(GLOB MOMETAL_PY_FILES CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.py"
        )
        add_test(NAME python_syntax COMMAND "${Python3_EXECUTABLE}" -m py_compile ${MOMETAL_PY_FILES})
        set_tests_properties(python_syntax PROPERTIES ENVIRONMENT "PYTHONPYCACHEPREFIX=${CMAKE_CURRENT_BINARY_DIR}/pycache")
    endif()
endif()
