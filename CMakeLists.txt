cmake_minimum_required(VERSION 3.16)

project(KaiBench VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KAIBENCH_BUILD_TESTS "Build host unit tests" ON)
option(KAIBENCH_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer on host builds" OFF)
option(KAIBENCH_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

if(NINTENDO_SWITCH2)
    find_path(KAIBENCH_ZSTD_INCLUDE_DIR zstd.h HINTS /opt/devkitpro/portlibs/switch/include)
    find_library(KAIBENCH_ZSTD_LIBRARY NAMES zstd libzstd HINTS /opt/devkitpro/portlibs/switch/lib)
else()
    find_path(KAIBENCH_ZSTD_INCLUDE_DIR zstd.h HINTS /opt/homebrew/opt/zstd/include)
    find_library(KAIBENCH_ZSTD_LIBRARY NAMES zstd libzstd HINTS /opt/homebrew/opt/zstd/lib)
endif()
if(NOT KAIBENCH_ZSTD_INCLUDE_DIR OR NOT KAIBENCH_ZSTD_LIBRARY)
    message(FATAL_ERROR "libzstd (zstd.h + libzstd) is required for KaiBench CPU compression workloads")
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(KAIBENCH_FREETYPE REQUIRED IMPORTED_TARGET freetype2)

# Embeds a TTF as a byte array; symbol is the C++ identifier (<symbol> and <symbol>Size).
function(kaibench_embed_font out_var ttf symbol)
    set(out_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/${symbol}.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ttf}")
    file(READ "${ttf}" font_hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," font_bytes "${font_hex}")
    file(WRITE "${out_cpp}.tmp"
        "#include <cstddef>\n"
        "namespace kaibench::ui {\n"
        "extern const unsigned char ${symbol}[] = {${font_bytes}};\n"
        "extern const std::size_t ${symbol}Size = sizeof(${symbol});\n"
        "}  // namespace kaibench::ui\n")
    configure_file("${out_cpp}.tmp" "${out_cpp}" COPYONLY)
    set(${out_var} "${out_cpp}" PARENT_SCOPE)
endfunction()

# Console builds use the Horizon shared fonts; only the Thai subset is embedded there. The
# Latin subset exists for host captures and tests, which have no shared fonts.
kaibench_embed_font(KAIBENCH_THAI_FONT_CPP
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/NotoSansThai-Subset.ttf" kEmbeddedThaiFont)
if(NOT NINTENDO_SWITCH2)
    kaibench_embed_font(KAIBENCH_LATIN_FONT_CPP
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/fonts/NotoSans-Latin-Subset.ttf" kEmbeddedLatinFont)
endif()

add_library(kaibench_core STATIC
    src/bench/cpu_workloads.cpp
    src/bench/gpu_workloads.cpp
    src/bench/memory_workloads.cpp
    src/bench/runner.cpp
    src/bench/stats.cpp
    src/bench/storage_workloads.cpp
    src/bench/stress_workloads.cpp
    src/gpu/vulkan_backend.cpp
    src/gpu/vulkan_probe.cpp
    src/i18n/language.cpp
    src/i18n/strings.cpp
    src/platform/host_profile.cpp
    src/platform/system_probes.cpp
    src/report/comparison.cpp
    src/report/json_v1.cpp
    src/report/json_v1_validate.cpp
    src/report/report_store.cpp
    src/ui/app_state.cpp
    src/ui/canvas.cpp
    src/ui/display_coexistence.cpp
    src/ui/font.cpp
    src/ui/font_select.cpp
    src/ui/renderer.cpp
)

# Record the source identity for clean Git builds. Source archives and modified
# checkouts carry the app version with an unavailable source-identity status.
# Trust only this configured source path when it is bind-mounted into the SDK.
execute_process(COMMAND git -c "safe.directory=${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --verify HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE KAIBENCH_SOURCE_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git -c "safe.directory=${CMAKE_CURRENT_SOURCE_DIR}" status --porcelain --untracked-files=no
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE KAIBENCH_TRACKED_CHANGES RESULT_VARIABLE KAIBENCH_GIT_STATUS ERROR_QUIET)
if(KAIBENCH_GIT_STATUS EQUAL 0 AND KAIBENCH_SOURCE_REVISION MATCHES "^[0-9a-f]+$"
   AND KAIBENCH_TRACKED_CHANGES STREQUAL "")
    target_compile_definitions(kaibench_core PRIVATE KAIBENCH_SOURCE_REVISION="${KAIBENCH_SOURCE_REVISION}")
endif()

target_include_directories(kaibench_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/generated"
    "${KAIBENCH_ZSTD_INCLUDE_DIR}"
)

target_link_libraries(kaibench_core PUBLIC
    "${KAIBENCH_ZSTD_LIBRARY}"
    PkgConfig::KAIBENCH_FREETYPE
)

target_compile_options(kaibench_core PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Werror=return-type
    $<$<BOOL:${KAIBENCH_WARNINGS_AS_ERRORS}>:-Werror>
)

if(NINTENDO_SWITCH2)
    target_compile_definitions(kaibench_core PUBLIC KAIBENCH_TARGET_NS2=1 KAIBENCH_HAS_FREETYPE=1)
    target_include_directories(kaibench_core PUBLIC
        "/opt/devkitpro/portlibs/switch2/include"
        "/opt/devkitpro/portlibs/switch/include/freetype2"
        "/opt/devkitpro/portlibs/switch/include"
    )

    find_library(KAIBENCH_FREETYPE_LIBRARY NAMES freetype HINTS /opt/devkitpro/portlibs/switch/lib REQUIRED)
    find_library(KAIBENCH_HARFBUZZ_LIBRARY NAMES harfbuzz HINTS /opt/devkitpro/portlibs/switch/lib REQUIRED)
    find_library(KAIBENCH_PNG16_LIBRARY NAMES png16 HINTS /opt/devkitpro/portlibs/switch/lib REQUIRED)
    find_library(KAIBENCH_BZ2_LIBRARY NAMES bz2 HINTS /opt/devkitpro/portlibs/switch/lib REQUIRED)
    find_library(KAIBENCH_Z_LIBRARY NAMES z HINTS /opt/devkitpro/portlibs/switch/lib REQUIRED)

    target_link_libraries(kaibench_core PUBLIC
        -Wl,--start-group
        "${KAIBENCH_FREETYPE_LIBRARY}"
        "${KAIBENCH_HARFBUZZ_LIBRARY}"
        -Wl,--end-group
        "${KAIBENCH_PNG16_LIBRARY}"
        "${KAIBENCH_BZ2_LIBRARY}"
        "${KAIBENCH_Z_LIBRARY}"
    )

    add_executable(KaiBench
        src/platform/ns2_fonts.cpp
        src/platform/ns2_main.cpp
        src/platform/ns2_host_profile.cpp
        src/platform/ns2_probes.cpp
        "${KAIBENCH_THAI_FONT_CPP}"
    )

    target_include_directories(KaiBench PRIVATE
        "/opt/devkitpro/portlibs/switch2/include"
    )

    target_link_libraries(KaiBench PRIVATE
        kaibench_core
        vulkan
        nx
    )

    target_compile_options(KaiBench PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror=return-type
        $<$<BOOL:${KAIBENCH_WARNINGS_AS_ERRORS}>:-Werror>
    )

    nx_generate_nacp(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/KaiBench.nacp"
        NAME "KaiBench"
        AUTHOR "thedavidweng"
        VERSION "${PROJECT_VERSION}"
    )

    nx_create_nro(KaiBench
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kaibench.nro"
        ICON "${CMAKE_CURRENT_SOURCE_DIR}/assets/icon.jpg"
        NACP "${CMAKE_CURRENT_BINARY_DIR}/KaiBench.nacp"
    )
else()
    target_sources(kaibench_core PRIVATE
        src/ui/host_fonts.cpp
        "${KAIBENCH_LATIN_FONT_CPP}"
        "${KAIBENCH_THAI_FONT_CPP}"
    )

    if(KAIBENCH_ENABLE_SANITIZERS)
        target_compile_options(kaibench_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(kaibench_core PUBLIC -fsanitize=address,undefined)
    endif()

    if(KAIBENCH_BUILD_TESTS)
        enable_testing()

        function(kaibench_add_test test_name target_name source_file)
            add_executable("${target_name}" "${source_file}")
            target_link_libraries("${target_name}" PRIVATE kaibench_core)
            target_compile_options("${target_name}" PRIVATE
                -Wall
                -Wextra
                -Wpedantic
                -Werror=return-type
                $<$<BOOL:${KAIBENCH_WARNINGS_AS_ERRORS}>:-Werror>
            )
            add_test(NAME "${test_name}" COMMAND "${target_name}")
        endfunction()

        kaibench_add_test(coexistence_tests kaibench_tests tests/coexistence_tests.cpp)
        kaibench_add_test(canvas_tests kaibench_canvas_tests tests/canvas_tests.cpp)
        kaibench_add_test(probes_tests kaibench_probes_tests tests/probes_tests.cpp)
        kaibench_add_test(navigation_tests kaibench_navigation_tests tests/navigation_tests.cpp)
        kaibench_add_test(renderer_tests kaibench_renderer_tests tests/renderer_tests.cpp)
        kaibench_add_test(stats_tests kaibench_stats_tests tests/stats_tests.cpp)
        kaibench_add_test(json_v1_tests kaibench_json_v1_tests tests/json_v1_tests.cpp)
        target_compile_definitions(kaibench_json_v1_tests PRIVATE
            KAIBENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        kaibench_add_test(cpu_workloads_tests kaibench_cpu_workloads_tests tests/cpu_workloads_tests.cpp)
        kaibench_add_test(memory_workloads_tests kaibench_memory_workloads_tests tests/memory_workloads_tests.cpp)
        kaibench_add_test(runner_tests kaibench_runner_tests tests/runner_tests.cpp)
        kaibench_add_test(ui_bench_tests kaibench_ui_bench_tests tests/ui_bench_tests.cpp)
        kaibench_add_test(gpu_probe_tests kaibench_gpu_probe_tests tests/gpu_probe_tests.cpp)
        kaibench_add_test(gpu_workloads_tests kaibench_gpu_workloads_tests tests/gpu_workloads_tests.cpp)
        kaibench_add_test(gpu_json_tests kaibench_gpu_json_tests tests/gpu_json_tests.cpp)
        kaibench_add_test(gpu_ui_tests kaibench_gpu_ui_tests tests/gpu_ui_tests.cpp)
        kaibench_add_test(gpu_graphics_tests kaibench_gpu_graphics_tests tests/gpu_graphics_tests.cpp)
        kaibench_add_test(history_store_tests kaibench_history_store_tests tests/history_store_tests.cpp)
        kaibench_add_test(full_benchmark_tests kaibench_full_benchmark_tests tests/full_benchmark_tests.cpp)
        kaibench_add_test(comparison_tests kaibench_comparison_tests tests/comparison_tests.cpp)
        kaibench_add_test(comparison_parity_tests kaibench_comparison_parity_tests tests/comparison_parity_tests.cpp)
        target_compile_definitions(kaibench_comparison_parity_tests PRIVATE
            KAIBENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        kaibench_add_test(history_ui_tests kaibench_history_ui_tests tests/history_ui_tests.cpp)
        kaibench_add_test(visual_parity_tests kaibench_visual_parity_tests tests/visual_parity_tests.cpp)
        kaibench_add_test(i18n_tests kaibench_i18n_tests tests/i18n_tests.cpp)
        kaibench_add_test(storage_tests kaibench_storage_tests tests/storage_tests.cpp)
        kaibench_add_test(stress_tests kaibench_stress_tests tests/stress_tests.cpp)
        kaibench_add_test(host_profile_tests kaibench_host_profile_tests tests/host_profile_tests.cpp)
    endif()
endif()
