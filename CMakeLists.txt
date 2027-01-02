cmake_minimum_required(VERSION 3.18)
project(kiri_runtime VERSION 0.5.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(KIRI_BUILD_SHARED "Build shared library libkiri_runtime" ON)
option(KIRI_BUILD_STATIC "Build static library libkiri_runtime_static" ON)
option(KIRI_BUILD_TESTS "Build C/C++ unit tests and benchmarks" ON)
set(KIRI_ENABLE_AVX2 "AUTO" CACHE STRING "x86_64 AVX2/FMA/F16C: AUTO (runtime dispatch), ON (required), OFF")
set_property(CACHE KIRI_ENABLE_AVX2 PROPERTY STRINGS AUTO ON OFF)
option(KIRI_ENABLE_BLAS "Use Accelerate or a linkable CBLAS when available" ON)
option(KIRI_ENABLE_CUDA "Build CUDA kernels into libkiri_runtime_cuda" OFF)
option(KIRI_ENABLE_METAL "Compile Metal kernel shader library on macOS when xcrun metal is available" ON)

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# CPU BLAS-3 Detection (macOS Accelerate / Linux OpenBLAS / CBLAS)
# ---------------------------------------------------------------------------
set(KIRI_BLAS_LIBS "")
set(KIRI_BLAS_DEFS "")
set(KIRI_BLAS_INCLUDES "")

if(KIRI_ENABLE_BLAS AND APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    list(APPEND KIRI_BLAS_LIBS ${ACCELERATE_FRAMEWORK})
    list(APPEND KIRI_BLAS_DEFS KIRI_USE_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
    message(STATUS "kiri-runtime: Enabling Apple Accelerate BLAS-3 (KIRI_USE_ACCELERATE=1)")
elseif(KIRI_ENABLE_BLAS AND NOT EMSCRIPTEN)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    find_package(BLAS QUIET)
    if(BLAS_FOUND)
        find_path(KIRI_CBLAS_INCLUDE_DIR
            NAMES cblas.h openblas/cblas.h
            PATHS /usr/include /usr/local/include /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu
        )
        # FindBLAS can return a Fortran-only BLAS. Check the actual C API we call.
        if(KIRI_CBLAS_INCLUDE_DIR)
            set(KIRI_CBLAS_HEADER "cblas.h")
            if(NOT EXISTS "${KIRI_CBLAS_INCLUDE_DIR}/cblas.h")
                set(KIRI_CBLAS_HEADER "openblas/cblas.h")
            endif()
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_LIBRARIES BLAS::BLAS)
            set(CMAKE_REQUIRED_INCLUDES ${KIRI_CBLAS_INCLUDE_DIR})
            unset(KIRI_CBLAS_LINKS CACHE)
            check_cxx_source_compiles("
                #include <${KIRI_CBLAS_HEADER}>
                int main() {
                    float x = 1, y = 0;
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 1, 1, 1, 1, &x, 1, &x, 1, 0, &y, 1);
                }" KIRI_CBLAS_LINKS)
            cmake_pop_check_state()
        endif()
        if(KIRI_CBLAS_INCLUDE_DIR AND KIRI_CBLAS_LINKS)
            list(APPEND KIRI_BLAS_LIBS ${BLAS_LIBRARIES})
            list(APPEND KIRI_BLAS_DEFS KIRI_USE_CBLAS=1)
            list(APPEND KIRI_BLAS_INCLUDES ${KIRI_CBLAS_INCLUDE_DIR})
            if(KIRI_CBLAS_HEADER STREQUAL "openblas/cblas.h")
                list(APPEND KIRI_BLAS_DEFS KIRI_CBLAS_OPENBLAS_HEADER=1)
            endif()
            message(STATUS "kiri-runtime: Enabling CBLAS/OpenBLAS BLAS-3 (${BLAS_LIBRARIES})")
        else()
            message(STATUS "kiri-runtime: BLAS found but cblas_sgemm unavailable; using SIMD fallback")
        endif()
    else()
        message(STATUS "kiri-runtime: No system BLAS found; using SIMD fallback")
    endif()
endif()

set(KIRI_CORE_SOURCES
    core/kiri_cpu_kernels.cpp
    core/kiri_graph_executor.cpp
)

# ---------------------------------------------------------------------------
# Native CUDA Graph Executor (SM 7.5+ / Ampere / Hopper / Blackwell RTX 5090)
# ---------------------------------------------------------------------------
set(KIRI_CUDA_LIBS "")
set(KIRI_CUDA_DEFS "")
if(KIRI_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
        endif()
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    list(APPEND KIRI_CUDA_LIBS CUDA::cudart)
    list(APPEND KIRI_CUDA_DEFS KIRI_WITH_CUDA_EXECUTOR=1)
    list(APPEND KIRI_CORE_SOURCES core/backends/cuda/kiri_cuda_executor.cu)
    set_source_files_properties(core/backends/cuda/kiri_cuda_executor.cu
        PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
    )
    message(STATUS "kiri-runtime: Enabling native CUDA Graph Executor (archs=${CMAKE_CUDA_ARCHITECTURES})")
endif()

# ---------------------------------------------------------------------------
# Apple Silicon Metal Graph Executor (runtime MSL via newLibraryWithSource:)
# ---------------------------------------------------------------------------
set(KIRI_METAL_LIBS "")
set(KIRI_METAL_DEFS "")
if(APPLE AND KIRI_ENABLE_METAL)
    enable_language(OBJCXX)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    list(APPEND KIRI_METAL_LIBS ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    list(APPEND KIRI_METAL_DEFS KIRI_WITH_METAL_EXECUTOR=1)
    list(APPEND KIRI_CORE_SOURCES core/backends/metal/kiri_metal_executor.mm)
    set_source_files_properties(core/backends/metal/kiri_metal_executor.mm
        PROPERTIES COMPILE_FLAGS "-fobjc-arc"
    )
    message(STATUS "kiri-runtime: Enabling native Apple Silicon Metal Graph Executor (runtime MSL)")
endif()

if(MSVC)
    set(KIRI_COMPILE_OPTS /O2 /EHsc)
else()
    set(KIRI_COMPILE_OPTS -O3 -fno-math-errno)
endif()

string(TOUPPER "${KIRI_ENABLE_AVX2}" KIRI_AVX2_MODE)
if(KIRI_AVX2_MODE STREQUAL "AUTO")
    # Only individual SIMD helpers may use AVX in a distributable build.
    set(KIRI_CPU_DEFS KIRI_RUNTIME_AVX2=1)
    message(STATUS "kiri-runtime: CPU runtime dispatch (AVX2/FMA/F16C on supported x86_64 hosts)")
elseif(NOT KIRI_AVX2_MODE MATCHES "^(ON|OFF|YES|NO|TRUE|FALSE|Y|N|1|0)$")
    message(FATAL_ERROR "KIRI_ENABLE_AVX2 must be AUTO, ON or OFF")
elseif(KIRI_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    if(MSVC)
        list(APPEND KIRI_COMPILE_OPTS /arch:AVX2)
    else()
        list(APPEND KIRI_COMPILE_OPTS -mavx2 -mfma -mf16c)
    endif()
    message(STATUS "kiri-runtime: AVX2/FMA/F16C required")
endif()

# Clang ships the SME headers even with toolchains whose runtime lacks
# the streaming-mode helpers. Keep NEON and dotprod available in that case.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND
   CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 19)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles([[
        #include <arm_sme.h>
        __arm_locally_streaming __arm_new("za") __attribute__((target("sme")))
        int probe(char* dst, const char* src, int n) {
            __builtin_memcpy(dst, src, n);
            return int(svcntw());
        }
        int main(int argc, char**) {
            char a[256] = {}, b[256] = {};
            return probe(a, b, argc & 255) + a[0];
        }
    ]] KIRI_ARM_SME_LINKS)
    if(NOT KIRI_ARM_SME_LINKS)
        list(APPEND KIRI_CPU_DEFS KIRI_DISABLE_ARM_SME=1)
    endif()
endif()

function(kiri_configure_core_target target_name link_vis)
    target_include_directories(${target_name}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/core
            ${KIRI_BLAS_INCLUDES}
    )
    target_compile_options(${target_name} PRIVATE ${KIRI_COMPILE_OPTS})
    target_compile_definitions(${target_name} PRIVATE ${KIRI_BLAS_DEFS} ${KIRI_CPU_DEFS} ${KIRI_METAL_DEFS} ${KIRI_CUDA_DEFS})
    target_link_libraries(${target_name} ${link_vis} Threads::Threads ${KIRI_BLAS_LIBS} ${KIRI_METAL_LIBS} ${KIRI_CUDA_LIBS})
endfunction()

set(KIRI_INSTALL_TARGETS "")

if(KIRI_BUILD_STATIC)
    add_library(kiri_runtime_static STATIC ${KIRI_CORE_SOURCES})
    add_library(kiri_runtime::kiri_runtime_static ALIAS kiri_runtime_static)
    kiri_configure_core_target(kiri_runtime_static PUBLIC)
    if(NOT WIN32)
        set_target_properties(kiri_runtime_static PROPERTIES OUTPUT_NAME kiri_runtime)
    endif()
    list(APPEND KIRI_INSTALL_TARGETS kiri_runtime_static)
endif()

if(KIRI_BUILD_SHARED)
    add_library(kiri_runtime SHARED ${KIRI_CORE_SOURCES})
    add_library(kiri_runtime::kiri_runtime ALIAS kiri_runtime)
    target_compile_definitions(kiri_runtime PRIVATE KIRI_RUNTIME_BUILD_SHARED=1)
    kiri_configure_core_target(kiri_runtime PRIVATE)
    list(APPEND KIRI_INSTALL_TARGETS kiri_runtime)
endif()

# ---------------------------------------------------------------------------
# Optional Legacy CUDA Kernel Library (`libkiri_runtime_cuda`)
# ---------------------------------------------------------------------------
if(KIRI_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core/cuda/kiri_cuda_kernels.cu")
    add_library(kiri_runtime_cuda SHARED core/cuda/kiri_cuda_kernels.cu)
    target_include_directories(kiri_runtime_cuda
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/core
    )
    target_compile_definitions(kiri_runtime_cuda PRIVATE KIRI_WITH_CUDA=1)
    set_target_properties(kiri_runtime_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        OUTPUT_NAME kiri_runtime_cuda
    )
    list(APPEND KIRI_INSTALL_TARGETS kiri_runtime_cuda)
    message(STATUS "kiri-runtime: CUDA backend target 'kiri_runtime_cuda' enabled")
endif()

# ---------------------------------------------------------------------------
# Optional Apple Metal Shader Compilation (`kiri_metal_kernels.metallib`)
# ---------------------------------------------------------------------------
if(APPLE AND KIRI_ENABLE_METAL)
    find_program(XCRUN_EXECUTABLE xcrun)
    if(XCRUN_EXECUTABLE)
        execute_process(
            COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metal --version
            RESULT_VARIABLE KIRI_METAL_CHECK_RC
            OUTPUT_QUIET
            ERROR_QUIET
        )
        if(KIRI_METAL_CHECK_RC EQUAL 0)
            set(KIRI_METAL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/core/metal/kiri_metal_kernels.metal")
            set(KIRI_METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/kiri_metal_kernels.air")
            set(KIRI_METAL_LIB "${CMAKE_CURRENT_BINARY_DIR}/kiri_metal_kernels.metallib")
            add_custom_command(
                OUTPUT "${KIRI_METAL_AIR}"
                COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metal -O3 -c "${KIRI_METAL_SRC}" -o "${KIRI_METAL_AIR}"
                DEPENDS "${KIRI_METAL_SRC}"
                COMMENT "Compiling Metal kernels to AIR"
                VERBATIM
            )
            add_custom_command(
                OUTPUT "${KIRI_METAL_LIB}"
                COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metallib "${KIRI_METAL_AIR}" -o "${KIRI_METAL_LIB}"
                DEPENDS "${KIRI_METAL_AIR}"
                COMMENT "Linking Metal shader library kiri_metal_kernels.metallib"
                VERBATIM
            )
            add_custom_target(kiri_metal_kernels ALL DEPENDS "${KIRI_METAL_LIB}")
            message(STATUS "kiri-runtime: Metal shader compilation enabled -> ${KIRI_METAL_LIB}")
        else()
            message(STATUS "kiri-runtime: xcrun metal toolchain not installed; skipping Metal shader compilation")
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Install Rules & CMake Package Config
# ---------------------------------------------------------------------------
if(KIRI_INSTALL_TARGETS)
    install(TARGETS ${KIRI_INSTALL_TARGETS}
        EXPORT kiri_runtimeTargets
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/kiri_runtime.h"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    install(EXPORT kiri_runtimeTargets
        FILE kiri_runtimeTargets.cmake
        NAMESPACE kiri_runtime::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/kiri_runtime"
    )

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kiri_runtimeConfig.cmake.in")
        configure_package_config_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kiri_runtimeConfig.cmake.in"
            "${CMAKE_CURRENT_BINARY_DIR}/kiri_runtimeConfig.cmake"
            INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/kiri_runtime"
        )

        write_basic_package_version_file(
            "${CMAKE_CURRENT_BINARY_DIR}/kiri_runtimeConfigVersion.cmake"
            VERSION "${PROJECT_VERSION}"
            COMPATIBILITY SameMajorVersion
        )

        install(FILES
            "${CMAKE_CURRENT_BINARY_DIR}/kiri_runtimeConfig.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/kiri_runtimeConfigVersion.cmake"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/kiri_runtime"
        )
    endif()
endif()

# ---------------------------------------------------------------------------
# Unit Tests & Native Benchmarks
# ---------------------------------------------------------------------------
if(KIRI_BUILD_TESTS)
    enable_testing()
    if(TARGET kiri_runtime_static)
        set(KIRI_TEST_LIB kiri_runtime_static)
    else()
        set(KIRI_TEST_LIB kiri_runtime)
    endif()

    add_executable(test_kiri_c_api tests/test_c_api.cpp)
    target_link_libraries(test_kiri_c_api PRIVATE ${KIRI_TEST_LIB})
    target_include_directories(test_kiri_c_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/core)
    if(MSVC)
        target_compile_options(test_kiri_c_api PRIVATE /O2 /EHsc)
    else()
        target_compile_options(test_kiri_c_api PRIVATE -O2)
    endif()
    add_test(NAME kiri_c_api COMMAND test_kiri_c_api)
    set_tests_properties(kiri_c_api PROPERTIES TIMEOUT 120)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_native.cpp")
        add_executable(bench_native benchmarks/bench_native.cpp)
        target_link_libraries(bench_native PRIVATE ${KIRI_TEST_LIB})
        target_include_directories(bench_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/core)
        target_compile_options(bench_native PRIVATE ${KIRI_COMPILE_OPTS})
    endif()
endif()
