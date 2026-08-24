cmake_minimum_required(VERSION 3.16)

project(squeezebench LANGUAGES CXX)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(cxxopts CONFIG REQUIRED)

option(SQUEEZEBENCH_ENABLE_LZ4 "Enable the LZ4 CPU codec" OFF)
option(SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4 "Enable the hipCOMP LZ4 GPU codec" OFF)
option(SQUEEZEBENCH_ENABLE_NVCOMP_LZ4 "Enable the nvCOMP LZ4 GPU codec" OFF)

if(SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4 AND SQUEEZEBENCH_ENABLE_NVCOMP_LZ4)
    message(FATAL_ERROR "Enable only one GPU codec backend per build")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(
    squeezebench_core
    OBJECT
        src/codec_registry.cpp
        src/compressed_record.cpp
)
target_include_directories(
    squeezebench_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_features(squeezebench_core PUBLIC cxx_std_20)
target_compile_options(
    squeezebench_core
    PUBLIC
        $<$<COMPILE_LANG_AND_ID:CXX,AppleClang,Clang,GNU>:-Wall;-Wextra;-Wpedantic>
)
target_link_libraries(squeezebench_core PUBLIC OpenMP::OpenMP_CXX)

if(SQUEEZEBENCH_ENABLE_LZ4)
    find_package(lz4 CONFIG QUIET)
    if(TARGET lz4::lz4)
        set(SQUEEZEBENCH_LZ4_TARGET lz4::lz4)
    else()
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(LZ4 REQUIRED IMPORTED_TARGET liblz4)
        set(SQUEEZEBENCH_LZ4_TARGET PkgConfig::LZ4)
    endif()
    target_sources(
        squeezebench_core
        PRIVATE
            src/codecs/lz4.cpp
            src/codecs/lz4_record.cpp
    )
    target_link_libraries(squeezebench_core PUBLIC ${SQUEEZEBENCH_LZ4_TARGET})
    target_compile_definitions(squeezebench_core PUBLIC SQUEEZEBENCH_HAS_LZ4=1)
endif()

if(SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4)
    find_package(hip REQUIRED CONFIG)
    find_package(hipcomp CONFIG REQUIRED)
    target_sources(
        squeezebench_core
        PRIVATE
            src/codecs/hipcomp_lz4.cpp
            src/codecs/hipcomp_lz4_record.cpp
            src/hip_error.cpp
    )
    target_link_libraries(
        squeezebench_core
        PUBLIC
            hip::host
            hipcomp::hipcomp
    )
    target_compile_definitions(squeezebench_core PUBLIC SQUEEZEBENCH_HAS_HIPCOMP=1)
endif()

if(SQUEEZEBENCH_ENABLE_NVCOMP_LZ4)
    find_package(CUDAToolkit REQUIRED)
    find_package(nvcomp CONFIG QUIET)
    if(NOT TARGET nvcomp::nvcomp)
        file(GLOB NVCOMP_CONFIG_HINTS
            "/usr/lib/*/cmake/libnvcomp*-dev-cuda-*/nvcomp")
        find_package(
            nvcomp CONFIG QUIET
            PATHS ${NVCOMP_CONFIG_HINTS}
            NO_DEFAULT_PATH
        )
    endif()
    if(NOT TARGET nvcomp::nvcomp)
        file(GLOB NVCOMP_INCLUDE_HINTS
            "/usr/include/libnvcomp*-dev-cuda-*")
        file(GLOB NVCOMP_LIBRARY_HINTS
            "/usr/lib/*/libnvcomp*-dev-cuda-*"
            "/usr/lib/*/libnvcomp*-cuda-*")
        find_path(
            NVCOMP_INCLUDE_DIR
            NAMES nvcomp/lz4.h
            HINTS
                ${NVCOMP_INCLUDE_HINTS}
                ${CUDAToolkit_INCLUDE_DIRS}
                /usr/local/cuda/include
        )
        find_library(
            NVCOMP_LIBRARY
            NAMES nvcomp
            HINTS
                ${NVCOMP_LIBRARY_HINTS}
                ${CUDAToolkit_LIBRARY_DIR}
                /usr/local/cuda/lib64
                /usr/lib/x86_64-linux-gnu
        )
        if(NOT NVCOMP_INCLUDE_DIR OR NOT NVCOMP_LIBRARY)
            message(FATAL_ERROR
                "nvCOMP headers or library not found; set nvcomp_DIR, "
                "NVCOMP_INCLUDE_DIR, and NVCOMP_LIBRARY as needed")
        endif()
        add_library(nvcomp::nvcomp UNKNOWN IMPORTED)
        set_target_properties(
            nvcomp::nvcomp
            PROPERTIES
                IMPORTED_LOCATION "${NVCOMP_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${NVCOMP_INCLUDE_DIR}"
        )
    endif()
    file(GLOB NVCOMP_RUNTIME_DIRS
        "/usr/lib/*/libnvcomp*-cuda-*")
    list(APPEND CMAKE_BUILD_RPATH ${NVCOMP_RUNTIME_DIRS})
    target_sources(
        squeezebench_core
        PRIVATE
            src/codecs/nvcomp_lz4_record.cpp
            src/cuda_error.cpp
    )
    target_link_libraries(
        squeezebench_core
        PUBLIC
            CUDA::cudart
            nvcomp::nvcomp
    )
    target_compile_definitions(
        squeezebench_core
        PUBLIC SQUEEZEBENCH_HAS_NVCOMP=1
    )
endif()
add_executable(
    squeezebench_cli
    src/main.cpp
    src/benchmark/scenarios/in_memory_cpu.cpp
    src/benchmark/cache_provisioner.cpp
    src/benchmark/input.cpp
    src/benchmark/measurement.cpp
    src/benchmark/scenarios/in_memory.cpp
    src/benchmark/scenario_runner.cpp
    src/benchmark/statistics.cpp
    src/cli/options.cpp
    src/scenario/scenarios.cpp
)
if(SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4)
    target_sources(
        squeezebench_cli
        PRIVATE
            src/benchmark/scenarios/in_memory_hip.cpp
    )
else()
    target_sources(
        squeezebench_cli
        PRIVATE
            src/benchmark/scenarios/in_memory_gpu_stub.cpp
    )
endif()
if(SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4 OR SQUEEZEBENCH_ENABLE_NVCOMP_LZ4)
    if(SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4)
        target_sources(squeezebench_cli PRIVATE
            src/benchmark/scenarios/gpu_buffer_hip.cpp)
    else()
        target_sources(squeezebench_cli PRIVATE
            src/benchmark/scenarios/gpu_buffer_cuda.cpp)
    endif()
else()
    target_sources(
        squeezebench_cli
        PRIVATE
            src/benchmark/scenarios/gpu_buffer_stub.cpp
    )
endif()
if(SQUEEZEBENCH_ENABLE_LZ4 AND
   (SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4 OR SQUEEZEBENCH_ENABLE_NVCOMP_LZ4))
    target_sources(
        squeezebench_cli
        PRIVATE
            src/benchmark/scenarios/compressed_host.cpp
    )
else()
    target_sources(
        squeezebench_cli
        PRIVATE
            src/benchmark/scenarios/compressed_host_stub.cpp
    )
endif()
set_target_properties(squeezebench_cli PROPERTIES OUTPUT_NAME squeezebench)
target_link_libraries(
    squeezebench_cli
    PRIVATE
        squeezebench_core
        cxxopts::cxxopts
)

include(CTest)

if(BUILD_TESTING)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG 063de7e9578f82b369302001269680b4b1553359
    )
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    include(GoogleTest)

    add_executable(
        scenario_test
        tests/scenario_test.cpp
        src/scenario/scenarios.cpp
    )
    target_include_directories(scenario_test PRIVATE include)
    target_link_libraries(scenario_test PRIVATE squeezebench_core)
    target_link_libraries(scenario_test PRIVATE GTest::gtest_main)
    gtest_discover_tests(scenario_test)

    add_executable(
        statistics_test
        tests/statistics_test.cpp
        src/benchmark/statistics.cpp
    )
    target_include_directories(statistics_test PRIVATE include)
    target_link_libraries(statistics_test PRIVATE GTest::gtest_main)
    gtest_discover_tests(statistics_test)

    add_executable(openmp_test tests/openmp_test.cpp)
    target_link_libraries(
        openmp_test
        PRIVATE
            squeezebench_core
            OpenMP::OpenMP_CXX
            GTest::gtest_main
    )
    gtest_discover_tests(openmp_test)

    add_executable(codec_registry_test tests/codec_registry_test.cpp)
    target_link_libraries(
        codec_registry_test
        PRIVATE
            squeezebench_core
            GTest::gtest_main
    )
    gtest_discover_tests(codec_registry_test)

    add_executable(gpu_resources_test tests/gpu_resources_test.cpp)
    target_include_directories(gpu_resources_test PRIVATE include)
    target_link_libraries(gpu_resources_test PRIVATE GTest::gtest_main)
    gtest_discover_tests(gpu_resources_test)

    add_test(NAME squeezebench_list_scenarios
             COMMAND squeezebench_cli --list-scenarios)
    set_tests_properties(
        squeezebench_list_scenarios
        PROPERTIES
            PASS_REGULAR_EXPRESSION "gpu-buffer-compress-to-host"
    )

    if(SQUEEZEBENCH_ENABLE_LZ4)
        add_executable(lz4_test tests/lz4_test.cpp)
        target_link_libraries(
            lz4_test
            PRIVATE
                squeezebench_core
                GTest::gtest_main
        )
        gtest_discover_tests(lz4_test)

        add_executable(lz4_record_test tests/lz4_record_test.cpp)
        target_link_libraries(
            lz4_record_test
            PRIVATE
                squeezebench_core
                GTest::gtest_main
        )
        gtest_discover_tests(lz4_record_test)
        add_test(
            NAME squeezebench_cli_lz4
            COMMAND squeezebench_cli
                --codec lz4
                --device cpu
                --input ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE
                --iterations 6
                --summary-only
        )
        add_test(
            NAME squeezebench_cli_lz4_cold
            COMMAND squeezebench_cli
                --codec lz4
                --device cpu
                --scenario in-memory-compress
                --input ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE
                --iterations 6
                --warmups 99
                --cache-state cold
                --summary-only
        )
        set_tests_properties(
            squeezebench_cli_lz4_cold
            PROPERTIES
                PASS_REGULAR_EXPRESSION "cache_state=cold"
        )
    endif()

    if(SQUEEZEBENCH_ENABLE_LZ4 AND SQUEEZEBENCH_ENABLE_HIPCOMP_LZ4)
        add_executable(
            hipcomp_lz4_compatibility_test
            tests/hipcomp_lz4_compatibility_test.cpp
        )
        target_link_libraries(
            hipcomp_lz4_compatibility_test
            PRIVATE
                squeezebench_core
                GTest::gtest_main
        )
        gtest_discover_tests(
            hipcomp_lz4_compatibility_test
            PROPERTIES LABELS gpu
        )

        add_executable(
            hipcomp_lz4_record_test
            tests/hipcomp_lz4_record_test.cpp
        )
        target_link_libraries(
            hipcomp_lz4_record_test
            PRIVATE
                squeezebench_core
                GTest::gtest_main
        )
        gtest_discover_tests(
            hipcomp_lz4_record_test
            PROPERTIES LABELS gpu
        )
    endif()

    if(SQUEEZEBENCH_ENABLE_LZ4 AND SQUEEZEBENCH_ENABLE_NVCOMP_LZ4)
        add_executable(
            nvcomp_lz4_record_test
            tests/nvcomp_lz4_record_test.cpp
        )
        target_link_libraries(
            nvcomp_lz4_record_test
            PRIVATE
                squeezebench_core
                GTest::gtest_main
        )
        add_test(NAME nvcomp_lz4_record_test COMMAND nvcomp_lz4_record_test)
        set_tests_properties(
            nvcomp_lz4_record_test
            PROPERTIES LABELS cuda
        )
    endif()
endif()
