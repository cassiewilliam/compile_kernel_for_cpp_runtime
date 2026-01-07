cmake_minimum_required(VERSION 3.20)
project(kernel_runtime LANGUAGES CXX CUDA)

# ============================================================================
# 项目配置
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA 架构设置 (可通过 -DCUDA_ARCH=89 指定)
if(NOT DEFINED CUDA_ARCH)
    set(CUDA_ARCH "80;86;89;90" CACHE STRING "CUDA architectures to compile for")
endif()
set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})

# 构建类型
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ============================================================================
# 查找依赖
# ============================================================================
find_package(CUDAToolkit REQUIRED)

# 检查 CUDA Driver API
if(NOT TARGET CUDA::cuda_driver)
    message(FATAL_ERROR "CUDA Driver API not found")
endif()

# 可选：Google Test for testing
option(BUILD_TESTS "Build tests" ON)
if(BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
    )
    FetchContent_MakeAvailable(googletest)
    enable_testing()
endif()

# 可选：Google Benchmark
option(BUILD_BENCHMARKS "Build benchmarks" ON)
if(BUILD_BENCHMARKS)
    FetchContent_Declare(
        benchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.8.3
    )
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(benchmark)
endif()

# ============================================================================
# 库目录
# ============================================================================
set(INCLUDE_DIR ${CMAKE_SOURCE_DIR}/include)
set(SRC_DIR ${CMAKE_SOURCE_DIR}/src)
set(COMPILED_KERNELS_DIR ${CMAKE_SOURCE_DIR}/compiled_kernels)

# ============================================================================
# 主库: kernel_runtime
# ============================================================================
add_library(kernel_runtime SHARED
    ${SRC_DIR}/kernel_loader.cpp
    ${SRC_DIR}/kernel_registry.cpp
    ${SRC_DIR}/triton_kernel.cpp
    ${SRC_DIR}/cute_kernel.cpp
    ${SRC_DIR}/deepgemm_kernel.cpp
)

target_include_directories(kernel_runtime PUBLIC
    ${INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(kernel_runtime PUBLIC
    CUDA::cuda_driver
    CUDA::cudart
)

target_compile_definitions(kernel_runtime PRIVATE
    COMPILED_KERNELS_DIR="${COMPILED_KERNELS_DIR}"
)

# 编译选项
target_compile_options(kernel_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
)

# ============================================================================
# 测试目标
# ============================================================================
if(BUILD_TESTS)
    add_executable(test_kernel_loader
        ${CMAKE_SOURCE_DIR}/tests/cpp/test_kernel_loader.cpp
    )
    target_link_libraries(test_kernel_loader
        kernel_runtime
        GTest::gtest_main
    )
    add_test(NAME test_kernel_loader COMMAND test_kernel_loader)

    add_executable(test_matmul
        ${CMAKE_SOURCE_DIR}/tests/cpp/test_matmul.cpp
    )
    target_link_libraries(test_matmul
        kernel_runtime
        GTest::gtest_main
    )
    add_test(NAME test_matmul COMMAND test_matmul)

    add_executable(test_softmax
        ${CMAKE_SOURCE_DIR}/tests/cpp/test_softmax.cpp
    )
    target_link_libraries(test_softmax
        kernel_runtime
        GTest::gtest_main
    )
    add_test(NAME test_softmax COMMAND test_softmax)

    add_executable(test_integration
        ${CMAKE_SOURCE_DIR}/tests/cpp/test_integration.cpp
    )
    target_link_libraries(test_integration
        kernel_runtime
        GTest::gtest_main
    )
    add_test(NAME test_integration COMMAND test_integration)

    add_executable(test_cute
        ${CMAKE_SOURCE_DIR}/tests/cpp/test_cute.cpp
    )
    target_link_libraries(test_cute
        kernel_runtime
        GTest::gtest_main
    )
    add_test(NAME test_cute COMMAND test_cute)
endif()

# ============================================================================
# Benchmark 目标
# ============================================================================
if(BUILD_BENCHMARKS)
    add_executable(benchmark_all
        ${CMAKE_SOURCE_DIR}/benchmarks/benchmark_all.cpp
    )
    target_link_libraries(benchmark_all
        kernel_runtime
        benchmark::benchmark
    )

    add_executable(benchmark_triton
        ${CMAKE_SOURCE_DIR}/benchmarks/benchmark_triton.cpp
    )
    target_link_libraries(benchmark_triton
        kernel_runtime
        benchmark::benchmark
    )

    add_executable(benchmark_cute
        ${CMAKE_SOURCE_DIR}/benchmarks/benchmark_cute.cpp
    )
    target_link_libraries(benchmark_cute
        kernel_runtime
        benchmark::benchmark
    )
endif()

# ============================================================================
# 示例
# ============================================================================
add_executable(example_matmul
    ${CMAKE_SOURCE_DIR}/examples/simple_matmul.cpp
)
target_link_libraries(example_matmul kernel_runtime)

# ============================================================================
# 安装
# ============================================================================
install(TARGETS kernel_runtime
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(DIRECTORY ${INCLUDE_DIR}/
    DESTINATION include
)

# ============================================================================
# 编译 kernels 的自定义命令
# ============================================================================
add_custom_target(compile_kernels
    COMMAND ${CMAKE_COMMAND} -E echo "Compiling Triton kernels..."
    COMMAND python3 ${CMAKE_SOURCE_DIR}/python/compile_all.py 
            --output ${COMPILED_KERNELS_DIR}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Compiling all Python kernels to cubin"
)

# ============================================================================
# 输出配置信息
# ============================================================================
message(STATUS "")
message(STATUS "========================================")
message(STATUS "Kernel Runtime Configuration")
message(STATUS "========================================")
message(STATUS "  CUDA Toolkit: ${CUDAToolkit_VERSION}")
message(STATUS "  CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  Build Tests: ${BUILD_TESTS}")
message(STATUS "  Build Benchmarks: ${BUILD_BENCHMARKS}")
message(STATUS "========================================")
message(STATUS "")

