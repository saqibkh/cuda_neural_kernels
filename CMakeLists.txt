cmake_minimum_required(VERSION 3.20)

project(cuda_neural_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

add_library(cuda_kernels
    kernels/naive_gemm.cu
    kernels/tiled_gemm.cu
    kernels/bias.cu
    kernels/relu.cu
    kernels/fused_linear_relu.cu
)

target_include_directories(cuda_kernels PUBLIC ${CMAKE_SOURCE_DIR}/kernels)
set_target_properties(cuda_kernels PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(correctness tests/correctness.cu)
target_link_libraries(correctness PRIVATE cuda_kernels)

add_executable(benchmark benchmarks/benchmark.cu)
target_link_libraries(benchmark PRIVATE cuda_kernels)

add_executable(tile_size_benchmark benchmarks/tile_size_benchmark.cu)
target_link_libraries(tile_size_benchmark PRIVATE cuda_kernels)
