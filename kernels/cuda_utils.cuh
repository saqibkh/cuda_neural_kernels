#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t status__ = (call);                                         \
        if (status__ != cudaSuccess) {                                         \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " for " << #call << ": "                               \
                      << cudaGetErrorString(status__) << std::endl;             \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST()                                                      \
    do {                                                                       \
        cudaError_t status__ = cudaGetLastError();                             \
        if (status__ != cudaSuccess) {                                         \
            std::cerr << "CUDA kernel launch error at " << __FILE__ << ":"     \
                      << __LINE__ << ": "                                       \
                      << cudaGetErrorString(status__) << std::endl;             \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                      \
    } while (0)

