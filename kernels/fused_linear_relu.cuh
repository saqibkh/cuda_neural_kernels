#pragma once

#include <cuda_runtime.h>

template <int TILE_SIZE>
void launchFusedLinearRelu(const float* a,
                           const float* b,
                           const float* bias,
                           float* c,
                           int m,
                           int k,
                           int n,
                           cudaStream_t stream = 0);

extern template void launchFusedLinearRelu<16>(const float* a,
                                               const float* b,
                                               const float* bias,
                                               float* c,
                                               int m,
                                               int k,
                                               int n,
                                               cudaStream_t stream);

extern template void launchFusedLinearRelu<32>(const float* a,
                                               const float* b,
                                               const float* bias,
                                               float* c,
                                               int m,
                                               int k,
                                               int n,
                                               cudaStream_t stream);
