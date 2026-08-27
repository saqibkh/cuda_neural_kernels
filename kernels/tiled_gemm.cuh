#pragma once

#include <cuda_runtime.h>

template <int TILE_SIZE>
void launchTiledGemm(const float* a,
                     const float* b,
                     float* c,
                     int m,
                     int k,
                     int n,
                     cudaStream_t stream = 0);

extern template void launchTiledGemm<8>(const float* a,
                                        const float* b,
                                        float* c,
                                        int m,
                                        int k,
                                        int n,
                                        cudaStream_t stream);

extern template void launchTiledGemm<16>(const float* a,
                                         const float* b,
                                         float* c,
                                         int m,
                                         int k,
                                         int n,
                                         cudaStream_t stream);

extern template void launchTiledGemm<32>(const float* a,
                                         const float* b,
                                         float* c,
                                         int m,
                                         int k,
                                         int n,
                                         cudaStream_t stream);
