#pragma once

#include <cuda_runtime.h>

void launchNaiveGemm(const float* a,
                     const float* b,
                     float* c,
                     int m,
                     int k,
                     int n,
                     cudaStream_t stream = 0);
