#pragma once

#include <cuda_runtime.h>

void launchBiasAdd(float* c,
                   const float* bias,
                   int m,
                   int n,
                   cudaStream_t stream = 0);
