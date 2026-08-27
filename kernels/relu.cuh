#pragma once

#include <cuda_runtime.h>

void launchRelu(float* c, int count, cudaStream_t stream = 0);
