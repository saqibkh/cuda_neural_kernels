#include "relu.cuh"

#include "cuda_utils.cuh"

namespace {

__global__ void reluKernel(float* c, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const float value = c[index];
        c[index] = value > 0.0f ? value : 0.0f;
    }
}

}  // namespace

void launchRelu(float* c, int count, cudaStream_t stream) {
    constexpr int kThreadsPerBlock = 256;
    const int blocks = (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    reluKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(c, count);
    CUDA_CHECK_LAST();
}
