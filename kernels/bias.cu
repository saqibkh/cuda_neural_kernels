#include "bias.cuh"

#include "cuda_utils.cuh"

namespace {

__global__ void biasAddKernel(float* c, const float* bias, int m, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        c[row * n + col] += bias[col];
    }
}

}  // namespace

void launchBiasAdd(float* c,
                   const float* bias,
                   int m,
                   int n,
                   cudaStream_t stream) {
    constexpr int kBlockSize = 16;
    const dim3 block(kBlockSize, kBlockSize);
    const dim3 grid((n + block.x - 1) / block.x, (m + block.y - 1) / block.y);
    biasAddKernel<<<grid, block, 0, stream>>>(c, bias, m, n);
    CUDA_CHECK_LAST();
}
