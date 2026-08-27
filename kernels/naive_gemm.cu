#include "naive_gemm.cuh"

#include "cuda_utils.cuh"

namespace {

__global__ void naiveMatmulKernel(const float* a,
                                  const float* b,
                                  float* c,
                                  int m,
                                  int k,
                                  int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        sum += a[row * k + inner] * b[inner * n + col];
    }

    c[row * n + col] = sum;
}

}  // namespace

void launchNaiveGemm(const float* a,
                     const float* b,
                     float* c,
                     int m,
                     int k,
                     int n,
                     cudaStream_t stream) {
    constexpr int kBlockSize = 16;
    const dim3 block(kBlockSize, kBlockSize);
    const dim3 grid((n + block.x - 1) / block.x, (m + block.y - 1) / block.y);
    naiveMatmulKernel<<<grid, block, 0, stream>>>(a, b, c, m, k, n);
    CUDA_CHECK_LAST();
}
