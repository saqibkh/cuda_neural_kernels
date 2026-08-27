#include "fused_linear_relu.cuh"

#include "cuda_utils.cuh"

namespace {

template <int TILE_SIZE>
__global__ void fusedLinearReluKernel(const float* a,
                                      const float* b,
                                      const float* bias,
                                      float* c,
                                      int m,
                                      int k,
                                      int n) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    const int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    const int tiles = (k + TILE_SIZE - 1) / TILE_SIZE;

    float sum = 0.0f;

    for (int tile = 0; tile < tiles; ++tile) {
        const int tiledACol = tile * TILE_SIZE + threadIdx.x;
        const int tiledBRow = tile * TILE_SIZE + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < m && tiledACol < k) ? a[row * k + tiledACol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] =
            (tiledBRow < k && col < n) ? b[tiledBRow * n + col] : 0.0f;

        __syncthreads();

        for (int inner = 0; inner < TILE_SIZE; ++inner) {
            sum += tileA[threadIdx.y][inner] * tileB[inner][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        const float value = sum + bias[col];
        c[row * n + col] = value > 0.0f ? value : 0.0f;
    }
}

}  // namespace

template <int TILE_SIZE>
void launchFusedLinearRelu(const float* a,
                           const float* b,
                           const float* bias,
                           float* c,
                           int m,
                           int k,
                           int n,
                           cudaStream_t stream) {
    const dim3 block(TILE_SIZE, TILE_SIZE);
    const dim3 grid((n + TILE_SIZE - 1) / TILE_SIZE,
                    (m + TILE_SIZE - 1) / TILE_SIZE);
    fusedLinearReluKernel<TILE_SIZE>
        <<<grid, block, 0, stream>>>(a, b, bias, c, m, k, n);
    CUDA_CHECK_LAST();
}

template void launchFusedLinearRelu<16>(const float* a,
                                        const float* b,
                                        const float* bias,
                                        float* c,
                                        int m,
                                        int k,
                                        int n,
                                        cudaStream_t stream);
template void launchFusedLinearRelu<32>(const float* a,
                                        const float* b,
                                        const float* bias,
                                        float* c,
                                        int m,
                                        int k,
                                        int n,
                                        cudaStream_t stream);
