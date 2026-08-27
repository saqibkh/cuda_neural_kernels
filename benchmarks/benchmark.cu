#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "bias.cuh"
#include "cuda_utils.cuh"
#include "fused_linear_relu.cuh"
#include "naive_gemm.cuh"
#include "relu.cuh"
#include "tiled_gemm.cuh"

namespace {

constexpr int kTileSize = 16;
constexpr int kWarmupIterations = 10;

std::vector<float> makeMatrix(int count, int modulo, int offset, int divisor) {
    std::vector<float> values(count);
    for (int i = 0; i < count; ++i) {
        values[i] = static_cast<float>((i % modulo) - offset) /
                    static_cast<float>(divisor);
    }
    return values;
}

int measuredIterations(int size) {
    if (size <= 256) {
        return 200;
    }
    if (size <= 512) {
        return 100;
    }
    if (size <= 1024) {
        return 50;
    }
    return 20;
}

template <typename Fn>
float timeKernelLoop(Fn fn, int iterations) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        fn();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return elapsed_ms / static_cast<float>(iterations);
}

template <typename Fn>
void warmup(Fn fn) {
    for (int i = 0; i < kWarmupIterations; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace

int main() {
    const std::vector<int> sizes = {128, 256, 512, 1024, 2048};

    std::cout << std::fixed << std::setprecision(6);
    std::cout
        << "size,naive_gemm_ms,tiled_gemm_ms,unfused_ms,fused_ms,tiling_speedup,"
        << "fusion_improvement_percent" << std::endl;

    for (int size : sizes) {
        const int m = size;
        const int k = size;
        const int n = size;
        const int iterations = measuredIterations(size);

        const std::vector<float> h_a = makeMatrix(m * k, 100, 50, 100);
        const std::vector<float> h_b = makeMatrix(k * n, 80, 40, 80);
        const std::vector<float> h_bias = makeMatrix(n, 20, 10, 20);

        float* d_a = nullptr;
        float* d_b = nullptr;
        float* d_bias = nullptr;
        float* d_c = nullptr;

        const size_t bytes_a = static_cast<size_t>(m) * k * sizeof(float);
        const size_t bytes_b = static_cast<size_t>(k) * n * sizeof(float);
        const size_t bytes_c = static_cast<size_t>(m) * n * sizeof(float);
        const size_t bytes_bias = static_cast<size_t>(n) * sizeof(float);

        CUDA_CHECK(cudaMalloc(&d_a, bytes_a));
        CUDA_CHECK(cudaMalloc(&d_b, bytes_b));
        CUDA_CHECK(cudaMalloc(&d_bias, bytes_bias));
        CUDA_CHECK(cudaMalloc(&d_c, bytes_c));

        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(d_bias, h_bias.data(), bytes_bias, cudaMemcpyHostToDevice));

        const auto naive = [&]() { launchNaiveGemm(d_a, d_b, d_c, m, k, n); };
        const auto tiled = [&]() { launchTiledGemm<kTileSize>(d_a, d_b, d_c, m, k, n); };
        const auto unfused = [&]() {
            launchTiledGemm<kTileSize>(d_a, d_b, d_c, m, k, n);
            launchBiasAdd(d_c, d_bias, m, n);
            launchRelu(d_c, m * n);
        };
        const auto fused = [&]() {
            launchFusedLinearRelu<kTileSize>(d_a, d_b, d_bias, d_c, m, k, n);
        };

        warmup(naive);
        const float naive_ms = timeKernelLoop(naive, iterations);

        warmup(tiled);
        const float tiled_ms = timeKernelLoop(tiled, iterations);

        warmup(unfused);
        const float unfused_ms = timeKernelLoop(unfused, iterations);

        warmup(fused);
        const float fused_ms = timeKernelLoop(fused, iterations);

        const float tiling_speedup = naive_ms / tiled_ms;
        const float fusion_improvement =
            ((unfused_ms - fused_ms) / unfused_ms) * 100.0f;

        std::cout << size << "," << naive_ms << "," << tiled_ms << ","
                  << unfused_ms << "," << fused_ms << "," << tiling_speedup
                  << "," << fusion_improvement << std::endl;

        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_c));
    }

    return 0;
}
