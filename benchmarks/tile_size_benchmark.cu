#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "cuda_utils.cuh"
#include "fused_linear_relu.cuh"
#include "tiled_gemm.cuh"

namespace {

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
void warmup(Fn fn) {
    for (int i = 0; i < kWarmupIterations; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

template <typename Fn>
float averageMs(Fn fn, int iterations) {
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

template <int TILE_SIZE>
float benchmarkTiledGemm(const float* d_a,
                         const float* d_b,
                         float* d_c,
                         int m,
                         int k,
                         int n,
                         int iterations) {
    const auto fn = [&]() { launchTiledGemm<TILE_SIZE>(d_a, d_b, d_c, m, k, n); };
    warmup(fn);
    return averageMs(fn, iterations);
}

template <int TILE_SIZE>
float benchmarkFused(const float* d_a,
                     const float* d_b,
                     const float* d_bias,
                     float* d_c,
                     int m,
                     int k,
                     int n,
                     int iterations) {
    const auto fn = [&]() {
        launchFusedLinearRelu<TILE_SIZE>(d_a, d_b, d_bias, d_c, m, k, n);
    };
    warmup(fn);
    return averageMs(fn, iterations);
}

}  // namespace

int main() {
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "matrix_size,tile_8_ms,tile_16_ms,tile_32_ms,best_tile"
              << std::endl;

    for (int size : std::vector<int>{256, 512, 1024, 2048}) {
        const int iterations = measuredIterations(size);
        const std::vector<float> h_a = makeMatrix(size * size, 100, 50, 100);
        const std::vector<float> h_b = makeMatrix(size * size, 80, 40, 80);

        float* d_a = nullptr;
        float* d_b = nullptr;
        float* d_c = nullptr;

        const size_t bytes = static_cast<size_t>(size) * size * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        CUDA_CHECK(cudaMalloc(&d_c, bytes));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

        const float tile_8_ms =
            benchmarkTiledGemm<8>(d_a, d_b, d_c, size, size, size, iterations);
        const float tile_16_ms =
            benchmarkTiledGemm<16>(d_a, d_b, d_c, size, size, size, iterations);
        const float tile_32_ms =
            benchmarkTiledGemm<32>(d_a, d_b, d_c, size, size, size, iterations);

        int best_tile = 8;
        float best_time = tile_8_ms;
        if (tile_16_ms < best_time) {
            best_tile = 16;
            best_time = tile_16_ms;
        }
        if (tile_32_ms < best_time) {
            best_tile = 32;
        }

        std::cout << size << "," << tile_8_ms << "," << tile_16_ms << ","
                  << tile_32_ms << "," << best_tile << std::endl;

        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_c));
    }

    std::cout << std::endl;
    std::cout
        << "size,fused_tile16_ms,fused_tile32_ms,tile32_improvement_percent"
        << std::endl;

    for (int size : std::vector<int>{128, 256, 512, 1024, 2048}) {
        const int iterations = measuredIterations(size);
        const std::vector<float> h_a = makeMatrix(size * size, 100, 50, 100);
        const std::vector<float> h_b = makeMatrix(size * size, 80, 40, 80);
        const std::vector<float> h_bias = makeMatrix(size, 20, 10, 20);

        float* d_a = nullptr;
        float* d_b = nullptr;
        float* d_bias = nullptr;
        float* d_c = nullptr;

        const size_t bytes = static_cast<size_t>(size) * size * sizeof(float);
        const size_t bias_bytes = static_cast<size_t>(size) * sizeof(float);

        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        CUDA_CHECK(cudaMalloc(&d_bias, bias_bytes));
        CUDA_CHECK(cudaMalloc(&d_c, bytes));

        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(d_bias, h_bias.data(), bias_bytes, cudaMemcpyHostToDevice));

        const float tile16_ms = benchmarkFused<16>(
            d_a, d_b, d_bias, d_c, size, size, size, iterations);
        const float tile32_ms = benchmarkFused<32>(
            d_a, d_b, d_bias, d_c, size, size, size, iterations);
        const float improvement = ((tile16_ms - tile32_ms) / tile16_ms) * 100.0f;

        std::cout << size << "," << tile16_ms << "," << tile32_ms << ","
                  << improvement << std::endl;

        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_c));
    }

    return 0;
}
