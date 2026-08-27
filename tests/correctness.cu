#include <algorithm>
#include <cmath>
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

constexpr float kTolerance = 1.0e-3f;
constexpr int kTileSize = 16;

std::vector<float> makeMatrix(int count, int modulo, int offset, int divisor) {
    std::vector<float> values(count);
    for (int i = 0; i < count; ++i) {
        values[i] = static_cast<float>((i % modulo) - offset) /
                    static_cast<float>(divisor);
    }
    return values;
}

void computeReferenceGemm(const std::vector<float>& a,
                          const std::vector<float>& b,
                          std::vector<float>* out,
                          int m,
                          int k,
                          int n) {
    out->assign(m * n, 0.0f);
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int inner = 0; inner < k; ++inner) {
                sum += a[row * k + inner] * b[inner * n + col];
            }
            (*out)[row * n + col] = sum;
        }
    }
}

void applyBiasRelu(std::vector<float>* values,
                   const std::vector<float>& bias,
                   int m,
                   int n) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            const int index = row * n + col;
            const float value = (*values)[index] + bias[col];
            (*values)[index] = value > 0.0f ? value : 0.0f;
        }
    }
}

float maxAbsError(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    float max_error = 0.0f;
    for (size_t i = 0; i < lhs.size(); ++i) {
        max_error = std::max(max_error, std::fabs(lhs[i] - rhs[i]));
    }
    return max_error;
}

bool validateSize(int size) {
    const int m = size;
    const int k = size;
    const int n = size;

    const std::vector<float> h_a = makeMatrix(m * k, 100, 50, 100);
    const std::vector<float> h_b = makeMatrix(k * n, 80, 40, 80);
    const std::vector<float> h_bias = makeMatrix(n, 20, 10, 20);

    std::vector<float> reference_gemm;
    computeReferenceGemm(h_a, h_b, &reference_gemm, m, k, n);

    std::vector<float> reference_full = reference_gemm;
    applyBiasRelu(&reference_full, h_bias, m, n);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_bias = nullptr;
    float* d_naive = nullptr;
    float* d_tiled = nullptr;
    float* d_unfused = nullptr;
    float* d_fused = nullptr;

    const size_t bytes_a = static_cast<size_t>(m) * k * sizeof(float);
    const size_t bytes_b = static_cast<size_t>(k) * n * sizeof(float);
    const size_t bytes_c = static_cast<size_t>(m) * n * sizeof(float);
    const size_t bytes_bias = static_cast<size_t>(n) * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_a, bytes_a));
    CUDA_CHECK(cudaMalloc(&d_b, bytes_b));
    CUDA_CHECK(cudaMalloc(&d_bias, bytes_bias));
    CUDA_CHECK(cudaMalloc(&d_naive, bytes_c));
    CUDA_CHECK(cudaMalloc(&d_tiled, bytes_c));
    CUDA_CHECK(cudaMalloc(&d_unfused, bytes_c));
    CUDA_CHECK(cudaMalloc(&d_fused, bytes_c));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_bias, h_bias.data(), bytes_bias, cudaMemcpyHostToDevice));

    launchNaiveGemm(d_a, d_b, d_naive, m, k, n);
    launchTiledGemm<kTileSize>(d_a, d_b, d_tiled, m, k, n);
    launchTiledGemm<kTileSize>(d_a, d_b, d_unfused, m, k, n);
    launchBiasAdd(d_unfused, d_bias, m, n);
    launchRelu(d_unfused, m * n);
    launchFusedLinearRelu<kTileSize>(d_a, d_b, d_bias, d_fused, m, k, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_naive(m * n);
    std::vector<float> h_tiled(m * n);
    std::vector<float> h_unfused(m * n);
    std::vector<float> h_fused(m * n);

    CUDA_CHECK(
        cudaMemcpy(h_naive.data(), d_naive, bytes_c, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(h_tiled.data(), d_tiled, bytes_c, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        h_unfused.data(), d_unfused, bytes_c, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(h_fused.data(), d_fused, bytes_c, cudaMemcpyDeviceToHost));

    const float naive_error = maxAbsError(h_naive, reference_gemm);
    const float tiled_error = maxAbsError(h_tiled, reference_gemm);
    const float unfused_error = maxAbsError(h_unfused, reference_full);
    const float fused_error = maxAbsError(h_fused, reference_full);
    const float worst_error =
        std::max(std::max(naive_error, tiled_error), std::max(unfused_error, fused_error));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_naive));
    CUDA_CHECK(cudaFree(d_tiled));
    CUDA_CHECK(cudaFree(d_unfused));
    CUDA_CHECK(cudaFree(d_fused));

    std::cout << size << "x" << size << " : "
              << (worst_error <= kTolerance ? "PASS" : "FAIL")
              << " | naive error = " << naive_error
              << " | tiled error = " << tiled_error
              << " | unfused error = " << unfused_error
              << " | fused error = " << fused_error << std::endl;

    return worst_error <= kTolerance;
}

}  // namespace

int main() {
    const std::vector<int> sizes = {128, 256, 512, 1024, 2048};

    std::cout << "CUDA kernel correctness validation" << std::endl;
    std::cout << "Tolerance: " << kTolerance << std::endl << std::endl;
    std::cout << std::fixed << std::setprecision(6);

    bool all_passed = true;
    for (int size : sizes) {
        all_passed &= validateSize(size);
    }

    return all_passed ? 0 : 1;
}
