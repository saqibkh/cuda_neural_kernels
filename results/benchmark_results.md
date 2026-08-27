# Benchmark Results

These measurements were collected from a runtime-verified CUDA environment on August 27, 2026. Absolute timings will vary across GPU architecture, clocks, drivers, CUDA runtime/toolkit version, and system load.

## Benchmark Environment

Verified environment:

```text
GPU: NVIDIA Tesla T4
Compute Capability: 7.5
GPU Memory: 14.56 GB
NVIDIA Driver: 580.82.07
Driver-supported CUDA API: 13.0
CUDA Runtime: 12.8
CUDA Toolkit / nvcc: 12.8 (V12.8.93)
PyTorch: 2.11.0+cu128
PyTorch CUDA Build: 12.8
Python: 3.13.15
Precision: FP32
```

## Multi-size CUDA benchmark

| size | naive_gemm_ms | tiled_gemm_ms | unfused_ms | fused_ms | tiling_speedup | fusion_improvement_percent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.027453 | 0.019136 | 0.030524 | 0.019323 | 1.434613 | 36.696251 |
| 256 | 0.146391 | 0.099401 | 0.108660 | 0.100011 | 1.472734 | 7.959644 |
| 512 | 0.787216 | 0.351451 | 0.362004 | 0.352252 | 2.239904 | 2.693805 |
| 1024 | 5.124543 | 3.302481 | 3.363942 | 3.326648 | 1.551725 | 1.108637 |
| 2048 | 53.474365 | 37.036411 | 37.438629 | 37.562370 | 1.443832 | -0.330517 |

The small `-0.33%` difference at `2048x2048` should be treated as effectively negligible measurement noise rather than evidence that fusion is inherently harmful.

## PyTorch benchmark

| size | pytorch_gemm_ms | pytorch_full_op_ms |
| --- | ---: | ---: |
| 128 | 0.031027 | 0.047747 |
| 256 | 0.048609 | 0.059532 |
| 512 | 0.131858 | 0.153129 |
| 1024 | 0.827064 | 0.904964 |
| 2048 | 5.753960 | 6.169291 |

## Tile-size GEMM benchmark

| matrix_size | tile_8_ms | tile_16_ms | tile_32_ms | best_tile |
| --- | ---: | ---: | ---: | ---: |
| 256 | 0.152500 | 0.106651 | 0.105944 | 32 |
| 512 | 1.123104 | 0.674467 | 0.338534 | 32 |
| 1024 | 4.846129 | 3.388371 | 2.841887 | 32 |
| 2048 | 62.296459 | 38.522366 | 24.376873 | 32 |

## Controlled fused 16x16 vs 32x32 experiment

| size | fused_tile16_ms | fused_tile32_ms | tile32_improvement_percent |
| --- | ---: | ---: | ---: |
| 128 | 0.020583 | 0.025706 | -24.887856 |
| 256 | 0.081582 | 0.078551 | 3.714930 |
| 512 | 0.542433 | 0.515792 | 4.911434 |
| 1024 | 3.325419 | 2.852213 | 14.229960 |
| 2048 | 37.350300 | 24.326843 | 34.868412 |

Important finding: at `2048x2048`, the `32x32` fused kernel reduced latency from `37.3503 ms` to `24.3268 ms`, which is approximately `34.9%` lower latency than the `16x16` fused configuration on that development GPU.

At `128x128`, `16x16` was faster than `32x32`, which reinforces that tile tuning is workload-dependent rather than universally optimal.

This controlled side-by-side fused comparison is stronger evidence than comparing numbers collected in separate runs because both tile variants are timed under the same benchmark harness and workload definition.

## Interpretation

### Shared-memory tiling

Recorded speedup over naive GEMM was approximately `1.4x-2.2x`.

### Kernel fusion

Fusion had its largest relative benefit at smaller workloads because kernel-launch overhead and intermediate global-memory traffic represented a larger fraction of runtime. At larger matrices, GEMM dominated. The recorded `-0.33%` result at `2048x2048` should be treated as effectively negligible noise.

### Tile-size tuning

The controlled `16x16` vs `32x32` fused experiment is the strongest tile-size evidence because both configurations were measured in the same harness.

At `2048x2048`:

```text
16x16 = 37.3503 ms
32x32 = 24.3268 ms
```

This corresponds to approximately `34.9%` lower latency for `32x32` in that controlled comparison. At `128x128`, `16x16` was faster. Tile size is therefore workload- and hardware-dependent.

### PyTorch baseline

PyTorch substantially outperformed the custom kernels for large GEMMs, which provides a realistic optimized-library baseline and motivates future optimization work.

## Methodology Note

Some historical tables were collected during separate development runs, so absolute values across separate tables should not be used for overly precise cross-run comparisons. Controlled same-harness comparisons are stronger evidence.
