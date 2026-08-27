# CUDA-Accelerated Neural Network Kernels

This repository implements, validates, benchmarks, and incrementally optimizes a CUDA implementation of a common neural-network operator. The focus is performance engineering: start from a baseline FP32 GEMM, add shared-memory tiling, add standalone bias and ReLU kernels, then fuse the full operator and compare the result against CUDA-enabled PyTorch execution.

## Target Operator

```python
torch.relu(A @ B + bias)
```

Where:

- `A` is `M x K`
- `B` is `K x N`
- `bias` has `N` elements and is broadcast across rows
- `C` is `M x N`

## Motivation

The project is intended to make the lower-level mechanics of deep-learning workloads concrete by implementing the operator stack directly in CUDA:

- GEMM
- shared-memory optimization
- elementwise bias addition
- elementwise ReLU
- kernel fusion
- correctness validation
- multi-size performance benchmarking

## Architecture / Optimization Progression

```text
Naive GEMM
    ↓
Shared-memory tiled GEMM
    ↓
Bias addition
    ↓
ReLU
    ↓
Fused GEMM + Bias + ReLU
    ↓
Tile-size tuning
```

## Kernel Fusion

Unfused execution writes intermediate results back to global memory between stages:

```text
GEMM kernel
→ global memory
→ bias kernel
→ global memory
→ ReLU kernel
→ global memory
```

The fused path performs the same mathematical work inside one tiled kernel and emits only the final output:

```text
GEMM
→ Bias
→ ReLU
→ one final global-memory write
```

Fusion can reduce launch overhead and intermediate memory traffic, but for larger matrices the GEMM work dominates total runtime, so the relative benefit becomes smaller.

## Verified Environment

This repository was compiled, tested, benchmarked, and runtime-verified on August 27, 2026 using the following environment:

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

## Repository Layout

```text
cuda-neural-kernels/
├── kernels/
│   ├── naive_gemm.cu              # baseline one-thread-per-output GEMM
│   ├── tiled_gemm.cu              # shared-memory tiled GEMM (8/16/32)
│   ├── bias.cu                    # standalone bias-add kernel
│   ├── relu.cu                    # standalone ReLU kernel
│   └── fused_linear_relu.cu       # fused tiled GEMM + bias + ReLU
├── benchmarks/
│   ├── benchmark.cu               # naive vs tiled, unfused vs fused
│   ├── tile_size_benchmark.cu     # tile-size sweeps and fused 16 vs 32
│   └── pytorch_benchmark.py       # PyTorch GPU baseline timings
├── tests/
│   └── correctness.cu             # deterministic validation across sizes
├── scripts/
│   └── run_all.sh                 # build + run all CUDA/PyTorch benchmarks
├── results/
│   └── benchmark_results.md       # historical measured development results
├── CMakeLists.txt
├── Makefile                       # make, make test, make benchmark, clean
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Key Results

- Shared-memory tiling produced approximately `1.4x-2.2x` speedup over naive GEMM in the recorded multi-size benchmark.
- Kernel fusion reduced full-operator latency by up to approximately `36.7%` at `128x128` in the recorded benchmark.
- Fusion benefits decreased as matrix size increased because GEMM increasingly dominated runtime.
- In the controlled fused tile-size experiment, `32x32` reduced `2048x2048` latency from `37.3503 ms` to `24.3268 ms` relative to `16x16`, approximately `34.9%` lower latency.
- `16x16` was faster at `128x128`, showing that tile selection is workload-dependent.
- PyTorch remained substantially faster for large GEMMs.

See [results/benchmark_results.md](results/benchmark_results.md) for complete benchmark tables, environment details, and interpretation.

## Why PyTorch Is Faster

PyTorch performance is backed by optimized NVIDIA GPU libraries and backends such as cuBLAS and cuBLASLt, along with architecture-specific scheduling, register tiling, multiple outputs per thread, vectorized memory operations, warp-level optimization, instruction-level parallelism, and Tensor Core paths for suitable datatypes. This project intentionally starts with understandable CUDA kernels before introducing those more advanced techniques.

## Correctness and Verification

Deterministic FP32 correctness was validated with maximum absolute error tolerance `1e-3` across:

```text
128x128
256x256
512x512
1024x1024
2048x2048
```

The cleaned repository was successfully runtime-verified on the NVIDIA Tesla T4 environment listed above.

The following workflows completed successfully:

- `make`
- `make test`
- `make benchmark`
- `./bin/correctness`
- `./bin/benchmark`
- `./bin/tile_size_benchmark`
- `python3 benchmarks/pytorch_benchmark.py`
- `bash scripts/run_all.sh`

The CMake configure/build workflow also completed successfully.

## Build

Using `make`:

```bash
make
make test
make benchmark
```

Using CMake directly:

```bash
mkdir -p build
cd build
cmake ..
cmake --build . -j
```

## Run

CUDA binaries are emitted to `./bin`:

```bash
./bin/correctness
./bin/benchmark
./bin/tile_size_benchmark
```

For the PyTorch comparison:

```bash
pip install -r requirements.txt
python3 benchmarks/pytorch_benchmark.py
```

## Future Work

The following items are future work, not implemented functionality in the current repository:

- Nsight Compute profiling
- Nsight Systems timeline analysis
- register tiling
- multiple output elements per thread
- vectorized memory accesses
- bank-conflict analysis
- occupancy analysis
- FP16 kernels
- Tensor Core / WMMA implementation
- explicit cuBLAS comparison
- PyTorch C++/CUDA extension bindings
- additional fused operators such as LayerNorm/RMSNorm
