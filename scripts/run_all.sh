#!/usr/bin/env bash

set -euo pipefail

cmake -S . -B build
cmake --build build -j

./bin/correctness
./bin/benchmark
./bin/tile_size_benchmark
python3 benchmarks/pytorch_benchmark.py
