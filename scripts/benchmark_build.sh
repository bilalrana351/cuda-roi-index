#!/usr/bin/env bash
# Build a dedicated CUDA checkout. No lifecycle or provisioning actions.
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:-build-cuda}
logs=${2:-results/benchmark-smoke}
mkdir -p "$logs"
timeout 120 cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DROI_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_FLAGS=-lineinfo > "$logs/configure.log" 2>&1
timeout 480 cmake --build "$build" -j4 > "$logs/build.log" 2>&1
# Short correctness gates only. Final long campaigns are a separate explicit call.
timeout 240 ctest --test-dir "$build" -R '^(workloads|particle_io|benchmark_cpu_smoke)$' --output-on-failure > "$logs/ctest.log" 2>&1
