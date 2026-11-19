# Building and validation

## CPU build

Requires CMake 3.16+, a C++17 compiler and Make/Ninja. Python 3.11+ is needed for scripts using `hashlib.file_digest` and enables benchmark-contract tests.

The recorded environment is Linux. Campaign orchestration uses Unix file locks; the optional shell build helper also uses GNU `timeout`. Other operating systems require separate validation.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DROI_ENABLE_CUDA=OFF
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/roi_demo
./build/roi_benchmark sequence --grid 8 --frames 4 --repeats 1 --warmup 1
```

With Python available, the CPU CTest suite contains eight targets. The demo/sequence example is deliberately small. The CPU implementation requires no third-party C++ libraries.

## CUDA build

Provide a compatible driver, CUDA toolkit and host C++ compiler. The original measurements used CUDA 13.2.86, GNU 13.3/glibc 2.39 and an RTX 3090 (SM86). Other environments need validation; the project does not claim that every CUDA release is interchangeable for exact threshold parity.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DROI_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda -j2
ctest --test-dir build-cuda --output-on-failure
```

Set the architecture for the actual GPU. If CMake cannot locate `nvcc`, provide `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`. Avoid fast math. CUDA options retain `--fmad=false --prec-div=true` to protect the recorded numerical contract. CPU sanitizers and CUDA use separate build trees.

## CPU sanitizer build

For GCC/Clang:

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DROI_ENABLE_CUDA=OFF -DROI_SANITIZERS=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize --output-on-failure
```

## Correctness scope

Tests cover explicit expected partitions, independent graph-oracle comparisons, activation/deletion, split/merge/bridge cases, empty/fragmented grids, counts and overflow, page replacement/writeback, exact spatial-query refinement, temporal generations, malformed input, and recovery. The historical integrated GPU suite passed 19 CTest targets; bounded component-level Compute Sanitizer runs reported zero errors. These are recorded checks, not a claim that the current machine has rerun GPU validation.

The benchmark runner checks every timed result against reference outside the timing interval. Keep that external validation separate from the measured public API call.

## Optional Python tools

Data adapters require NumPy, h5py and openPMD-api; plotting requires the pinned analysis environment under `analysis/requirements.lock.txt` (Python 3.12+). CPU build/CTest does not require these optional packages. The lock records the analysis environment; do not assume it also pins a WarpX installation. Recorded data-adapter versions are in [data.md](data.md).

The portable runner-contract tests execute under CTest. Additional analysis and adapter tests are in `tests/python/`; dependency-heavy tests require their documented optional environment. Create `results/analysis-tooling/` before standalone analysis tests, since those tests use task-owned temporary directories there.
