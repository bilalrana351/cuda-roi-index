<img src="assets/icon.svg" width="64" height="64" alt="CUDA ROI Index">

# CUDA ROI Index

**GPU-accelerated construction, incremental repair, and memory-bounded caching of dynamic regions of interest.**

Particle simulations can produce millions of records per snapshot, while an analysis may only need a few interesting regions. This C++17/CUDA research prototype maps particles onto a regular analysis grid, identifies qualifying blocks, groups neighboring blocks into connected regions, and supports spatial searches and tracking across snapshots.

The current particle predicate selects blocks with an elevated fraction of high-energy **electron simulation records**. The indexing and maintenance APIs also accept masks or precomputed block summaries. WarpX laser-wakefield acceleration is the evaluated real-data example; synthetic workloads exercise controlled motion, growth, fragmentation, splitting, and merging.

## What is implemented?

| Module | Approach | Important boundary |
| --- | --- | --- |
| CPU reference | Particle summaries, classification, flood-fill components, metadata | Correctness reference; CPU-only build works without CUDA |
| Full CUDA construction | Particle binning/counting, atomic union-find, sorting and reduction | Returns a complete host index; includes transfers and allocation |
| Incremental CUDA repair | Detect changes; reconstruct affected old components; retain untouched topology | Deleting a bridge may require repairing a large component |
| Bounded page cache | GPU page-local connectivity; LRU and decayed-activity replacement | CPU backing, global stitching and metadata; scratch reported separately |
| Spatial queries | Full scans, coordinate subwindows, directory filtering with exact refinement | A bounding-box overlap alone is not an exact component hit |
| Temporal tracking | Shared-block overlap, split/merge events, persistent IDs and successors | Tracks spatial association, not individual particle identity |

B1/B2/B3/B4 in the benchmark output refer respectively to CPU reconstruction, CUDA reconstruction, incremental repair, and the bounded hybrid cache engine. B4 is a separate page-based implementation, not a fully GPU-resident wrapper around B3. Prepared GPU query indexes are separate from B4's memory budget.

## Quick start: no GPU required

Requirements: CMake 3.16+, a C++17 compiler, and a build tool. Python 3.11+ enables the runner-contract tests and benchmark orchestration.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DROI_ENABLE_CUDA=OFF
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/roi_demo
./build/roi_benchmark sequence --grid 8 --frames 4 --repeats 1 --warmup 1
```

The demo and small sequence are correctness examples, not representative performance measurements. CPU code has no required third-party C++ dependency.

## CUDA build

Use a compatible NVIDIA driver, CUDA toolkit and host compiler. The measured configuration was an RTX 3090 (SM86), CUDA 13.2.86, GNU 13.3 and glibc 2.39. Replace `86` with the architecture of the GPU being tested.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DROI_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda -j2
ctest --test-dir build-cuda --output-on-failure
```

The build deliberately avoids fast math. Strict energy-threshold agreement depends on the recorded host/device arithmetic and needs validation on a new toolchain. See [building and validation](docs/public/building.md).

## Research findings

The evaluation covered **221 benchmark tasks and 195,000 raw records**, including synthetic sequences and a real WarpX run with 101 snapshots. The primary analysis grid was 128³ blocks; construction also used 32³ and 64³ grids.

- GPU particle processing was faster than the CPU in the tested cases, while host packing and transfers remained substantial.
- Incremental repair helped in some regimes. Change percentage alone did not predict repair cost; affected-component size and evolving fragmentation mattered.
- In the real sequence, repair did not clearly improve on the same engine's forced-full path. A faster B3/B2 comparison alone does not isolate a benefit from incremental reuse.
- High cache hit rates did not remove global update costs. B4 bounds persistent GPU index residency but retains CPU work and full host backing.
- Coordinate-subwindow queries were a strong baseline. Directory refinement could be slower, and query preparation must be accounted for separately.

![Dispersed and localized change experiments](assets/figures/rq2-delta.png)

*Whole-call update measurements under the recorded workload. Curves compare different implementations and locality patterns; this is not a universal crossover threshold. See [results and measurement contracts](docs/public/results.md).*

## Documentation and artifacts

- [Architecture, correctness contracts and API map](docs/public/architecture.md)
- [Builds, tests and small workloads](docs/public/building.md)
- [WarpX data generation and processing](docs/public/data.md)
- [Benchmarking and analysis](docs/public/benchmarking.md)
- [Results, provenance and limitations](docs/public/results.md)
- [Technical report](paper/report.pdf), [readable Markdown](paper/report.md)
- [Editable presentation](paper/slides.pptx), [presentation PDF](paper/slides.pdf), [speaker notes](paper/speaker-notes.md)
- [Complete aggregate measurement table](benchmarks/results/summary.csv.gz) and [standalone figure PDFs](benchmarks/figures/)

Large raw simulation datasets, machine-specific operations records, and historical development exports are not included. The configurations and processing tools are provided for generating new inputs. Published tables are a documented public export of the original aggregate measurements, not a new experiment or a claim of independent replication.

## Scope and limitations

This is a research prototype evaluated on one GPU/toolchain and a small uniform-mesh physics example, not a production service or a physically converged simulation study. Connectivity uses a fixed, nonperiodic analysis grid. AMR/moving analysis grids, distributed multi-GPU indexing, bounded tracking history, and integration into a running simulation remain future work. CPU backing and returned full host indexes constrain scale.

## Attribution and licensing

The compensated device energy helper adapts glibc code under LGPL-2.1-or-later; its source notice, full license and provenance are retained under [third_party/glibc](third_party/glibc/). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No additional project-wide license grant is specified. Public visibility alone should not be read as a license to reuse unrelated code.
