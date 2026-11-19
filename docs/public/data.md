# Data generation and processing

## Scientific example

The real workload is a small 3D laser-wakefield acceleration run in WarpX. It is an application example for indexing, not a validated physical-convergence study. The simulation mesh is uniform 64×64×512. The analysis lattice is separate: primary 128³, with 32³/64³ companions. The simulation uses a moving window, while the analysis grid retains fixed laboratory-frame coordinates.

The recorded simulation used WarpX 26.10, commit `ec1660d961696c865c87c26728b7e248b5454082`, AMReX 26.10 and openPMD-api 0.17.1, with CUDA, 3D, MPI off and HDF5 output. The 1,000-step run produced 101 snapshots, including the initial frame. Six early snapshots calibrated the ROI; 95 later snapshots were held out. The original record population was approximately 0.67–3.79 million electron records per snapshot.

Simulation fields were periodic in x/y with conducting z boundaries. Index connectivity is nonperiodic on all three axes. Do not infer particle boundary conditions from that field statement.

## Generate new inputs

The input files are under `configs/warpx/`: `inputs_lwfa_pilot`, `inputs_lwfa_preflight` and `inputs_lwfa_real`. Use an independently built compatible 3D WarpX executable, an empty run directory and the selected input file. For example, from the repository root:

```sh
mkdir -p data/warpx-run
cd data/warpx-run
/path/to/warpx.3d ../../configs/warpx/inputs_lwfa_real
```

The actual executable name depends on WarpX build options. The original CUDA build needed a scoped assembler-optimization workaround for an unused implicit-pusher translation unit; the exact patch is retained at `patches/warpx-implicit-ptxas-O1.patch`. It is version-specific and should not be applied blindly to another WarpX version. The measured simulation used the explicit pusher.

Full snapshot output requires substantial disk space. Original datasets and credentials/account-specific backup records are not redistributed here. The inputs and processing code support generating a new dataset with a new provenance identity.

## Normalize openPMD particles

The adapter uses NumPy, h5py and openPMD-api. The recorded reader environment used Python 3.11.17, NumPy 2.2.6, h5py 3.13.0 and openPMD-api 0.17.1. The optional pins are in `requirements-data.txt`; the analysis lock describes a separate environment. Install dependencies in a separate environment and inspect the CLI before processing:

```sh
python3 scripts/openpmd_normalize.py --help
python3 scripts/openpmd_bridge.py --help
python3 scripts/benchmark_convert_series.py --help
```

For the supplied input's output layout, a normalization command is:

```sh
python3 scripts/openpmd_normalize.py \
  'data/warpx-run/snapshots/lwfa/openpmd_%T.h5' data/normalized --species electrons
```

`openpmd_normalize.py` requires an openPMD pattern, an explicit selected species and an output directory. It preserves SI positions (including position offsets), physical momentum in kg m/s, weights as metadata, physical time and iteration. It independently audits HDF5 values/counts. Reject missing/ambiguous units or inconsistent metadata instead of guessing. The index counts selected simulation records without applying macro-particle weights. Do not filter away low-energy records before computing high-energy fractions.

`openpmd_bridge.py` converts normalized arrays to the portable `ROIPART1` input accepted by the C++ particle reader. `warpx_process_series.py` invokes the canonical C++ summarizer through `roi_real_data`; Python transports/compresses exact counts rather than replacing the production energy calculation. `benchmark_convert_series.py` validates a canonical summary manifest and emits a portable `ROICNT01` series contract for maintenance benchmarks.

Representative workflow after normalization and a CUDA build:

```sh
python3 scripts/warpx_process_series.py \
  data/normalized/manifest.json build-cuda/roi_real_data data/canonical \
  --energy 10000 --alpha 0.5 --nmin 4 --grids 32 64 128
python3 scripts/benchmark_convert_series.py \
  data/canonical/series.json data/portable --grid 128 --split evaluation
```

The processing CLI preserves a fixed physical lattice across snapshots. Inspect its generated manifest for the actual output paths and bounds. Calibration/evaluation splitting in this pipeline follows the recorded cadence/iteration convention; adjust it deliberately for a new scientific dataset rather than pretending a different run has the old identity.

The canonical real predicate is strict `E > 10 keV`, fraction ≥0.5 and count ≥4. Coordinate offsets and grid consistency are essential for temporal overlap tracking. See [architecture.md](architecture.md).

## Synthetic workloads

`src/workloads.cpp` generates controlled masks and summaries: compact/fragmented/filamentary components, motion, expansion/contraction, creation/disappearance, merges/splits, bridges, occupancy sweeps and localized/dispersed membership changes. Use these to isolate topology and maintenance without loading particle snapshots. `roi_benchmark` also generates particle workloads up to the configured count; memory/time requirements grow with both particle and grid sizes.
