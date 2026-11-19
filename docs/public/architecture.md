# Architecture and correctness contracts

The analysis pipeline is:

```text
selected electron records → per-block total/high counts → active mask
                         → six-face components → component directory
                         → spatial queries and temporal association
```

A block is an application-space cuboid, not a CUDA thread block. The analysis grid is independent of the simulation mesh. The C++ API is under `include/roi/`.

## Inputs and region definition

`ParticleSnapshot` uses positions in metres and physical single-electron momentum in kg m/s. Electron species selection must already be correct. Every supplied simulation record contributes one count; optional macro-particle weights are retained as provenance but do not weight these counts. Do not prefilter away low-energy records, since they contribute to the denominator.

A record is high energy exactly when `E > E0`. A block is active when:

```text
total > 0 && total >= Nmin && double(high) / double(total) >= alpha
```

Require `0 <= high <= total <= 2^53`. Threshold decisions have no epsilon. The real-data evaluation used `E0 = 10 keV`, `alpha = 0.5`, and `Nmin = 4`; other inputs may use other validated thresholds.

The fixed regular grid uses half-open cells, excludes its global upper edge, and rejects invalid/out-of-domain particles. Block IDs are x-fastest: `x + nx * (y + ny * z)`. Connectivity uses faces only (±x/±y/±z), without periodic wrap, edge/corner adjacency or linear-ID row wrapping.

## Outputs

An index contains a dense active mask, dense labels and a sorted component directory. A component's canonical label is its minimum member block ID; inactive blocks have a reserved sentinel. Directory records hold block count, full-block axis-aligned bounds, the mean of member block centres, optional total/high particle aggregates, status and a caller-supplied snapshot version. Mask-only input does not invent particle statistics. Frame-local labels and persistent tracking IDs are different concepts.

Topology, masks and integer counts have exact comparison contracts. Geometry permits the documented domain-scaled tolerance because reduction order differs. The current particle implementation uses a compensated glibc-derived helper for strict host/device threshold agreement; other math libraries/toolchains require new tests.

## CPU and full CUDA reconstruction

- `reference.hpp`, `reference.cpp`: CPU binning/classification, flood fill and metadata.
- `cuda.hpp`, `cuda.cu`, `cuda_particles.cu`: CUDA particle summaries and reconstruction.
- GPU union-find initializes active parents, processes each face edge once, atomically links larger roots to smaller roots, and compresses paths.
- CUB sorting/reduction constructs grouped geometry and counts. B2 sorts the dense domain and allocates per call.
- The complete particle call retains a summary device-to-host/host-to-device round trip and returns full host results. Its cost is included in whole-call timing.

## Exact incremental repair

`incremental.hpp` and `incremental.cu` retain masks/labels and compare consecutive masks. The repair set contains all activations, every surviving member of an old component containing a deletion, and old components adjacent to an activation. GPU connectivity and geometry are reconstructed on that set. Untouched topology/geometry is reused; supplied counts and versions are refreshed globally.

A deletion can split only an old component it touches. Every new connection passes through an activation, which selects the neighboring old components. Those rules prevent a repair-set edge from reaching an unselected active component, so repairing that set preserves the full-rebuild partition.

The adaptive mode can choose full reconstruction using the selected repair fraction. Historical evaluation froze a pilot-calibrated cutoff of 0.01; equality repaired. It is not a universal tuning recommendation. Dense worklist scans, host materialization and statistics refresh remain even for small repairs.

## Bounded hybrid page cache

`cache.hpp` and `cache.cu` divide the domain into configurable cuboid pages (default 8×8×8 analysis blocks). GPU slots hold a fixed number of pages, with reusable one-page scratch. CPU backing holds the complete page payload and policy/version state.

Changed membership triggers page-local GPU connectivity; counts-only changes reuse local labels. Materialization flushes dirty pages and builds a fresh CPU union table from active cross-page face pairs. CPU passes then assemble global labels and component metadata. Rebuilding the boundary unions handles deleted bridges and global splits. A global component may exceed the device cache capacity.

LRU evicts the unpinned resident page with the oldest acquisition. Decayed activity increments a request score and periodically halves all scores; lower scores are evicted first, followed by recency/page-ID tie breaks. The default decay interval is 64 acquisitions, not seconds. Dirty pages are written back before reuse; resident pages currently in use are pinned.

The budget covers persistent GPU payload/control. One-page scratch is separate; CUDA context/driver overhead is not included in requested-allocation telemetry. Host backing, global CPU work and full output are not memory-bounded by this budget. A hit does not eliminate new input uploads or the D2H copy returned by `read_page`.

## Queries and lineage

`queries.hpp` / `gpu_queries.hpp` provide block and component searches. A window requires positive physical overlap on every axis; touching alone does not match. Directory bounding boxes generate candidates, then actual member blocks remove empty-hole false positives. Directory refinement still scans the coordinate subwindow. Prepared immutable query handles validate once; GPU handles retain a full index outside B4's budget.

`tracking.hpp` associates consecutive ROIs if they share at least one active fixed-grid block. GPU label-pair counting accelerates overlaps; host code assembles events and persistent IDs. IDs persist only for one-to-one associations. Split/merge destinations get fresh IDs; predecessor links remain. Frame-qualified successor traversal follows all branches and deduplicates reconverging paths. No overlap means disappearance plus creation, even when a physical region appears to have moved. This is spatial lineage, not particle identity tracking. History is retained rather than automatically truncated.
