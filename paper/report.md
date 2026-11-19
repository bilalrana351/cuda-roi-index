# GPU ROI indexing under change and constrained residency

## 1. Problem and formulation

Energetic-electron regions in particle-in-cell simulations motivate offline spatial indexing. We evaluate a CPU reference, CUDA construction, exact incremental repair, a constrained-residency hybrid engine, and spatial/temporal queries. The questions concern full construction (RQ1), reuse under changes (RQ2), capacity and replacement (RQ3), and prepared query costs (RQ4). Results favor particular regimes; they establish neither universal speedup nor new connectivity primitives. WarpX provides the simulation context [5].

For electron momentum p in SI units, let q=||p||/(m_e c) and E=(q m_e c^2)[q/(sqrt(1+q^2)+1)]. Each selected electron record counts once, without particle-weight weighting. A record is high-energy iff E>E0. A block with total n and high-energy h is active iff n>0, n>=Nmin and binary64(h)/binary64(n)>=alpha. Per-block counts obey 0<=h<=n<=2^53. The fixed, half-open lattice is x-fastest; rounded edges determine both binning and geometry. Out-of-domain particles are rejected. Six-face connectivity is nonperiodic. A component's label is its minimum member block ID. The sorted directory stores size, full-block AABB, mean block-center centroid, particle aggregates and version; labels are not persistent temporal identities.

## 2. Construction and exact repair

B1 validates inputs, bins particles, flood-fills active blocks and accumulates the directory on CPU. B2 packs 48-byte host particle records, uploads them, and uses CUDA binning and atomic integer counts. Dense summaries return to host and upload for reconstruction; the full particle timing includes this round trip. Membership kernels initialize active parents. Atomic CAS joins larger roots to smaller roots with path splitting; complete face-edge processing followed by compression yields canonical labels. CUB radix sorting/reduction constructs directory geometry and aggregates. B2 sorts the dense domain, including background, and allocates per call. GPU union-find and compression are established techniques [1,2].

B3 detects and compacts activations A and deletions D while retaining old labels. It selects every old component containing a deletion or adjacent to an activation. W contains all activations and every surviving member of those selected components. GPU scans/compaction construct W; CCL and geometry reduction run on W. Deleted labels and touched directory entries are replaced; untouched topology and geometry persist. Host passes still refresh all supplied counts and versions and materialize full output. B3 retains buffers; its forced-full path compacts active blocks before sorting. Comparing repair with B3 forced-full isolates reuse more closely than comparing with B2 alone.

Exactness follows because deletion can split only a selected old component, and every new connection passes through an activation that selects all neighboring old components. An active edge from W to an untouched component would contradict one of those selection rules. Exact CCL on W and retained untouched partitions therefore equal full reconstruction, including shrinkage after deleting extrema. This handles deletions as well as insertions; insertion-only connectivity results [2] and fully dynamic bounds [3] do not describe its complexity. Dense selection and full output remain O(N), even for tiny W.

The adaptive rule rebuilds when |W|/N>0.01; equality repairs. Separate pilot seeds selected 0.01 as the smallest of four tied cost minima (0.01, 0.025, 0.05, 0.1). Evaluation never retunes it. Changed fraction alone is an insufficient cost predictor: removing one bridge can select almost an entire component.

Construction companions retain all grids/geometries; no previous-frame topology is reused.

<!-- PAGE -->

# Residency, queries and measurement

## 3. GPU implementation and memory

B4 caches whole padded spatial pages. CUDA computes exact page-local CCL for topology changes; statistics-only changes reuse local labels. A fresh CPU union table joins every active cross-page face pair, removing obsolete connections after splits. CPU passes materialize global labels, geometry and aggregates. Contracting exact page components and retaining all boundary edges preserves global connectivity.

LRU and decayed-activity policies use equal slot capacities and identical page order. Dirty eviction flushes payload. A hit on a topology replacement still uploads new records; hit count therefore need not imply avoided writes. Persistent GPU payload/control is budgeted separately from one-page input/parent scratch; budgets below one slot fail. Host storage remains O(N). B3/B4 timing differences combine engine and allocation changes and cannot isolate caching. Related GPU streaming systems motivate separating residency and transfer cost [4].

## 4. Exact queries and temporal associations

CPU/GPU immutable handles validate once; preparation includes validation and upload/copy. Spatial comparisons include full scans, coordinate subwindows and directory-pruned refinement under the same host-output contract. AABBs only prune: actual member blocks eliminate hole false positives. Windows require positive overlap; mere touching is excluded. Directory search still scans metadata and candidate coordinates, and can lose to a subwindow scan. These GPU query handles hold a separate full index and do not satisfy B4's budget.

Temporal edges join consecutive components sharing at least one active block. GPU sort/reduce counts label pairs; host code assigns IDs, association groups and split/merge/birth/death events. One-to-one associations preserve IDs; other current nodes receive new IDs. Successor traversal uses frame-qualified nodes and deduplicated frontiers. This is shared-block lineage, not particle tracking: motion without overlap can appear as death/birth. Preparation, overlap/event assembly and successor traversal are separate costs.

## 5. Experimental method

Differential/adversarial topology and query checks, 19 integrated CUDA CTest targets, and component-scoped Compute Sanitizer checks reported zero errors (results/benchmark-review/manifest.json; results/cache/manifest.json; results/gpu-queries/manifest.json). Every timed result is checked against reference outside timing.

The 221-task orthogonal selection spans eight configurations with explicit omissions. RTX 3090/SM86 uses CUDA 13.2.86 and GNU 13.3/glibc 2.39, fixed order and unlocked clocks; CPU quota is 18.432 cores. Construction has five fresh builds; particle APIs have five warmed calls. Sequences have three independent resets of 100 synthetic or 95 real frames. First-frame construction and steady means are separate; plotted ranges span reset means, never independent frames. Spatial ranges span five calls on one prepared index, not five preparations. Synchronized API time includes host output/cleanup, excluding loading, external correctness checks and later output destruction. Internal intervals overlap; requested allocation peaks exclude driver/context memory.

WarpX 26.10 CUDA explicit LWFA uses a uniform 64x64x512 simulation mesh, 1000 steps and 101 cadence-10 snapshots over 0..4.343827613e-13 s [5]. Six frames (steps 0..50) calibrate the ROI; 95 frames (60..1000) are held out. The independent 128^3 index fixes lab x/y=[-30,30] um, z=[-56,142.15625] um, E0=10 keV, alpha=0.5, Nmin=4. Simulation fields are periodic in x/y with PEC z boundaries and a moving z window; the fixed lab-frame ROI uses nonperiodic connectivity in all axes. Synthetic sequences control motion, growth, birth/death, merging/splitting, fragmentation, filaments and bridge edits, plus occupancy and localized/dispersed balanced changes. Fresh construction spans 32^3/64^3/128^3 and five geometries, including empty/fragmented cases; it contains no temporal reuse.

<!-- PAGE -->

# Construction and incremental results

## RQ1: full particle pipelines

Full GPU calls at 1/5/10/20M particles take 125.843/272.990/493.661/957.684 ms; CPU 469.082/1807.743/3365.317/6475.048 ms. In construction, B3-full is not uniformly faster than B2.

**Figure: rq1-particle-scaling / whole.**

CPU and GPU B2 particle indexing on 128³ blocks, 1–20 million particles. Summary-only and full-pipeline calls are timed separately. Full calls include host validation/packing, allocation, transfers and returned host results; generation, file I/O, external validation and later output destruction are excluded. Synthetic paired speedup ratios are withheld without file fingerprints. RTX 3090. Median and full min–max range across five independent warmed API calls per task; summary-only and whole-pipeline calls are independently timed. Descriptive range, not a confidence interval.

## RQ2: reuse depends on locality and topology

Dispersed repair beats B3-full at 0.1/1% changes but loses at 5/10/20% (20% occupancy): crossover bracket 1–5%. At 1%, repair 52.103 ms versus adaptive 61.991. Localized repair medians win all levels; full three-reset ranges retain small high-delta differences.

**Figure: rq2-delta / whole.**

All five frozen target deltas and five variants at 20% target occupancy. Mean caller_ms over frames 1–99 per reset; adaptive threshold 0.01 is frozen, never retuned. Median and full min–max across 3 independent resets; phase reduced within each reset.

Localized components: 179699 initially, 144169/36 finally at 0.1%/20% changes (419430 active). Coarsening confounds latency; B2 wins the two smallest levels.

Static fragmented refresh: repair 125.213 ms versus B2 92.906. Small-delta repair loses at 5% occupancy.

<!-- PAGE -->

# Capacity, transfers and update cost

## RQ3: residency helps reads more than global updates

Warm steady hot-statistics hits are 100% at all five budgets under both policies. Full updates remain about 345–347 ms: 5% LRU takes 345.354 ms. Its individual page read is 0.019290 ms, under a separate API. B4 CPU global work persists.

**Figure: rq3-cache-capacities / steady.**

All 5 requested budgets × 2 policies × cold/warm replay. B4 includes CPU global scan, stitching and metadata; this is a hybrid engine, not a GPU-only or isolated cache speedup. Cold frame 0/warm replay frame 0 and steady frames 1–99 are separate. Per-reset mean caller_ms per update. Median and full min–max across 3 independent resets; phase reduced within each reset.

Cold construction and warm replay frame 0 remain in companion charts. Warm steady hot-statistics updates/read requests hit at every capacity, yet the full global update persists. Equal-capacity LRU/activity curves support workload-specific comparisons, not a general policy ranking.

**Figure: rq3-cache-page-reads / steady.**

All 5 requested budgets × 2 policies × cold/warm replay. B4 includes CPU global scan, stitching and metadata; this is a hybrid engine, not a GPU-only or isolated cache speedup. Cold frame 0/warm replay frame 0 and steady frames 1–99 are separate. Per-reset mean caller_ms per page read (8 requests/frame); never added to update latency. Median and full min–max across 3 independent resets; phase reduced within each reset.

Real read hits rise approximately 46% to 78% to 100% at 5/25/100% capacity, while full updates remain 323–330 ms. Higher hits need not avoid topology writes or CPU global work. Explicit transfer sums, requested peaks and one-slot oversized-component controls are retained in the companion; neither high hit rate nor fitting the index proves a latency benefit.

<!-- PAGE -->

# Spatial queries and temporal tracking

## RQ4: selectivity and preparation govern query value

For the fragmented center window of volume fraction 0.001, component search takes 0.108 ms GPU-subwindow [0.107,0.111], 0.152 ms CPU-subwindow [0.152,0.156], and 0.374 ms GPU-directory [0.369,0.773]. These are five calls on one prepared index; the CPU full scan is not the only relevant comparator.

**Figure: rq4-spatial-fragmented-components / whole.**

Center-window components queries on the fragmented workload, all applicable CPU/GPU paths and five selectivities. The top axis gives coordinate candidates/grid blocks, not returned ROI selectivity. Calls include synchronization and result materialization; external validation is excluded. Preparation is separate. Other window positions remain in full tables; this selection was fixed before timing. Median and full min–max across five calls to one prepared index, not five independent index builds. No confidence interval; preparation has one observation and no timing uncertainty.

**Figure: rq4-temporal-maintenance / whole.**

Steady temporal costs for four synthetic cases. Checked CPU tracking includes topology validation; prepared CPU overlap and event assembly are separate probes. GPU maintenance includes overlap plus host event assembly after separately measured preparation. These contracts are not additive. Cold costs and real temporal results have separate companion panels. Median and full min–max range across three independent sequence resets of per-repeat mean costs: cold frame 0 separately; steady means over frames 1–99. Frame variation is not independent-repeat uncertainty. No confidence interval.

CPU can win small-graph successor traversal. Preparation and host event assembly remain separate from traversal.

<!-- PAGE -->

# Held-out WarpX results and conclusions

## Real index: little incremental benefit

Held-out steady means give B3 repair 13.954 ms [13.745,14.049] versus B3-full 13.775 [13.722,13.776] and B2 24.422 [24.339,24.688]. B3/B2 also differ in allocation and active compaction. Full particle calls at steps 500/1000 take GPU 217.427/214.653 ms versus CPU 671.246/673.255; host packing alone takes about 143–144 ms.

**Figure: real-evaluation-companion / whole.**

All five frozen index variants across 95 held-out frames; cold frame 0 and per-reset steady mean over frames 1–94 separate. Adaptive threshold remains 0.01. Full raw evidence retains every frame. Median and full min–max across 3 independent resets; phase reduced within each reset.

## 6. Limitations and future work

Real occupancy is only about 0.2–0.9%; this small uniform LWFA pilot has no physical-convergence validation. Cold step-60 delta zero means initialization, not physical step-50-to-60 change.

Index-only B3 retains about 489 MB at 128^3; B2 peaks near 497 MB. Full host output/backing and growing history constrain scale. Strict E>E0 parity depends on this toolchain and its compensated glibc 2.39 hypot helper (LGPL attribution: third_party/glibc); portability needs new checks. Hierarchy, bounded history, moving/AMR grids, multi-GPU and in-situ coupling remain future work.

## 7. Conclusions

GPU particle calls are faster here, but packing/transfers remain material. Repair value follows affected-component size and evolving fragmentation; the frozen fallback misses savings. Residency improves some reads without removing global update costs. Queries require selectivity and preparation reuse. These RQ1–RQ4 answers apply to one device, fixed lattice and explicit host-output contracts.

## References

[1] J. Jaiganesh and M. Burtscher. A High-Performance Connected Components Implementation for GPUs. HPDC, 2018. doi:10.1145/3208040.3208041.

[2] C. Hong, L. Dhulipala and J. Shun. Exploring the Design Space of Static and Incremental Graph Connectivity Algorithms on GPUs. PACT, 2020. arXiv:2008.11839.

[3] J. Holm, K. de Lichtenberg and M. Thorup. Poly-logarithmic deterministic fully-dynamic algorithms for connectivity, minimum spanning tree, 2-edge, and biconnectivity. JACM 48(4):723–760, 2001. doi:10.1145/502090.502095.

[4] W. Han, D. Mawhirter, B. Wu and M. Buland. Graphie: Large-Scale Asynchronous Graph Traversals on Just a GPU. PACT, 2017. doi:10.1109/PACT.2017.41.

[5] A. Myers et al. Porting WarpX to GPU-accelerated platforms. Parallel Computing 108:102833, 2021. doi:10.1016/j.parco.2021.102833.
