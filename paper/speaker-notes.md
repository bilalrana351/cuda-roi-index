# GPU ROI indexing under change and constrained residency

1200 seconds allocated; questions outside this allocation.

## 1. GPU ROI indexing under change
Allocation: 00:00-00:45 (45 seconds).

The scientific problem is to find connected energetic-electron regions in a sequence of particle snapshots, then ask where those regions are and how they relate across time. Reconstructing everything is simple but may repeat work. Reusing topology or GPU-resident pages is attractive, but each introduces costs that a kernel-only comparison can hide. I will describe the exact output contract, the algorithms and four measured answers. The central finding is conditional: component structure, host work and query preparation determine when an optimization helps. This is a single-device systems prototype, not a validation of accelerator physics. [Pause briefly before the formulation.]


## 2. Define the same ROI on CPU and GPU
Allocation: 00:45-01:50 (65 seconds).

Each input record is an explicitly selected electron, with position in metres and physical momentum in kilograms metres per second. Counts are counts of records, not sums of macroparticle weights. We evaluate relativistic kinetic energy with the rationalized expression in the report to avoid cancellation at low momentum. The energy comparison is strict; block activation requires enough records and a high-energy fraction at least alpha. Per-block total count is bounded by 2^53 for the declared binary64 fraction semantics. Binning uses the same rounded half-open edges as geometry. Active blocks form a six-face lattice graph. A component label is its smallest block ID; the directory stores size, bounding box, mean block-center centroid and particle aggregates. Repeated labels across frames do not establish persistence. These choices make the CPU/GPU comparison precise, while differing deliberately from the field boundary configuration: periodic x/y, PEC z, and a moving z window. We do not infer particle-boundary defaults. [Point to the energy and connectivity conditions.]


## 3. Full construction: where work actually goes
Allocation: 01:50-03:15 (85 seconds).

B1 is a correctness-oriented CPU reference. It validates and bins records, classifies blocks, flood-fills components and builds the directory. B2 packs forty-eight-byte particle records on the host, uploads them and computes integer counts with CUDA atomics. The current API returns dense summaries to the host and uploads them again for reconstruction. We include that round trip in the full pipeline. Connectivity processes face edges and links larger roots to smaller roots with atomic compare-and-swap and path splitting; compression emits canonical labels. CUB sorting and reduction construct component metadata. These are established primitives, not a novelty claim. B2 sorts a dense domain and allocates per call. B3 forced-full instead compacts active blocks and retains allocations, so a B2/B3 difference alone cannot measure incremental reuse. Construction companions retain all five geometries at all three grids, including empty and fragmented inputs. B3-full is not uniformly faster. [Allow time to trace the pipeline.]


## 4. Repair whole affected components
Allocation: 03:15-04:45 (90 seconds).

Consider the bridge in this schematic. Removing its central block separates the old component into two pieces. Updating only the changed block and its immediate neighbors would not identify the complete split or recompute the correct extrema. B3 preserves old labels, touches the component containing every deletion, and touches all old components adjacent to activations. Its repair set contains all surviving members of those components plus all activations. The separate gray component remains untouched. Exactness follows because any splitting old component is selected in full, and any newly joining path passes through an activation that selects its neighboring components. An active edge across the repair boundary would contradict those rules. We can therefore relabel the repair set and retain untouched partitions. GPU scans and compaction select the work; CUDA CCL and reduction recompute topology and geometry. Host statistics and full output still cost work even when the mask does not change. [Trace both sides of the deleted bridge; pause on the untouched component.]


## 5. Method: independent resets and a held-out pilot
Allocation: 04:45-06:15 (90 seconds).

The frozen selection contains two hundred twenty-one tasks rather than a complete Cartesian product; omissions are recorded. Construction uses five fresh builds, particle APIs five warmed calls, and sequences three independent resets. We average steady frames within each reset and show the median and full range across those three means. Frames are an ordered workload, not independent experimental repetitions. Differential and adversarial topology/query tests, nineteen integrated CUDA CTest targets and component-scoped zero-error Compute Sanitizer checks provide bounded correctness evidence; every timed result is checked against reference outside timing. Spatial queries use five calls on one prepared index, with preparation separate. External synchronized API time includes host output and cleanup, but excludes loading, correctness checks and later destruction. Stream and wall phases overlap and must not be added. The actual CUDA WarpX 26.10 pilot uses a uniform sixty-four by sixty-four by five-hundred-twelve mesh for one thousand steps. Its one hundred one cadence-ten snapshots span zero to 4.343827613e-13 seconds. Steps zero through fifty calibrate the fixed lab ROI; sixty through one thousand are held out. The index resolution is independent of the simulation mesh. Toolchain is GNU 13.3, glibc 2.39 and CUDA 13.2.86; order is fixed and clocks are not locked.


## 6. RQ1: particle calls include host work
Allocation: 06:15-07:50 (95 seconds).

Read these as full public calls, not CUDA kernel timings. At one, five, ten and twenty million particles, GPU medians are 125.843, 272.990, 493.661 and 957.684 milliseconds. The corresponding CPU medians are 469.082, 1807.743, 3365.317 and 6475.048 milliseconds. The figure retains the full five-call ranges and separates summary-only from full indexing. We withhold paired synthetic speedup ratios because file fingerprints were not saved; deterministic parameters and source identity do not replace that missing check. The absolute calls are still useful observations. Host packing grows substantially with particle count, and summaries cross the device boundary before reconstruction. On the two retained real snapshots, packing alone is approximately one hundred forty-three to one hundred forty-four milliseconds, while the bin/energy stream interval is about 5.87 milliseconds. These internal intervals overlap broader stages and cannot be summed into a reconstructed total. Optimizing only CCL will not remove the dominant host particle work. [Point to both full and summary series and their ranges; leave a brief reading pause.]

Figure particle-scaling | CPU and GPU B2 particle indexing on 128³ blocks, 1–20 million particles. Summary-only and full-pipeline calls are timed separately. Full calls include host validation/packing, allocation, transfers and returned host results; generation, file I/O, external validation and later output destruction are excluded. Synthetic paired speedup ratios are withheld without file fingerprints. RTX 3090. Median and full min–max range across five independent warmed API calls per task; summary-only and whole-pipeline calls are independently timed. Descriptive range, not a confidence interval.
Registry SHA256: 89eb2f449b47324dfb1f8dbe38a5e73a79938938da20674ed85265db8ddc205a
Asset SHA256: 26736dbe64c32ca7b397b8f8431013e1ee913f35aa0b1b98823741d39411988f
Tasks: particles-1000000-b2, particles-1000000-cpu, particles-10000000-b2, particles-10000000-cpu, particles-20000000-b2, particles-20000000-cpu, particles-5000000-b2, particles-5000000-cpu

## 7. RQ2: a workload-specific crossover
Allocation: 07:50-09:20 (90 seconds).

Both locality families share twenty-percent occupancy and the same five configured change levels. For dispersed edits, repair has the lower median than same-engine forced-full at 0.1 and one percent, and the higher median at five, ten and twenty percent. That brackets a crossover between one and five percent; it does not locate an exact threshold. At one percent, repair is 52.103 milliseconds, with a full three-reset range of 51.966 to 78.486. Frozen adaptive is 61.991, with range 61.934 to 89.800. The overlapping ranges matter, and no slow reset was discarded. Localized repair medians are below same-engine full at all five levels, but that falling curve needs a structural explanation: with the same 419430 active blocks, the initial 179699 components end at 144169 for 0.1-percent changes and only thirty-six for twenty-percent changes. More changes coarsen the topology over time. B2 still wins the two smallest localized levels. [Compare the two axes, then pause on the high-delta localized end.]

Figure delta-localities | All five frozen target deltas and five variants at 20% target occupancy. Mean caller_ms over frames 1–99 per reset; adaptive threshold 0.01 is frozen, never retuned. Median and full min–max across 3 independent resets; phase reduced within each reset.
Registry SHA256: 89eb2f449b47324dfb1f8dbe38a5e73a79938938da20674ed85265db8ddc205a
Asset SHA256: b11a7104a957833b3f04e17a7340243e6a3708f6bc6f77810bfde76d0a4213b2
Tasks: delta-10-0-adaptive, delta-10-0-b2, delta-10-0-b3-full, delta-10-0-cpu, delta-10-0-repair, delta-10-1-adaptive, delta-10-1-b2, delta-10-1-b3-full, delta-10-1-cpu, delta-10-1-repair, delta-100-0-adaptive, delta-100-0-b2, delta-100-0-b3-full, delta-100-0-cpu, delta-100-0-repair, delta-100-1-adaptive, delta-100-1-b2, delta-100-1-b3-full, delta-100-1-cpu, delta-100-1-repair, delta-1000-0-adaptive, delta-1000-0-b2, delta-1000-0-b3-full, delta-1000-0-cpu, delta-1000-0-repair, delta-1000-1-adaptive, delta-1000-1-b2, delta-1000-1-b3-full, delta-1000-1-cpu, delta-1000-1-repair, delta-2000-0-adaptive, delta-2000-0-b2, delta-2000-0-b3-full, delta-2000-0-cpu, delta-2000-0-repair, delta-2000-1-adaptive, delta-2000-1-b2, delta-2000-1-b3-full, delta-2000-1-cpu, delta-2000-1-repair, delta-500-0-adaptive, delta-500-0-b2, delta-500-0-b3-full, delta-500-0-cpu, delta-500-0-repair, delta-500-1-adaptive, delta-500-1-b2, delta-500-1-b3-full, delta-500-1-cpu, delta-500-1-repair

## 8. Topology predicts work better than delta alone
Allocation: 09:20-10:50 (90 seconds).

The bridge stress case makes the failure of delta alone concrete: one changed block can select about 1.9845 million active blocks for repair, roughly ninety-five percent of the entire grid. The reported steady series is not an event-only timing. Each ninety-nine-frame bridge series contains forty-nine changed-mask and fifty unchanged-mask frames; merge/split contains nine changed and ninety unchanged. The fragmented sequence selected here has a static mask, so it tests statistics refresh over many singleton components, not changing fragmentation. B3 repair there takes 125.213 milliseconds versus B2 92.906, despite beating same-engine full. The adaptive decision compares repair work with the whole grid and rebuilds above 0.01. Separate pilot seeds yielded four tied minima: 0.01, 0.025, 0.05 and 0.1; the smallest was frozen before evaluation. It misses the one-percent dispersed benefit and modest localized savings. We retain that limitation rather than retune on held-out results. Occupancy is another dependency: even at 0.1-percent dispersed changes, five-percent occupancy makes repair slower than same-engine full. The reused twenty-percent delta cohort is not another replicate. All reset ranges remain visible.


## 9. B4 bounds GPU pages; CPU work persists
Allocation: 10:50-12:20 (90 seconds).

B4 uses fixed padded pages as allocation units. CUDA labels active blocks inside each changed page. On global materialization, host code builds a fresh union table across active boundary faces, then assembles global labels, geometry and statistics. Contracting exact local components and joining every cross-page face preserves global connectivity; rebuilding the table removes old links after deletions. LRU and decayed activity share the same page order and slot budget. Dirty eviction writes payload back. A topology-changing hit can still upload replacement input, so a hit is not equivalent to avoided bytes. The GPU budget covers persistent payload and explicit control separately from bounded one-page input and parent scratch; full backing and global output live on the host. One-slot cases demonstrate streaming even when a component exceeds capacity. This is a hybrid constrained-memory engine. It must be compared internally at equal capacity; its difference from B3 cannot isolate a caching effect. [Trace the GPU-local and CPU-global boundary in the schematic.]


## 10. RQ3: hits do not remove full update costs
Allocation: 12:20-13:40 (80 seconds).

This profile shows steady updates while retaining cold and warm states as separate axes. The companion preserves cold frame zero and warm replay frame zero rather than mixing them with these means. At all five capacities, the warmed hot-statistics trace has one hundred percent steady update and read hits under both policies. Yet full updates remain around three hundred forty-five to three hundred forty-seven milliseconds. The global host scan, stitch and metadata path survives residency. These are medians of within-reset means and full ranges across three resets; the same input sequence is used for equal-slot policy comparisons. We therefore cannot claim that increasing a hit fraction guarantees an end-to-end improvement, or declare a universal replacement-policy winner. Capacity is a memory constraint, not evidence that this small index must be faster when cached. [Point to the similar steady curves across capacity and leave a short reading pause.]

Figure cache-updates-steady | All 5 requested budgets × 2 policies × cold/warm replay. B4 includes CPU global scan, stitching and metadata; this is a hybrid engine, not a GPU-only or isolated cache speedup. Cold frame 0/warm replay frame 0 and steady frames 1–99 are separate. Per-reset mean caller_ms per update. Median and full min–max across 3 independent resets; phase reduced within each reset.
Registry SHA256: 89eb2f449b47324dfb1f8dbe38a5e73a79938938da20674ed85265db8ddc205a
Asset SHA256: 8802aed5e42d9eb203d7f3d395c30ce00367b23da4bd09fa7b7e436a55da32fa
Tasks: cache-10-activity-cold-hot_stats-hot, cache-10-activity-warm-hot_stats-hot, cache-10-lru-cold-hot_stats-hot, cache-10-lru-warm-hot_stats-hot, cache-100-activity-cold-hot_stats-hot, cache-100-activity-warm-hot_stats-hot, cache-100-lru-cold-hot_stats-hot, cache-100-lru-warm-hot_stats-hot, cache-25-activity-cold-hot_stats-hot, cache-25-activity-warm-hot_stats-hot, cache-25-lru-cold-hot_stats-hot, cache-25-lru-warm-hot_stats-hot, cache-5-activity-cold-hot_stats-hot, cache-5-activity-warm-hot_stats-hot, cache-5-lru-cold-hot_stats-hot, cache-5-lru-warm-hot_stats-hot, cache-50-activity-cold-hot_stats-hot, cache-50-activity-warm-hot_stats-hot, cache-50-lru-cold-hot_stats-hot, cache-50-lru-warm-hot_stats-hot

## 11. RQ3: page reads have a different contract
Allocation: 13:40-15:00 (80 seconds).

An individual page read is much smaller than a complete index update. Warmed hot-trace reads are around 0.019 to 0.020 milliseconds even though full updates are hundreds of milliseconds. We do not add these APIs or substitute one for the other. In the cold-start trace, capacity can improve page residency and avoid loading old payload, whereas dirty writes and host materialization remain. Actual hits are summed over references within each reset before forming a ratio; we do not average arbitrary frame ratios. Real-data reads show hit rates rising roughly from forty-six to seventy-eight to one hundred percent at five, twenty-five and one hundred percent capacity. Full real updates still occupy roughly 323 to 330 milliseconds. Physical transfer sums, requested allocation maxima, scratch, host backing and one-slot controls are in the companion. Hits need not avoid topology writes. [Compare the units with the previous slide before discussing the capacity trend.]

Figure cache-reads-steady | All 5 requested budgets × 2 policies × cold/warm replay. B4 includes CPU global scan, stitching and metadata; this is a hybrid engine, not a GPU-only or isolated cache speedup. Cold frame 0/warm replay frame 0 and steady frames 1–99 are separate. Per-reset mean caller_ms per page read (8 requests/frame); never added to update latency. Median and full min–max across 3 independent resets; phase reduced within each reset.
Registry SHA256: 89eb2f449b47324dfb1f8dbe38a5e73a79938938da20674ed85265db8ddc205a
Asset SHA256: 966735ae00ad9dc0d10268f5f45f67a8c44bd1e5dc5414378600aed4d8763220
Tasks: cache-10-activity-cold-hot_stats-hot, cache-10-activity-warm-hot_stats-hot, cache-10-lru-cold-hot_stats-hot, cache-10-lru-warm-hot_stats-hot, cache-100-activity-cold-hot_stats-hot, cache-100-activity-warm-hot_stats-hot, cache-100-lru-cold-hot_stats-hot, cache-100-lru-warm-hot_stats-hot, cache-25-activity-cold-hot_stats-hot, cache-25-activity-warm-hot_stats-hot, cache-25-lru-cold-hot_stats-hot, cache-25-lru-warm-hot_stats-hot, cache-5-activity-cold-hot_stats-hot, cache-5-activity-warm-hot_stats-hot, cache-5-lru-cold-hot_stats-hot, cache-5-lru-warm-hot_stats-hot, cache-50-activity-cold-hot_stats-hot, cache-50-activity-warm-hot_stats-hot, cache-50-lru-cold-hot_stats-hot, cache-50-lru-warm-hot_stats-hot

## 12. RQ4: the subwindow baseline matters
Allocation: 15:00-16:30 (90 seconds).

These exact component queries vary window selectivity on a highly fragmented prepared index. For the central window of volume fraction 0.001, GPU subwindow takes 0.108 milliseconds, CPU subwindow 0.152, and GPU directory 0.374. Their full five-call ranges are approximately 0.107 to 0.111, 0.152 to 0.156, and 0.369 to 0.773 respectively. These calls reuse one prepared index, so they do not measure preparation uncertainty. Looking only at a CPU full scan would overstate what the GPU directory adds. Subwindows avoid scanning irrelevant coordinates; the directory must still inspect records and refine candidate members. AABB intersection is insufficient when a region contains holes, and exact refinement can erase the pruning benefit. Large fragmented windows also change output size and component count. Preparation is a separately measured validation/copy/upload operation. The companion retains geometry, occupancy, positions, empty answers and preparation. [Point first to the smallest window and then the broad-window curves; do not infer a universal speedup.]

Figure spatial-fragmented-components | Center-window components queries on the fragmented workload, all applicable CPU/GPU paths and five selectivities. The top axis gives coordinate candidates/grid blocks, not returned ROI selectivity. Calls include synchronization and result materialization; external validation is excluded. Preparation is separate. Other window positions remain in full tables; this selection was fixed before timing. Median and full min–max across five calls to one prepared index, not five independent index builds. No confidence interval; preparation has one observation and no timing uncertainty.
Registry SHA256: 89eb2f449b47324dfb1f8dbe38a5e73a79938938da20674ed85265db8ddc205a
Asset SHA256: b9ce18e57f1dfdced30fb4e3a51ccb390f6606633c62def7f8177d08fc3c2bf4
Tasks: queries-fragmented

## 13. RQ4: prepare, associate, then traverse
Allocation: 16:30-17:55 (85 seconds).

Temporal association connects consecutive components that share active lattice blocks. The GPU counts label pairs; host code constructs association groups, IDs and events. One-to-one overlap preserves identity; splits and merges allocate fresh current IDs while retaining every edge. The generation-qualified graph prevents recycled component labels from resurrecting old lineages. Read the timing contracts separately. In merge/split, GPU preparation is 241.81 milliseconds and subsequent overlap plus host assembly is 5.18. Prepared CPU overlap is 9.59 and event assembly 0.00475; the checked tracker additionally validates and is a different comparison. Reporting only the GPU overlap would omit the dominant preparation API. Successor traversal is yet another operation: for these small retained graphs, CPU can beat GPU because launch and transfer overhead matter. Shared-block lineage is not particle tracking, and motion without overlap may look like disappearance and creation. History currently grows without automatic eviction. [Pause to identify each timing boundary before interpreting its relative height.]

Figure temporal-maintenance | Steady temporal costs for four synthetic cases. Checked CPU tracking includes topology validation; prepared CPU overlap and event assembly are separate probes. GPU maintenance includes overlap plus host event assembly after separately measured preparation. These contracts are not additive. Cold costs and real temporal results have separate companion panels. Median and full min–max range across three independent sequence resets of per-repeat mean costs: cold frame 0 separately; steady means over frames 1–99. Frame variation is not independent-repeat uncertainty. No confidence interval.
Registry SHA256: 89eb2f449b47324dfb1f8dbe38a5e73a79938938da20674ed85265db8ddc205a
Asset SHA256: 75e73590e1937dffbd2f28cbb5cf118da4b7e33d7971d5272bf79327bd4e70d5
Tasks: temporal-birth_death, temporal-bridge, temporal-merge_split, temporal-moving

## 14. Held-out WarpX: little repair benefit
Allocation: 17:55-19:05 (70 seconds).

These measurements start at step sixty after six calibration snapshots. The first evaluation frame initializes an engine, so its algorithm delta is zero even if the physical mask changed since step fifty. Steady means average the remaining ninety-four frames separately within three independent resets. Repair is 13.954 milliseconds, forced-full 13.775, and B2 24.422, with the complete reset ranges shown. The B3/B2 difference also reflects active compaction and retained allocations; it is not evidence for a large incremental gain. Full particle calls at steps five hundred and one thousand are GPU 217.427 and 214.653 milliseconds versus CPU 671.246 and 673.255. At step five hundred packing is 143.925921 milliseconds and bin/energy stream 5.867520; at step one thousand they are 142.683215 and 5.873664. Occupancy is only about 0.2 to 0.9 percent, so synthetic cases characterize broader regimes. This small computational pilot does not establish physical convergence.

Figure real-index | All five frozen index variants across 95 held-out frames; cold frame 0 and per-reset steady mean over frames 1–94 separate. Adaptive threshold remains 0.01. Full raw evidence retains every frame. Median and full min–max across 3 independent resets; phase reduced within each reset.
Registry SHA256: 89eb2f449b47324dfb1f8dbe38a5e73a79938938da20674ed85265db8ddc205a
Asset SHA256: 5e59861ee638afd93f189fa01f34740cb42d59a7c18fb63f71b195255e511e3d
Tasks: real-adaptive, real-b2, real-b3-full, real-cpu, real-repair

## 15. Conclusions and practical limits
Allocation: 19:05-20:00 (55 seconds).

The four answers are conditional. CUDA particle calls are faster here, but packing remains substantial. Repair value follows affected topology; the frozen fallback misses savings. Residency improves selected reads without removing CPU global work. Queries need selectivity and preparation reuse. Index-only B3 retains roughly 489 megabytes at the primary grid; B2 peaks near 497. Strict energy-threshold parity is validated on this toolchain, with LGPL attribution for the compensated helper; portability needs new checks. Moving or adaptive grids, multiple GPUs, hierarchy and in-situ integration remain future work. The measured priorities are host packing, bounded history and a richer repair cost model.


## Bibliography

[1] J. Jaiganesh and M. Burtscher. A High-Performance Connected Components Implementation for GPUs. HPDC, 2018. doi:10.1145/3208040.3208041.

[2] C. Hong, L. Dhulipala and J. Shun. Exploring the Design Space of Static and Incremental Graph Connectivity Algorithms on GPUs. PACT, 2020. arXiv:2008.11839.

[3] J. Holm, K. de Lichtenberg and M. Thorup. Poly-logarithmic deterministic fully-dynamic algorithms for connectivity, minimum spanning tree, 2-edge, and biconnectivity. JACM 48(4):723–760, 2001. doi:10.1145/502090.502095.

[4] W. Han, D. Mawhirter, B. Wu and M. Buland. Graphie: Large-Scale Asynchronous Graph Traversals on Just a GPU. PACT, 2017. doi:10.1109/PACT.2017.41.

[5] A. Myers et al. Porting WarpX to GPU-accelerated platforms. Parallel Computing 108:102833, 2021. doi:10.1016/j.parco.2021.102833.
