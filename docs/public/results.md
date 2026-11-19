# Results, provenance and limits

## Study scope

The recorded campaign ran on one RTX 3090/SM86, CUDA 13.2.86, GNU 13.3 and glibc 2.39. Its explicit selected matrix contained 221 tasks over eight configuration groups and 195,000 raw measurement records. The selection was orthogonal rather than an exhaustive Cartesian product. Synthetic sequences used 100 frames; the real evaluation used 95 frames, with cold construction separated from later updates. No new GPU experiment is claimed by this public-repository packaging.

The [technical report](../../paper/report.pdf) provides methods and measured conclusions. The [aggregate table](../../benchmarks/results/summary.csv.gz) retains all original summary rows, metrics, dimensions, reducers and numeric values; the export only removes the private absolute `task` path and internal review-status column. `task_id` remains. [provenance.json](../../benchmarks/provenance.json) records the source/export hashes, original measured identities, repeat populations and source-file fingerprints. It is a public export record, not a substitute for the original raw-data audit or independent replication.

To inspect the table using the Python standard library:

```python
import csv, gzip
with gzip.open("benchmarks/results/summary.csv.gz", "rt", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["metric"] == "caller_ms" and row["repeat_aggregate"] == "mean":
            print(row["task_id"], row["dimensions"], row["median"])
```

Dimensions are JSON strings. A task may have several phases, API kinds and reducer rows: filter them explicitly rather than mixing cold/steady or sum/mean/max. The CSV is compressed because its expanded form repeats substantial metadata.

## Main findings

- **Particle pipelines:** GPU full calls were faster in the measured workloads, but validation/packing and transfers remained material. Synthetic paired speedup ratios are withheld where retained input-file fingerprints were unavailable.
- **Incremental repair:** repair beat same-engine full reconstruction at the lowest dispersed change levels in the selected 20%-occupancy workload, but lost at higher levels. This bracket is workload-specific. Localized updates evolved the component structure, confounding any conclusion based on change percentage alone. B2 could still be the stronger practical baseline.
- **Real updates:** B3 repair was close to, rather than clearly better than, B3 forced-full. B3 and B2 differ in allocation and active compaction, so their gap does not isolate incremental reuse.
- **Cache residency:** hits can avoid some old-payload loads, but not new writes, full host output or global CPU stitching/metadata. High hit rates and a fully resident payload do not establish lower whole-update latency. Page reads and complete updates are separate APIs.
- **Queries:** a coordinate subwindow is a strong exact baseline. Directory filtering may add overhead, and a bounding box needs actual-member refinement. Preparation can be amortized over repeated queries, but is not free.
- **Tracking:** GPU overlap counting and successor traversal have different cost profiles; CPU can win small lineage-graph traversals. Host event/ID assembly remains explicit.

These are scoped observations, not promises of universal GPU, incremental or cache-policy superiority. Standalone figure PDFs are under [benchmarks/figures](../../benchmarks/figures/); the selected overview image in the README is unchanged from the recorded figure export.

## Reproduction boundaries

The published code contains the same C++/CUDA algorithms as the measured prototype. Public documentation, paths and support-script fixes can differ from the original frozen campaign inventory. Rebuilding this repository yields a new binary identity; it does not recreate the old measured hash automatically. The original producer inventory/binary hashes are retained as historical identifiers only.

Large HDF5/NPZ inputs, raw per-frame benchmark logs and operational account records are intentionally absent. Re-run the supplied generators/configurations to obtain new inputs/results; exact reanalysis of the original raw campaign requires those separately retained originals. The repository does not imply public access to a private dataset backup.

Original numerical validation is limited to the recorded GNU/glibc/CUDA arithmetic. B3/B4 retain full CPU backing/output costs; GPU query handles have a separate full index outside the B4 budget. Tracking history grows without automatic truncation. No AMR/moving analysis-grid, multi-GPU or in-situ implementation is claimed. The real physics pilot has no convergence validation.

Development used AI-assisted implementation and iterative review. Automated checks and local reviews are not external peer review or scientific validation of the physics model.
