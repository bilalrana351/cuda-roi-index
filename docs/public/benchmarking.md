# Benchmarking and measurement contracts

## Small synthetic example

The binary prints JSONL rows. Use a fresh output directory for each changed source/configuration/binary identity:

```sh
./build/roi_benchmark sequence --grid 8 --frames 4 --repeats 1 --warmup 1
python3 scripts/benchmark_campaign.py \
  --binary build/roi_benchmark \
  --config configs/benchmarks/cpu-smoke.json \
  --output results/cpu-smoke --wall-seconds 90
```

That CPU smoke is not representative performance. `configs/benchmarks/quick.json` contains CUDA paths as well and requires a CUDA-enabled binary. Larger generic configurations are supplied alongside it. The historical 221-task selection is also available under `benchmarks/configs/`, with portable real-particle input paths. They define explicit task/time/output limits; inspect the JSON before running a large sweep. Real tasks need separately generated data, not just a config file.

The runner is sequential and resumable. It records source/config/binary/input identities, checks completed output hashes and coverage, and rejects changed resume identities. `--only-task` narrows scheduling without redefining the complete config identity. It never silently claims an idle/exclusive GPU. `--exclusive` is the operator's assertion that competing work has ended; it is not a measurement that establishes exclusivity. Concurrent smoke timing is not publication evidence.

## Separate the workloads

- Particle summary computation and complete particle-to-index calls are separate measurements.
- Fresh construction has no prior topology to reuse.
- Sequence reset frame 0 is cold construction; later frames are steady updates.
- A warmed page read and a complete global cache update are separate APIs, not parts to add together.
- Query preparation is separate from queries on that prepared handle.
- Temporal preparation, overlap/event maintenance, prepared CPU probes and successor traversal have different contracts.

Whole-call timing includes synchronized host results, validation/packing, allocations inside the call, transfers, computation and internal cleanup. It excludes data generation/loading, external correctness checks and later destruction of returned results. Constructor allocation policies are stated for each API. CUDA event intervals can overlap wall-time stages and must not be summed into a fabricated total.

Memory counters describe requested allocations, not driver/context overhead. Persistent index bytes, reusable scratch, host backing and returned host outputs have separate scopes. Cache hit rate, avoided old-payload H2D bytes, actual transfer volume and total latency are different metrics.

## Repeat populations

The historical study used five independent fresh construction calls, five warmed particle calls, three independent resets of synthetic/real sequences, and five spatial queries on one prepared handle. Sequence means are computed within each reset, then summarized across resets. Frames are not independent repeats. Reported ranges/quartiles are descriptive, not confidence intervals. Fixed workload order and unlocked GPU clocks are limitations.

## Analysis

`analyze_results.py` reads complete runner output plus the exact expected configuration bytes. It verifies hashes, task/row coverage, finite values, ROI validity and matched fingerprints before publishing analysis. It uses bounded disk-backed reduction rather than loading the full campaign into RAM. Leave at least 2 GiB free disk; temporary work is written under the project rather than a small RAM-backed `/tmp`.

For a CPU smoke inspection:

```sh
mkdir -p results/analysis-tooling
python3 scripts/analyze_results.py results/cpu-smoke \
  --expect-config configs/benchmarks/cpu-smoke.json \
  --smoke --no-figures \
  --output results/analysis-tooling/cpu-smoke
```

Smoke output is explicitly nonpublication. Final analysis requires complete exclusive evidence and all expected groups; a short wall-time cap may leave a campaign incomplete. Do not convert a coverage failure into a speedup claim. Reusing an existing output directory is intentionally restricted.

The [published aggregate table](../../benchmarks/results/summary.csv.gz) is a public export of original measurements, not newly generated rows. See [results.md](results.md) and [provenance](../../benchmarks/provenance.json).
