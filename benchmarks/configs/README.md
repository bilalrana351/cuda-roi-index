# Historical selected campaign configurations

These eight groups contain the 221 selected benchmark tasks. The selection is
orthogonal, not every combination of every suggested parameter. Configurations
include explicit per-task timeouts. Runtime/storage costs can be significant;
use the small CPU/quick configs under `configs/benchmarks/` first.

Seven group files preserve the original selected config bytes. The real-particle
config replaces old machine-specific input locations with `data/` paths and adds
this explanation, so it has a new configuration hash. Generate the corresponding
portable particle files first. The original measured identities remain historical
identifiers in `benchmarks/provenance.json`.

Example on a prepared CUDA host:

```sh
python3 scripts/benchmark_campaign.py \
  --binary build-cuda/roi_benchmark --config benchmarks/configs/construction.json \
  --output results/construction --wall-seconds 3600 --max-output-mb 200 --exclusive
```

Only assert `--exclusive` when competing work is actually absent. For real-summary
tasks, add `--series data/portable/series.txt`. The runner verifies the series
contract, input hashes, source/config/binary identity, completed output and
coverage; separate output groups and changed identities need distinct directories.
This repository does not include the original large data or raw timing logs.
