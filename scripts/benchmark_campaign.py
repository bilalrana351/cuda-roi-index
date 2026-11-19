#!/usr/bin/env python3
"""Bounded sequential, resumable campaign. Never detects/claims GPU exclusivity.
Only an explicit parent --exclusive assertion marks publishable candidate rows.
"""
import argparse
import fcntl
import gzip
import shutil
import shlex
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def sources():
    paths = [ROOT / 'CMakeLists.txt']
    for directory, patterns in [('include/roi', ['*.hpp']), ('src', ['*.cpp', '*.cu']),
                                ('tests', ['*.cpp', 'python/test_benchmark_*.py']), ('scripts', ['benchmark_*.py', 'benchmark_*.sh']),
                                ('configs/benchmarks', ['*.json', 'final/*.json']), ('docs', ['BENCHMARKS.md', 'EVALUATION_PROTOCOL.md'])]:
        for pattern in patterns:
            paths += sorted((ROOT / directory).glob(pattern))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}

def metadata():
    # Safe allowlist only: no environment, credentials, process arguments or logs.
    commands = [['date', '-u', '+%FT%TZ'], ['uname', '-smr'], ['g++', '--version'],
                ['cmake', '--version'], ['/usr/local/cuda/bin/nvcc', '--version'],
                ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,compute_cap', '--format=csv,noheader'],
                ['getconf', '_NPROCESSORS_ONLN'], ['ldd', '--version']]
    result = {}
    for command in commands:
        try:
            p = subprocess.run(command, capture_output=True, text=True, timeout=12, check=False)
            result[' '.join(command)] = {'exit_code': p.returncode, 'stdout': p.stdout[:4096], 'stderr': p.stderr[:1024]}
        except (OSError, subprocess.TimeoutExpired) as error:
            result[' '.join(command)] = {'unavailable': type(error).__name__}
    for path in ['/sys/fs/cgroup/cpu.max', '/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/cpuset.cpus.effective']:
        try:
            result[path] = Path(path).read_text()[:128]
        except OSError:
            pass
    return result

def write(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)

def strict_json(text):
    def bad(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    return json.loads(text, parse_constant=bad)

def validate_tasks(config):
    seen = set()
    for task in config['tasks']:
        name = task['id']
        if not isinstance(name, str) or not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name):
            raise ValueError('unsafe task ID')
        if name in seen:
            raise ValueError('duplicate task ID: ' + name)
        seen.add(name)

def selected_tasks(config, selections):
    """Filter scheduling only; identity always covers the complete config."""
    if not selections:
        return {t['id'] for t in config['tasks']}
    ids = [name for selection in selections for name in selection.split(',')]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate task selection')
    known = {t['id'] for t in config['tasks']}
    if set(ids) - known:
        raise ValueError('unknown task selection: ' + ','.join(sorted(set(ids) - known)))
    chosen = set(ids)
    # Calibration is a prerequisite, never recomputed on a resumed subset.
    if any(t['id'] in chosen and '--threshold-file' in t.get('args', []) and t['command'] != 'calibrate' for t in config['tasks']):
        calibrations = [t['id'] for t in config['tasks'] if t['command'] == 'calibrate']
        if len(calibrations) != 1 or config['tasks'][0]['id'] != calibrations[0]:
            raise ValueError('adaptive selection requires one leading calibration task')
        chosen.update(calibrations)
    return chosen

def validate_rows(path, task, series_frames=None):
    """Independent command coverage plus a final record; valid JSON prefixes fail closed."""
    from collections import Counter
    import math
    options = {}
    args = list(map(str, task.get('args', [])))
    for i, arg in enumerate(args[:-1]):
        if arg.startswith('--') and not args[i + 1].startswith('--'):
            options[arg] = args[i + 1]
    n = lambda key, default: int(options.get('--' + key, default))
    command = task['command']
    repeats, warmup = n('repeats', 3), n('warmup', 1)
    frames = n('frames', len(series_frames) if series_frames else 100)
    if command == 'real': frames = len(series_frames or [])
    if command == 'construction': frames = 1
    gpu = options.get('--variant', 'cpu') != 'cpu'
    rows = [strict_json(line) for line in path.read_text().splitlines()]
    if not rows or rows[-1].get('kind') != 'completion':
        raise ValueError('missing final completion record')
    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('nonfinite JSON number')
        if isinstance(value, dict):
            for key, item in value.items():
                finite(item)
                if key.endswith('_ms') or key.endswith('_s'):
                    if item is not None and (not isinstance(item, (int, float)) or isinstance(item, bool) or item < 0):
                        raise ValueError('invalid time: ' + key)
        if isinstance(value, list):
            for item in value: finite(item)
    result_kinds = {'measurement', 'warmup', 'particle_summary', 'particle_summary_warmup',
                    'preparation', 'page_read', 'page_read_warmup', 'cache_warmup',
                    'temporal_cpu', 'temporal_gpu', 'temporal_overlap', 'temporal_assembly',
                    'descendants', 'calibration'}
    legal = result_kinds | {'teardown', 'calibration_candidate', 'calibration_rule', 'completion'}
    actual = Counter()
    keys = set()
    for row in rows:
        finite(row)
        kind = row.get('kind')
        if kind not in legal or row.get('valid') is False or row.get('correct') is False:
            raise ValueError('invalid result category/correctness')
        if kind == 'completion':
            if row is not rows[-1]: raise ValueError('completion must be last')
            continue
        if row.get('experiment_id') not in {task['id'], task['id'] + '-warmup'} or row.get('command') != command:
            raise ValueError('wrong task identity')
        if kind in result_kinds:
            if row.get('valid') is not True or row.get('correct') is not True:
                raise ValueError('unvalidated timed result: ' + kind)
            field = 'preparation_ms' if kind == 'preparation' else 'caller_ms'
            if field not in row: raise ValueError('missing result time')
        # Warmup temporal trace is separately marked and checked below.
        phase = bool(row.get('warmup_trace'))
        key = (phase, kind, row.get('repeat'), row.get('frame'), row.get('variant'),
               row.get('query'), row.get('window_volume_fraction'), row.get('window_id'),
               row.get('request'), row.get('source_frame'), row.get('candidate_threshold'))
        if key in keys: raise ValueError('duplicate result coverage')
        keys.add(key)
        actual[phase, kind] += 1
    if rows[-1].get('emitted_rows') != len(rows) - 1 or rows[-1].get('experiment_id') != task['id']:
        raise ValueError('completion count/identity mismatch')
    expected = Counter()
    def count(kind, value, phase=False):
        if value: expected[phase, kind] = value
    if command in {'sequence', 'real', 'construction'}:
        count('measurement', repeats * frames); count('warmup', warmup); count('teardown', repeats)
    elif command == 'particles':
        for kind in ['measurement', 'particle_summary']: count(kind, repeats)
        for kind in ['warmup', 'particle_summary_warmup']: count(kind, warmup)
    elif command == 'cache':
        count('measurement', repeats * frames); count('teardown', repeats)
        reads = n('requests', 64) if options.get('--trace', 'hot') != 'update' else 0
        count('page_read', repeats * frames * reads)
        if options.get('--cache-state', 'cold') == 'warm':
            count('cache_warmup', repeats * frames); count('page_read_warmup', repeats * frames * reads)
    elif command == 'queries':
        selected = {n('frame-index', 0)} if '--frame-index' in options else ({0, len(series_frames)//2, len(series_frames)-1} if series_frames else {0})
        if repeats < 5: raise ValueError('queries need five repeats')
        paths = 10 if gpu else 5
        count('measurement', len(selected) * 30 * repeats * paths)
        count('warmup', len(selected) * 30 * warmup * paths)
        count('preparation', len(selected) * (2 if gpu else 1))
        for phase, kind, rep, frame, variant, query, volume, window, request, source, candidate in keys:
            if kind in {'measurement', 'warmup'}:
                if (frame not in selected or volume not in {.001,.01,.1,.5,1.} or
                    window not in {'center','boundary-low','boundary-high','interior-0','interior-1','outside'} or
                    query not in {'blocks','components'} or rep not in range(warmup if kind == 'warmup' else repeats)):
                    raise ValueError('invalid spatial coverage')
    elif command == 'calibrate':
        count('calibration', 6 * frames); count('calibration_candidate', 10); count('calibration_rule', 1)
    elif command == 'temporal':
        for phase, rs in [(False, repeats), (True, 1 if warmup else 0)]:
            phase_frames = min(3, frames) if phase else frames
            count('temporal_cpu', rs * phase_frames, phase)
            count('temporal_overlap', rs * max(0, phase_frames-1), phase)
            count('temporal_assembly', rs * max(0, phase_frames-1), phase)
            if gpu:
                count('temporal_gpu', rs * phase_frames, phase); count('preparation', rs * phase_frames, phase)
                components = {(r['repeat'],r['frame']): r['components'] for r in rows if r.get('kind')=='temporal_cpu' and bool(r.get('warmup_trace'))==phase}
                descendants = sum(2 for rep in range(rs) for k in range(1,phase_frames) for source in {0,k//2,k-1} if components.get((rep,source),0))
                count('descendants', descendants, phase)
    else: raise ValueError('unknown task command')
    if actual != expected:
        raise ValueError(f'incomplete result coverage: expected {dict(expected)}, got {dict(actual)}')
    # Require all frame/repeat pairs, not only aggregate row counts.
    if command in {'sequence','real','construction','cache','temporal','particles'}:
        kind = 'temporal_cpu' if command == 'temporal' else 'measurement'
        expected_pairs = {(r,f) for r in range(repeats) for f in range(1 if command=='particles' else frames)}
        pairs = {(r['repeat'],r['frame']) for r in rows if r.get('kind')==kind and not r.get('warmup_trace')}
        if pairs != expected_pairs: raise ValueError('missing frame/repeat coverage')
    if command == 'temporal':
        for phase, rs in [(False,repeats),(True,1 if warmup else 0)]:
            nf=min(3,frames) if phase else frames
            for kind in ['temporal_cpu','temporal_overlap','temporal_assembly'] + (['temporal_gpu','preparation'] if gpu else []):
                want={(r,f) for r in range(rs) for f in range(1 if kind in {'temporal_overlap','temporal_assembly'} else 0,nf)}
                got={(r['repeat'],r['frame']) for r in rows if r.get('kind')==kind and bool(r.get('warmup_trace'))==phase}
                if got != want: raise ValueError('incomplete temporal frame coverage')
            if gpu:
                components={(r['repeat'],r['frame']):r['components'] for r in rows if r.get('kind')=='temporal_cpu' and bool(r.get('warmup_trace'))==phase}
                want={(rep,k,s,v) for rep in range(rs) for k in range(1,nf) for s in {0,k//2,k-1} for v in ['cpu-descendants','gpu-descendants'] if components.get((rep,s),0)}
                got={(r['repeat'],r['frame'],r['source_frame'],r['variant']) for r in rows if r.get('kind')=='descendants' and bool(r.get('warmup_trace'))==phase}
                if got != want: raise ValueError('incomplete descendants coverage')
    if command == 'queries':
        paths = [('cpu-full','blocks'),('cpu-subwindow','blocks'),('cpu-full','components'),('cpu-subwindow','components'),('cpu-directory','components')]
        if gpu: paths += [(v.replace('cpu','gpu'),q) for v,q in paths[:]]
        for kind, rs in [('measurement',repeats),('warmup',warmup)]:
            want={(k,r,f,v,q,x,w) for k in [kind] for r in range(rs) for f in selected for v,q in paths for x in [.001,.01,.1,.5,1.] for w in ['center','boundary-low','boundary-high','interior-0','interior-1','outside']}
            got={(r['kind'],r['repeat'],r['frame'],r['variant'],r.get('query'),r.get('window_volume_fraction'),r.get('window_id')) for r in rows if r.get('kind')==kind}
            if got != want: raise ValueError('incomplete spatial Cartesian coverage')
    if command == 'cache':
        for kind in ['page_read'] + (['page_read_warmup'] if options.get('--cache-state')=='warm' else []):
            want={(r,f,q) for r in range(repeats) for f in range(frames) for q in range(reads)}
            got={(r['repeat'],r['frame'],r['request']) for r in rows if r.get('kind')==kind}
            if got != want: raise ValueError('incomplete page read coverage')
    return len(rows), sum(v for (phase, kind), v in actual.items() if not phase and kind in result_kinds)

def verify_series(path):
    path = Path(path).resolve()
    lines = path.read_text().splitlines()
    if len(lines) < 6 or lines[0] != 'ROI_SUMMARY_SERIES 1':
        raise ValueError('invalid portable series contract')
    import math
    shape = [int(x) for x in lines[1].split()]
    blocks = math.prod(shape)
    frames = []
    for line in lines[5:]:
        if not line:
            continue
        fields = shlex.split(line)
        if len(fields) != 5:
            raise ValueError('malformed series frame')
        source = path.parent / fields[4]
        if source.stat().st_size != 16 + 16 * blocks or sha(source) != fields[2]:
            raise ValueError('portable counts length or SHA256 mismatch')
        frames.append({'iteration': int(fields[0]), 'counts_sha256': fields[2], 'particle_source_sha256': fields[3]})
    if not frames:
        raise ValueError('empty series')
    return frames

def run(args):
    config_path = Path(args.config).resolve()
    config = strict_json(config_path.read_text())
    validate_tasks(config)
    selected = selected_tasks(config, getattr(args, 'only_task', None))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.campaign.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        binary = Path(args.binary).resolve()
        source_files = sources()
        source_hash = hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest()
        series_frames = verify_series(args.series) if args.series else None
        particle_inputs = {}
        for task in config['tasks']:
            task_args = list(map(str, task.get('args', [])))
            if '--input' in task_args:
                input_path = Path(task_args[task_args.index('--input') + 1]).resolve()
                particle_inputs[str(input_path)] = sha(input_path)
        identity = {'particle_inputs': particle_inputs, 'series_frames': series_frames, 'series_contract_sha256': sha(args.series) if args.series else None, 'schema': 'roi-campaign-v1', 'config_sha256': sha(config_path), 'source_sha256': source_hash,
                    'binary_sha256': sha(binary), 'timing_context': 'exclusive-campaign' if args.exclusive else 'concurrent-smoke',
                    'source_files': source_files}
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            if any(old.get(k) != identity[k] for k in ['config_sha256', 'source_sha256', 'binary_sha256', 'timing_context', 'series_contract_sha256', 'particle_inputs']):
                raise ValueError('resume identity changed: use a distinct output directory')
        else:
            write(manifest_path, {**identity, 'metadata': metadata(), 'build_contract': 'Release C++/CUDA17 SM86 --fmad=false --prec-div=true -lineinfo; see build logs'})
        (output / 'config.snapshot.json').write_text(json.dumps(config, indent=2) + '\n')
        if args.series:
            (output / 'series.snapshot.txt').write_text(Path(args.series).read_text())
        build_cache = binary.parent / 'CMakeCache.txt'
        if build_cache.exists():
            allowed = {'CMAKE_BUILD_TYPE', 'CMAKE_CXX_COMPILER', 'CMAKE_CUDA_COMPILER', 'CMAKE_CUDA_ARCHITECTURES', 'CMAKE_CXX_FLAGS', 'CMAKE_CXX_FLAGS_RELEASE', 'CMAKE_CUDA_FLAGS', 'CMAKE_CUDA_FLAGS_RELEASE'}
            cache = {}
            for line in build_cache.read_text().splitlines():
                if ':' in line and '=' in line:
                    key = line.split(':', 1)[0]
                    if key in allowed:
                        cache[key] = line.split('=', 1)[1]
            write(output / 'build-settings.json', cache)
        began = time.monotonic()
        for task in config['tasks']:
            task_id = task['id']
            if not task_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in task_id):
                raise ValueError('unsafe task ID')
            raw = output / (task_id + '.jsonl.gz')
            done = output / (task_id + '.done.json')
            if done.exists():
                info = json.loads(done.read_text())
                if info.get('raw_sha256') != sha(raw):
                    raise ValueError('completed raw output hash changed')
                if info.get('threshold_sha256') and info['threshold_sha256'] != sha(output / 'threshold.txt'):
                    raise ValueError('completed threshold hash changed')
                continue
            if task_id not in selected:
                continue
            if sum(p.stat().st_size for p in output.iterdir() if p.is_file()) > args.max_output_mb * 1024**2:
                print(json.dumps({'status': 'output_size_stop', 'next_task': task_id}), flush=True)
                return
            remaining = args.wall_seconds - (time.monotonic() - began)
            if remaining < 1:
                print(json.dumps({'status': 'bounded_stop', 'next_task': task_id}), flush=True)
                return
            command = [str(binary), task['command']] + [str(x).replace('{output}', str(output)) for x in task.get('args', [])]
            command += ['--id', task_id, '--source-sha256', source_hash, '--tag', identity['timing_context']]
            if args.series and task['command'] != 'calibrate':
                command += ['--series', str(Path(args.series).resolve()), '--dataset-sha256', sha(args.series)]
            timeout = min(task.get('timeout_s', 300), remaining)
            partial = output / (task_id + '.partial.jsonl')
            start = time.monotonic()
            status = {'id': task_id, 'command': command, 'timeout_s': timeout, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            try:
                with partial.open('w') as out, (output / (task_id + '.stderr.log')).open('w') as err:
                    p = subprocess.run(command, stdout=out, stderr=err, timeout=timeout, check=False)
                status['exit_code'] = p.returncode
                if p.returncode:
                    raise RuntimeError('runner returned nonzero')
                rows, measured = validate_rows(partial, task, series_frames)
                packed = output / (task_id + '.partial.jsonl.gz')
                with partial.open('rb') as source, gzip.open(packed, 'wb', compresslevel=6) as target:
                    shutil.copyfileobj(source, target)
                packed.replace(raw)
                partial.unlink()
                status.update({'rows': rows, 'measured_rows': measured, 'raw_sha256': sha(raw), 'elapsed_s': time.monotonic() - start})
                if '--threshold-file' in task.get('args', []):
                    status['threshold_sha256'] = sha(output / 'threshold.txt')
                write(done, status)
                print(json.dumps({'id': task_id, 'status': 'complete', 'elapsed_s': status['elapsed_s'], 'rows': rows}), flush=True)
            except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
                status.update({'status': type(error).__name__, 'elapsed_s': time.monotonic() - start})
                write(output / (task_id + '.failed.json'), status)
                raise
    finally:
        lock.close()

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--binary', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--wall-seconds', type=float, default=300)
    p.add_argument('--max-output-mb', type=float, default=50)
    p.add_argument('--exclusive', action='store_true', help='parent assertion that competing work has ended; never inferred from utilization')
    p.add_argument('--only-task', action='append', help='schedule selected IDs (repeatable/comma-separated); complete config identity and calibration are retained')
    p.add_argument('--series', help='verified portable summary-series contract for real tasks')
    run(p.parse_args())
