#!/usr/bin/env python3
"""Small end-to-end runner contract checks; no GPU or bulky inputs required."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def run(exe, *args, success=True):
    p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=30)
    rows = [json.loads(line) for line in p.stdout.splitlines()]
    assert (p.returncode == 0) == success, (args, p.stderr)
    assert rows
    if success:
        assert all(r.get('valid', True) and r.get('correct', True) for r in rows), rows
    else:
        assert rows[-1]['kind'] == 'fatal' and rows[-1]['valid'] is False
    return rows


def main(exe):
    exe = Path(exe).resolve()
    rows = run(exe, 'sequence', '--grid', 16, '--frames', 100, '--repeats', 2,
               '--occupancy', .2, '--delta', .2, '--variant', 'cpu')
    measured = [r for r in rows if r['kind'] == 'measurement']
    assert len(measured) == 200
    first = measured[:100]
    second = measured[100:]
    assert [r['input_fnv1a64'] for r in first] == [r['input_fnv1a64'] for r in second]
    for i, row in enumerate(measured):
        assert row['active_blocks'] == round(.2 * 16**3)
        assert row['activations'] == row['deletions'] == (409 if i % 100 else 0)
        assert row['correct'] and row['valid'] and row['performance_sample'] is False
        assert row['caller_ms'] >= 0 and row['validation_ms'] >= 0
    run(exe, 'sequence', '--grid', 16, '--frames', 2, '--occupancy', .05, '--delta', .2, success=False)
    run(exe, 'sequence', '--grid', 16, '--frames', 2, '--variant', 'adaptive', success=False)
    rows = run(exe, 'queries', '--grid', 16, '--case', 'hole', '--repeats', 5, '--variant', 'cpu')
    query = [r for r in rows if r['kind'] == 'measurement']
    assert len(query) == 6 * 5 * 5 * 5  # two block paths + three component paths.
    assert all(r['result_count'] == 0 for r in query if r['window_volume_fraction'] == .001 and r['window_id'] == 'center')
    assert all(r['cpu_preparation_ms'] >= 0 for r in query)
    rows = run(exe, 'temporal', '--grid', 16, '--case', 'merge_split', '--frames', 24, '--repeats', 1, '--variant', 'cpu')
    assert len([r for r in rows if r['kind'] == 'temporal_assembly']) >= 23
    particle = run(exe, 'particles', '--grid', 8, '--particles', 1000, '--repeats', 2, '--variant', 'cpu')
    assert len([r for r in particle if r['kind'] == 'particle_summary']) == 2
    assert all(r['summary_blocks'] == 512 and r['caller_ms'] >= 0 for r in particle if r['kind'] == 'particle_summary')
    assert {r['window_id'] for r in query} == {'center','boundary-low','boundary-high','interior-0','interior-1','outside'}
    assert all(r['result_count'] == 0 and r['coordinate_candidates'] == 0 for r in query if r['window_id'] == 'outside')
    assert all(0 <= r['coordinate_candidate_fraction'] <= 1 and 0 <= r['result_fraction'] <= 1 for r in query)
    run(exe, 'queries', '--grid', 8, '--repeats', 4, success=False)
    with tempfile.TemporaryDirectory(prefix='roi-benchmark-contract-') as directory:
        temp = Path(directory)
        header = 'ROI_SUMMARY_SERIES 1\n8 8 8\n-0.000002 -0.000001 0.000003\n0.000006 0.000005 0.000015\n0 0.5 1\n'
        lines = []
        for frame in range(3):
            data = b'ROICNT01' + struct.pack('<Q', 512)
            data += b''.join(struct.pack('<QQ', 100, 80 + frame if i < 10 else 10) for i in range(512))
            path = temp / f'f{frame}.counts'
            path.write_bytes(data)
            lines.append(f'{10+frame*10} {1e-12*(frame+1):.17g} {hashlib.sha256(data).hexdigest()} {"a"*64} "{path.name}"')
        series = temp / 'series.txt'
        series.write_text(header + '\n'.join(lines) + '\n')
        rows = run(exe, 'real', '--series', series, '--variant', 'cpu', '--repeats', 2)
        real = [r for r in rows if r['kind'] == 'measurement']
        assert len(real) == 6 and all(r['active_blocks'] == 10 for r in real)
        assert [r['iteration'] for r in real] == [10, 20, 30, 10, 20, 30]
        assert all(r['controlled_rates'] is False for r in real)
        # Same complete summary contract feeds cache/query/temporal paths as well.
        run(exe, 'temporal', '--series', series, '--variant', 'cpu', '--frames', 2, '--repeats', 1)
        spatial = run(exe, 'queries', '--series', series, '--variant', 'cpu', '--repeats', 5)
        assert {r['frame'] for r in spatial if r['kind'] == 'measurement'} == {0,1,2}
        selected = run(exe, 'queries', '--series', series, '--variant', 'cpu', '--repeats', 5, '--frame-index', 1)
        assert {r['iteration'] for r in selected if r['kind'] == 'measurement'} == {20}
        run(exe, 'queries', '--series', series, '--frame-index', 3, '--repeats', 5, success=False)
        series.write_text(header + lines[0] + '\n20 2e-12 truncated\n')
        run(exe, 'real', '--series', series, '--variant', 'cpu', success=False)
        series.write_text(header + '\n'.join(lines) + '\n')
        (temp / 'f1.counts').write_bytes(b'ROICNT01')
        run(exe, 'real', '--series', series, '--variant', 'cpu', success=False)
    print('runner contracts passed: 100-frame resets, JSON rates, prepared queries, temporal assembly, particles, real transport and rejection')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary')
    main(p.parse_args().binary)
