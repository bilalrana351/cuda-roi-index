#!/usr/bin/env python3
"""Tiny NumPy transport integration fixtures; run on remote, never production data."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np
from benchmark_convert_series import convert
from benchmark_campaign import verify_series


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('expected transport rejection')


def main(exe):
    exe = Path(exe).resolve()
    with tempfile.TemporaryDirectory(prefix='roi-transport-test-') as directory:
        temp = Path(directory)
        rows = []
        for step in [10, 60, 70]:
            path = temp / f'f{step}.npz'
            total = np.full(512, 100, dtype='<u8')
            high = np.full(512, 10, dtype='<u8')
            high[:20] = 80 + step % 3
            np.savez_compressed(path, total=total, high=high, mask=(high >= 50).astype('u1'),
                                shape=np.array([8, 8, 8]), lower_m=np.array([0., 0., 0.]),
                                upper_m=np.array([1e-6, 2e-6, 3e-6]), iteration=np.array(step),
                                time_s=np.array(step * 1e-15), E0_J=np.array(100 * 1.602176634e-19),
                                alpha=np.array(.5), Nmin=np.array(1))
            rows.append({'grid': 8, 'iteration': step, 'time_s': step * 1e-15,
                         'counts_producer': 'roi::summarize C++ canonical binary64',
                         'split': 'calibration' if step <= 50 else 'evaluation',
                         'summary_file': path.name, 'summary_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                         'source_sha256': 'a' * 64})
        # These are transport-test fixtures attesting a fake producer string, not
        # scientific input; production provenance is reviewed by the parent.
        manifest = temp / 'series.json'
        manifest.write_text(json.dumps({'schema': 'roi-canonical-summary-series-v1', 'frames': rows,
                                       'fixed_lab_lattice': {'lower_m': [0., 0., 0.], 'upper_m': [1e-6, 2e-6, 3e-6]},
                                       'thresholds': {'E0_eV': 100, 'alpha': .5, 'Nmin': 1}}))
        output = temp / 'portable'
        convert(manifest, output, 8)
        series = output / 'series.txt'
        assert len(verify_series(series)) == 2
        counts = output / 'frame-0000000060.counts'
        raw = counts.read_bytes()
        assert raw[:16] == b'ROICNT01' + struct.pack('<Q', 512)
        assert struct.unpack('<QQ', raw[16:32]) == (100, 80)
        tasks = [('real', ['--variant', v, '--repeats', '1']) for v in ['cpu', 'b2', 'b3-full', 'repair']]
        tasks += [('cache', ['--variant', v, '--case', 'real', '--page', '4', '--budget', '.25', '--requests', '3', '--cache-state', state, '--repeats', '1'])
                  for v in ['lru', 'activity'] for state in ['cold', 'warm']]
        tasks += [('queries', ['--variant', 'all', '--case', 'real', '--repeats', '5']),
                  ('temporal', ['--variant', 'all', '--case', 'real', '--repeats', '1'])]
        for command, args in tasks:
            p = subprocess.run([str(exe), command, '--series', str(series), *args], capture_output=True, text=True, timeout=30)
            assert p.returncode == 0, (command, args, p.stderr, p.stdout[-2048:])
            result = [json.loads(line) for line in p.stdout.splitlines()]
            assert all(r.get('correct', True) and r.get('valid', True) for r in result)
        # Independent known-byte portable particle writer, 512 selected SI records.
        n = 512
        header = b'ROIPART1' + struct.pack('<IIQQd3Q6d', 1, 1, n, 60, 60 * 1e-15, 8, 8, 8,
                                         0., 0., 0., 1e-6, 2e-6, 3e-6)
        name = b'test_electrons'
        particle_data = header + struct.pack('<I', len(name)) + name
        for i in range(n):
            x, y, z = i % 8, (i // 8) % 8, i // 64
            momentum = (.01 if i % 2 else 2.) * 9.1093837139e-31 * 299792458.
            particle_data += struct.pack('<7d', (x+.5)*1e-6/8, (y+.5)*2e-6/8, (z+.5)*3e-6/8,
                                         momentum, 0., 0., 1.)
        portable = temp / 'particles.bin'
        portable.write_bytes(particle_data)
        p = subprocess.run([str(exe), 'particles', '--input', str(portable), '--series', str(series),
                            '--variant', 'b2', '--repeats', '1'], capture_output=True, text=True, timeout=30)
        assert p.returncode == 0, p.stderr
        counts.write_bytes(raw[:-1] + b'\x01')
        rejected(lambda: verify_series(series))
        counts.write_bytes(raw)
        # Corrupt compressed source: converter must reject before conversion.
        rows[-1]['summary_sha256'] = '0' * 64
        changed = json.loads(manifest.read_text())
        changed['frames'] = rows
        manifest.write_text(json.dumps(changed))
        rejected(lambda: convert(manifest, temp / 'bad', 8))
    print('transport contracts passed: split, exact counts/hashes, B1/B2/B3/B4, prepared windows/lineage, ROIPART1, corruption rejection')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary')
    main(p.parse_args().binary)
