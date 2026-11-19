#!/usr/bin/env python3
"""Convert worker's compressed canonical NPZ series to portable ROICNT01 inputs.
Never computes energy or changes worker output. Stream one frame at a time.
Remote scratch recommended: complete uncompressed 128^3 x100 is 3.2 GiB.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def convert(manifest, output, grid=128, split='evaluation'):
    manifest = Path(manifest).resolve()
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads(manifest.read_text())
    if m['schema'] != 'roi-canonical-summary-series-v1':
        raise ValueError('unsupported series schema')
    if 'fixed_lab_lattice' not in m or 'thresholds' not in m:
        raise ValueError('missing frozen lattice or thresholds')
    frames = [x for x in m['frames'] if x['grid'] == grid and (split == 'all' or x['split'] == split)]
    if not frames:
        raise ValueError('no selected complete frames')
    lines = []
    fixed = None
    provenance = []
    previous = None
    for row in frames:
        if not row['counts_producer'].startswith('roi::summarize C++ canonical'):
            raise ValueError('production counts must originate canonical C++')
        src = manifest.parent / row['summary_file']
        if sha(src) != row['summary_sha256']:
            raise ValueError('summary SHA256 mismatch')
        with np.load(src, allow_pickle=False) as a:
            shape = tuple(int(x) for x in a['shape'])
            lo, hi = a['lower_m'].astype(float), a['upper_m'].astype(float)
            cfg = (float(a['E0_J']), float(a['alpha']), int(a['Nmin']))
            metadata = (shape, tuple(lo), tuple(hi), cfg)
            if fixed is None:
                fixed = metadata
            thresholds = m['thresholds']
            frozen = (float(thresholds['E0_eV']) * 1.602176634e-19, float(thresholds['alpha']), int(thresholds['Nmin']))
            if (tuple(lo) != tuple(m['fixed_lab_lattice']['lower_m']) or
                tuple(hi) != tuple(m['fixed_lab_lattice']['upper_m']) or cfg != frozen or
                not all(np.isfinite(x) for x in cfg[:2]) or cfg[0] < 0 or not 0 <= cfg[1] <= 1 or cfg[2] < 1):
                raise ValueError('manifest and frozen frame metadata disagree')
            if metadata != fixed or shape != (grid,) * 3 or not np.isfinite(lo).all() or not np.isfinite(hi).all() or not (hi > lo).all():
                raise ValueError('grid or thresholds changed')
            total, high, mask = a['total'], a['high'], a['mask']
            if total.dtype.kind != 'u' or high.dtype.kind != 'u' or total.shape != high.shape or total.shape != mask.shape or total.size != grid**3 or high.size != grid**3 or mask.size != grid**3:
                raise ValueError('invalid dense arrays')
            if np.any(high > total) or np.any(total > 2**53):
                raise ValueError('invalid count bounds')
            classified = (total > 0) & (total >= cfg[2]) & (np.divide(high, total, out=np.zeros(total.shape, dtype='f8'), where=total > 0) >= cfg[1])
            if not np.array_equal(classified.astype('u1'), mask):
                raise ValueError('stored mask disagrees with canonical counts')
            iteration, time_s = int(a['iteration']), float(a['time_s'])
            if iteration != row['iteration'] or time_s != row['time_s'] or not np.isfinite(time_s) or (previous and (iteration <= previous[0] or time_s <= previous[1])):
                raise ValueError('unordered or inconsistent frame stamps')
            previous = iteration, time_s
            target = out / f'frame-{iteration:010d}.counts'
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as f:
                f.write(b'ROICNT01' + struct.pack('<Q', grid**3))
                # No Python energy classification; preserve exact canonical ints.
                pairs = np.empty((grid**3, 2), dtype='<u8')
                pairs[:, 0], pairs[:, 1] = total.reshape(-1), high.reshape(-1)
                f.write(pairs.tobytes())
            temporary.replace(target)
        digest = sha(target)
        lines.append(f'{iteration} {time_s:.17g} {digest} {row["source_sha256"]} {json.dumps(target.name)}')
        provenance.append({'counts_file': target.name, 'counts_sha256': digest, 'canonical_summary_sha256': row['summary_sha256'], 'particle_source_sha256': row['source_sha256']})
    shape, lo, hi, cfg = fixed
    header = ['ROI_SUMMARY_SERIES 1', ' '.join(map(str, shape)), ' '.join(format(x, '.17g') for x in lo),
              ' '.join(format(x, '.17g') for x in hi), f'{cfg[0]:.17g} {cfg[1]:.17g} {cfg[2]}']
    (out / 'series.txt').write_text('\n'.join(header + lines) + '\n')
    (out / 'provenance.json').write_text(json.dumps({'manifest_sha256': sha(manifest), 'split': split, 'frames': provenance}, indent=2) + '\n')
    print(out / 'series.txt')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest')
    p.add_argument('output')
    p.add_argument('--grid', type=int, default=128)
    p.add_argument('--split', choices=['evaluation', 'calibration', 'all'], default='evaluation')
    a = p.parse_args()
    convert(a.manifest, a.output, a.grid, a.split)
