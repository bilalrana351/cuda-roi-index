#!/usr/bin/env python3
"""Export audited normalized NPZ to ROIPART1; no filtering or energy labels."""
import argparse
import json
import struct
from pathlib import Path
import numpy as np

def export(npz, output, manifest, item, shape):
    if manifest['schema'] != 'roi-particle-npz-v1':
        raise ValueError('unsupported normalized schema')
    names = [manifest['species']]
    for name in names:
        if not name or len(name)>4096 or any(ord(c)<33 or ord(c)>126 for c in name):
            raise ValueError('unsupported species name')
    bounds=manifest['fixed_lab_lattice']
    with np.load(npz, allow_pickle=False) as ar:
        xyz, mom, weights=ar['position_m'],ar['momentum_kg_m_s'],ar['weighting']
        n=len(xyz)
        if xyz.shape!=(n,3) or mom.shape!=(n,3) or weights.shape!=(n,) or n!=item['count']:
            raise ValueError('normalized extent mismatch')
        if int(ar['iteration'])!=item['iteration'] or float(ar['time_s'])!=item['time_s']:
            raise ValueError('normalized metadata mismatch')
        if not all(np.isfinite(a).all() for a in (xyz,mom,weights)) or (weights<0).any():
            raise ValueError('invalid normalized values')
        if not ((xyz>=bounds['lower_m']).all() and (xyz<bounds['upper_m']).all()):
            raise ValueError('outside fixed bounds')
        with open(output,'wb') as f:
            f.write(struct.pack('<8sIIQQd3Q6d',b'ROIPART1',1,len(names),n,item['iteration'],item['time_s'],
                                *shape,*bounds['lower_m'],*bounds['upper_m']))
            for name in names:
                raw=name.encode('ascii');f.write(struct.pack('<I',len(raw)));f.write(raw)
            # Modest chunks avoid another full-frame packed array.
            for start in range(0,n,65536):
                f.write(np.column_stack((xyz[start:start+65536],mom[start:start+65536],weights[start:start+65536])).astype('<f8').tobytes())
    return n

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest');p.add_argument('npz');p.add_argument('output');p.add_argument('--grid',type=int,default=128)
    a=p.parse_args();m=json.loads(Path(a.manifest).read_text());item=next(s for s in m['snapshots'] if s['normalized_file']==Path(a.npz).name)
    print(export(a.npz,a.output,m,item,[a.grid]*3))
