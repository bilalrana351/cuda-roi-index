#!/usr/bin/env python3
"""Diagnostic-only early-frame threshold inspection; not production labels."""
import argparse,json
from pathlib import Path
import numpy as np
from openpmd_normalize import energy_j,EV

def calibrate(manifest_path,out):
    path=Path(manifest_path);m=json.loads(path.read_text());bounds=dict(m['fixed_lab_lattice']);bounds['shape']=[128]*3;bounds['purpose']='early calibration on the primary fixed lab lattice';lower=np.array(bounds['lower_m']);upper=np.array(bounds['upper_m']);shape=128
    edges=[lower[a]+(upper[a]-lower[a])*(np.arange(shape+1,dtype='f8')/shape) for a in range(3)]
    for a in range(3):edges[a][-1]=upper[a]
    rows=[]
    for item in m['snapshots']:
        if item['iteration']>50:continue
        with np.load(path.parent/item['normalized_file'],allow_pickle=False) as ar:
            xyz=ar['position_m'];energy=energy_j(ar['momentum_kg_m_s'])/EV
            coords=np.column_stack([np.searchsorted(edges[a],xyz[:,a],side='right')-1 for a in range(3)])
            if ((coords<0)|(coords>=shape)).any():raise ValueError('outside calibration lattice')
            ids=coords[:,0]+shape*(coords[:,1]+shape*coords[:,2]);total=np.bincount(ids,minlength=shape**3)
            candidates=[]
            for e0 in [1e4,1e5,1e6]:
                high=np.bincount(ids[energy>e0],minlength=shape**3)
                for alpha in [.1,.5]:
                    for nmin in [1,2,4]:
                        active=(total>=nmin)&(total>0)&(np.divide(high,total,out=np.zeros(len(total)),where=total>0)>=alpha)
                        candidates.append({'E0_eV':e0,'alpha':alpha,'Nmin':nmin,'high_particles_diagnostic':int((energy>e0).sum()),'active_blocks_diagnostic':int(active.sum())})
            nonzero=total[total>0];rows.append({'iteration':item['iteration'],'count':item['count'],'energy_eV_quantiles':np.quantile(energy,[0,.5,.9,.99,1]).tolist(),
                'occupied_blocks':int((total>0).sum()),'nonempty_count_quantiles':np.quantile(nonzero,[0,.5,.9,1]).tolist(),'candidates':candidates})
    result={'purpose':'early calibration only; NumPy energy diagnostic, not canonical production classification','grid':128,'fixed_lab_lattice':bounds,'frames':rows}
    Path(out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');a=p.parse_args();calibrate(a.manifest,a.output)
