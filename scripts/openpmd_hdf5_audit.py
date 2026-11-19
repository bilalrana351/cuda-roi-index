#!/usr/bin/env python3
"""Independent h5py-only domain, time, component extents and metadata audit."""
import argparse,json
from pathlib import Path
import h5py
import numpy as np

def audit(manifest_path,output):
    m=json.loads(Path(manifest_path).read_text());rows=[]
    def text(x):return x.decode() if isinstance(x,bytes) else str(x)
    def require(ok,message):
        if not ok:raise ValueError(message)
    for s in m['snapshots']:
        with h5py.File(s['source'],'r') as f:
            base=text(f.attrs['basePath']).replace('%T',str(s['iteration']))
            it=f[base];mesh=it[text(f.attrs['meshesPath'])+'rho']
            axes=[text(a) for a in mesh.attrs['axisLabels']]
            require(axes==s['mesh_axis_labels'] and list(mesh.shape)==s['mesh_shape'],'HDF5/openPMD mesh layout mismatch')
            require(np.array_equal(mesh.attrs['position'],s['mesh_relative_cell_position']),'HDF5/openPMD cell position mismatch')
            require(text(mesh.attrs['geometry'])=='cartesian','unsupported HDF5 mesh geometry')
            require(float(mesh.attrs.get('timeOffset',0))==0,'staggered HDF5 mesh time unsupported')
            spacing=mesh.attrs['gridSpacing'];offset=mesh.attrs['gridGlobalOffset'];unit=float(mesh.attrs['gridUnitSI'])
            bounds=[]
            for axis in 'xyz':
                i=axes.index(axis);bounds.append([float(offset[i])*unit,(float(offset[i])+float(spacing[i])*mesh.shape[i])*unit])
            require(np.array_equal(bounds,s['domain_m']),'HDF5/openPMD domain mismatch')
            t=float(it.attrs['time'])*float(it.attrs['timeUnitSI'])
            require(t==s['time_s'],'HDF5/openPMD time mismatch')
            species=it[text(f.attrs['particlesPath'])+m['species']]
            for name,metadata in s['records'].items():
                rec=species[name]
                require(np.array_equal(rec.attrs['unitDimension'],metadata['unitDimension']),name+' dimension mismatch')
                require(float(rec.attrs.get('timeOffset',0))==metadata['timeOffset'],name+' time offset mismatch')
                for key in ('macroWeighted','weightingPower'):
                    require(float(rec.attrs[key])==metadata[key],name+' weighting metadata mismatch')
                for axis,component in metadata['components'].items():
                    comp=rec if axis=='\x0bScalar' else rec[axis]
                    shape=list(comp.attrs['shape']) if isinstance(comp,h5py.Group) else list(comp.shape)
                    require(shape==[s['count']],name+' extent mismatch')
                    require(float(comp.attrs['unitSI'])==component['unitSI'],name+' unitSI mismatch')
                    require(isinstance(comp,h5py.Group)==component['constant'],name+' constant flag mismatch')
            rows.append({'iteration':s['iteration'],'time_s':t,'count':s['count'],'domain_m':bounds,'source_sha256':s['source_sha256']})
    result={'method':'h5py only; independent declared paths, raw HDF5 mesh/time/particle metadata; values separately checked by normalizer','passed_frames':len(rows),'frames':rows}
    Path(output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed_frames':len(rows)}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');a=p.parse_args();audit(a.manifest,a.output)
