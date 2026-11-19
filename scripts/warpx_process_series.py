#!/usr/bin/env python3
"""Canonical C++ summary campaign; Python only transports and compresses counts."""
import argparse,hashlib,json,struct,subprocess,time,shutil
from pathlib import Path
import numpy as np
from openpmd_bridge import export

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def process(manifest_path,exe,out,energy,alpha,nmin,grids,representatives):
    manifest_path=Path(manifest_path);m=json.loads(manifest_path.read_text());out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if not grids or len(set(grids))!=len(grids):raise ValueError('unique nonempty grid list required')
    m['fixed_lab_lattice']['shape']=[128 if 128 in grids else grids[0]]*3
    m['fixed_lab_lattice']['purpose']='primary production lattice; alternate shapes recorded per summary'
    rows=[]
    for item in m['snapshots']:
        transport_start=time.monotonic()
        bridge=out/'current.particles';counts=out/'current.counts'
        npz=manifest_path.parent/item['normalized_file']
        if sha(npz)!=item['normalized_sha256']:raise ValueError('NPZ source hash mismatch')
        export(npz,bridge,m,item,[grids[0]]*3)
        transport_setup_s=time.monotonic()-transport_start
        for grid in grids:
            begin=time.monotonic();iteration=item['iteration'];stem=f'g{grid}_t{iteration:06d}'
            # Bounds and all particle bytes stay fixed; only this grid's shape changes.
            with bridge.open('r+b') as header:
                header.seek(40);header.write(struct.pack('<3Q',grid,grid,grid))
            parity=iteration in representatives
            command=[str(exe),str(bridge),str(counts),str(energy),str(alpha),str(nmin),str(int(parity))]
            result=subprocess.run(command,capture_output=True,text=True,timeout=180)
            if result.returncode:raise RuntimeError(result.stderr+result.stdout)
            row=json.loads(result.stdout);row.update({'time_s':item['time_s'],'E0_eV':energy,'alpha':alpha,'Nmin':nmin,'source_sha256':item['source_sha256'],'normalized_sha256':item['normalized_sha256'],
                'transport_setup_s_per_frame':transport_setup_s,'split':'calibration' if iteration<=50 else 'evaluation','counts_producer':'roi::summarize C++ canonical binary64',
                'bridge_sha256':sha(bridge)})
            with counts.open('rb') as f:
                magic=f.read(8);n=struct.unpack('<Q',f.read(8))[0]
                if magic!=b'ROICNT02' or n!=grid**3 or counts.stat().st_size!=16+n*17:raise ValueError('bad count output')
                pairs=np.fromfile(f,dtype='<u8',count=n*2).reshape(n,2)
                canonical_mask=np.fromfile(f,dtype='u1',count=n)
            total,high=pairs[:,0],pairs[:,1]
            if total.sum()!=item['count'] or (high>total).any():raise ValueError('invalid canonical counts')
            # The mask is independently checked against exact binary64 count division.
            active=(total>=nmin)&(total>0)&(np.divide(high,total,out=np.zeros(n,dtype='f8'),where=total>0)>=alpha)
            if int(active.sum())!=row['active_blocks'] or not np.array_equal(active.astype('u1'),canonical_mask):raise ValueError('C++/transport mask mismatch')
            nonzero=total[total>0];row['nonempty_count_quantiles_0_50_90_100']=np.quantile(nonzero,[0,.5,.9,1]).tolist() if len(nonzero) else []
            output=out/(stem+'.npz')
            np.savez_compressed(output,total=total,high=high,mask=canonical_mask,shape=np.array([grid]*3,dtype='<u8'),
                lower_m=np.array(m['fixed_lab_lattice']['lower_m'],dtype='<f8'),upper_m=np.array(m['fixed_lab_lattice']['upper_m'],dtype='<f8'),
                iteration=np.array(iteration,dtype='<u8'),time_s=np.array(item['time_s'],dtype='<f8'),E0_J=np.array(energy*1.602176634e-19,dtype='<f8'),alpha=np.array(alpha,dtype='<f8'),Nmin=np.array(nmin,dtype='<u8'))
            row['summary_file']=output.name;row['summary_sha256']=sha(output);row['summary_bytes']=output.stat().st_size;row['conversion_analysis_wall_s']=time.monotonic()-begin
            rows.append(row);(out/'series.json').write_text(json.dumps({'schema':'roi-canonical-summary-series-v1','fixed_lab_lattice':m['fixed_lab_lattice'],'grids':grids,'thresholds':{'E0_eV':energy,'alpha':alpha,'Nmin':nmin},'frames':rows},indent=2)+'\n')
            if parity and grid==128:
                readback=out/'readback.records'
                reader=Path(exe).parent/'roi_particle_io_tests'
                if not reader.is_file():reader=Path(exe).parent/'particle_io_tests'
                checked=subprocess.run([str(reader),str(bridge),str(readback)],capture_output=True,text=True,timeout=180)
                if checked.returncode:raise RuntimeError(checked.stderr)
                expected=hashlib.sha256()
                with np.load(npz,allow_pickle=False) as ar:
                    positions,momenta,weights=ar['position_m'],ar['momentum_kg_m_s'],ar['weighting']
                    for start in range(0,item['count'],65536):
                        expected.update(np.column_stack((positions[start:start+65536],momenta[start:start+65536],weights[start:start+65536])).astype('<f8').tobytes())
                if sha(readback)!=expected.hexdigest():raise ValueError('NPZ/C++ loaded records differ')
                row['npz_cpp_all_record_bytes_exact']=True
                readback.unlink()
                shutil.copyfile(bridge,out/f'particles_{iteration:06d}.bin')
            counts.unlink();(out/'series.json').write_text(json.dumps({'schema':'roi-canonical-summary-series-v1','fixed_lab_lattice':m['fixed_lab_lattice'],'grids':grids,'thresholds':{'E0_eV':energy,'alpha':alpha,'Nmin':nmin},'frames':rows},indent=2)+'\n');print(json.dumps(row),flush=True)
        bridge.unlink()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('exe');p.add_argument('output');p.add_argument('--energy',type=float,required=True);p.add_argument('--alpha',type=float,required=True);p.add_argument('--nmin',type=int,required=True);p.add_argument('--grids',type=int,nargs='+',default=[128]);p.add_argument('--representatives',type=int,nargs='+',default=[10,50,500,1000]);a=p.parse_args();process(a.manifest,a.exe,a.output,a.energy,a.alpha,a.nmin,a.grids,a.representatives)
