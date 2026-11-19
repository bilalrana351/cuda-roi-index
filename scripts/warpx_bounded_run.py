#!/usr/bin/env python3
"""Bounded simulation runner and scoped sampling; no lifecycle operations."""
import argparse,json,subprocess,time,threading,os,signal
from pathlib import Path

def run(exe,config,directory,seconds,max_gb):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    start=time.time(); samples=[]; reason=None; peak=0
    with (directory/'run.log').open('w') as log:
        p=subprocess.Popen([str(Path(exe).resolve()),str(Path(config).resolve())],cwd=directory,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while p.poll() is None:
            elapsed=time.time()-start
            size=sum(f.stat().st_size for f in directory.rglob('*.h5'))
            rss=0
            try:
                status=Path(f'/proc/{p.pid}/status').read_text()
                rss=int(next(s.split()[1] for s in status.splitlines() if s.startswith('VmRSS:')))*1024
                peak=max(peak,rss)
            except (OSError,StopIteration):pass
            try:
                gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5).stdout.strip()
                # Keep only this simulator PID; shared-GPU memory is not attributed to it.
                own=[s for s in gpu.splitlines() if s.split(',')[0].strip()==str(p.pid)]
            except subprocess.TimeoutExpired:own=[]
            samples.append({'elapsed_s':elapsed,'hdf5_bytes':size,'rss_bytes':rss,'gpu_pid_memory_MiB':own})
            if elapsed>seconds or size>max_gb*10**9:
                reason='wall_timeout' if elapsed>seconds else 'output_limit'
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=10)
                break
            time.sleep(1)
        code=p.wait(timeout=10)
    result={'exit_code':code,'stop_reason':reason,'wall_s':time.time()-start,'peak_sampled_rss_bytes':peak,'samples':samples,
            'hdf5_bytes':sum(f.stat().st_size for f in directory.rglob('*.h5')),'hdf5_files':len(list(directory.rglob('*.h5'))),
            'simulation_only_timing':'shared GPU; smoke/data generation, no algorithm speedup claim'}
    (directory/'run-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
    if code:raise SystemExit(code if code>0 else 1)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('exe');a.add_argument('config');a.add_argument('directory');a.add_argument('--seconds',type=int,default=1200);a.add_argument('--max-gb',type=float,default=60);p=a.parse_args();run(p.exe,p.config,p.directory,p.seconds,p.max_gb)
