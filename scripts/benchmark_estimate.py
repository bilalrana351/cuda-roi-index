#!/usr/bin/env python3
"""Planning extrapolation of complete command wall time, never speedup results."""
import argparse
import gzip
import json
from pathlib import Path
import statistics

def estimate(matrix, probe, real, output):
    matrix,probe,real=map(Path,[matrix,probe,real]);result={};details=[]
    def load(path):return json.loads(path.read_text())
    def opts(task):
        a=list(map(str,task.get('args',[])));return {a[i]:a[i+1] for i in range(len(a)-1) if a[i].startswith('--') and not a[i+1].startswith('--')}
    def duration(root,name):return load(root/(name+'.done.json'))['elapsed_s']
    for group in ['construction','sequences','topology','cache','particles','queries','real']:
        total=0
        for task in load(matrix/(group+'.json'))['tasks']:
            o=opts(task);cmd=task['command'];variant=o.get('--variant','cpu');reps=int(o.get('--repeats',3));frames=int(o.get('--frames',100));warm=int(o.get('--warmup',1));factor=1.;basis=''
            if cmd=='calibrate':basis='calibrate';seconds=duration(probe,basis)*frames/4
            elif group=='real':
                if cmd=='real':basis='real-'+variant;seconds=duration(real,basis)*(95*reps+warm)/4
                elif cmd=='cache':
                    basis='real-cache-'+variant;passes=2 if o.get('--cache-state')=='warm' else 1
                    seconds=duration(real,basis)*95*reps*passes/6
                elif cmd=='queries':basis='real-spatial';seconds=duration(real,basis)
                elif cmd=='temporal':basis='real-temporal';seconds=duration(real,basis)*(95*reps+3)/6
            elif cmd=='particles':basis='probe-particles-'+variant;seconds=duration(probe,basis)*int(o.get('--particles',1000000))/1000000*(reps+warm)/2
            elif cmd=='cache':
                case=o.get('--case');basis='probe-cache-'+case;passes=2 if o.get('--cache-state')=='warm' else 1
                seconds=duration(probe,basis)*frames*reps*passes/10
                if '--one-slot' in list(map(str,task.get('args',[]))):factor=2 # unmeasured extra acquisition cost allowance
            elif cmd=='queries':basis='real-spatial';seconds=duration(real,basis)/3 # one synthetic prepared frame
            elif cmd=='temporal':basis='real-temporal';seconds=duration(real,basis)*(frames*reps+3)/6
            else:
                basis='probe-'+variant;frames=1 if cmd=='construction' else frames
                seconds=duration(probe,basis)*(frames*reps+warm)/6*(int(o.get('--grid',128))/128)**3
            seconds*=factor;total+=seconds
            details.append(dict(group=group,id=task['id'],planning_seconds=seconds,basis=basis,unmeasured_allowance=factor))
        result[group]={'tasks':sum(t['group']==group for t in details),'planning_hours':total/3600}
    steady={}
    for path in probe.glob('probe-*.jsonl.gz'):
        with gzip.open(path,'rt') as f:rows=[json.loads(x) for x in f]
        samples=[r['caller_ms'] for r in rows if r.get('kind')=='measurement' and r.get('frame',0)>0]
        if samples:steady[path.stem]={'warm_caller_median_ms':statistics.median(samples),'warm_frames':len(samples)}
    hours=sum(g['planning_hours'] for g in result.values())
    payload=dict(status='PLANNING ESTIMATE ONLY; concurrent smoke, no exclusive performance result',groups=result,total_hours=hours,planning_range_hours=[hours,2*hours],rental_only_usd=[hours*.42778,2*hours*.42778],assumptions='Linear frame/repeat/particle extrapolation of command elapsed including generation/oracle/validation, retained cold/warm replay; one-slot costs unmeasured (2x allowance); geometry, occupancy, cache capacity and contention can change runtime. 2x upper planning allowance is not a guaranteed bound.',warm_probe=steady,tasks=details)
    Path(output).write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps({k:payload[k] for k in ['groups','total_hours','planning_range_hours','rental_only_usd']},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['matrix','probe','real','output']:p.add_argument('--'+name,required=True)
    a=p.parse_args();estimate(a.matrix,a.probe,a.real,a.output)
