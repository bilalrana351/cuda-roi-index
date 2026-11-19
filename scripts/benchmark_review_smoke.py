#!/usr/bin/env python3
"""Create bounded correctness/probe configs in the benchmark worker's own output.
No dataset edits, campaign launch, exclusivity detection or lifecycle actions.
"""
import argparse
import json
from pathlib import Path

def main(output, particle_input):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    def task(name, command, args, timeout=180):
        return dict(id=name,command=command,args=args,timeout_s=timeout)
    def write(name,tasks):
        (out/name).write_text(json.dumps(dict(schema='roi-campaign-v1',description='Bounded concurrent correctness smoke; not performance evidence',tasks=tasks),indent=2)+'\n')
    real=[task('calibrate','calibrate',['--grid',128,'--frames',4,'--repeats',1,'--threshold-file','{output}/threshold.txt'])] + [task('real-'+v,'sequence',['--variant',v,'--frames',3,'--repeats',1]) for v in ['cpu','b2','b3-full','repair','adaptive']]
    real += [task('real-cache-'+v,'cache',['--variant',v,'--case','real','--frames',3,'--repeats',1,'--requests',3,'--budget',.05,'--cache-state','warm']) for v in ['lru','activity']]
    real += [task('real-spatial','queries',['--variant','all','--case','real','--repeats',5],300),task('real-temporal','temporal',['--variant','all','--case','real','--frames',3,'--repeats',1])]
    real += [task('real-particles-'+v,'particles',['--variant',v,'--input',str(Path(particle_input).resolve()),'--repeats',1]) for v in ['cpu','b2']]
    for t in real:
        if t['id']=='real-adaptive':t['args'] += ['--threshold-file','{output}/threshold.txt']
    write('real-smoke-config.json',real)
    probe=[task('calibrate','calibrate',['--grid',128,'--frames',4,'--repeats',1,'--threshold-file','{output}/threshold.txt'])] + [task('probe-'+v,'sequence',['--grid',128,'--case','controlled','--variant',v,'--frames',5,'--repeats',1]) for v in ['cpu','b2','b3-full','repair','adaptive']]
    probe += [task('probe-cache-'+case,'cache',['--grid',128,'--case',case,'--variant','lru','--frames',5,'--repeats',1,'--requests',8,'--budget',.05,'--cache-state','warm']) for case in ['hot_stats','controlled','bridge']]
    probe += [task('probe-particles-'+v,'particles',['--grid',128,'--particles',1000000,'--variant',v,'--repeats',1]) for v in ['cpu','b2']]
    for t in probe:
        if t['id']=='probe-adaptive':t['args'] += ['--threshold-file','{output}/threshold.txt']
    write('probe-config.json',probe)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--particle-input',required=True);a=p.parse_args();main(a.output,a.particle_input)
