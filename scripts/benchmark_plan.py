#!/usr/bin/env python3
"""Generate an explicit orthogonal selection; preserve full frames/repeats.
Selection only. Does not launch campaigns or imply parent approval.
"""
import argparse
import copy
import json
from pathlib import Path

def generate(destination, core=False):
    source=Path(__file__).resolve().parents[1]/'configs/benchmarks'
    out=Path(destination);out.mkdir(parents=True,exist_ok=True)
    record={}
    for name in ['construction','sequences','topology','cache','particles','queries','real']:
        config=json.loads((source/(name+'.json')).read_text())
        tasks=config['tasks'];selected=[]
        def options(t):
            a=list(map(str,t.get('args',[])));return {a[i]:a[i+1] for i in range(len(a)-1) if a[i].startswith('--') and not a[i+1].startswith('--')}
        for t in tasks:
            o=options(t);keep=True
            if name=='sequences':
                # The occupancy-20/.001 dispersed point already exists in the main delta sweep.
                keep=not ('occupancy' in t['id'] and float(o.get('--occupancy',0))==.2)
            if name=='cache':
                # All capacities/policies/warm states on localized statistics; two stress controls.
                keep=((o.get('--case')=='hot_stats' and (o.get('--trace')=='hot' or (float(o.get('--budget',0))==.05 and o.get('--cache-state')=='cold'))) or
                      (o.get('--case') in {'controlled','bridge'} and o.get('--cache-state')=='cold' and float(o.get('--budget',0))==.05) or
                      '--one-slot' in list(map(str,t.get('args',[]))))
            if name=='real' and t['command']=='cache':
                budget=float(o.get('--budget',0));state=o.get('--cache-state')
                keep=(budget in {.05,.25,1.} and state=='cold') or (budget==.05 and state=='warm')
            if keep and core:
                if name=='sequences' and t['command']!='calibrate':
                    rate=float(o.get('--delta',0));occ=float(o.get('--occupancy',.2));v=o.get('--variant');localized='--localized' in list(map(str,t.get('args',[])))
                    keep=((occ==.2 and rate in {.001,.05,.2} and not localized) or
                          (localized and occ==.2 and rate==.001) or
                          (occ in {.01,.05,.1} and v in {'cpu','b3-full','repair'}))
                if name=='topology' and t['command']!='calibrate':keep=o.get('--case') in {'bridge','filament','merge_split'}
                if name=='cache':
                    keep=((o.get('--case')=='hot_stats' and o.get('--trace')=='hot' and (o.get('--cache-state')=='cold' or float(o.get('--budget',0))==.05)) or
                          (o.get('--case')=='controlled') or
                          (o.get('--case')=='bridge' and '--one-slot' in list(map(str,t.get('args',[])))))
                if name=='real' and t['command']=='cache':keep=float(o.get('--budget',0))==.05
            if keep:selected.append(copy.deepcopy(t))
        config['tasks']=selected
        config['description']='PROPOSED parent-launch matrix: '+config.get('description','')
        (out/(name+'.json')).write_text(json.dumps(config,indent=2)+'\n')
        record[name]={'original_tasks':len(tasks),'selected_tasks':len(selected),'omitted_ids':[t['id'] for t in tasks if t not in selected]}
    (out/'selection.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--core',action='store_true');a=p.parse_args();generate(a.output,a.core)
