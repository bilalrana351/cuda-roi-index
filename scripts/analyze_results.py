#!/usr/bin/env python3
"""CPU-only, fail-closed analysis of roi-campaign-v1. See docs/ANALYSIS.md."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sqlite3
import sys
import tempfile
import os
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import bounded

VERSION = 'roi-analysis-v1'
TIMED = {'measurement', 'particle_summary', 'warmup', 'particle_summary_warmup',
         'preparation', 'page_read', 'page_read_warmup', 'cache_warmup',
         'temporal_cpu', 'temporal_gpu', 'temporal_overlap', 'temporal_assembly',
         'descendants', 'calibration'}
AUX = {'teardown', 'calibration_candidate', 'calibration_rule'}
WARM = {'warmup', 'particle_summary_warmup', 'page_read_warmup', 'cache_warmup'}
SEQUENCES = {'sequence', 'real', 'cache', 'temporal'}
WINDOWS = ('center', 'boundary-low', 'boundary-high', 'interior-0', 'interior-1', 'outside')
VOLUMES = (.001, .01, .1, .5, 1.)
PATHS = (('cpu-full','blocks'), ('cpu-subwindow','blocks'), ('cpu-full','components'),
         ('cpu-subwindow','components'), ('cpu-directory','components'))
IDENTITY = ('source_sha256', 'binary_sha256', 'series_contract_sha256')

class Invalid(ValueError):
    pass

def require(ok, message):
    if not ok:
        raise Invalid(message)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

def loads(text):
    def bad(x):
        raise Invalid('nonfinite JSON constant: ' + x)
    def unique(pairs):
        out = {}
        for k, v in pairs:
            require(k not in out, 'duplicate JSON field: ' + k)
            out[sys.intern(k)] = sys.intern(v) if isinstance(v,str) and len(v)<256 else v
        return out
    result = json.loads(text, parse_constant=bad, object_pairs_hook=unique)
    finite(result)
    return result

def finite(value, key=''):
    if isinstance(value, float):
        require(math.isfinite(value), 'nonfinite numeric value: ' + key)
    if key.endswith(('_ms', '_bytes')):
        require(type(value) in (int, float) and value >= 0, 'invalid time/bytes: ' + key)
    if isinstance(value, dict):
        for k, v in value.items():
            finite(v, k)
    elif isinstance(value, list):
        for v in value:
            finite(v)

def read(path):
    return loads(Path(path).read_text())

def options(task):
    args = list(map(str, task.get('args', [])))
    out = {}
    i = 0
    while i < len(args):
        require(args[i].startswith('--'), 'invalid task args')
        key = args[i][2:]
        require(key not in out, 'duplicate task option: ' + key)
        if i + 1 < len(args) and not args[i+1].startswith('--'):
            out[key] = args[i+1]; i += 2
        else:
            out[key] = True; i += 1
    return out

def tasks(config):
    require(config.get('schema') == 'roi-campaign-v1', 'unsupported config schema')
    out = {}
    for task in config['tasks']:
        tid = task['id']
        require(isinstance(tid, str) and re.fullmatch(r'[A-Za-z0-9_-]+', tid), 'unsafe task ID')
        require(tid not in out, 'duplicate task ID')
        options(task)
        out[tid] = task
    require(out, 'empty expected configuration')
    return out

def row_key(r):
    return (bool(r.get('warmup_trace')), r['kind'], r.get('repeat'), r.get('frame'),
            r.get('variant'), r.get('query'), r.get('window_volume_fraction'),
            r.get('window_id'), r.get('request'), r.get('source_frame'),
            r.get('candidate_threshold'))

def validate_rows(rows, task, manifest, smoke=False, legacy=False):
    """Independent category counts AND Cartesian identities; never import runner code."""
    opt = options(task); cmd = task['command']; tid = task['id']
    nr, nw = int(opt.get('repeats', 3)), int(opt.get('warmup', 1))
    sf = manifest.get('series_frames')
    nf = int(opt.get('frames', len(sf) if sf else 100))
    if cmd == 'real':
        require(sf, 'real requires manifest series_frames'); nf = len(sf)
    if cmd in {'particles', 'construction'}: nf = 1
    require(nr > 0 and nf > 0 and nw >= 0, 'invalid configured counts')
    if not smoke:
        require(nr >= (3 if cmd in SEQUENCES else 5) or cmd == 'calibrate', 'insufficient independent repetitions')
        require(nw >= 1 or cmd in {'calibrate', 'cache'}, 'missing warmup')
    complete = bool(rows and rows[-1].get('kind') == 'completion')
    require(complete or (smoke and legacy), 'missing final completion record')
    body = rows[:-1] if complete else rows
    if complete:
        c = rows[-1]
        require(c.get('valid') is not False and c.get('correct') is not False, 'failed completion status')
        require(c.get('experiment_id') == tid and c.get('emitted_rows') == len(body), 'completion count/identity mismatch')
    actual = Counter(); keys = set()
    for r in body:
        finite(r)
        k = r.get('kind')
        require(k in TIMED | AUX, 'unsupported/partial/fatal row category: ' + str(k))
        require(r.get('schema') == 'roi-benchmark-v1', 'unsupported row schema')
        require(r.get('experiment_id') in {tid, tid+'-warmup'} and r.get('command') == cmd, 'task row identity mismatch')
        require(r.get('source_sha256') == manifest['source_sha256'], 'row source hash mismatch')
        require(r.get('timing_context') == manifest['timing_context'], 'row timing_context mismatch')
        require(r.get('correct') is not False and r.get('valid') is not False, 'failed correctness/validity')
        if cmd in {'sequence','real','construction','cache','particles'}:
            require(r.get('variant') == opt.get('variant', 'cpu'), 'variant does not match configuration')
        if k in TIMED:
            require(r.get('valid') is True and r.get('correct') is True, 'missing positive correctness/validity')
            if not smoke and k=='measurement' and cmd in {'construction','sequence','real','cache'}:
                require(r.get('input_fnv1a64'), 'missing input fingerprint')
            field = 'preparation_ms' if k == 'preparation' else 'caller_ms'
            require(type(r.get(field)) in (int, float) and r[field] >= 0, 'missing/nonfinite result time')
            require(isinstance(r.get('timing_contract'),str) and r['timing_contract'], 'missing timing contract')
            require(type(r.get('repeat')) is int and type(r.get('frame')) is int, 'invalid repeat/frame')
        if not smoke and k == 'measurement' and r.get('variant') == 'b2':
            require(r.get('extended_telemetry') is True, 'legacy B2 telemetry in final rows')
        key = row_key(r)
        require(key not in keys, 'duplicate result coverage')
        keys.add(key); actual[bool(r.get('warmup_trace')), k] += 1
        if sf and 'summary_sha256' in r:
            idx = r.get('source_frame_index', r.get('frame'))
            require(type(idx) is int and 0 <= idx < len(sf), 'invalid real source frame')
            require(r['summary_sha256'] == sf[idx]['counts_sha256'], 'real summary hash mismatch')
    expected = Counter()
    def count(k, n, phase=False):
        if n: expected[phase,k] = n
    def cartesian(kind, want, fields=('repeat','frame'), phase=False):
        got = {tuple(r.get(f) for f in fields) for r in body if r['kind']==kind and bool(r.get('warmup_trace'))==phase}
        require(got == set(want), 'incomplete '+kind+' Cartesian coverage')
    gpu = opt.get('variant', 'cpu') != 'cpu'
    if cmd in {'sequence','real','construction','cache'}:
        count('measurement',nr*nf); count('teardown',nr)
        cartesian('measurement', itertools.product(range(nr),range(nf)))
        if cmd != 'cache':
            count('warmup',nw)
            cartesian('warmup', ((0,f) for f in range(nw)))
        else:
            reads = int(opt.get('requests',64)) if opt.get('trace','hot') != 'update' else 0
            count('page_read',nr*nf*reads)
            cartesian('page_read', itertools.product(range(nr),range(nf),range(reads)), ('repeat','frame','request'))
            if opt.get('cache-state','cold') == 'warm':
                count('cache_warmup',nr*nf); count('page_read_warmup',nr*nf*reads)
                cartesian('cache_warmup',itertools.product(range(nr),range(nf)))
                cartesian('page_read_warmup',itertools.product(range(nr),range(nf),range(reads)), ('repeat','frame','request'))
    elif cmd == 'particles':
        for k, n in [('measurement',nr),('particle_summary',nr),('warmup',nw),('particle_summary_warmup',nw)]:
            count(k,n); cartesian(k, ((r,0) for r in range(n)))
    elif cmd == 'queries':
        selected = {int(opt['frame-index'])} if 'frame-index' in opt else ({0,len(sf)//2,len(sf)-1} if sf else {0})
        paths = list(PATHS) + ([(v.replace('cpu','gpu'),q) for v,q in PATHS] if gpu else [])
        for k, n in [('measurement',nr),('warmup',nw)]:
            count(k,len(selected)*len(VOLUMES)*len(WINDOWS)*n*len(paths))
            want = ((r,f,v,q,x,w) for r,f,(v,q),x,w in itertools.product(range(n),selected,paths,VOLUMES,WINDOWS))
            cartesian(k,want,('repeat','frame','variant','query','window_volume_fraction','window_id'))
        count('preparation',len(selected)*(2 if gpu else 1))
        cartesian('preparation',itertools.product(selected,['cpu-prepared','gpu-prepared'] if gpu else ['cpu-prepared']),('frame','variant'))
    elif cmd == 'temporal':
        for phase, n in [(False,nr),(True,1 if nw else 0)]:
            frames = min(3,nf) if phase else nf
            for k in ['temporal_cpu','temporal_overlap','temporal_assembly'] + (['temporal_gpu','preparation'] if gpu else []):
                first = 1 if k in {'temporal_overlap','temporal_assembly'} else 0
                count(k,n*max(0,frames-first),phase)
                cartesian(k,itertools.product(range(n),range(first,frames)),phase=phase)
            if gpu:
                components = {(r['repeat'],r['frame']):r['components'] for r in body if r['kind']=='temporal_cpu' and bool(r.get('warmup_trace'))==phase}
                want = {(r,f,s,v) for r in range(n) for f in range(1,frames) for s in {0,f//2,f-1} for v in ['cpu-descendants','gpu-descendants'] if components.get((r,s),0)}
                count('descendants',len(want),phase)
                cartesian('descendants',want,('repeat','frame','source_frame','variant'),phase)
    elif cmd == 'calibrate':
        count('calibration',6*nf);count('calibration_candidate',10);count('calibration_rule',1)
        cartesian('calibration',itertools.product(range(3),range(nf),['b3-full','repair']),('repeat','frame','variant'))
    else:
        raise Invalid('unhandled command: '+cmd)
    require(actual == expected, 'incomplete row categories: expected '+str(dict(expected))+' got '+str(dict(actual)))
    return {'expected_categories': {str(k):v for k,v in expected.items()}, 'rows':len(rows), 'legacy_missing_completion':not complete}

def load_campaign(directory, config_path, smoke=False, legacy=False, store=None):
    if store is None:
        parent=Path(__file__).resolve().parents[1]/'results/analysis-tooling'
        parent.mkdir(parents=True,exist_ok=True)
        store=bounded.Store.owned(parent)
    directory = Path(directory); m = read(directory/'manifest.json'); config = read(config_path)
    require(m.get('schema') == 'roi-campaign-v1','unsupported campaign schema')
    require(smoke or m.get('timing_context') == 'exclusive-campaign', 'concurrent timing rejected; --smoke required')
    require(sha(config_path) == m.get('config_sha256'), 'expected config hash mismatch')
    if (directory/'config.snapshot.json').exists():
        require(read(directory/'config.snapshot.json') == config, 'config snapshot mismatch')
    require(all(re.fullmatch('[0-9a-f]{64}',m.get(k,'')) for k in ['source_sha256','binary_sha256','config_sha256']), 'invalid identity hash')
    require(smoke or m.get('source_files'), 'missing source-file hash inventory')
    if m.get('source_files'):
        digest = hashlib.sha256(json.dumps(m['source_files'],sort_keys=True).encode()).hexdigest()
        require(digest == m['source_sha256'], 'source-file inventory digest mismatch')
    for flag in ['interference_detected', 'unexpected_interference', 'timing_invalid']:
        require(not m.get(flag), 'campaign interference/invalid timing: '+flag)
    lock = None
    if (directory/'.campaign.lock').exists():
        lock = (directory/'.campaign.lock').open('rb')
        try: fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close(); raise Invalid('campaign is still running (locked)')
    audit = {'directory':str(directory.resolve()),'manifest_sha256':sha(directory/'manifest.json'),
             'config':str(Path(config_path).resolve()),'config_sha256':sha(config_path),
             'manifest':m,'tasks':[], 'issues':[], 'failed_attempts':[]}
    accepted = []
    try:
        expected = tasks(config)
        actual_ids = {p.name[:-10] for p in directory.glob('*.done.json')}
        extra = actual_ids - expected.keys()
        if extra: audit['issues'].append('unexpected completed task IDs: '+str(sorted(extra)))
        for p in sorted(directory.glob('*.failed.json')):
            audit['failed_attempts'].append({'path':str(p),'sha256':sha(p)})
        for p in sorted(directory.glob('*.partial*')):
            audit['failed_attempts'].append({'path':str(p),'sha256':sha(p)})
            audit['issues'].append('partial artifact retained: '+p.name)
        for tid, task in expected.items():
            record = {'task_id':tid,'command':task['command'],'args':task.get('args',[]),'status':'rejected'}
            audit['tasks'].append(record)
            try:
                done_path=directory/(tid+'.done.json'); raw_path=directory/(tid+'.jsonl.gz')
                d=read(done_path)
                require(d.get('id')==tid and d.get('exit_code')==0,'invalid done status/identity')
                require(sha(raw_path)==d.get('raw_sha256'),'corrupted raw SHA256')
                if d.get('threshold_sha256'):
                    require(sha(directory/'threshold.txt')==d['threshold_sha256'],'corrupted threshold SHA256')
                rows=store.records()
                with gzip.open(raw_path,'rt') as f:
                    for line in f:
                        # loads validates all original fields, including discarded vectors.
                        rows.append(bounded.compact(loads(line)))
                store.db.commit()
                require(d.get('rows')==len(rows),'done row count mismatch')
                coverage=validate_rows(rows,task,m,smoke,legacy)
                opt=options(task)
                if opt.get('variant')=='adaptive' and opt.get('threshold-file'):
                    threshold_path=directory/Path(str(opt['threshold-file'])).name
                    threshold=float(threshold_path.read_text().strip())
                    require(math.isfinite(threshold),'invalid frozen threshold')
                    require(all(r.get('threshold')==threshold for r in rows if r.get('kind')=='measurement'),'adaptive row/frozen threshold mismatch')
                    record['threshold_sha256']=sha(threshold_path)
                record.update(coverage,status='accepted',raw_path=str(raw_path.resolve()),raw_sha256=d['raw_sha256'],done_sha256=sha(done_path),done=d)
                accepted.append({'id':str(directory.resolve())+'/'+tid,'task':task,'manifest':m,'record':record,'rows':rows})
            except (OSError,EOFError,ValueError,KeyError,TypeError) as e:
                record['error']=str(e);audit['issues'].append(tid+': '+str(e))
        audit['complete']=not audit['issues']
        return accepted,audit
    finally:
        if lock: lock.close()

def quartile(xs, p):
    xs=sorted(xs); a=(len(xs)-1)*p; i=int(a); j=min(i+1,len(xs)-1)
    return xs[i]+(xs[j]-xs[i])*(a-i)

def stats(xs):
    require(bool(xs),'empty aggregation')
    return {'median':statistics.median(xs),'min':min(xs),'max':max(xs),'q1':quartile(xs,.25),'q3':quartile(xs,.75),'n_repeats':len(xs)}

def measured(rows):
    return (r for r in rows if r.get('kind') in TIMED-WARM-{'calibration'} and not r.get('warmup_trace'))

def phase(r):
    if r['command'] in SEQUENCES:
        if r['command']=='cache' and r.get('cache_state')=='warm': return 'warm-replay-frame0' if r['frame']==0 else 'steady'
        return 'cold-frame0' if r['frame']==0 else 'steady'
    if r['command']=='construction': return 'fresh-construction'
    if r['kind']=='preparation':return 'preparation-once'
    return 'microbenchmark'

def dimensions(r):
    keys=('variant','kind','case','nx','ny','nz','particles','target_occupancy','target_delta','localized',
          'cache_state','budget_fraction','budget_bytes','payload_bytes','slot_count','one_slot','trace',
          'query','window_id','window_volume_fraction','source_frame','output_contract','timing_contract',
          'extended_telemetry')
    d={k:r[k] for k in keys if k in r};d['phase']=phase(r)
    if r['command']=='queries':
        d['query_frame']=r['frame']
        if 'coordinate_candidate_fraction' in r:d['actual_coordinate_fraction']=r['coordinate_candidate_fraction']
    return d

def metrics(r):
    out={k:float(v) for k,v in r.items() if type(v) in (int,float) and (k.endswith(('_ms','_bytes')) or k in {'occupancy','delta','generator_delta','active_blocks','components','repair_fraction','repair_blocks','affected_old_blocks','hits','misses','references','dirty_writebacks','evictions','result_count','coordinate_candidates','examined_blocks','candidate_components','directory_entries','coordinate_candidate_fraction','particles','blocks'})}
    if 'caller_ms' in out and out['caller_ms']>0:
        unit=None
        if r['command']=='particles' and r.get('kind') in {'measurement','particle_summary'}:
            unit='particles'
        elif r['command'] in {'construction','sequence','real','cache'} and r.get('kind')=='measurement':
            unit='blocks'
        if unit is not None and unit in r: out[unit+'_per_s']=r[unit]*1000/out['caller_ms']
    if 'path' in r:
        out['fallback_full_indicator']=float(r['path']=='adaptive_full')
        for path in ['initial_full','forced_full','adaptive_full','repair','statistics_only']:
            out['path_'+path+'_indicator']=float(r['path']==path)
    return out

def analysis_store(campaigns, store=None):
    if store is not None:return store
    if campaigns and isinstance(campaigns[0]['rows'],bounded.Records):return campaigns[0]['rows'].store
    parent=Path(__file__).resolve().parents[1]/'results/analysis-tooling'
    parent.mkdir(parents=True,exist_ok=True)
    return bounded.Store.owned(parent)

def aggregate(campaigns, store=None, release_rows=False):
    return bounded.aggregate(campaigns, analysis_store(campaigns,store), SimpleNamespace(**globals()), release_rows)

# Speed comparisons are deliberately opt-in; fingerprints are required for every matched row.
def paired_ratios(campaigns, store=None):
    store=analysis_store(campaigns,store)
    # In-memory hand fixtures also use the bounded comparison implementation.
    campaigns=[dict(c) for c in campaigns]
    for c in campaigns:
        if not isinstance(c['rows'],bounded.Records):
            rows=store.records()
            for r in c['rows']:rows.append(bounded.compact(r))
            c['rows']=rows
    comparisons=store.records();blocked=store.records();groups=defaultdict(list)
    for c in campaigns:
        t=c['task'];o=options(t)
        if t['command'] in {'calibrate','temporal','queries'}:continue
        ignored={'variant','threshold-file','policy'}
        sig={k:v for k,v in o.items() if k not in ignored}
        sig.update(command=t['command'],identity=[c['manifest'].get(k) for k in IDENTITY])
        groups[canonical(sig)].append(c)
    for group in groups.values():
        for a,b in itertools.combinations(group,2):
            av=options(a['task']).get('variant','cpu');bv=options(b['task']).get('variant','cpu')
            if av==bv:continue
            # B4 policy comparisons are confined to identical B4 capacities and traces.
            if a['task']['command']=='cache' and {av,bv}!={'lru','activity'}:continue
            try:
                left_rows,right_rows=a['rows'].paired(),b['rows'].paired()
                pairs=itertools.zip_longest(left_rows,right_rows)
                numeric=bounded.Numbers(store); across=bounded.Numbers(store)
                matched=0
                for left,right in pairs:
                    require(left is not None and right is not None and left[0]==right[0],'comparison frame/repeat keys mismatch')
                    ar,br=left[1],right[1];matched+=1
                    for field in ['input_fnv1a64','summary_sha256','particle_source_sha256','output_contract','nx','ny','nz','E0_J','alpha','Nmin','seed','generator']:
                        if field in ar or field in br:require(ar.get(field)==br.get(field),'input/contract mismatch: '+field)
                    if a['task']['command']=='particles':
                        ah=a['manifest'].get('particle_inputs',{}).get(ar.get('particle_input'))
                        bh=b['manifest'].get('particle_inputs',{}).get(br.get('particle_input'))
                        require(ah and bh, 'missing particle file fingerprint; ratio withheld')
                        require(ah==bh,'particle file input mismatch')
                    else:
                        require(ar.get('input_fnv1a64') or ar.get('summary_sha256'), 'missing input fingerprint; ratio withheld')
                    if a['task']['command']=='cache':
                        for field in ['payload_bytes','budget_bytes','slot_count','trace','page','cache_state']:
                            require(ar.get(field)==br.get(field),'B4 capacity/trace mismatch: '+field)
                    require(br['caller_ms']>0,'zero ratio denominator')
                    numeric.append(canonical([ar['kind'],phase(ar),ar['repeat']]),'',ar['caller_ms']/br['caller_ms'])
                require(matched,'comparison frame/repeat keys mismatch')
                numeric.index()
                for g,metric,n in numeric.groups():
                    kind,p,rep=json.loads(g)
                    across.append(canonical([kind,p]),'',math.fsum(numeric.values(g,metric))/n)
                across.index()
                for g,metric,n in across.groups():
                    kind,p=json.loads(g)
                    comparisons.append({'numerator_task':a['id'],'denominator_task':b['id'],'kind':kind,'phase':p,'aggregation':'mean of paired per-frame caller_ms ratios per repeat, then median/range/IQR; not ratio of aggregate times',**across.describe(g,metric,n)})
            except Invalid as e:blocked.append({'numerator_task':a['id'],'denominator_task':b['id'],'reason':str(e)})
            finally:
                left_rows.close();right_rows.close()
                numeric.drop();across.drop()
    return comparisons,blocked

def write_json(path, value):
    content=json.dumps(value,indent=2 if path.suffix!='.gz' else None,allow_nan=False)+'\n'
    if path.suffix=='.gz':
        with gzip.open(path,'wt') as f:f.write(content)
    else:path.write_text(content)

def write_csv(path, rows, label):
    # Status is present on EVERY record, including smoke CSVs.
    keys=set()
    for r in rows: keys.update(r)
    keys=sorted(keys | {'evidence_status'})
    opener=gzip.open(path,'wt',newline='') if path.suffix=='.gz' else path.open('w',newline='')
    with opener as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows:
            w.writerow({'evidence_status':label,**{k:(canonical(v) if isinstance(v,(dict,list)) else v) for k,v in r.items()}})

class Auxiliary:
    """Re-read verified compressed originals one row at a time, retaining every field."""
    def __init__(self, campaigns): self.campaigns=campaigns
    def __iter__(self):
        for c in self.campaigns:
            path=c['record']['raw_path']
            require(sha(path)==c['record']['raw_sha256'],'raw changed during analysis')
            if 'auxiliary_positions' in c:
                positions=(r['seq'] for r in c['auxiliary_positions'])
            else:
                positions=(i for i,r in enumerate(c['rows']) if r.get('kind') in AUX|WARM|{'calibration'} or r.get('warmup_trace'))
            wanted=next(positions,None)
            count=0
            with gzip.open(path,'rt') as f:
                for seq,line in enumerate(f):
                    count+=1
                    if seq==wanted:
                        yield {'task':c['id'],**loads(line)}
                        wanted=next(positions,None)
            require(count==len(c['rows']) and wanted is None,'raw row count changed during analysis')

def write_table(path, rows, label):
    with gzip.open(path,'wt') as f:
        f.write('{"evidence_status":'+canonical(label)+',"rows":[')
        first=True
        for row in rows:
            if not first: f.write(',')
            f.write(canonical(row));first=False
        f.write(']}\n')

def figure_reducer(metric):
    """Allocation peaks use repeat maxima; ordinary costs retain repeat means."""
    return 'within_sequence_max' if metric.endswith('_bytes') and 'peak' in metric.split('_') else 'mean'

def figure_summaries(summaries):
    return [r for r in summaries if r['repeat_aggregate']==figure_reducer(r['metric'])]

def figures(out, summaries, trajectories, label, selection=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    registry=[]
    specifications=[
        ('RQ1-construction',{'construction'},['caller_ms','host_assembly_ms','device_allocation_ms','peak_device_bytes'],False),
        ('RQ1-particles',{'particles'},['caller_ms','particle_host_pack_ms','particle_pipeline_ms','total_h2d_bytes'],False),
        ('RQ2-delta-occupancy-topology',{'sequence','real'},['caller_ms','delta','occupancy','repair_fraction'],True),
        ('RQ2-host-and-allocation',{'sequence','real'},['host_metadata_wall_ms','allocation_wall_ms','peak_device_bytes','fallback_full_indicator'],False),
        ('RQ3-capacity-policies',{'cache'},['caller_ms','payload_bytes','scratch_bytes','peak_device_bytes'],False),
        ('RQ3-transfers-host',{'cache'},['h2d_bytes','d2h_bytes','avoided_payload_h2d_bytes','host_stitch_ms'],False),
        ('RQ4-spatial-preparation',{'queries'},['caller_ms','preparation_ms','coordinate_candidates','result_count'],False),
        ('RQ4-temporal',{'temporal'},['caller_ms','preparation_ms','overlap_ms','host_assembly_ms'],False),
        ('REAL-trajectories',{'real'},['caller_ms','occupancy','delta','components'],True)]
    for name,commands,ms,trajectory in specifications:
        def panel_rows():
            for r in trajectories if trajectory else summaries:
                if not trajectory and r['repeat_aggregate']!=figure_reducer(r['metric']):continue
                if r['command'] not in commands or r['metric'] not in ms:continue
                if selection is not None and r['task_id'] not in selection:continue
                yield r
        ds=sorted({(r['task'],canonical(r['dimensions'])) for r in panel_rows()})
        if not ds:
            registry.append({'panel':name,'status':'no accepted rows','selection_purpose':'exploratory overview; not final publication selection','files':[]});continue
        # Deterministic pagination includes every selected series; no timing-driven selection.
        omitted=[]
        if selection is None and len(ds)>12:
            representatives={}
            for i,(_,dk) in enumerate(ds):
                d=json.loads(dk); representatives.setdefault((d.get('variant'),d.get('phase')),i)
            indices=set(list(representatives.values())[:12])
            for i in [round(k*(len(ds)-1)/11) for k in range(12)]+list(range(len(ds))):
                if len(indices)>=12:break
                indices.add(i)
            omitted=[x for i,x in enumerate(ds) if i not in indices]
            ds=[x for i,x in enumerate(ds) if i in indices]
        for page in range(0,len(ds),12):
            chosen=set(ds[page:page+12]); data=[r for r in panel_rows() if (r['task'],canonical(r['dimensions'])) in chosen]
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            ids=[]
            for ax,metric in zip(axes.flat,ms):
                rows=[r for r in data if r['metric']==metric]
                for j,(task,dk) in enumerate(sorted(chosen)):
                    sr=[r for r in rows if r['task']==task and canonical(r['dimensions'])==dk]
                    if not sr:continue
                    dim=json.loads(dk); caption=task.split('/')[-1]+' / '+dim.get('variant','')+' / '+dim.get('kind','')+' / '+dim['phase']
                    if dim.get('query'):caption+=' / '+dim['query']+' '+str(dim.get('window_volume_fraction'))+' '+str(dim.get('window_id'))+' f'+str(dim.get('query_frame'))
                    if trajectory:
                        sr=sorted(sr,key=lambda r:r['frame']);ax.plot([r['iteration'] if r['iteration'] is not None else r['frame'] for r in sr],[r['median'] for r in sr],label=caption,linewidth=1,marker='o' if len(sr)==1 else None,markersize=3)
                    else:
                        for r in sr:
                            x=(dim.get('particles',j) if commands=={'particles'} else math.prod(dim.get(k,1) for k in ['nx','ny','nz']) if commands=={'construction'} else dim.get('payload_bytes',j) if commands=={'cache'} else dim.get('actual_coordinate_fraction',dim.get('window_volume_fraction',j)) if commands=={'queries'} else j)
                            ax.errorbar(x,r['median'],yerr=[[r['median']-r['min']],[r['max']-r['median']]],fmt='o',capsize=3,label=caption)
                    ids.extend(r.get('trajectory_id',r.get('summary_id')) for r in sr)
                peak=not trajectory and figure_reducer(metric)=='within_sequence_max'
                ax.set_title(metric+(' (median of per-repeat maxima within phase)' if peak else ''));ax.set_ylabel('milliseconds' if metric.endswith('_ms') else 'bytes (requested)' if metric.endswith('_bytes') else metric)
                if trajectory:ax.set_xlabel('iteration (real) / frame (synthetic); no frame uncertainty claim')
                else:
                    xlabel='actual particles' if commands=={'particles'} else 'actual grid blocks' if commands=={'construction'} else 'actual payload capacity (bytes)' if commands=={'cache'} else 'actual coordinate fraction (target fraction if unavailable)' if commands=={'queries'} else 'separate configurations'
                    ax.set_xlabel(xlabel+('; bars = range of repeat maxima' if peak else '; bars = repeat range'))
                if rows:ax.legend(fontsize=5,loc='best')
                else:ax.text(.5,.5,'No observed field',ha='center',transform=ax.transAxes)
                ax.grid(alpha=.2)
            fig.suptitle(name+' | '+label,fontsize=11)
            stem=name+'-'+str(page//12+1)
            paths=[]
            for ext in ['svg','pdf','png']:
                p=out/(stem+'.'+ext);fig.savefig(p,dpi=130,metadata={'Creator':VERSION});paths.append(p.name)
            plt.close(fig)
            registry.append({'panel':name,'files':paths,'table':'trajectories' if trajectory else 'summary','row_ids':sorted(set(ids)),
                             'selection_purpose':'exploratory overview; not final publication selection',
                             'selection':'explicit task selection, paginated' if selection is not None else 'automatic overview: at most 12 series stratified by variant/phase then evenly spaced in sorted task/dimension order; never uses measured values', 'omitted_series':[{'task':x[0],'dimensions':json.loads(x[1])} for x in omitted],'filter':{'commands':sorted(commands),'metrics':ms,'repeat_aggregate':None if trajectory else {metric:figure_reducer(metric) for metric in ms}},
                             'aggregation':'see referenced table row; phase wall and event metrics remain separate'})
    return registry

def _run(args, out, store):
    require(not args.allow_legacy_smoke or args.smoke,'legacy allowance requires --smoke')
    label='NONPUBLICATION SMOKE' if args.smoke else 'EXCLUSIVE CANDIDATE / PARENT REVIEW REQUIRED'
    configs={sha(p):Path(p) for p in args.expect_config}
    used=set();allc=[];audits=[];issues=[]
    for directory in args.campaign:
        try:
            m=read(Path(directory)/'manifest.json');key=m.get('config_sha256')
            require(key in configs,'no explicit --expect-config matches manifest')
            used.add(key)
            cs,audit=load_campaign(directory,configs[key],args.smoke,args.allow_legacy_smoke,store)
            allc.extend(cs);audits.append(audit);issues.extend(audit['issues'])
        except (OSError,EOFError,ValueError,KeyError,TypeError) as e:issues.append(str(directory)+': '+str(e))
    for key in configs.keys()-used:issues.append('missing expected configuration '+str(configs[key]))
    require(len({c['id'] for c in allc})==len(allc),'duplicate campaign/task input')
    # Distinct source/binary generations never silently pool or compare.
    if not args.smoke and len({tuple(c['manifest'].get(k) for k in ['source_sha256','binary_sha256']) for c in allc})>1:
        issues.append('multiple source/binary identities in complete-output run')
    coverage={'evidence_status':label,'complete':not issues,'issues':issues,'expected_configurations':[{'path':str(p),'sha256':h,'tasks':list(tasks(read(p)))} for h,p in configs.items()],'campaigns':audits}
    write_json(out/'coverage.json',coverage)
    # Complete-output mode fails before publishing any summary/figure if ANY coverage gap exists.
    if issues and not args.smoke:
        print('Analysis rejected; see '+str(out/'coverage.json'),file=sys.stderr);return 2
    comparison_candidates,blocked=paired_ratios(allc,store)
    comparisons=comparison_candidates if args.paired_ratios else []
    fatal_blocked=[b for b in blocked if args.paired_ratios or 'mismatch' in b['reason']]
    if fatal_blocked and not args.smoke:
        coverage['issues'].extend('comparison blocked: '+x['reason'] for x in fatal_blocked);coverage['complete']=False
        write_json(out/'coverage.json',coverage);write_json(out/'blocked_comparisons.json',{'evidence_status':label,'rows':list(blocked)});return 2
    reps,summary,trajectory=aggregate(allc,store,release_rows=True)
    auxiliary=Auxiliary(allc)
    tables={'auxiliary':auxiliary,'repeat_aggregates':reps,'summary':summary,'trajectories':trajectory,'paired_ratios':comparisons,'blocked_comparisons':blocked}
    for name,rows in tables.items():
        write_table(out/(name+'.json.gz'),rows,label)
        store.guard()
        write_csv(out/(name+'.csv.gz'),rows,label)
        store.guard()
    selected=None
    if args.selection:
        obj=read(args.selection);selected=set(obj['task_ids'])
        require(selected <= {c['task']['id'] for c in allc},'unknown/rejected task in figure selection')
    selections={'evidence_status':label,'task_ids':sorted(selected) if selected is not None else sorted({c['task']['id'] for c in allc}),
                'purpose':'exploratory overview; not final publication selection; final report requires parent-chosen explicit selection/custom figures',
                'mode':'explicit task selection' if selected is not None else 'automatic overview',
                'omitted_from_figures':sorted({c['task']['id'] for c in allc}-(selected or {c['task']['id'] for c in allc})),
                'rule':'all accepted tasks eligible; each automatic panel shows at most 12 evenly spaced sorted series; exact omitted dimensions in evidence_registry panels; explicit selection overrides cap; complete tables retained; no performance sorting'}
    write_json(out/'selection.json',selections)
    panels=[] if args.no_figures else figures(out,summary,trajectory,label,selected)
    if args.real_audit:
        audit=read(args.real_audit)
        require(audit.get('status')=='independent_retained_summary_audit_passed','real audit not parent-accepted')
        write_json(out/'physical_real_statistics.json',{'evidence_status':label,'source':str(Path(args.real_audit).resolve()),'sha256':sha(args.real_audit),'notice':'physical delta from previous snapshot INCLUDING calibration to first evaluation; distinct from cold-run algorithm delta0; prototype periodic simulation / nonperiodic analysis; no physical convergence claim; GNU/CUDA math portability scope','audit':audit})
        if not args.no_figures:
            import matplotlib.pyplot as plt
            fs=[r for r in audit['primary_frame_metrics'] if r['split']=='evaluation']
            fig,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained')
            for ax,k in zip(axs.flat,['occupancy','delta_from_previous_snapshot','components','particles']):
                ax.plot([r['iteration'] for r in fs],[r[k] for r in fs]);ax.set_title(k);ax.set_xlabel('physical iteration')
            fig.suptitle('Physical real trajectory (first delta includes calibration predecessor) | '+label,fontsize=9)
            paths=[]
            for ext in ['svg','pdf','png']:
                path=out/('REAL-physical.'+ext);fig.savefig(path,dpi=130);paths.append(path.name)
            plt.close(fig);panels.append({'panel':'REAL-physical','files':paths,'source':str(args.real_audit),'sha256':sha(args.real_audit),'filter':'split=evaluation','aggregation':'none; physical snapshot trajectory, not repeat uncertainty'})
    sources=[{'task':c['id'],'task_id':c['task']['id'],'raw_sha256':c['record']['raw_sha256'],'raw_path':c['record']['raw_path'],'source_sha256':c['manifest']['source_sha256'],'config_sha256':c['manifest']['config_sha256'],'done_sha256':c['record']['done_sha256']} for c in allc]
    registry={'schema':VERSION,'evidence_status':label,'parent_acceptance':None,'script_sha256':sha(__file__),'bounded_module_sha256':sha(bounded.__file__),'requirements_sha256':sha(Path(__file__).resolve().parents[1]/'analysis/requirements.lock.txt'),
              'storage':{'backend':'compressed SQLite records; exact disk-backed numeric reductions','record_compression':'zlib level 6 with lossless fixed per-task/partition dictionaries (at most 32 KiB each; 64-entry cache)','sqlite_cache_kib':4096,'temporary_sort_location':'workspace disk (never /tmp tmpfs)','minimum_observed_free_bytes':store.minimum_free_bytes,'peak_observed_database_bytes':store.peak_database_bytes},
              'sources':sources,'panels':panels,'selection':selections,'filters':'only accepted complete tasks; no warmup_trace, warmup/cache replay/calibration in summary; cold frame0 separate',
              'uncertainty':'range and linearly interpolated quartiles across repeat aggregates; frames are trajectory variation; no confidence intervals',
              'timing':'caller synchronized wall, preparation, host assembly, GPU event intervals retained individually; NEVER added',
              'files':[{'path':p.name,'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()]}
    write_json(out/'evidence_registry.json',registry)
    output_cap_mib=36 if args.no_figures else 30
    output_bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    require(output_bytes<output_cap_mib*1024**2,f'output exceeds {output_cap_mib} MiB ({output_bytes} bytes); use explicit figure selection or --no-figures')
    require(shutil.disk_usage(out).free>=2*1024**3,'disk free fell below 2 GiB')
    store.result_summary={'output':str(Path(args.output).resolve()),'evidence_status':label,'coverage_complete':not issues,'accepted_tasks':len(allc),'rejected_or_missing':len(issues),'figure_pages':sum(bool(p.get('files')) for p in panels)}
    return 2 if issues else 0

def run(args):
    destination=Path(args.output).resolve()
    allowed=Path(__file__).resolve().parents[1]/'results/analysis-tooling'
    require(destination.is_relative_to(allowed.resolve()),'output must be under results/analysis-tooling/')
    require(not destination.exists() or not any(destination.iterdir()),'output must be empty; protects stale artifacts')
    allowed.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(allowed).free>=2*1024**3,'less than 2 GiB free')
    destination.parent.mkdir(parents=True,exist_ok=True)
    # A failed run publishes only a rejection audit. Tables become visible together.
    with tempfile.TemporaryDirectory(prefix='.analysis-stage-',dir=destination.parent) as temporary:
        root=Path(temporary); stage=root/'output';stage.mkdir()
        store=bounded.Store(root/'working.sqlite')
        try:
            result=_run(args,stage,store)
        except Exception as error:
            coverage=read(stage/'coverage.json') if (stage/'coverage.json').exists() else {'complete':False,'issues':[]}
            coverage['complete']=False;coverage['issues'].append('output generation failed: '+str(error))
            destination.mkdir(exist_ok=True)
            write_json(destination/'coverage.json',coverage)
            raise
        finally:
            store.close()
        if destination.exists(): destination.rmdir()
        os.replace(stage,destination)
        if hasattr(store,'result_summary'):print(json.dumps(store.result_summary))
        return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',nargs='+',help='completed campaign directories')
    p.add_argument('--expect-config',action='append',required=True,help='exact original JSON config bytes; repeat for ALL expected groups')
    p.add_argument('--output',required=True)
    p.add_argument('--smoke',action='store_true',help='every artifact marked NONPUBLICATION; incomplete tasks rejected/excluded, exit 2 for gaps')
    p.add_argument('--allow-legacy-smoke',action='store_true',help='ONLY smoke: permit absent completion sentinel if done/hash and full current row matrix validate')
    p.add_argument('--no-figures',action='store_true')
    p.add_argument('--selection',help='JSON object with task_ids for figures only; complete tables retained')
    p.add_argument('--paired-ratios',action='store_true',help='opt-in matched per-frame ratios; mismatched inputs fail final analysis')
    p.add_argument('--real-audit',help='accepted parent-dataset-audit.json for physical trajectories')
    args=p.parse_args()
    try:return run(args)
    except (OSError,EOFError,ValueError,KeyError,TypeError,sqlite3.Error) as e:
        print('analysis error: '+str(e),file=sys.stderr);return 2

if __name__=='__main__':sys.exit(main())
