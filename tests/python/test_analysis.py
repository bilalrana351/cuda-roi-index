"""Small hand-calculated validation/aggregation fixtures; no GPU, binary or network."""
import copy
import fcntl
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('analysis',ROOT/'scripts/analyze_results.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def fixture(directory, variant='cpu'):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    task={'id':'sequence-'+variant,'command':'sequence','args':['--frames',3,'--repeats',3,'--warmup',1,'--variant',variant]}
    config={'schema':'roi-campaign-v1','tasks':[task]}
    cp=directory/'config.json';cp.write_text(json.dumps(config))
    inventory={'src/fixture.cpp':'a'*64}
    m={'schema':'roi-campaign-v1','source_files':inventory,'source_sha256':hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest(),
       'binary_sha256':'b'*64,'config_sha256':a.sha(cp),'timing_context':'exclusive-campaign'}
    def row(k,rep,f,ms):
        return {'schema':'roi-benchmark-v1','experiment_id':task['id'],'command':'sequence','kind':k,'variant':variant,
                'source_sha256':m['source_sha256'],'timing_context':m['timing_context'],'repeat':rep,'frame':f,
                'caller_ms':ms,'correct':True,'valid':True,'input_fnv1a64':'abcdef'+str(f),'blocks':100,
                'timing_contract':'caller synchronized API','output_contract':'complete host labels','extended_telemetry':True}
    rows=[row('warmup',0,0,5000)]
    for rep,values in enumerate([[100,1,99],[200,10,12],[300,20,22]]):
        rows += [row('measurement',rep,f,v) for f,v in enumerate(values)]
        end=row('teardown',rep,3,0);end.pop('caller_ms');end['teardown_ms']=4;rows.append(end)
    rows.append({'kind':'completion','experiment_id':task['id'],'emitted_rows':len(rows)})
    a.write_json(directory/'manifest.json',m)
    save(directory,task,rows)
    return task,m,rows,cp


def save(directory,task,rows):
    directory=Path(directory)
    path=directory/(task['id']+'.jsonl.gz')
    with gzip.open(path,'wt') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    a.write_json(directory/(task['id']+'.done.json'),{'id':task['id'],'exit_code':0,'rows':len(rows),'raw_sha256':a.sha(path)})


class Analysis(unittest.TestCase):
    def test_throughput_requires_full_domain_measurement(self):
        base={'caller_ms':10,'blocks':100,'examined_blocks':12,'particles':1000}
        for command,kind in [('queries','measurement'),('cache','page_read'),
                             ('queries','preparation'),('temporal','preparation'),
                             ('temporal','descendants'),('temporal','temporal_cpu'),
                             ('sequence','warmup'),('particles','particle_summary_warmup')]:
            with self.subTest(command=command,kind=kind):
                m=a.metrics({**base,'command':command,'kind':kind})
                self.assertEqual(m['blocks'],100)
                self.assertEqual(m['examined_blocks'],12)
                self.assertFalse(any(k.endswith('_per_s') for k in m))
        for command in ['construction','sequence','real','cache']:
            m=a.metrics({**base,'command':command,'kind':'measurement'})
            self.assertEqual(m['blocks_per_s'],10000)
            self.assertNotIn('particles_per_s',m)
        for kind in ['measurement','particle_summary']:
            m=a.metrics({**base,'command':'particles','kind':kind})
            self.assertEqual(m['particles_per_s'],100000)
            self.assertNotIn('blocks_per_s',m)

    def test_peak_figure_uses_repeat_maximum(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            for row in rows:
                if row['kind']=='measurement':
                    row['peak_device_bytes']=100 if row['frame']<2 else 500
                    row['host_metadata_wall_ms']=100 if row['frame']<2 else 500
            save(d,task,rows)
            cs,audit=a.load_campaign(d,cp)
            self.assertTrue(audit['complete'])
            _,summary,_=a.aggregate(cs)
            steady=[r for r in summary if r['dimensions']['phase']=='steady']
            peak_means=[r for r in steady if r['metric']=='peak_device_bytes' and r['repeat_aggregate']=='mean']
            self.assertEqual(peak_means[0]['median'],300)
            plotted=a.figure_summaries(steady)
            peaks=[r for r in plotted if r['metric']=='peak_device_bytes']
            self.assertEqual(len(peaks),1)
            self.assertEqual((peaks[0]['median'],peaks[0]['min'],peaks[0]['max']),(500,500,500))
            self.assertEqual(peaks[0]['repeat_aggregate'],'within_sequence_max')
            self.assertIn('maximum per repeat',peaks[0]['aggregation'])
            self.assertEqual(next(r for r in plotted if r['metric']=='host_metadata_wall_ms')['median'],300)
        for metric in ['peak_device_bytes','device_peak_bytes','device_peak_allocated_bytes']:
            self.assertEqual(a.figure_reducer(metric),'within_sequence_max')
        self.assertEqual(a.figure_reducer('allocation_wall_ms'),'mean')

    def test_repeat_aggregation_and_cold(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            cs,audit=a.load_campaign(d,cp)
            self.assertTrue(audit['complete'])
            reps,summary,traj=a.aggregate(cs)
            pick=lambda phase,metric='caller_ms':next(r for r in summary if r['dimensions']['phase']==phase and r['metric']==metric and r['repeat_aggregate']=='mean')
            steady=pick('steady')
            self.assertEqual((steady['median'],steady['min'],steady['max'],steady['q1'],steady['q3'],steady['n_repeats']),(21,11,50,16,35.5,3))
            self.assertEqual(pick('cold-frame0')['median'],200)
            self.assertNotEqual(steady['median'],16) # median of pooled frames is wrong
            self.assertEqual(pick('steady','blocks_per_s')['median'],200000/42)
            self.assertEqual(len({r['frame'] for r in traj}),3)
            self.assertTrue(all(r['n_repeats']==3 for r in traj))

    def test_invalid_missing_duplicate_nonfinite(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            changes=[]
            bad=copy.deepcopy(rows);bad[1]['valid']=False;changes.append(bad)
            bad=copy.deepcopy(rows);bad[1].pop('correct');changes.append(bad)
            bad=copy.deepcopy(rows);bad[1]['caller_ms']=float('inf');changes.append(bad)
            bad=copy.deepcopy(rows);bad[1]['caller_ms']=float('nan');changes.append(bad)
            bad=copy.deepcopy(rows);bad[1]['caller_ms']=-1;changes.append(bad)
            bad=copy.deepcopy(rows);bad[1]['caller_ms']=None;changes.append(bad)
            bad=copy.deepcopy(rows);bad[1]['repeat']=2;changes.append(bad)
            bad=copy.deepcopy(rows);bad[1]['variant']='repair';changes.append(bad)
            changes.append(rows[:-1])
            bad=copy.deepcopy(rows);del bad[1];bad[-1]['emitted_rows']-=1;changes.append(bad)
            for bad in changes:
                with self.subTest(change=changes.index(bad)):
                    with self.assertRaises(a.Invalid):a.validate_rows(bad,task,m)
            with self.assertRaises(a.Invalid):a.loads('{"caller_ms":1e999}')
            with self.assertRaises(a.Invalid):a.loads('{"correct":true,"correct":false}')

    def test_input_mismatch_blocks_ratios(self):
        with tempfile.TemporaryDirectory() as d:
            _,_,_,cp=fixture(Path(d)/'cpu');x,_=a.load_campaign(Path(d)/'cpu',cp)
            _,_,_,cp=fixture(Path(d)/'gpu','b2');y,_=a.load_campaign(Path(d)/'gpu',cp)
            ratios,blocked=a.paired_ratios(x+y)
            self.assertFalse(blocked);self.assertEqual({r['median'] for r in ratios},{1})
            y[0]['rows'][1]['input_fnv1a64']='wrong'
            ratios,blocked=a.paired_ratios(x+y)
            self.assertFalse(ratios);self.assertIn('mismatch',blocked[0]['reason'])

    def test_corrupted_hash_and_config(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            path=Path(d)/(task['id']+'.jsonl.gz');path.write_bytes(path.read_bytes()+b'corruption')
            cs,audit=a.load_campaign(d,cp)
            self.assertFalse(cs);self.assertIn('SHA256',audit['issues'][0])
            cp.write_text(cp.read_text()+' ')
            with self.assertRaisesRegex(a.Invalid,'config hash'):a.load_campaign(d,cp)

    def test_concurrent_gate_and_active_lock(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            lock=(Path(d)/'.campaign.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
            with self.assertRaisesRegex(a.Invalid,'still running'):a.load_campaign(d,cp)
            lock.close()
            m['timing_context']='concurrent-smoke'
            for row in rows:
                if 'timing_context' in row:row['timing_context']='concurrent-smoke'
            a.write_json(Path(d)/'manifest.json',m);save(d,task,rows)
            with self.assertRaisesRegex(a.Invalid,'concurrent'):a.load_campaign(d,cp)
            cs,audit=a.load_campaign(d,cp,smoke=True);self.assertTrue(audit['complete'])

    def test_missing_task_and_legacy_are_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            save(d,task,rows[:-1])
            cs,audit=a.load_campaign(d,cp,smoke=True)
            self.assertFalse(audit['complete']);self.assertFalse(cs)
            cs,audit=a.load_campaign(d,cp,smoke=True,legacy=True)
            self.assertTrue(audit['complete']);self.assertTrue(cs[0]['record']['legacy_missing_completion'])
            (Path(d)/(task['id']+'.done.json')).unlink()
            cs,audit=a.load_campaign(d,cp,smoke=True,legacy=True)
            self.assertFalse(audit['complete'])

    def test_spatial_cartesian_not_just_counts(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            task={'id':'q','command':'queries','args':['--variant','cpu','--repeats','5','--warmup','1']}
            proto=copy.deepcopy(rows[1]);proto.update(experiment_id='q',command='queries',frame=0)
            rows=[]
            prep={**proto,'kind':'preparation','variant':'cpu-prepared','preparation_ms':1};rows.append(prep)
            for k,n in [('measurement',5),('warmup',1)]:
                for rep,(v,q),x,w in __import__('itertools').product(range(n),a.PATHS,a.VOLUMES,a.WINDOWS):
                    rows.append({**proto,'kind':k,'repeat':rep,'variant':v,'query':q,'window_volume_fraction':x,'window_id':w})
            rows.append({'kind':'completion','experiment_id':'q','emitted_rows':len(rows)})
            a.validate_rows(rows,task,m)
            rows[1]['window_id']='not-a-window'
            with self.assertRaisesRegex(a.Invalid,'Cartesian'):a.validate_rows(rows,task,m)

    def test_smoke_failure_never_becomes_success(self):
        with tempfile.TemporaryDirectory() as d:
            task,m,rows,cp=fixture(d)
            rows[1]['correct']=False;save(d,task,rows)
            cs,audit=a.load_campaign(d,cp,smoke=True,legacy=True)
            self.assertFalse(cs);self.assertFalse(audit['complete'])

class MoreCoverage(unittest.TestCase):
    def test_particle_summary_is_not_full_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            _,m,base,_=fixture(d)
            task={'id':'particles','command':'particles','args':['--variant','cpu','--repeats','5','--warmup','1']}
            rows=[]
            for kind,n,ms in [('measurement',5,100),('particle_summary',5,10),('warmup',1,200),('particle_summary_warmup',1,20)]:
                for rep in range(n):
                    rows.append({**base[1],'experiment_id':'particles','command':'particles','kind':kind,'repeat':rep,'frame':0,'caller_ms':ms,'particles':1000})
            rows.append({'kind':'completion','experiment_id':'particles','emitted_rows':len(rows)})
            a.validate_rows(rows,task,m)
            campaign={'id':'particles','task':task,'manifest':m,'rows':rows}
            _,summary,_=a.aggregate([campaign])
            times={r['dimensions']['kind']:r['median'] for r in summary if r['metric']=='caller_ms' and r['repeat_aggregate']=='mean'}
            self.assertEqual(times,{'measurement':100,'particle_summary':10})
            broken=copy.deepcopy(rows);del broken[0];broken[-1]['emitted_rows']-=1
            with self.assertRaises(a.Invalid):a.validate_rows(broken,task,m)

    def test_b4_equal_capacity_only_and_warm_phase(self):
        with tempfile.TemporaryDirectory() as d:
            _,m,base,_=fixture(d)
            cs=[]
            for variant in ['lru','activity']:
                task={'id':variant,'command':'cache','args':['--variant',variant,'--frames','3','--repeats','3','--trace','update']}
                rows=[]
                for rep in range(3):
                    for f in range(3):
                        rows.append({**base[1],'experiment_id':variant,'command':'cache','variant':variant,'kind':'measurement','repeat':rep,'frame':f,'payload_bytes':1000,'budget_bytes':1000,'slot_count':1,'trace':'update','cache_state':'cold'})
                    rows.append({**rows[-1],'kind':'teardown','frame':3})
                rows.append({'kind':'completion','experiment_id':variant,'emitted_rows':len(rows)})
                a.validate_rows(rows,task,m)
                cs.append({'id':variant,'task':task,'manifest':m,'rows':rows})
            ratios,blocked=a.paired_ratios(cs);self.assertTrue(ratios);self.assertFalse(blocked)
            cs[1]['rows'][0]['payload_bytes']=2000
            ratios,blocked=a.paired_ratios(cs);self.assertFalse(ratios);self.assertIn('capacity',blocked[0]['reason'])
            row={**base[1],'command':'cache','cache_state':'warm','frame':0}
            self.assertEqual(a.phase(row),'warm-replay-frame0')

    def test_complete_output_stops_before_summary(self):
        import contextlib,io
        allowed=ROOT/'results/analysis-tooling';allowed.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=allowed) as d:
            directory=Path(d)/'campaign';task,m,rows,cp=fixture(directory)
            rows[1]['correct']=False;save(directory,task,rows)
            args=type('Args',(),dict(output=str(Path(d)/'out'),expect_config=[str(cp)],campaign=[str(directory)],smoke=False,allow_legacy_smoke=False,no_figures=True,selection=None,paired_ratios=False,real_audit=None))()
            with contextlib.redirect_stderr(io.StringIO()):result=a.run(args)
            self.assertEqual(result,2)
            self.assertEqual([p.name for p in Path(args.output).iterdir()],['coverage.json'])
            self.assertFalse(a.read(Path(args.output)/'coverage.json')['complete'])

    def test_temporal_gpu_descendant_and_preparation_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            _,m,base,_=fixture(d)
            task={'id':'temporal','command':'temporal','args':['--variant','b2','--frames','3','--repeats','3']}
            rows=[]
            variants={'temporal_cpu':'cpu-tracker-checked','temporal_overlap':'cpu-prepared-overlap','temporal_assembly':'cpu-prepared-assembly','temporal_gpu':'gpu-overlap-host-assembly','preparation':'gpu-temporal-prepared'}
            for phase,n in [(False,3),(True,1)]:
                for rep in range(n):
                    for frame in range(3):
                        for kind,variant in variants.items():
                            if kind in {'temporal_overlap','temporal_assembly'} and frame==0:continue
                            r={**base[1],'experiment_id':'temporal-warmup' if phase else 'temporal','command':'temporal','kind':kind,'variant':variant,'repeat':rep,'frame':frame,'warmup_trace':phase,'components':1}
                            if kind=='preparation':r['preparation_ms']=5
                            rows.append(r)
                        if frame:
                            for source in {0,frame//2,frame-1}:
                                for variant in ['cpu-descendants','gpu-descendants']:
                                    rows.append({**r,'kind':'descendants','variant':variant,'source_frame':source})
            rows.append({'kind':'completion','experiment_id':'temporal','emitted_rows':len(rows)})
            a.validate_rows(rows,task,m)
            rows=copy.deepcopy(rows);rows[0]['frame']=99
            with self.assertRaises(a.Invalid):a.validate_rows(rows,task,m)

    def test_calibration_pilot_categories(self):
        with tempfile.TemporaryDirectory() as d:
            _,m,base,_=fixture(d)
            task={'id':'pilot','command':'calibrate','args':['--frames','2']}
            p={**base[1],'experiment_id':'pilot','command':'calibrate'}
            rows=[{**p,'kind':'calibration','variant':v,'repeat':r,'frame':f} for r in range(3) for f in range(2) for v in ['b3-full','repair']]
            rows += [{**p,'kind':'calibration_candidate','candidate_threshold':i/10} for i in range(10)]
            rows += [{**p,'kind':'calibration_rule'}]
            rows.append({'kind':'completion','experiment_id':'pilot','emitted_rows':len(rows)})
            a.validate_rows(rows,task,m)
            rows[0]['variant']='unknown'
            with self.assertRaises(a.Invalid):a.validate_rows(rows,task,m)

    def test_actual_fallback_path_names(self):
        for path,expected in [('initial_full',0),('forced_full',0),('adaptive_full',1),('repair',0),('statistics_only',0)]:
            r={'command':'sequence','path':path}
            self.assertEqual(a.metrics(r)['fallback_full_indicator'],expected)



class BoundedAnalysis(unittest.TestCase):
    def test_disk_reducers_match_hand_calculated_cold_steady_peak(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis-tooling') as d:
            task,m,rows,cp=fixture(Path(d)/'campaign')
            for r in rows:
                if r['kind']=='measurement':
                    r['peak_device_bytes']=[100,200,900][r['frame']]
                    r['affected_old_sizes']=[1,2,3]*1000
            save(Path(d)/'campaign',task,rows)
            store=a.bounded.Store(Path(d)/'work.sqlite')
            try:
                cs,audit=a.load_campaign(Path(d)/'campaign',cp,store=store)
                self.assertTrue(audit['complete'])
                self.assertNotIn('affected_old_sizes',cs[0]['rows'][1])
                self.assertEqual(cs[0]['rows'][1]['affected_old_sizes_metadata']['sum'],6000)
                actual=a.aggregate(cs,store)
                legacy,_=a.load_campaign(Path(d)/'campaign',cp)
                for c in legacy:c['rows']=list(c['rows'])
                expected=a.aggregate(legacy)
                for x,y in zip(actual,expected):
                    self.assertEqual(sorted(map(a.canonical,x)),sorted(map(a.canonical,y)))
                steady=[r for r in actual[1] if r['metric']=='peak_device_bytes' and r['dimensions']['phase']=='steady' and r['repeat_aggregate']=='within_sequence_max']
                self.assertEqual(steady[0]['median'],900)
            finally:store.close()

    def test_disk_ratios_are_mean_of_paired_ratios(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis-tooling') as d:
            store=a.bounded.Store(Path(d)/'work.sqlite')
            try:
                cs=[];memory=[]
                for variant in ['cpu','b2']:
                    task,m,rows,cp=fixture(Path(d)/variant,variant)
                    if variant=='b2':
                        for r in rows:
                            if r['kind']=='measurement':r['caller_ms']=r['frame']+1
                        save(Path(d)/variant,task,rows)
                    x,_=a.load_campaign(Path(d)/variant,cp,store=store);cs+=x
                    x,_=a.load_campaign(Path(d)/variant,cp)
                    for c in x:c['rows']=list(c['rows'])
                    memory+=x
                ratios,blocked=a.paired_ratios(cs,store)
                expected,expected_blocked=a.paired_ratios(memory)
                self.assertEqual(sorted(map(a.canonical,ratios)),sorted(map(a.canonical,expected)))
                self.assertEqual(list(blocked),list(expected_blocked))
                steady=next(r for r in ratios if r['phase']=='steady')
                self.assertEqual(steady['median'],(20/2+22/3)/2)
                self.assertNotEqual(steady['median'],42/5)
            finally:store.close()

    def test_late_invalid_missing_and_export_failure_publish_only_rejection(self):
        import contextlib,io
        from unittest.mock import patch
        allowed=ROOT/'results/analysis-tooling';allowed.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=allowed) as d:
            campaign=Path(d)/'campaign';task,m,rows,cp=fixture(campaign)
            args=type('Args',(),dict(output=str(Path(d)/'out'),expect_config=[str(cp)],campaign=[str(campaign)],smoke=False,allow_legacy_smoke=False,no_figures=True,selection=None,paired_ratios=False,real_audit=None))()
            for mode in ['invalid','missing','export']:
                modified=copy.deepcopy(rows)
                if mode=='invalid':modified[-3]['correct']=False
                if mode=='missing':del modified[-3];modified[-1]['emitted_rows']-=1
                save(campaign,task,modified)
                args.output=str(Path(d)/mode)
                with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
                    if mode=='export':
                        with patch.object(a,'write_csv',side_effect=OSError('injected late export failure')):
                            with self.assertRaises(OSError):a.run(args)
                    else:self.assertEqual(a.run(args),2)
                self.assertEqual([p.name for p in Path(args.output).iterdir()],['coverage.json'])
                self.assertFalse(a.read(Path(args.output)/'coverage.json')['complete'])
            self.assertFalse(list(Path(d).glob('.analysis-stage-*')))

    def test_late_task_hash_and_row_gaps_fail_global_matrix(self):
        import contextlib,io
        allowed=ROOT/'results/analysis-tooling'
        with tempfile.TemporaryDirectory(dir=allowed) as d:
            campaign=Path(d)/'campaign';task,m,base,cp=fixture(campaign)
            config=a.read(cp);config['tasks']=[]
            final_rows=None
            for index in range(12):
                item={**task,'id':'late-'+str(index)}
                rows=[{**r,'experiment_id':item['id']} for r in base]
                save(campaign,item,rows);config['tasks'].append(item)
                final_rows=rows
            (campaign/(task['id']+'.done.json')).unlink()
            (campaign/(task['id']+'.jsonl.gz')).unlink()
            a.write_json(cp,config);m['config_sha256']=a.sha(cp);a.write_json(campaign/'manifest.json',m)
            args=type('Args',(),dict(output='',expect_config=[str(cp)],campaign=[str(campaign)],smoke=False,allow_legacy_smoke=False,no_figures=True,selection=None,paired_ratios=False,real_audit=None))()
            last=config['tasks'][-1]
            for mode in ['hash','missing','absent-global-config']:
                save(campaign,last,final_rows)
                if mode=='hash':
                    path=campaign/(last['id']+'.jsonl.gz');path.write_bytes(path.read_bytes()+b'late-corruption')
                if mode=='missing':
                    broken=copy.deepcopy(final_rows);del broken[-3];broken[-1]['emitted_rows']-=1
                    save(campaign,last,broken)
                if mode=='absent-global-config':
                    missing=Path(d)/'missing-config.json';a.write_json(missing,{'schema':'roi-campaign-v1','tasks':[task]})
                    args.expect_config.append(str(missing))
                args.output=str(Path(d)/mode)
                with contextlib.redirect_stderr(io.StringIO()):self.assertEqual(a.run(args),2)
                audit=a.read(Path(args.output)/'coverage.json')
                self.assertFalse(audit['complete'])
                self.assertEqual(sum(t['status']=='accepted' for t in audit['campaigns'][0]['tasks']),12 if mode=='absent-global-config' else 11)
                self.assertEqual([p.name for p in Path(args.output).iterdir()],['coverage.json'])

    def test_vector_nonfinite_is_checked_before_compaction(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis-tooling') as d:
            task,m,rows,cp=fixture(d)
            rows[-3]['affected_old_sizes']=[1,float('nan')]
            save(d,task,rows)
            store=a.bounded.Store(Path(d)/'work.sqlite')
            try:
                cs,audit=a.load_campaign(d,cp,store=store)
                self.assertFalse(cs);self.assertFalse(audit['complete'])
            finally:store.close()

if __name__=='__main__':unittest.main()
