"""Fail-closed orchestration regression tests with tiny portable inputs."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('campaign', ROOT/'scripts/benchmark_campaign.py')
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
BINARY = Path(sys.argv.pop()).resolve() if len(sys.argv)>1 and not sys.argv[-1].startswith('-') else None

class Contracts(unittest.TestCase):
    def test_duplicate_before_work(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=root/'config.json';out=root/'never-created'
            config.write_text(json.dumps({'tasks':[{'id':'same'},{'id':'same'}]}))
            args=type('Args',(),{'config':str(config),'output':str(out)})()
            with self.assertRaisesRegex(ValueError,'duplicate'): c.run(args)
            self.assertFalse(out.exists())

    def test_subset_identity_and_no_replay(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=root/'config.json';out=root/'out'
            tasks=[{'id':x,'command':'sequence','args':[]} for x in ['first','second']]
            config.write_text(json.dumps({'tasks':tasks}))
            args=type('Args',(),dict(config=str(config),output=str(out),binary='/bin/true',series=None,exclusive=True,wall_seconds=30,max_output_mb=1,only_task=['first']))()
            calls=[]
            def fake_run(command, **kwargs):
                calls.append(command[command.index('--id')+1])
                kwargs['stdout'].write('{}\n')
                return type('Result',(),{'returncode':0})()
            with patch.object(c, 'metadata', return_value={}), patch.object(c, 'validate_rows', return_value=(1,1)), patch.object(c.subprocess,'run',side_effect=fake_run):
                c.run(args);identity=json.loads((out/'manifest.json').read_text())
                first=(out/'first.done.json').read_bytes()
                args.only_task=['second'];c.run(args)
                args.only_task=None;c.run(args)
            self.assertEqual(calls,['first','second'])
            self.assertEqual(first,(out/'first.done.json').read_bytes())
            self.assertEqual(identity,json.loads((out/'manifest.json').read_text()))
            self.assertEqual(json.loads((out/'config.snapshot.json').read_text())['tasks'],tasks)
            self.assertEqual({p.stem for p in out.glob('*.done.json')},{'first.done','second.done'})

    def test_selection_validation_before_work(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=root/'config.json';out=root/'never-created'
            config.write_text(json.dumps({'tasks':[{'id':'first'}]}))
            for selection, message in [(['unknown'],'unknown'),(['first,first'],'duplicate'),(['first','first'],'duplicate'),([''],'unknown')]:
                args=type('Args',(),dict(config=str(config),output=str(out),only_task=selection))()
                with self.assertRaisesRegex(ValueError,message):c.run(args)
                self.assertFalse(out.exists())
        config={'tasks':[{'id':'calibrate','command':'calibrate','args':['--threshold-file','{output}/threshold.txt']},{'id':'adaptive','command':'sequence','args':['--threshold-file','{output}/threshold.txt']}]}
        self.assertEqual(c.selected_tasks(config,['adaptive']),{'calibrate','adaptive'})

    def test_complete_and_corrupt_rows(self):
        if not BINARY: self.skipTest('binary argument required')
        for command, extra in [('sequence',['--frames','3']),('queries',['--case','hole','--repeats','5']),('temporal',['--frames','3']),('particles',['--particles','100'])]:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as d:
                task={'id':'test','command':command,'args':['--grid','8','--variant','cpu','--repeats','1',*extra]}
                p=subprocess.run([str(BINARY),command,*task['args'],'--id','test'],text=True,capture_output=True,check=True)
                path=Path(d)/'rows';path.write_text(p.stdout);c.validate_rows(path,task)
                rows=[json.loads(x) for x in p.stdout.splitlines()]
                variants=[rows[:-2]+rows[-1:], rows[:-1], rows[1:], copy.deepcopy(rows), copy.deepcopy(rows)]
                variants[-2][0]['caller_ms']=float('nan');variants[-1][0]['caller_ms']=1e999
                for broken in variants:
                    path.write_text('\n'.join(json.dumps(x) for x in broken)+'\n')
                    with self.assertRaises(ValueError): c.validate_rows(path,task)
                # Even a forged updated completion count cannot hide missing frame/results.
                broken=copy.deepcopy(rows);del broken[0];broken[-1]['emitted_rows']-=1
                path.write_text('\n'.join(json.dumps(x) for x in broken)+'\n')
                with self.assertRaises(ValueError):c.validate_rows(path,task)

    def test_counts_and_series_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'f.counts';series=root/'series.txt'
            raw=b'ROICNT01'+struct.pack('<Q',1)+struct.pack('<QQ',10,8);path.write_bytes(raw)
            def contract(iteration=1):
                series.write_text('ROI_SUMMARY_SERIES 1\n1 1 1\n0 0 0\n1 1 1\n0 .5 1\n'+f'{iteration} {iteration} {c.sha(path)} {"a"*64} "f.counts"\n')
            contract();self.assertEqual(len(c.verify_series(series)),1)
            path.write_bytes(raw[:-1]+b'\x01')
            with self.assertRaises(ValueError):c.verify_series(series)
            path.unlink()
            with self.assertRaises(OSError):c.verify_series(series)
            path.write_bytes(raw);contract();old=c.sha(series);contract(2);self.assertNotEqual(old,c.sha(series))
            # Actual resume guard, with a changed valid series and unchanged binary/config/source.
            config=root/'config.json';config.write_text('{"tasks":[]}')
            binary=BINARY or Path('/bin/true')
            args=type('Args',(),dict(config=str(config),output=str(root/'out'),binary=str(binary),series=str(series),exclusive=False))()
            c.run(args);contract(3)
            with self.assertRaisesRegex(ValueError,'resume identity changed'):c.run(args)

if __name__=='__main__':unittest.main()
