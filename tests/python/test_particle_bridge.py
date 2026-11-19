"""Independent transport check: NPZ -> Python writer -> C++ reader -> all bytes."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('bridge',root/'scripts/openpmd_bridge.py')
bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
class BridgeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ROI_PARTICLE_IO_TEST_EXE'),'C++ readback executable required')
    def test_npz_cpp_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);source=tmp/'particles_000042.npz';binary=tmp/'particles.bin';readback=tmp/'readback.bin'
            xyz=np.array([[1e-7,-2e-7,0.],[-3e-7,4e-7,5e-7]],dtype='<f8')
            momentum=np.array([[1e-22,-2e-22,0.],[0.,1e-24,-9e-23]],dtype='<f8');weights=np.array([123.,456.],dtype='<f8')
            np.savez_compressed(source,position_m=xyz,momentum_kg_m_s=momentum,weighting=weights,iteration=np.array(42,dtype='<u8'),time_s=np.array(1e-12,dtype='<f8'))
            item={'count':2,'iteration':42,'time_s':1e-12}
            manifest={'schema':'roi-particle-npz-v1','species':'electrons','fixed_lab_lattice':{'lower_m':[-1e-6]*3,'upper_m':[1e-6]*3}}
            bridge.export(source,binary,manifest,item,[128]*3)
            subprocess.run([os.environ['ROI_PARTICLE_IO_TEST_EXE'],str(binary),str(readback)],check=True,timeout=20)
            expected=np.column_stack([xyz,momentum,weights]).astype('<f8').tobytes()
            self.assertEqual(expected,readback.read_bytes())
