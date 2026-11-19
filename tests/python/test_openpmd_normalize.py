"""Independent known-value fixtures; run with the pinned reader environment."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import openpmd_api as io

spec = importlib.util.spec_from_file_location('adapter', Path(__file__).resolve().parents[2]/'scripts/openpmd_normalize.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

class AdapterTests(unittest.TestCase):
    def test_micrometre_positions_with_distinct_units_and_offsets(self):
        p = [[1,2],[-3,-2],[0,1]]
        offsets = [[2,2],[1,1],[-4,-4]]
        result = adapter.positions(p,[1e-6]*3,offsets,[1e-7,2e-6,1e-6])
        expected = np.array([[1.2,-1,-4],[2.2,0,-3]])*1e-6
        np.testing.assert_allclose(result,expected,rtol=0,atol=1e-21)
        # Micrometre tolerances, never an integer-scale absolute tolerance.
        self.assertLess(np.max(np.abs(result-expected)),1e-20)

    def test_constant_components_and_unit_conversion_through_actual_api(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d)/'fixture.h5')
            series = io.Series(path,io.Access.create)
            sp = series.iterations[0].particles['electrons']
            dims = {io.Unit_Dimension.L: 1}
            for name in ('position','positionOffset'):
                rec = sp[name]
                rec.set_unit_dimension(dims)
                rec.set_attribute('macroWeighted',np.uint32(0))
                rec.set_attribute('weightingPower',0.0)
                for axis in 'xyz':
                    comp = rec[axis]
                    comp.reset_dataset(io.Dataset(np.dtype('float64'),[2]))
                    comp.set_unit_SI(1e-6 if name == 'position' else 1e-7)
                    if name == 'positionOffset':
                        comp.make_constant(2.0)
                    else:
                        comp.store_chunk(np.array([1.0,3.0]))
            rec = sp['momentum']
            rec.set_unit_dimension({io.Unit_Dimension.L:1, io.Unit_Dimension.M:1, io.Unit_Dimension.T:-1})
            rec.set_attribute('macroWeighted',np.uint32(0))
            rec.set_attribute('weightingPower',1.0)
            for a in 'xyz':
                comp = rec[a]
                comp.reset_dataset(io.Dataset(np.dtype('float64'),[2]))
                comp.set_unit_SI(1e-22)
                comp.store_chunk(np.array([2.0,4.0]))
            series.close()
            series = io.Series(path,io.Access.read_only)
            sp = series.iterations[0].particles['electrons']
            p,pu,_ = adapter.read_record(series,sp,'position')
            o,ou,meta = adapter.read_record(series,sp,'positionOffset')
            xyz = adapter.positions([p[a] for a in 'xyz'],[pu[a] for a in 'xyz'],[o[a] for a in 'xyz'],[ou[a] for a in 'xyz'])
            np.testing.assert_allclose(xyz,np.array([[1.2]*3,[3.2]*3])*1e-6,rtol=0,atol=1e-21)
            self.assertTrue(all(v['constant'] for v in meta['components'].values()))
            mom, mu, _ = adapter.read_record(series,sp,'momentum')
            momentum = np.column_stack([adapter.to_si(mom[a],mu[a]) for a in 'xyz'])
            expected_momentum = np.array([[2.0]*3,[4.0]*3])*1e-22
            np.testing.assert_array_equal(momentum,expected_momentum)
            self.assertEqual(adapter.hdf5_check(path,0,'electrons',xyz,momentum),2)
            series.close()

    def test_rejects_macroweighted_momentum_and_wrong_dimensions(self):
        cases = [('momentum', {io.Unit_Dimension.L:1, io.Unit_Dimension.M:1, io.Unit_Dimension.T:-1}, 1, 1.0),
                 ('position', {io.Unit_Dimension.M:1}, 0, 0.0)]
        for name, dims, weighted, power in cases:
            with self.subTest(record=name), tempfile.TemporaryDirectory() as d:
                path = str(Path(d)/'bad.h5')
                series = io.Series(path,io.Access.create)
                rec = series.iterations[0].particles['electrons'][name]
                rec.set_unit_dimension(dims)
                rec.set_attribute('macroWeighted',np.uint32(weighted))
                rec.set_attribute('weightingPower',power)
                rec['x'].reset_dataset(io.Dataset(np.dtype('float64'),[1]))
                rec['x'].make_constant(0.0)
                series.close()
                series = io.Series(path,io.Access.read_only)
                with self.assertRaises(ValueError):
                    adapter.read_record(series,series.iterations[0].particles['electrons'],name)
                series.close()

    def test_complete_series_mesh_time_and_direct_hdf5_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory); pattern=str(directory/'source_%T.h5')
            series=io.Series(pattern,io.Access.create)
            for step in (0,1):
                it=series.iterations[step];it.set_time(step*1e-6/adapter.C);it.set_time_unit_SI(1.)
                sp=it.particles['electrons']
                for name in adapter.DIMS:
                    rec=sp[name]
                    rec.set_unit_dimension({key:val for key,val in zip([io.Unit_Dimension.L,io.Unit_Dimension.M,io.Unit_Dimension.T,io.Unit_Dimension.I],adapter.DIMS[name]) if val})
                    rec.set_attribute('macroWeighted',np.uint32(adapter.POLICY[name][0]))
                    rec.set_attribute('weightingPower',float(adapter.POLICY[name][1]))
                    if name in ('position','positionOffset','momentum'):
                        for a in 'xyz':
                            comp=rec[a];comp.reset_dataset(io.Dataset(np.dtype('float64'),[2]))
                            comp.set_unit_SI(1e-6 if name=='position' else 1.)
                            values=np.array([-.5,.5]) if name=='position' and a!='z' else np.array([.5,.5]) if name=='position' else np.array([0.,0.])
                            comp.store_chunk(values)
                    else:
                        comp=rec[io.Record_Component.SCALAR];comp.reset_dataset(io.Dataset(np.dtype('float64'),[2]));comp.set_unit_SI(1.)
                        if name=='weighting':comp.store_chunk(np.array([4.,8.]))
                        else:comp.make_constant(adapter.ME if name=='mass' else -adapter.EV)
                mesh=it.meshes['rho'];mesh.set_geometry(io.Geometry.cartesian);mesh.set_axis_labels(['z','y','x'])
                mesh.set_attribute('gridSpacing',np.array([1e-6]*3,dtype='f8'));mesh.set_grid_global_offset([(-1+step)*1e-6,-1e-6,-1e-6]);mesh.set_grid_unit_SI(1.)
                comp=mesh[io.Record_Component.SCALAR];comp.reset_dataset(io.Dataset(np.dtype('float64'),[2,2,2]));comp.position=[.5]*3;comp.store_chunk(np.zeros((2,2,2)))
            series.close()
            manifest=adapter.normalize(pattern,directory/'normalized','electrons')
            self.assertEqual([v['independent_hdf5_count'] for v in manifest['snapshots']],[2,2])
            self.assertEqual(manifest['fixed_lab_lattice']['upper_m'],[1e-6,1e-6,2e-6])
            with np.load(directory/'normalized/particles_000001.npz',allow_pickle=False) as ar:
                np.testing.assert_array_equal(ar['weighting'],[4.,8.])

    def test_momentum_energy_and_finite_rejection(self):
        # |p|/(mc)=sqrt(3) => gamma=2 => E=mc^2.
        p = np.array([[np.sqrt(3)*adapter.ME*adapter.C,0,0],[0,0,0]])
        np.testing.assert_allclose(adapter.energy_j(p),[adapter.ME*adapter.C**2,0],rtol=3e-16,atol=0)
        np.testing.assert_array_equal(adapter.to_si([1,2],1e-22),[1e-22,2e-22])
        for unit in (0,-1,np.inf,np.nan):
            with self.assertRaises(ValueError): adapter.to_si([1],unit)
        with self.assertRaises(ValueError): adapter.to_si([np.inf],1)

if __name__ == '__main__':
    unittest.main()
