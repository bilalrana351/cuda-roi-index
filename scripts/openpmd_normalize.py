#!/usr/bin/env python3
"""Strict WarpX ED-PIC -> portable NPZ adapter. No energy/subsampling filters.
Requires openpmd-api==0.17.1, numpy==2.2.6; HDF5 cross-check uses h5py==3.13.0.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import openpmd_api as io

ME = 9.1093837139e-31
C = 299792458.0
EV = 1.602176634e-19
DIMS = {'position': [1,0,0,0,0,0,0], 'positionOffset': [1,0,0,0,0,0,0],
        'momentum': [1,1,-1,0,0,0,0], 'weighting': [0]*7,
        'mass': [0,1,0,0,0,0,0], 'charge': [0,0,1,1,0,0,0]}
POLICY = {'position': (0,0), 'positionOffset': (0,0), 'momentum': (0,1),
          'weighting': (1,1), 'mass': (0,1), 'charge': (0,1)}

def file_sha256(path):
    with open(path,'rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def to_si(values, unit):
    unit = float(unit)
    require(np.isfinite(unit) and unit > 0, 'unitSI must be positive finite')
    result = np.asarray(values, dtype=np.float64) * unit
    require(np.all(np.isfinite(result)), 'nonfinite physical data')
    return result

def positions(pos, pos_units, offset, offset_units):
    result = np.column_stack([to_si(pos[a], pos_units[a]) +
                              to_si(offset[a], offset_units[a]) for a in range(3)])
    require(np.all(np.isfinite(result)), 'nonfinite positions after offset')
    return result

def energy_j(p):
    q = np.hypot(np.hypot(p[:,0], p[:,1]), p[:,2]) / (ME*C)
    require(np.all(np.isfinite(q)), 'momentum outside supported energy range')
    energy = (q*ME*C*C) * (q/(np.hypot(1,q)+1))
    require(np.all(np.isfinite(energy)), 'nonfinite kinetic energy')
    return energy

def read_record(series, species, name):
    rec = species[name]
    require(list(rec.unit_dimension) == DIMS[name], f'{name}: unexpected unitDimension')
    attrs = {key: float(rec.get_attribute(key)) for key in ('macroWeighted','weightingPower')}
    require((attrs['macroWeighted'], attrs['weightingPower']) == POLICY[name],
            f'{name}: unsupported weighting semantics {attrs}')
    time_offset = float(rec.get_attribute('timeOffset')) if 'timeOffset' in rec.attributes else 0.0
    require(np.isfinite(time_offset) and time_offset == 0, f'{name}: staggered record time not supported')
    meta = {'unitDimension': list(rec.unit_dimension), **attrs, 'timeOffset': time_offset, 'components': {}}
    arrays, units = {}, {}
    for name_c, comp in rec.items():
        arrays[name_c] = comp.load_chunk()
        units[name_c] = float(comp.unit_SI)
        meta['components'][name_c] = {'unitSI': units[name_c], 'constant': bool(comp.constant), 'shape': list(comp.shape)}
    series.flush()  # includes expansion of constant record components
    return arrays, units, meta

def hdf5_check(path, iteration, selected, xyz, momentum, weighting=None):
    """Independent backend check: direct HDF5 records, including constants."""
    import h5py
    with h5py.File(path, 'r') as f:
        g = f[f'data/{iteration}/particles/{selected}']
        def read(name, axis):
            comp = g[name][axis]
            raw = np.full(tuple(comp.attrs['shape']), comp.attrs['value']) if isinstance(comp, h5py.Group) else comp[...]
            return raw.astype(np.float64) * float(comp.attrs['unitSI'])
        direct = np.column_stack([read('position', a)+read('positionOffset', a) for a in 'xyz'])
        direct_p = np.column_stack([read('momentum', a) for a in 'xyz'])
        require(np.array_equal(xyz, direct), 'HDF5/openPMD physical positions differ')
        require(np.array_equal(momentum, direct_p), 'HDF5/openPMD physical momenta differ')
        if weighting is not None:
            comp=g['weighting']
            raw=np.full(tuple(comp.attrs['shape']),comp.attrs['value']) if isinstance(comp,h5py.Group) else comp[...]
            require(np.array_equal(weighting,raw.astype(np.float64)*float(comp.attrs['unitSI'])), 'HDF5/openPMD weighting differs')
        return len(direct)

def normalize(pattern, out, selected):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    series = io.Series(str(pattern), io.Access.read_only)
    manifest = {'schema': 'roi-particle-npz-v1', 'species': selected, 'reader_version': io.__version__,
                'frame': 'fixed lab Cartesian xyz; no recentering',
                'counts': 'unweighted selected macroparticle records; no filtering',
                'constants': {'electron_mass_kg': ME, 'c_m_s': C}, 'snapshots': []}
    for index, it in series.iterations.items():
        require(selected in it.particles, f'missing species {selected}')
        sp = it.particles[selected]
        records = {n: read_record(series, sp, n) for n in DIMS}
        p, pu, _ = records['position']
        o, ou, _ = records['positionOffset']
        require(set(p) == set('xyz') and set(o) == set('xyz'), '3D xyz required')
        xyz = positions([p[a] for a in 'xyz'], [pu[a] for a in 'xyz'],
                        [o[a] for a in 'xyz'], [ou[a] for a in 'xyz'])
        mom, mu, _ = records['momentum']
        momentum = np.column_stack([to_si(mom[a], mu[a]) for a in 'xyz'])
        scalar = io.Record_Component.SCALAR
        def scalar_si(name):
            ar, un, _ = records[name]
            return to_si(ar[scalar], un[scalar])
        weight, mass, charge = [scalar_si(n) for n in ('weighting','mass','charge')]
        n = len(xyz)
        require(momentum.shape == (n,3) and all(v.shape == (n,) for v in (weight,mass,charge)), 'record extent mismatch')
        require(np.all(weight >= 0), 'negative weighting')
        # Explicit electron attestation from exported physical mass/charge, not name.
        require(np.all(np.abs(mass/ME-1) < 1e-6), 'not electron mass')
        require(np.all(np.abs(charge/(-EV)-1) < 1e-10), 'not electron charge')
        mesh = it.meshes['rho']
        require(str(mesh.geometry) == 'Geometry.cartesian' or str(mesh.geometry) == 'cartesian', 'only Cartesian meshes supported')
        mesh_time_offset=float(mesh.get_attribute('timeOffset')) if 'timeOffset' in mesh.attributes else 0.0
        require(np.isfinite(mesh_time_offset) and mesh_time_offset == 0, 'staggered mesh time unsupported')
        axes = list(mesh.axis_labels)
        require(set(axes) == set('xyz'), 'unexpected mesh axes')
        require(list(mesh[scalar].position) == [0.5]*3, 'domain inference requires cell-centered rho')
        ms = float(mesh.grid_unit_SI)
        bounds = np.array([[mesh.grid_global_offset[axes.index(a)]*ms,
                            (mesh.grid_global_offset[axes.index(a)] + mesh.grid_spacing[axes.index(a)]*mesh[scalar].shape[axes.index(a)])*ms] for a in 'xyz'])
        require(np.all(np.isfinite(bounds)) and np.all(bounds[:,1] > bounds[:,0]), 'invalid domain')
        require(np.all(xyz >= bounds[:,0]) and np.all(xyz < bounds[:,1]), 'particles outside snapshot domain')
        time = float(it.time)*float(it.time_unit_SI)
        require(np.isfinite(time), 'nonfinite time')
        filename = out/f'particles_{index:06d}.npz'
        np.savez_compressed(filename, position_m=xyz.astype('<f8'), momentum_kg_m_s=momentum.astype('<f8'),
                            weighting=weight.astype('<f8'), time_s=np.array(time,dtype='<f8'), iteration=np.array(index,dtype='<u8'))
        source = str(pattern).replace('%T',str(index).zfill(6))
        # File naming may use a different padding; resolve by reading iteration below if needed.
        if not Path(source).is_file():
            candidates = list(Path(pattern).parent.glob('*.h5'))
            import h5py
            for candidate in candidates:
                with h5py.File(candidate,'r') as handle:
                    if str(index) in handle['data']:
                        source = str(candidate)
                        break
            require(Path(source).is_file(), 'cannot resolve source file')
        direct_count = hdf5_check(source, index, selected, xyz, momentum, weight)
        kinetic = energy_j(momentum)
        item = {'iteration': int(index), 'time_s': time, 'time_unit_SI': float(it.time_unit_SI),
                'count': n, 'available_species': list(it.particles),
                'mesh_axis_labels': axes, 'mesh_shape': list(mesh[scalar].shape),
                'mesh_relative_cell_position': list(mesh[scalar].position), 'mesh_spacing_m': [float(mesh.grid_spacing[axes.index(a)])*ms for a in 'xyz'],
                'independent_hdf5_count': direct_count, 'domain_m': bounds.tolist(),
                'position_min_m': xyz.min(axis=0).tolist() if n else None, 'position_max_m': xyz.max(axis=0).tolist() if n else None,
                'energy_eV_quantiles_0_50_90_99_100': (np.quantile(kinetic,[0,.5,.9,.99,1])/EV).tolist() if n else [],
                'weighting_min_max': [float(weight.min()),float(weight.max())] if n else [],
                'electron_mass_kg_min_max': [float(mass.min()),float(mass.max())] if n else [],
                'electron_charge_C_min_max': [float(charge.min()),float(charge.max())] if n else [],
                'records': {k:v[2] for k,v in records.items()},
                'source': source, 'source_bytes': Path(source).stat().st_size,
                'source_sha256': file_sha256(source),
                'normalized_file': filename.name, 'normalized_bytes': filename.stat().st_size,
                'normalized_sha256': file_sha256(filename)}
        manifest['snapshots'].append(item)
        it.close()
    series.close()
    snapshots = manifest['snapshots']
    require(len(snapshots) >= 2, 'multiple snapshots required')
    require(all(a['time_s'] < b['time_s'] for a,b in zip(snapshots,snapshots[1:])), 'times not increasing')
    domains = np.array([s['domain_m'] for s in snapshots])
    lower, upper = domains[:,:,0].min(axis=0), domains[:,:,1].max(axis=0)
    shifts = domains[:,:,0] - domains[0,:,0]
    times = np.array([s['time_s'] for s in snapshots])
    require(np.all(shifts[:,:2] == 0), 'unexpected transverse domain motion')
    require(np.all(np.diff(shifts[:,2]) >= 0), 'nonmonotonic moving window')
    residual = shifts[:,2] - C*(times-times[0])
    require(np.all(np.abs(residual) <= snapshots[0]['mesh_spacing_m'][2]*1.001), 'domain motion inconsistent with c within one z cell')
    manifest['moving_window_audit'] = {'configured_direction': 'z', 'configured_velocity_m_s': C,
        'observed_domain_shift_m': shifts.tolist(), 'shift_minus_c_elapsed_time_m': residual.tolist(),
        'tolerance': 'one simulation z cell; integer-cell window motion'}
    manifest['fixed_lab_lattice'] = {'shape': [32]*3, 'lower_m':lower.tolist(), 'upper_m':upper.tolist(),
        'boundary': 'half-open; reject outside/upper; x-fast ID x+nx*(y+ny*z)',
        'purpose': 'development only, independent of simulation mesh'}
    for s in snapshots:
        with np.load(out/s['normalized_file'], allow_pickle=False) as ar:
            xyz = ar['position_m']
            require(np.all(xyz >= lower) and np.all(xyz < upper), 'outside fixed lab lattice')
            cell = np.floor((xyz-lower)/(upper-lower)*32).astype(np.int64)
            require(np.all((cell >= 0)&(cell < 32)), 'invalid cell')
            ids = cell[:,0]+32*(cell[:,1]+32*cell[:,2])
            counts = np.bincount(ids,minlength=32**3)
            s['development_lattice_occupied_blocks'] = int(np.count_nonzero(counts))
            s['development_nonempty_block_count_quantiles_0_50_100'] = np.quantile(counts[counts>0],[0,.5,1]).tolist() if len(xyz) else []
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('series', help='WarpX HDF5 series pattern, e.g. openpmd_%T.h5')
    parser.add_argument('output')
    parser.add_argument('--species', required=True)
    args = parser.parse_args()
    result = normalize(args.series,args.output,args.species)
    print(json.dumps({'snapshots':len(result['snapshots']), 'counts':[s['count'] for s in result['snapshots']]}))
