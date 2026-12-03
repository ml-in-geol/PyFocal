#!/usr/bin/env python3
"""Six-component Marine IGUANA MT inversion with frozen DC waveform delays.

No lag, selection, weight, depth or Earth-model optimization is performed.
Native isotropic GFs are added to the existing deviatoric basis, then a
Kelvin-coordinate SVD solves weighted GM=d without damping or constraints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from obspy import UTCDateTime, read

from marine_iguana_full_mt_forward import make_full_solver, prefetch_depth
from marine_iguana_strict_forward import CorrectedEngine
from run_marine_iguana_corrected import request_for
from run_marine_iguana_surface_inversion import write_json

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s'
ORDER = ('m_tt', 'm_pp', 'm_rr', 'm_tp', 'm_rt', 'm_rp')
KELVIN = np.sqrt([1., 1., 1., 2., 2., 2.])
MOMENT_SCALE = 1.e15
DEV = np.column_stack((
    np.array([1., -1., 0., 0., 0., 0.]) / np.sqrt(2.),
    np.array([1., 1., -2., 0., 0., 0.]) / np.sqrt(6.),
    np.eye(6)[:, 3], np.eye(6)[:, 4], np.eye(6)[:, 5],
))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matrix_rtp(moment):
    tt, pp, rr, tp, rt, rp = moment
    return np.array([[rr, rt, rp], [rt, tt, tp], [rp, tp, pp]])


def matrix_ned(moment):
    tt, pp, rr, tp, rt, rp = moment
    return np.array([[tt, -tp, rt], [-tp, pp, -rp], [rt, -rp, rr]])


def solution_payload(moment, design, data, engine):
    residual = data - design @ moment
    sse = float(residual @ residual)
    payload = engine._moment_tensor_payload(moment, sse, float(data @ data), len(data))
    return dict(moment_components_nm=dict(zip(ORDER, map(float, moment))),
        **{k: v for k, v in payload.items() if k not in ORDER},
        moment_tensor_rtp_nm=matrix_rtp(moment).tolist(),
        moment_tensor_ned_nm=matrix_ned(moment).tolist(),
        eigenvalues_nm=np.linalg.eigvalsh(matrix_rtp(moment)).tolist(),
        source_type_decomposition=engine._moment_tensor_decomposition(moment, np))


def solve(design, data, deviatoric=False):
    # Kelvin coordinates make the Euclidean coefficient metric equal M:M.
    a = design / KELVIN * MOMENT_SCALE
    if deviatoric:
        q, _, rank, singular = np.linalg.lstsq(a @ DEV, data, rcond=None)
        moment = MOMENT_SCALE * (DEV @ q) / KELVIN
    else:
        q, _, rank, singular = np.linalg.lstsq(a, data, rcond=None)
        moment = MOMENT_SCALE * q / KELVIN
    return moment, int(rank), singular


def assemble(parent, output, selection, label, workers):
    source_dir = parent / 'inversions' / label
    source = json.loads((source_dir / 'grid_search.json').read_text())
    index = json.loads((source_dir / 'window_index.json').read_text())
    depth = float(source['source_depth_km'])
    directory = output / label
    directory.mkdir(parents=True, exist_ok=True)
    prefetch_depth(parent, output, selection, index, depth, workers=workers)
    solver = make_full_solver(output, selection['stations'])
    engine = CorrectedEngine(solver)
    req = request_for(selection, directory, depth, 0., 5.)
    origin = UTCDateTime(selection['event']['origin_utc'])
    engine._prepare_forward_solver(solver, index, req, origin, 'velocity', 0., 10.)
    shifts = {(x['station'], x['window']): float(x['shift_s'])
        for x in source['surface_time_alignment']['best_solution_shifts']}
    used = {(x['station'], x['window']): x for x in source['used_windows']}
    assert set(shifts) == set(used)
    expected = {(s, p) for s, entry in index.items() for p in entry if p != 'meta'}
    assert expected == set(used), 'No station/component may be added or removed'
    records = []
    for station, entry in sorted(index.items()):
        meta = entry['meta']
        gf = solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],
            source_depth_in_m=depth * 1000., origin_time=origin, kind='velocity',
            return_obspy_stream=True, receiver_id=station)
        for phase, filename in entry.items():
            if phase == 'meta':
                continue
            key = (station, phase)
            observed_trace = read(filename)[0]
            shifted = observed_trace.copy()
            shifted.stats.starttime -= shifts[key]
            # Sample full filtered contexts at t-lag. Never shift a cropped G.
            design = engine._forward_design_matrix(solver, gf, phase, shifted,
                origin, meta['azimuth_deg'], (.05, .1), 'velocity', 'pyfocal')
            observed = np.asarray(observed_trace.data, float)
            assert design.shape == (len(observed), 6)
            assert np.isfinite(design).all() and np.isfinite(observed).all()
            records.append(dict(station=station, phase=phase, distance_km=meta['distance_km'],
                azimuth_deg=meta['azimuth_deg'], shift_s=shifts[key], weight=float(used[key]['weight']),
                time_s=float(observed_trace.stats.starttime - origin) + observed_trace.times(),
                design=design, observed=observed, observed_file=str(Path(filename).resolve()),
                observed_sha256=sha(filename)))
    g = np.vstack([r['design'] * r['weight'] for r in records])
    d = np.concatenate([r['observed'] * r['weight'] for r in records])
    assert len(records) == source['waveform_count'] and len(d) == source['sample_count']
    return directory, source, records, g, d, engine, solver


def run_case(parent, output, selection, label, workers):
    start = time.monotonic()
    directory, source, records, g, d, engine, solver = assemble(parent, output, selection, label, workers)
    source_m = np.array([source['best_solution'][k] for k in ORDER])
    dc = solution_payload(source_m, g, d, engine)
    np.testing.assert_allclose(dc['variance_reduction'], source['best_solution']['variance_reduction'], atol=2.e-9, rtol=0.)
    full_m, rank, singular = solve(g, d)
    dev_m, dev_rank, dev_singular = solve(g, d, deviatoric=True)
    if rank != 6 or dev_rank != 5:
        raise RuntimeError(f'Full/deviatoric matrix ranks are {rank}/{dev_rank}, expected6/5')
    full = solution_payload(full_m, g, d, engine)
    dev = solution_payload(dev_m, g, d, engine)
    assert full['variance_reduction'] >= dev['variance_reduction'] - 1.e-10
    assert dev['variance_reduction'] >= dc['variance_reduction'] - 1.e-10
    a = g / KELVIN * MOMENT_SCALE
    _, _, vt = np.linalg.svd(a, full_matrices=False)
    residual = d - g @ full_m
    orthogonality = float(np.linalg.norm(a.T @ residual) / (np.linalg.norm(a) * np.linalg.norm(d)))
    assert orthogonality < 1.e-10
    # Independently column-normalized solve must give the same physical tensor.
    norms = np.linalg.norm(g, axis=0)
    col_q, _, col_rank, col_s = np.linalg.lstsq(g / norms, d, rcond=None)
    column_m = col_q / norms
    column_error = float(np.linalg.norm((column_m - full_m) * KELVIN) / np.linalg.norm(full_m * KELVIN))
    assert col_rank == 6 and column_error < 1.e-8
    truth = MOMENT_SCALE * np.array([.7, -.4, .9, .2, -.3, .15])
    recovered, _, _ = solve(g, g @ truth)
    recovery_error = float(np.linalg.norm((recovered - truth) * KELVIN) / np.linalg.norm(truth * KELVIN))
    assert recovery_error < 1.e-8
    for station in {r['station'] for r in records}:
        energy = sum(float(r['observed'] @ r['observed']) * r['weight']**2 for r in records if r['station'] == station)
        np.testing.assert_allclose(energy, 1., atol=1.e-12)
    fits, arrays = [], {}
    row_station, row_phase, row_time, row_weight = [], [], [], []
    for r in records:
        fit = {k: v for k, v in r.items() if k not in ('design', 'observed', 'time_s')}
        key = r['station'] + '_' + r['phase']
        arrays[key + '_observed'] = r['observed']
        arrays[key + '_time_s'] = r['time_s']
        energy = float(r['observed'] @ r['observed'])
        for name, m in [('source_dc', source_m), ('deviatoric', dev_m), ('full', full_m)]:
            synthetic = r['design'] @ m
            arrays[key + '_' + name] = synthetic
            denom = float(np.linalg.norm(r['observed']) * np.linalg.norm(synthetic))
            fit[name + '_cc'] = float(r['observed'] @ synthetic / denom) if denom else None
            fit[name + '_vr'] = 1. - float((r['observed'] - synthetic) @ (r['observed'] - synthetic)) / energy
        fits.append(fit)
        row_station.extend([r['station']] * len(r['observed']))
        row_phase.extend([r['phase']] * len(r['observed']))
        row_time.extend(r['time_s'])
        row_weight.extend([r['weight']] * len(r['observed']))
    np.savez_compressed(directory / 'fitted_waveforms.npz', **arrays)
    np.savez_compressed(directory / 'linear_system.npz', G_weighted=g, d_weighted=d,
        G_unweighted=np.vstack([r['design'] for r in records]),
        d_unweighted=np.concatenate([r['observed'] for r in records]),
        row_station=np.asarray(row_station), row_phase=np.asarray(row_phase), row_time_s=row_time,
        row_weight=row_weight, component_order=np.asarray(ORDER),
        moment_source_dc_nm=source_m, moment_deviatoric_nm=dev_m, moment_full_nm=full_m)
    write_json(directory / 'channel_fits.json', fits)
    jackknife = []
    row_station = np.asarray(row_station)
    for station in sorted(set(row_station)):
        keep = row_station != station
        m, jrank, js = solve(g[keep], d[keep])
        q, q0 = m * KELVIN, full_m * KELVIN
        angle = float(np.degrees(np.arccos(np.clip(q @ q0 / np.linalg.norm(q) / np.linalg.norm(q0), -1., 1.))))
        jackknife.append(dict(omitted_station=str(station), rank=jrank,
            condition_number_kelvin=float(js[0] / js[-1]), tensor_cosine_angle_to_full_deg=angle,
            solution=solution_payload(m, g[keep], d[keep], engine)))
    write_json(directory / 'station_jackknife.json', jackknife)
    source_dir = parent / 'inversions' / label
    files = [Path(__file__), ROOT / 'scripts/marine_iguana_full_mt_forward.py',
        ROOT / 'scripts/marine_iguana_strict_forward.py', ROOT / 'scripts/marine_iguana_forward.py',
        ROOT / 'src/pyfocal/services/forward.py', ROOT / 'src/pyfocal/services/inversion.py',
        source_dir / 'grid_search.json', source_dir / 'window_index.json']
    summary = dict(source_case=label, depth_km=source['source_depth_km'],
        station_count=source['station_count'], phase_window_count=len(records), sample_count=len(d),
        lag_policy='Frozen saved source DC per-window shifts; no lag optimization or zero-filled cropped edges',
        weight_policy='Exact saved source DC station weights; no renormalization or per-station gains',
        band_hz=[.05, .1], strict_filter_corners_hz=[.05, .055, .095, .1],
        component_order=list(ORDER), solutions=dict(dc=dc, deviatoric=dev, full=full),
        source_dc_sdr={k: source['best_solution'][k] for k in ('strike_deg', 'dip_deg', 'rake_deg')},
        matrix=dict(rank=rank, deviatoric_rank=dev_rank, singular_values_kelvin=singular.tolist(),
            singular_value_units='Weighted response to1e15Nm Kelvin coefficient; only common scale applied',
            condition_number_kelvin=float(singular[0] / singular[-1]),
            column_scaled_condition_number=float(col_s[0] / col_s[-1]),
            weakest_kelvin_tensor_components=dict(zip(ORDER, (vt[-1] / KELVIN).tolist())),
            no_damping=True, algorithm='numpy.linalg.lstsq SVD, rcond=None; six independent components'),
        validation=dict(source_dc_vr_error=dc['variance_reduction'] - source['best_solution']['variance_reduction'],
            residual_normal_equation_relative_error=orthogonality, column_scaled_solution_relative_error=column_error,
            known_full_tensor_recovery_relative_error=recovery_error,
            monotonic_vr_full_ge_dev_ge_dc=True, fixed_weights_station_energy_one=True),
        source_hashes={str(p.resolve()): sha(p) for p in files},
        forward_model_provenance=solver.provenance(), gf_audit=solver.gf_audit,
        elapsed_seconds=time.monotonic() - start,
        interpretation='Conditional on DC-derived frozen shifts, selected windows, source depth, response/orientation and path-averaged Earth models. Source-type fractions are algebraic, not waveform-energy fractions. No iid confidence intervals are claimed.')
    write_json(directory / 'summary.json', summary)
    print(f"DONE {label}: DC{100*dc['variance_reduction']:.3f}% DEV{100*dev['variance_reduction']:.3f}% FULL{100*full['variance_reduction']:.3f}% rank{rank} cond{singular[0]/singular[-1]:.3g}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cases', default='joint_10s,depth_10km')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    parent = args.parent.resolve()
    output = (args.output or parent / 'fixed_lag_full_mt').resolve()
    output.mkdir(parents=True, exist_ok=True)
    selection = json.loads((parent / 'selection.json').read_text())
    cases = {label: run_case(parent, output, selection, label, args.workers) for label in args.cases.split(',')}
    write_json(output / 'summary.json', dict(primary_case='joint_10s' if 'joint_10s' in cases else next(iter(cases)),
        event=selection['event'], cases=cases,
        command='OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts .condaenv/bin/python scripts/run_marine_iguana_fixed_mt.py --workers 3'))


if __name__ == '__main__':
    main()
