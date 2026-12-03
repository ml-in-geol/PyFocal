#!/usr/bin/env python3
"""Repeat Standard's frozen-data weight/site/spatial/sector tests with EUS GFs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from obspy import read

import run_illinois_eus_dgr as batch
import run_bellmont_model_control as control
import run_bellmont_polarity_validation as validation
from report_bellmont_polarity_validation import metrics
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.polarity import PolarityObservation, _candidate_arrays
from run_bellmont_mtuq_comparison import kagan_angle
from stage_illinois_candidates import ROOT, write_json

SOURCE = ROOT/'pyfocal_runs/validation/standard2023_polarity_validation_20261020'
EVENT = 'us6000lnhy'
SCHEMES = ('site', 'spatial20', 'sector90')


def request(output, depth, directory, mode):
    req = batch.make_request(output, EVENT, depth, directory, 'waveforms')
    if mode == 'joint':
        req = replace(req, extra_options=dict(req.extra_options,
            polarity_observations_path=str(SOURCE/'control/inputs/polarities'/f'depth_{depth:02d}km.json'),
            polarity_objective_mode='weighted', polarity_objective_weight='.5'))
    return req


def prepare(output):
    source = SOURCE/'control'
    old = json.loads((source/'manifest.json').read_text())
    index = json.loads((source/'inputs/window_index.json').read_text())
    paths = [source/'manifest.json', source/'inputs/window_index.json', SOURCE/'holdouts/manifest.json']
    paths.extend((source/'inputs/polarities').glob('*.json'))
    paths.extend(Path(e[p]) for e in index.values() for p in control.shared.PHASES if p in e)
    manifest = dict(source=str(SOURCE), source_sha256={str(p): control.sha256(p) for p in paths},
        masks=old['masks'], groups=json.loads((SOURCE/'holdouts/manifest.json').read_text())['groups'],
        script_sha256=control.sha256(__file__), weights=list(validation.WEIGHTS),
        geometry='Identical original fixed-CUS takeoff geometry in all three models. No signs repicked.',
        limitations=['Waveform mask selection predates holdouts and is not nested.',
            '19 first motions include six Raspberry Shake sites; spatial dependencies remain.',
            'Four azimuth blocks only; bootstrap intervals descriptive, not definitive uncertainty.'])
    path = output/'standard_validation/manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Validation inputs or script changed; use a new directory.')
    write_json(path, manifest)
    return manifest


def station_terms(output, depth, full):
    engine = InversionEngine()
    req = request(output, depth, output/'standard_validation'/f'depth_{depth:02d}km', 'waveforms')
    solver = control.solver_for(req)
    origin = engine._event_origin_utc(req)
    lower, upper = engine._inversion_distance_limits(req)
    engine._prepare_forward_solver(solver, full, req, origin, 'velocity', lower, upper)
    points = validation.grid(engine)
    coefficients = engine._double_couple_coefficients(*points.T).T
    per_station = {}
    for station, entry in sorted(full.items()):
        meta = entry['meta']
        greens = solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],
            source_depth_in_m=depth*1000., origin_time=origin, kind='velocity',
            return_obspy_stream=True, receiver_id=station)
        records = []
        for phase in control.shared.PHASES:
            if phase not in entry:
                continue
            trace = read(entry[phase])[0]
            design = engine._forward_design_matrix(solver, greens, phase, trace, origin, meta['azimuth_deg'],
                engine._band_for_window(req, phase), 'velocity', engine._regional_processing_style(req))
            design, obs, delta = engine._resample_grid_fit_data(design, engine._trace_array(trace, np), trace.stats.delta, 2., np)
            if not np.isfinite(design).all() or not np.isfinite(obs).all():
                raise RuntimeError('Nonfinite fit arrays.')
            records.append(dict(phase=phase, design=design, observed=obs, delta_s=delta))
        engine._apply_trace_weights(station, records, meta, req, np)
        n, d, e = np.zeros(len(points)), np.zeros(len(points)), 0.
        for record in records:
            rn, rd, re = validation.channel_terms(engine, coefficients, record['design'], record['observed'], record['delta_s'])
            n += rn; d += rd; e += re
        per_station[station] = n, d, e
    return points, per_station


def run_depth(arguments):
    output, depth = arguments
    started = time.monotonic()
    destination = output/'standard_validation/depths'/f'depth_{depth:02d}km.json'
    if destination.exists():
        return
    manifest = json.loads((output/'standard_validation/manifest.json').read_text())
    full = json.loads((SOURCE/'control/inputs/window_index.json').read_text())
    engine = InversionEngine()
    native = {}
    for mask in ('union', 'screened'):
        index = control.shared.filtered_index(full, set(map(tuple, manifest['masks'][mask])))
        for mode in batch.MODES:
            directory = output/'standard_validation/control'/mask/mode/f'depth_{depth:02d}km'
            req = request(output, depth, directory, mode)
            path = directory/'grid_result.json'
            if path.exists():
                result = json.loads(path.read_text())
            else:
                directory.mkdir(parents=True, exist_ok=True)
                result = engine._run_instaseis_grid_search(req, directory, database=control.solver_for(req), window_index=index)
                write_json(path, result)
            control.assert_matched(result, index, control.weights_for(index))
            native[mask, mode] = result
    points, terms = station_terms(output, depth, full)
    observations = [PolarityObservation(**r) for r in json.loads((SOURCE/'control/inputs/polarities'/f'depth_{depth:02d}km.json').read_text())]
    amplitudes, _ = _candidate_arrays(points, observations, np)
    signs = np.sign(amplitudes).astype(np.int8); signs[np.abs(amplitudes) <= 1.e-6] = 0
    measured = np.asarray([r.sign for r in observations]); q = np.asarray([abs(r.effective_score) for r in observations])
    costs = .5*(1.-signs*measured)*q
    tn = sum(v[0] for v in terms.values()); td = sum(v[1] for v in terms.values()); te = sum(v[2] for v in terms.values())
    rows = []
    groups = [dict(id='all', members=[])] + [g for g in manifest['groups'] if g['polarity_stations']]
    for group in groups:
        held = [terms[s] for s in group['members'] if s in terms]
        hn = sum((v[0] for v in held), np.zeros(len(points))); hd = sum((v[1] for v in held), np.zeros(len(points)))
        he = sum(v[2] for v in held)
        test = np.asarray([i for i, r in enumerate(observations) if r.station in group['members']], dtype=int)
        mismatch = (costs.sum(axis=1)-costs[:, test].sum(axis=1))/(q.sum()-q[test].sum())
        for weight in validation.WEIGHTS:
            best, moment, vr, objective = validation.winner(tn-hn, td-hd, te-he, mismatch, weight)
            rows.append(dict(model='eus_dgr_paths', fold=group['id'], weight=weight, depth_km=depth,
                sdr=points[best].tolist(), scalar_moment_nm=moment, waveform_vr=vr, objective=objective,
                polarity_misfit=float(mismatch[best]), training_waveform_energy=te-he,
                training_polarity_count=len(observations)-len(test),
                predictions=[dict(station=observations[i].station, observed=int(measured[i]), predicted=int(signs[best, i]),
                    confidence=float(q[i]), amplitude=float(amplitudes[best, i])) for i in test],
                heldout_waveform_vr=float(1.-(he-2*moment*hn[best]+moment**2*hd[best])/he) if he else None))
    checks = []
    for mode, weight in [('waveforms', 0.), ('joint', .5)]:
        actual = next(r for r in rows if r['fold'] == 'all' and r['weight'] == weight)
        expected = native['union', mode]['best_solution']
        np.testing.assert_allclose(actual['waveform_vr'], expected['variance_reduction'], atol=2.e-10, rtol=0.)
        np.testing.assert_allclose(actual['objective'], expected.get('joint_misfit', 1.-expected['variance_reduction']), atol=2.e-10, rtol=0.)
        angle = kagan_angle(actual['sdr'], [expected[f'{k}_deg'] for k in ('strike','dip','rake')], engine)
        if angle > .001:
            raise RuntimeError('Fast/native mechanism mismatch.')
        checks.append(dict(mode=mode, kagan_deg=angle))
    write_json(destination, dict(depth_km=depth, rows=rows, native_checks=checks, seconds=time.monotonic()-started))
    print(f'Standard EUS {depth:02d} km: native searches, weight sweep, 38 holdouts verified ({time.monotonic()-started:.1f}s)', flush=True)


def finish(output):
    destination = output/'standard_validation'
    manifest = json.loads((destination/'manifest.json').read_text())
    best = {}
    for path in sorted((destination/'depths').glob('depth_*km.json')):
        for row in json.loads(path.read_text())['rows']:
            key = row['fold'], row['weight']
            if key not in best or row['objective'] < best[key]['objective']:
                best[key] = row
    write_json(destination/'best_by_fold.json', list(best.values()))
    summaries = []
    for scheme in SCHEMES:
        ids = {g['id'] for g in manifest['groups'] if g['scheme'] == scheme and g['polarity_stations']}
        reference = [r for (f, w), r in best.items() if f in ids and w == 0.]
        for weight in validation.WEIGHTS:
            full = best['all', weight]
            folds = [r for (f, w), r in best.items() if f in ids and w == weight]
            summaries.append(dict(model='eus_dgr_paths', scheme=scheme, weight=weight, full=full,
                                  **metrics(folds, reference, full)))
    write_json(destination/'summary.json', summaries)
    projects = []
    full = json.loads((SOURCE/'control/inputs/window_index.json').read_text())
    for mask in ('union', 'screened'):
        index = control.shared.filtered_index(full, set(map(tuple, manifest['masks'][mask])))
        for mode in batch.MODES:
            rows = [dict(depth_km=d, result=json.loads((destination/'control'/mask/mode/f'depth_{d:02d}km/grid_result.json').read_text())) for d in batch.DEPTHS]
            selected = batch.best_depth(rows, mode)
            req = request(output, selected['depth_km'], destination/'control'/mask/mode/f'depth_{selected["depth_km"]:02d}km', mode)
            fits, project = control.fitted_records(destination, req, control.solver_for(req), selected['result'], index)
            projects.append(dict(model='eus_dgr_paths', mask=mask, mode=mode, project=str(project),
                best_solution=selected['result']['best_solution'], best_depth_km=selected['depth_km'], channel_count=len(fits)))
    write_json(destination/'control_summary.json', projects)
    # Independent native withheld-data checks, not just full-data equivalence.
    checks = []
    groups = [next(g for g in manifest['groups'] if g['scheme'] == 'site' and 'N4.L42A.00' in g['members']),
              next(g for g in manifest['groups'] if g['scheme'] == 'sector90' and 'N4.L42A.00' in g['members'])]
    for group in groups:
        for mode, weight in [('waveforms', 0.), ('joint', .5)]:
            actual = best[group['id'], weight]; depth = actual['depth_km']
            directory = destination/'native_holdout_checks'/group['id'].replace(':','_')/mode
            req = request(output, depth, directory, mode)
            index = {s: e for s, e in full.items() if s not in group['members']}
            if mode == 'joint':
                picks = json.loads(Path(req.extra_options['polarity_observations_path']).read_text())
                path = directory/'polarities.json'; write_json(path, [r for r in picks if r['station'] not in group['members']])
                req = replace(req, extra_options=dict(req.extra_options, polarity_observations_path=str(path)))
            directory.mkdir(parents=True, exist_ok=True)
            result = InversionEngine()._run_instaseis_grid_search(req, directory, database=control.solver_for(req), window_index=index)
            expected = result['best_solution']
            np.testing.assert_allclose(actual['waveform_vr'], expected['variance_reduction'], atol=2.e-10, rtol=0.)
            angle = kagan_angle(actual['sdr'], [expected[f'{k}_deg'] for k in ('strike','dip','rake')], InversionEngine())
            if angle > .001:
                raise RuntimeError('Heldout fast/native mechanism mismatch.')
            write_json(directory/'grid_result.json', result)
            checks.append(dict(fold=group['id'], mode=mode, depth_km=depth, kagan_deg=angle))
    write_json(destination/'native_holdout_checks.json', checks)
    changed = [p for p, digest in manifest['source_sha256'].items() if control.sha256(p) != digest]
    if changed:
        raise RuntimeError(f'Validation source files changed: {changed}')
    write_json(destination/'provenance.json', dict(source_files_verified=len(manifest['source_sha256']),
        original_inputs_unchanged=True, full_data_native_checks=30, independent_holdout_native_checks=len(checks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=batch.OUTPUT)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(); output = args.output.resolve()
    prepare(output)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_depth, (output, depth)) for depth in batch.DEPTHS]
        for future in as_completed(futures):
            future.result()
    finish(output)


if __name__ == '__main__':
    main()
