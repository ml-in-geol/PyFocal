#!/usr/bin/env python3
"""EUS-DGR path-model reruns with matched inputs and explicit CC sensitivities."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import time

import numpy as np
from obspy import UTCDateTime

import run_bellmont_model_control as control
from run_illinois_crust1_joint import DEPTHS, passing_keys, request_for
from stage_illinois_candidates import EVENTS, ROOT, write_json
from stage_illinois_path_polarities import path_ray
from pyfocal.services.forward import open_forward_solver
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.polarity import PolarityObservation
from pyfocal.services.tomography_models import discover_eus_dgr_model


OUTPUT = ROOT/'pyfocal_runs/validation/illinois_eus_dgr_20261020_v2'
PREVIOUS = control.PATHS
MODES = ('waveforms', 'joint')


def make_request(output, event_id, depth, directory, mode='waveforms', geometry='eus'):
    manifest = json.loads((output/'manifest.json').read_text())
    root = Path(manifest['events'][event_id]['event_root'])
    req = request_for(root, directory)
    options = dict(req.extra_options, pyfk_model_mode='eus_dgr_2022_path_average',
        eus_dgr_data_path=manifest['model_file'], pyfk_path_cache_dir=str(output/'path_models'),
        pyfk_greens_cache_dir=str(output/'greens_cache'), inversion_output_dir=str(directory))
    if mode == 'joint':
        options.update(polarity_observations_path=str(output/'inputs'/event_id/'rays'/geometry/f'depth_{depth:02d}km.json'),
                       polarity_objective_mode='weighted', polarity_objective_weight='.5')
    return replace(req, event=replace(req.event, depth_km=float(depth)), extra_options=options)


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    events, hashes = {}, {}
    for event_id, label in EVENTS:
        old = PREVIOUS/'inversions'/event_id
        summary = json.loads((old/'summary.json').read_text())
        events[event_id] = dict(label=label, event_root=summary['polarity_staging']['event_root'],
                               selected_windows=summary['selected_windows'])
        paths = [old/'summary.json', old/'all_windows/window_index.json',
                 PREVIOUS/'polarities'/event_id/'polarity_qc.json']
        paths.extend((old/'ray_geometry').glob('*.json'))
        index = json.loads((old/'all_windows/window_index.json').read_text())
        paths.extend(Path(index[s][p]) for s, p in summary['selected_windows'])
        hashes.update({str(p): control.sha256(p) for p in paths})
    model = discover_eus_dgr_model()
    manifest = dict(events=events, source_sha256=hashes, model_file=str(model), model_sha256=control.sha256(model),
        continuation_sha256=control.sha256(control.MODEL), depths_km=list(DEPTHS), period_range_s=[2, 10],
        units='velocity', fit_sample_rate_hz=2., synthetic_sample_rate_hz=4., maximum_shift_s=10.,
        numerical_source_sha256={str(p): control.sha256(p) for p in
            [ROOT/'vendor/pyfk/pyfk/taup/taup.pyx', ROOT/'src/pyfocal/services/tomography_models.py',
             ROOT/'src/pyfocal/services/forward.py', ROOT/'src/pyfocal/services/inversion.py',
             ROOT/'src/pyfocal/services/path_rays.py']},
        sdr_step_deg=5., joint_weight=.5, script_sha256=control.sha256(__file__),
        matched_policy='Exact previous CRUST1 joint-selected waveform mask, frozen across models and depth.',
        screened_policy='Monotone CC>=0.5 pruning within matched starting mask, separately for each objective; not a new all-station search.',
        polarity_policy='Same audited signs/confidences; EUS path rays for main joint result; old CRUST1 rays for matched geometry control.',
        model_policy='Arithmetic fixed-depth great-circle average of upper 60 km; common CUS continuation below; Qk=1456, Qmu=600 above splice.')
    path = output/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Inputs or numerical script changed; use another output directory.')
    write_json(path, manifest)
    for event_id, item in events.items():
        destination = output/'inputs'/event_id
        source = json.loads((PREVIOUS/'inversions'/event_id/'all_windows/window_index.json').read_text())
        index = {}
        for station, phase in item['selected_windows']:
            target = destination/'windows'/station/f'{phase}.sac'
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source[station][phase], target)
            assert control.sha256(target) == control.sha256(source[station][phase])
            index.setdefault(station, dict(meta=source[station]['meta']))[phase] = str(target)
        write_json(destination/'window_index.json', index)
        qc = [r for r in json.loads((PREVIOUS/'polarities'/event_id/'polarity_qc.json').read_text()) if r['accepted']]
        write_json(destination/'polarity_qc.json', qc)
        for depth in DEPTHS:
            original = PREVIOUS/'inversions'/event_id/'ray_geometry'/f'depth_{depth:02d}km.json'
            target = destination/'rays/crust1'/original.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
    return manifest


def eus_rays(output, event_id, depth, req, solver):
    path = output/'inputs'/event_id/'rays/eus'/f'depth_{depth:02d}km.json'
    if path.exists():
        return
    qc = json.loads((output/'inputs'/event_id/'polarity_qc.json').read_text())
    observations = []
    for row in qc:
        ray = path_ray(solver.path_model_provider, req.event, row['latitude'], row['longitude'], row['station'], depth)
        observations.append(asdict(PolarityObservation(station=row['station'], azimuth_deg=ray['azimuth_deg'],
            takeoff_angle_deg=ray['takeoff_angle_deg'], polarity_score=row['polarity_score'],
            phase_probability=row['phase_probability'], pick_time_utc=row['pick_time_utc'],
            predicted_p_time_utc=str(UTCDateTime(req.event.origin_time)+ray['time_s']),
            pick_residual_s=float(UTCDateTime(row['pick_time_utc'])-UTCDateTime(req.event.origin_time))-ray['time_s'],
            distance_km=ray['distance_km'], distance_deg=ray['distance_deg'], snr=row['snr'], channel=row['vertical_channel'])))
    write_json(path, observations)


def calculate(output, event_id, depth, mask, mode, index, *, geometry='eus'):
    directory = output/'inversions'/event_id/mask/(mode if geometry == 'eus' else 'joint_fixed_rays')/f'depth_{depth:02d}km'
    req = make_request(output, event_id, depth, directory, mode, geometry)
    solver = control.solver_for(req)
    eus_rays(output, event_id, depth, req, solver)
    path = directory/'grid_result.json'
    if path.exists():
        result = json.loads(path.read_text())
    else:
        directory.mkdir(parents=True, exist_ok=True)
        result = InversionEngine()._run_instaseis_grid_search(req, directory, database=solver, window_index=index)
        control.assert_matched(result, index, control.weights_for(index))
        write_json(path, result)
    control.assert_matched(result, index, control.weights_for(index))
    return result


def run_depth(arguments):
    output, event_id, depth = arguments
    started = time.monotonic()
    index = json.loads((output/'inputs'/event_id/'window_index.json').read_text())
    for mode in MODES:
        calculate(output, event_id, depth, 'matched', mode, index)
    calculate(output, event_id, depth, 'matched', 'joint', index, geometry='crust1')
    print(f'{event_id} {depth:02d} km: three matched searches done ({time.monotonic()-started:.1f}s)', flush=True)


def best_depth(rows, mode):
    return min(rows, key=lambda r: r['result']['best_solution']['joint_misfit']) if mode != 'waveforms' else max(
        rows, key=lambda r: r['result']['best_solution']['variance_reduction'])


def curves(output, event_id, mask, mode):
    return [dict(depth_km=d, result=json.loads((output/'inversions'/event_id/mask/mode/f'depth_{d:02d}km/grid_result.json').read_text()))
            for d in DEPTHS]


def save_best(output, event_id, mask, mode, index, rows):
    best = best_depth(rows, mode)
    geometry = 'crust1' if mode == 'joint_fixed_rays' else 'eus'
    directory = output/'inversions'/event_id/mask/mode/f'depth_{best["depth_km"]:02d}km'
    req = make_request(output, event_id, best['depth_km'], directory,
                       'waveforms' if mode == 'waveforms' else 'joint', geometry)
    fits, project = control.fitted_records(output, req, control.solver_for(req), best['result'], index)
    s = best['result']['best_solution']
    summary = dict(event_id=event_id, mask=mask, mode=mode, best_depth_km=best['depth_km'], best_solution=s,
        project=str(project), channel_count=len(fits), station_count=len(index),
        minimum_correlation=min(r['correlation'] for r in fits.values()),
        depth_results=[dict(depth_km=r['depth_km'], best_solution=r['result']['best_solution']) for r in rows],
        selected_windows=[list(k) for k in sorted(fits)], component_diagnostics=control.component_diagnostics(fits))
    write_json(directory.parent/'summary.json', summary)
    return summary


def finish_event(arguments):
    output, event_id = arguments
    full = json.loads((output/'inputs'/event_id/'window_index.json').read_text())
    summaries = []
    for mode in (*MODES, 'joint_fixed_rays'):
        rows = curves(output, event_id, 'matched', mode)
        summaries.append(save_best(output, event_id, 'matched', mode, full, rows))
    for mode in MODES:
        selected = {(s, p) for s, e in full.items() for p in control.shared.PHASES if p in e}
        rows = curves(output, event_id, 'matched', mode)
        history = []
        for iteration in range(len(selected)+1):
            best = best_depth(rows, mode)
            retained = passing_keys(best['result']['surface_time_alignment']['best_solution_shifts'])
            history.append(dict(iteration=iteration, before=len(selected), retained=len(retained), depth_km=best['depth_km']))
            if retained == selected:
                mask = 'matched' if iteration == 0 else f'cc_{mode}_{iteration:02d}'
                index = control.shared.filtered_index(full, selected)
                summary = save_best(output, event_id, mask, mode, index, rows)
                summaries.append(dict(summary, selection='screened', history=history))
                break
            if not retained:
                summaries.append(dict(event_id=event_id, mode=mode, selection='screened', status='no_surviving_windows', history=history))
                break
            if not retained < selected:
                raise RuntimeError('CC selection is not monotone.')
            selected = retained
            index = control.shared.filtered_index(full, selected)
            mask = f'cc_{mode}_{iteration+1:02d}'
            rows = [dict(depth_km=d, result=calculate(output, event_id, d, mask, mode, index)) for d in DEPTHS]
        else:
            raise RuntimeError('CC selection failed to converge.')
    write_json(output/'inversions'/event_id/'summary.json', summaries)
    print(f'{event_id}: saved matched and CC-screened projects', flush=True)
    return summaries


def verify_sources(output):
    manifest = json.loads((output/'manifest.json').read_text())
    changed = [p for p, digest in manifest['source_sha256'].items() if control.sha256(p) != digest]
    if changed:
        raise RuntimeError(f'Source files changed: {changed}')
    write_json(output/'provenance.json', dict(source_files_verified=len(manifest['source_sha256']),
        model_sha256=control.sha256(manifest['model_file']), original_inputs_unchanged=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--event', action='append')
    parser.add_argument('--finish-only', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    prepare(output)
    events = args.event or [e for e, _ in EVENTS]
    if not args.finish_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_depth, (output, event_id, depth)) for event_id in events for depth in DEPTHS]
            errors = []
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    errors.append(str(exc))
                    print(f'ERROR: {type(exc).__name__}: {exc}', flush=True)
            if errors:
                raise RuntimeError(f'{len(errors)} depth jobs failed; see run log: {errors}')
    with ProcessPoolExecutor(max_workers=min(args.workers, len(events))) as pool:
        results = [r for rows in pool.map(finish_event, [(output, e) for e in events]) for r in rows]
    write_json(output/'summary.json', results)
    verify_sources(output)


if __name__ == '__main__':
    main()
