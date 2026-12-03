#!/usr/bin/env python3
"""Audited PhaseNet+/velocity joint inversions with CRUST1.0 path models."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from pyfocal.services.appraisal import WaveformAppraiser
from pyfocal.services.forward import PyFKForwardSolver, open_forward_solver
from pyfocal.services.inversion import InversionEngine
from pyfocal.utils.project_layout import read_event_metadata
from stage_illinois_candidates import EVENTS, ROOT, write_json
from stage_illinois_path_polarities import DEFAULT_OUTPUT, path_ray, provider
import run_illinois_candidate_comparison as shared


DEPTHS = tuple(range(2, 31, 2))


def passing_keys(rows):
    return {(row['station'], row.get('window', row.get('phase'))) for row in rows
            if row.get('correlation') is not None and np.isfinite(row['correlation']) and row['correlation'] >= .5}


class CachedPyFK(PyFKForwardSolver):
    """Task-local numerical GF cache; NPZ loading never permits pickle."""

    def _cache_definition(self, distances, source_depth_km, source_type='dc'):
        return dict(depth=float(source_depth_km), distances=[float(value) for value in distances], source_type=source_type,
            dt=self.dt, npt=self.npt, dk=self.dk, taper=self.taper, smth=self.smth, pmin=self.pmin,
            pmax=self.pmax, kmax=self.kmax, before=self.samples_before, sigma=self.suppression_sigma,
            flattening=self.flattening, cuda=self.cuda, cache_version=1)

    def _calculate_greens(self, distances, source_depth_km, model_values, *, source_type='dc'):
        definition = self._cache_definition(distances, source_depth_km, source_type)
        digest = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()+np.asarray(model_values, float).tobytes()).hexdigest()
        directory = Path(self.options['pyfk_greens_cache_dir']); directory.mkdir(parents=True, exist_ok=True)
        path = directory/f'{digest}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                data = saved['data']
                metadata = json.loads(str(saved['metadata']))
            model = self.pyfk.SeisModel(model=np.asarray(model_values, float).copy(), flattening=self.flattening)
            config = self.pyfk.Config(model=model, source=self.pyfk.SourceModel(sdep=float(source_depth_km), srcType=source_type),
                receiver_distance=np.asarray(distances, float), degrees=True, taper=self.taper, npt=self.npt, dt=self.dt,
                dk=self.dk, smth=self.smth, pmin=self.pmin, pmax=self.pmax, kmax=self.kmax,
                samples_before_first_arrival=self.samples_before, suppression_sigma=self.suppression_sigma, cuda=self.cuda)
            streams = [Stream([Trace(values.copy(), dict(delta=header['delta'], starttime=UTCDateTime(header['starttime']),
                       sac=header['sac'])) for values, header in zip(receiver, receiver_meta)])
                       for receiver, receiver_meta in zip(data, metadata)]
            return config, streams
        config, streams = super()._calculate_greens(distances, source_depth_km, model_values, source_type=source_type)
        metadata = [[dict(delta=tr.stats.delta, starttime=float(tr.stats.starttime),
                     sac={k: float(v) for k, v in tr.stats.sac.items()}) for tr in stream] for stream in streams]
        temporary = path.with_name(path.stem+f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(temporary, data=np.asarray([[tr.data for tr in stream] for stream in streams]),
                            metadata=json.dumps(metadata), definition=json.dumps(definition))
        temporary.replace(path)
        return config, streams


def solver_for(options):
    original = open_forward_solver(options)
    return CachedPyFK(original.path, options, path_model_provider=original.path_model_provider)


def request_for(root, output):
    req = shared.request_for(root, output, ROOT/'models/velocity/crust1_cus_mean.nd', 5.)
    options = dict(req.extra_options, forward_solver='pyfk', pyfk_model_mode='crust1_path_average',
        pyfk_model_path=str(ROOT/'models/velocity/crust1_cus_mean.nd'),
        pyfk_path_cache_dir=str(output.parents[1]/'path_models'),
        pyfk_greens_cache_dir=str(output.parents[1]/'greens_cache'),
        pyfk_path_sample_step_km='10', pyfk_path_mantle_splice_depth_km='60',
        pyfk_dt_s='.25', pyfk_npt='2048', pyfk_samples_before_first_arrival='100', pyfk_flattening='true',
        pyfk_nd_max_depth_km='800')
    options.pop('instaseis_db_path', None)
    return replace(req, extra_options=options, frequency_band='0.1-0.5')


def write_result(directory, req, result, index):
    options = dict(req.extra_options, inversion_output_dir=str(directory),
        selected_stations=','.join(sorted(index)),
        selected_windows=','.join(f'{station}:{phase}' for station, entry in sorted(index.items())
                                 for phase in shared.PHASES if phase in entry))
    active = replace(req, extra_options=options)
    shared.write_project(directory, active, result, index)


def render(output, req, result, solver, engine, depth_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach

    dataset = WaveformAppraiser(engine).build(req.event_root, inversion_dir=output/'best', forward_solver=solver)
    fits = []
    energy = residual = 0.
    for record in dataset.records:
        design, observed, delta = engine._resample_grid_fit_data(record.synthetic[:, None], record.observed, record.delta_s, 2., np)
        synthetic = engine._shift_fixed_support(design[:, 0], int(round(record.initial_shift_s/delta)), np)
        sse = float((observed-synthetic)@(observed-synthetic)); signal = float(observed@observed)
        energy += record.weight**2*signal; residual += record.weight**2*sse
        cc = float(observed@synthetic/(np.linalg.norm(observed)*np.linalg.norm(synthetic)))
        fits.append(dict(station=record.station, phase=record.phase, distance_deg=record.distance_deg,
            azimuth_deg=record.azimuth_deg, observed=observed, synthetic=synthetic, correlation=cc,
            shift_s=record.initial_shift_s, variance_reduction=1.-sse/signal, weight=record.weight))
    np.testing.assert_allclose(1.-residual/energy, result['best_solution']['variance_reduction'], atol=1.e-9)
    if any(row['correlation'] < .5-1.e-12 for row in fits):
        raise RuntimeError('A rendered best-fit channel fails CC >=0.5.')
    write_json(output/'channel_fits.json', [shared.public_fit(row) for row in fits])
    lookup = {(row['station'], row['phase']): row for row in fits}
    stations = sorted({row['station'] for row in fits}, key=lambda station: next(row['distance_deg'] for row in fits if row['station'] == station))
    for page, offset in enumerate(range(0, len(stations), 8), 1):
        subset = stations[offset:offset+8]
        fig, axes = plt.subplots(len(subset), 3, figsize=(13., 1.55*len(subset)+1.4), squeeze=False, layout='constrained')
        for i, station in enumerate(subset):
            meta = next(row for row in fits if row['station'] == station)
            for j, phase in enumerate(shared.PHASES):
                ax = axes[i, j]; row = lookup.get((station, phase))
                if i == 0: ax.set_title(('Rayleigh Z', 'Rayleigh R', 'Love T')[j])
                if j == 0: ax.set_ylabel(f"{station}\n{meta['distance_deg']*111.1949:.0f} km", fontsize=8)
                if row is None:
                    ax.text(.5, .5, 'Not retained', transform=ax.transAxes, ha='center', color='.6')
                    ax.set(xticks=[], yticks=[])
                    for spine in ax.spines.values(): spine.set_visible(False)
                    continue
                scale = max(np.max(np.abs(row['observed'])), np.max(np.abs(row['synthetic'])), 1.e-30)
                t = np.arange(len(row['observed']))*.5
                ax.plot(t, row['observed']/scale, color='black', lw=.65)
                ax.plot(t, row['synthetic']/scale, color='C0', lw=.8)
                ax.set(xlim=(0., 35.), ylim=(-1.15, 1.15), yticks=[])
                ax.text(.99, .97, f"CC {row['correlation']:.3f} | shift {row['shift_s']:+.1f} s", transform=ax.transAxes, ha='right', va='top', fontsize=7)
                ax.grid(alpha=.15)
                if i == len(subset)-1: ax.set_xlabel('Seconds from component window start')
                else: ax.set_xticklabels([])
        best = result['best_solution']
        fig.suptitle(f"{req.event.event_id} | CRUST1.0 paths + PyFK | 2-10 s velocity | {req.event.depth_km:g} km\n"
                     f"Observed black / synthetic blue | Mw {best['moment_magnitude']:.2f} | weighted waveform VR {100*best['variance_reduction']:.1f}%")
        fig.savefig(output/f'waveform_fits_{page:02d}.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10., 4.), layout='constrained')
    axes[0].plot([row['depth_km'] for row in depth_rows], [100*row['best_solution']['variance_reduction'] for row in depth_rows], 'o-', color='C0')
    axes[1].plot([row['depth_km'] for row in depth_rows], [row['best_solution']['joint_misfit'] for row in depth_rows], 'o-', color='C3')
    for ax, label in zip(axes, ('Waveform VR (%)', 'Joint misfit (lower is better)')):
        ax.set(xlabel='Depth (km)', ylabel=label, xticks=DEPTHS); ax.grid(alpha=.2)
    fig.suptitle(req.event.event_id+' | fixed retained channels/weights at all depths')
    fig.savefig(output/'depth_profile.png', dpi=160); plt.close(fig)
    best = result['best_solution']; sdr = [best[key] for key in ('strike_deg', 'dip_deg', 'rake_deg')]
    fig, ax = plt.subplots(figsize=(4.5, 4.5), layout='constrained')
    ax.add_collection(beach(sdr, xy=(0., 0.), width=160, facecolor='C0', linewidth=.8))
    ax.set(xlim=(-110, 110), ylim=(-110, 110), aspect='equal'); ax.axis('off')
    ax.set_title(f"{req.event.event_id} | SDR {sdr[0]:g}/{sdr[1]:g}/{sdr[2]:g}\n"
                 f"{req.event.depth_km:g} km | Mw {best['moment_magnitude']:.2f} | VR {100*best['variance_reduction']:.1f}%")
    fig.savefig(output/'mechanism.png', dpi=160); plt.close(fig)


def run_event(event_id, label, output):
    directory = output/'inversions'/event_id; directory.mkdir(parents=True, exist_ok=True)
    if (directory/'summary.json').exists(): return json.loads((directory/'summary.json').read_text())
    stage = json.loads((output/'polarities'/event_id/'complete.json').read_text())
    if not stage['accepted_count']:
        raise RuntimeError('No confident audited P polarities; refusing to label a waveform-only result joint.')
    root = Path(stage['event_root']); req = request_for(root, directory)
    engine = InversionEngine(); solver = solver_for(req.extra_options)
    preparation = directory/'all_windows'; preparation.mkdir(exist_ok=True)
    if not (preparation/'window_index.json').exists():
        message = engine._window_waveforms(req, preparation)
        if not message.startswith('Windowing complete'): raise RuntimeError(message)
    index = json.loads((preparation/'window_index.json').read_text())
    excluded = []
    if event_id == 'us6000lnhy':
        excluded = [station for station in index if station.startswith('GS.DEC05.')]
        for station in excluded: index.pop(station)
    models = provider(output)
    qc = json.loads((output/'polarities'/event_id/'polarity_qc.json').read_text())
    picks = [row for row in qc if row.get('accepted')]
    from pyfocal.services.polarity import PolarityObservation
    from dataclasses import asdict
    ray_files = {}
    for depth in DEPTHS:
        observations = []
        for row in picks:
            ray = path_ray(models, req.event, row['latitude'], row['longitude'], row['station'], depth)
            observations.append(PolarityObservation(station=row['station'], azimuth_deg=ray['azimuth_deg'],
                takeoff_angle_deg=ray['takeoff_angle_deg'], polarity_score=row['polarity_score'],
                phase_probability=row['phase_probability'], pick_time_utc=row['pick_time_utc'],
                predicted_p_time_utc=str(UTCDateTime(req.event.origin_time)+ray['time_s']),
                pick_residual_s=float(UTCDateTime(row['pick_time_utc'])-UTCDateTime(req.event.origin_time))-ray['time_s'],
                distance_km=ray['distance_km'], distance_deg=ray['distance_deg'], snr=row['snr'], channel=row['vertical_channel']))
        path = directory/'ray_geometry'/f'depth_{depth:02d}km.json'; ray_files[depth] = path
        write_json(path, [asdict(item) for item in observations])
    selected = {(station, phase) for station, entry in index.items() for phase in shared.PHASES if phase in entry}
    seed = directory/'catalog_seed.json'
    if seed.exists():
        selected = {tuple(key) for key in json.loads(seed.read_text())['selected_windows']}
    else:
        seed_strategy = 'catalog_depth_waveform_screen'
        for iteration in range(15):
            active = shared.filtered_index(index, selected)
            print(f'{event_id} catalog CC seed {iteration}: {len(selected)} windows', flush=True)
            result = engine._run_instaseis_grid_search(req, directory, database=solver, window_index=active)
            retained = passing_keys(result['surface_time_alignment']['best_solution_shifts'])
            if not retained:
                selected = {(station, phase) for station, entry in index.items() for phase in shared.PHASES if phase in entry}
                seed_strategy = 'all_windows_full_depth_joint_fallback'
                print(f'{event_id}: catalog screen rejected all channels; starting full-depth joint selection on all {len(selected)} windows.', flush=True)
                break
            if retained == selected: break
            selected = retained
        else: raise RuntimeError('Catalog CC mask did not converge.')
        write_json(seed, dict(selected_windows=sorted(selected), model='New CRUST1.0 path average, waveform-only catalog-depth seed',
                             seed_strategy=seed_strategy, excluded_waveform_stations=excluded))
    history = []
    for iteration in range(15):
        active = shared.filtered_index(index, selected)
        curves = []
        for depth in DEPTHS:
            step_dir = directory/f'selection_{iteration:02d}'/f'depth_{depth:02d}km'
            step_dir.mkdir(parents=True, exist_ok=True)
            options = dict(req.extra_options, polarity_observations_path=str(ray_files[depth]),
                           polarity_objective_mode='weighted', polarity_objective_weight='.5')
            active_req = replace(req, event=replace(req.event, depth_km=float(depth)), extra_options=options)
            checkpoint = step_dir/'grid_result.json'
            if checkpoint.exists(): result = json.loads(checkpoint.read_text())
            else:
                print(f'{event_id} iteration {iteration} depth {depth} km: {len(selected)} windows', flush=True)
                result = engine._run_instaseis_grid_search(active_req, step_dir, database=solver, window_index=active)
                write_json(checkpoint, result)
            used = {(row['station'], row['window']) for row in result['used_windows']}
            if used != selected: raise RuntimeError(f'Depth {depth}: channel mismatch; cannot compare unequal depth data.')
            curves.append(dict(depth_km=depth, best_solution=result['best_solution'], result=result))
        best_row = min(curves, key=lambda row: row['best_solution']['joint_misfit'])
        result = best_row['result']; retained = passing_keys(result['surface_time_alignment']['best_solution_shifts'])
        history.append(dict(iteration=iteration, before=len(selected), retained=len(retained), best_depth_km=best_row['depth_km']))
        write_json(directory/'selection_history.json', history)
        if not retained: raise RuntimeError('No waveform channels survive joint-best CC >=0.5 screening.')
        if retained != selected:
            selected = retained; continue
        depth = best_row['depth_km']
        best_req = replace(req, event=replace(req.event, depth_km=float(depth)), extra_options=dict(req.extra_options,
            polarity_observations_path=str(ray_files[depth]), polarity_objective_mode='weighted', polarity_objective_weight='.5'))
        best_dir = directory/'best'; best_dir.mkdir(exist_ok=True)
        write_result(best_dir, best_req, result, active)
        render(directory, best_req, result, solver, engine, curves)
        minimum_cc = min(row['correlation'] for row in result['surface_time_alignment']['best_solution_shifts'])
        best = result['best_solution']
        np.testing.assert_allclose(best['joint_misfit'], .5*(1.-best['variance_reduction'])+.5*best['polarity_misfit'], atol=1.e-12)
        summary = dict(status='complete', event_id=event_id, label=label, depths_km=list(DEPTHS),
            best_depth_km=depth, best_solution=best, station_count=result['station_count'], channel_count=len(selected),
            selected_windows=sorted(selected), minimum_correlation=minimum_cc, polarity_count=len(picks),
            depth_results=[{k: v for k, v in row.items() if k != 'result'} for row in curves], selection_history=history,
            excluded_waveform_stations=excluded, polarity_staging=stage, project=str(best_dir/'project.pyfocal.json'),
            seed_strategy=json.loads(seed.read_text()).get('seed_strategy', 'catalog_depth_waveform_screen'),
            model_provenance=result['forward_model_provenance'])
        write_json(directory/'summary.json', summary)
        print(json.dumps({k: v for k, v in summary.items() if k not in ('depth_results', 'model_provenance', 'selected_windows', 'polarity_staging')}), flush=True)
        return summary
    raise RuntimeError('Joint CC selection did not converge.')


def worker(arguments):
    event_id, label, output = arguments
    try:
        return run_event(event_id, label, output)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        row = dict(event_id=event_id, label=label, status='failed', error=str(exc))
        write_json(output/'inversions'/event_id/'failure.json', row)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--events', default='')
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2, 3))
    parser.add_argument('--wait-for-picks', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    manifest = dict(depths_km=list(DEPTHS), period_range_s=[2, 10], units='velocity', forward_solver='PyFK',
        model='CRUST1.0 station-specific path-average; deep CUS continuation', path_sample_step_km=10,
        minimum_cc_inclusive=.5, maximum_distance_km=250, maximum_synthetic_shift_s=10.,
        waveform_weight=.5, polarity_weight=.5, waveform_station_balanced=True,
        seed='Waveform-only new path-model catalog-depth CC seed; fixed common channel mask at all trial depths; monotone best-joint CC pruning.',
        seed_fallback='If catalog screening rejects all channels, start full-depth joint selection with all windows; never relax CC.',
        pyfk_dt_s=.25, pyfk_npt=2048, grid_sdr_step_deg=5.,
        polarity='Signed confidence >0.5; P probability >=0.3; onset RMS SNR >=2; path-model catalog-depth residual <=5 s; colocated duplicate/conflict QC.',
        standard_waveform_exclusion='GS.DEC05 amplitude-scale outlier; its raw polarity remains eligible.')
    path = output/'run_manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Existing run settings differ; choose a new output directory.')
    write_json(path, manifest)
    requested = [(event, label) for event, label in EVENTS if not args.events or event in args.events.split(',')]
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    results, dispatched, pending = [], set(), {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while len(dispatched) < len(requested) or pending:
            for event_id, label in requested:
                if event_id in dispatched or len(pending) >= args.workers: continue
                if (output/'polarities'/event_id/'complete.json').exists():
                    pending[pool.submit(worker, (event_id, label, output))] = event_id; dispatched.add(event_id)
                elif not args.wait_for_picks:
                    raise RuntimeError(f'Missing completed picks for {event_id}.')
            if pending:
                done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    results.append(future.result()); pending.pop(future)
                    write_json(output/'inversion_summary.json', results)
            else:
                time.sleep(10.)
    print('Completed event jobs:', len(results), flush=True)


if __name__ == '__main__':
    main()
