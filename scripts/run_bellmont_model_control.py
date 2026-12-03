#!/usr/bin/env python3
"""Matched PyFK fixed-CUS/path-CRUST1 experiment without CC-based reselection."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from obspy import UTCDateTime, read

from pyfocal.services.appraisal import WaveformAppraiser
from pyfocal.services.forward import load_pyfk_model, open_forward_solver
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.path_models import discover_crust1_directory
from pyfocal.services.path_rays import first_p_ray
from pyfocal.services.polarity import PolarityObservation
from pyfocal.services.project import load_project
from pyfocal.utils.project_layout import read_event_metadata
from run_illinois_crust1_joint import CachedPyFK, DEPTHS, request_for, write_result
import run_illinois_candidate_comparison as shared
from stage_illinois_candidates import ROOT, write_json


OLD = ROOT/'pyfocal_runs/validation/illinois_candidates_20261020'
PATHS = ROOT/'pyfocal_runs/validation/illinois_crust1_polarity_20261020'
DEFAULT_OUTPUT = ROOT/'pyfocal_runs/validation/bellmont2012_pyfk_model_control_20261020'
MODEL = ROOT/'models/velocity/crust1_cus_mean.nd'
MODELS = ('cus_1d', 'crust1_paths')
MASKS = ('union', 'shared')
MODES = ('waveforms', 'joint')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def common_masks(old_keys, new_keys):
    first, second = set(map(tuple, old_keys)), set(map(tuple, new_keys))
    return dict(union=[list(key) for key in sorted(first | second)],
                shared=[list(key) for key in sorted(first & second)])


class SingleReceiverSolver(CachedPyFK):
    """Keep receiver-dependent FK integration sampling equal across models."""

    def prepare(self, distances_deg, *args, **kwargs):
        if self.path_model_provider is not None:
            return super().prepare(distances_deg, *args, **kwargs)
        for distance in sorted(set(distances_deg)):
            super().prepare([distance], *args, **kwargs)

    def _calculate_greens(self, distances, source_depth_km, model_values, *, source_type='dc'):
        if len(distances) != 1:
            raise RuntimeError('Controlled FK integration requires one receiver per call.')
        definition = self._cache_definition(distances, source_depth_km, source_type)
        digest = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()
                                +np.asarray(model_values, float).tobytes()).hexdigest()
        destination = Path(self.options['pyfk_greens_cache_dir'])/f'{digest}.npz'
        previous = PATHS/'greens_cache'/destination.name
        if not destination.exists() and previous.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(previous, destination)
        return super()._calculate_greens(distances, source_depth_km, model_values, source_type=source_type)


def make_request(output, model, depth, mask, mode):
    manifest = json.loads((output/'manifest.json').read_text())
    directory = output/mask/model/mode/f'depth_{depth:02d}km'
    req = request_for(Path(manifest['event_root']), directory)
    options = dict(req.extra_options, pyfk_model_mode='fixed' if model == 'cus_1d' else 'crust1_path_average',
        pyfk_greens_cache_dir=str(output/'greens_cache'), pyfk_path_cache_dir=str(output/'path_models'),
        crust1_data_path=manifest['crust1_data_path'], pyfk_model_path=str(MODEL),
        inversion_output_dir=str(directory))
    if mode == 'joint':
        options.update(polarity_observations_path=str(output/'inputs/polarities'/f'depth_{depth:02d}km.json'),
                       polarity_objective_mode='weighted', polarity_objective_weight='.5')
    return replace(req, event=replace(req.event, depth_km=float(depth)), extra_options=options)


def solver_for(req):
    original = open_forward_solver(req.extra_options)
    return SingleReceiverSolver(original.path, req.extra_options, path_model_provider=original.path_model_provider)


def weights_for(index):
    engine = InversionEngine()
    weights = {}
    for station, entry in index.items():
        energies = {}
        for phase in shared.PHASES:
            if phase not in entry:
                continue
            trace = read(entry[phase])[0]
            _, observed, _ = engine._resample_grid_fit_data(np.zeros((trace.stats.npts, 1)),
                engine._trace_array(trace, np), trace.stats.delta, 2., np)
            energies[phase] = float(observed@observed)
        factor = 1./np.sqrt(sum(energies.values()))
        weights.update({(station, phase): float(factor) for phase in energies})
    return weights


def assert_matched(result, index, expected_weights):
    actual = {(row['station'], row['window']): row['weight'] for row in result['used_windows']}
    if actual.keys() != expected_weights.keys():
        raise RuntimeError('A model omitted or added channels; refusing an unequal-data comparison.')
    for key in actual:
        np.testing.assert_allclose(actual[key], expected_weights[key], rtol=1.e-12, atol=0.)
    assert result['synthetic_kind'] == 'velocity'
    assert result['forward_solver'] == 'pyfk'
    alignment = result['surface_time_alignment']
    assert alignment['effective_max_shift_s'] == 10.
    assert alignment['fit_sample_rate_hz'] == 2.
    assert result['waveform_count'] == len(expected_weights)
    assert result['station_count'] == len(index)


def prepare(output):
    old = next(row for row in json.loads((OLD/'depth_search/summary.json').read_text())
               if row['event_id'] == 'nm609594' and row['mode'] == 'waveforms_polarities')
    new = json.loads((PATHS/'inversions/nm609594/summary.json').read_text())
    masks = common_masks(old['selected_windows'], new['selected_windows'])
    root = Path(new['polarity_staging']['event_root'])
    source_index = json.loads((PATHS/'inversions/nm609594/all_windows/window_index.json').read_text())
    manifest = dict(event_id='nm609594', event_root=str(root), depths_km=list(DEPTHS), period_range_s=[2, 10],
        units='velocity', models=list(MODELS), masks={name: keys for name, keys in masks.items()},
        modes=list(MODES), model_path=str(MODEL), model_sha256=sha256(MODEL),
        crust1_data_path=str(discover_crust1_directory()), maximum_shift_s=10., grid_step_deg=5.,
        mask_policy='Freeze union and intersection of previous joint masks; no additional CC rejection.',
        polarity_geometry='Identical depth-dependent fixed-CUS rays in both models, isolating waveform GFs.',
        observation_sha256={f'{station}:{phase}': sha256(source_index[station][phase])
                            for station, phase in masks['union']},
        polarity_qc_sha256=sha256(PATHS/'polarities/nm609594/polarity_qc.json'),
        forward_source_sha256=sha256(ROOT/'src/pyfocal/services/forward.py'),
        inversion_source_sha256=sha256(ROOT/'src/pyfocal/services/inversion.py'),
        integration='Identical settings and one receiver per FK call; dt=.25 s, npt=2048, flattening=true.')
    previous = output/'manifest.json'
    if previous.exists() and json.loads(previous.read_text()) != manifest:
        raise RuntimeError('Checkpoint settings or inputs differ; choose a new output directory.')
    write_json(previous, manifest)
    index = {}
    for station, phase in masks['union']:
        entry = source_index[station]
        destination = output/'inputs/windows'/station/f'{phase}.sac'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(entry[phase], destination)
        assert sha256(destination) == manifest['observation_sha256'][f'{station}:{phase}']
        index.setdefault(station, dict(meta=entry['meta']))[phase] = str(destination)
    write_json(output/'inputs/window_index.json', index)
    event = read_event_metadata(root)
    warm_solver = solver_for(make_request(output, 'crust1_paths', DEPTHS[0], 'union', 'joint'))
    for station, entry in index.items():
        meta = entry['meta']
        path_model = warm_solver.path_model_provider.model_for_path(source_latitude=event.latitude,
            source_longitude=event.longitude, receiver_latitude=meta['station_latitude_deg'],
            receiver_longitude=meta['station_longitude_deg'], receiver_id=station)
        load_pyfk_model(path_model.path)
    qc = [row for row in json.loads((PATHS/'polarities/nm609594/polarity_qc.json').read_text()) if row['accepted']]
    values = load_pyfk_model(MODEL)
    for depth in DEPTHS:
        observations = []
        for row in qc:
            ray = first_p_ray(values, depth, row['distance_deg'])
            observations.append(asdict(PolarityObservation(station=row['station'], azimuth_deg=row['azimuth_deg'],
                takeoff_angle_deg=ray['takeoff_angle_deg'], polarity_score=row['polarity_score'],
                phase_probability=row['phase_probability'], pick_time_utc=row['pick_time_utc'],
                predicted_p_time_utc=str(UTCDateTime(event.origin_time)+ray['time_s']),
                pick_residual_s=float(UTCDateTime(row['pick_time_utc'])-UTCDateTime(event.origin_time))-ray['time_s'],
                distance_km=row['distance_km'], distance_deg=row['distance_deg'], snr=row['snr'], channel=row['vertical_channel'])))
        write_json(output/'inputs/polarities'/f'depth_{depth:02d}km.json', observations)
    return manifest


def run_depth(arguments):
    output, model, depth = arguments
    full = json.loads((output/'inputs/window_index.json').read_text())
    manifest = json.loads((output/'manifest.json').read_text())
    solver = solver_for(make_request(output, model, depth, 'union', 'joint'))
    engine = InversionEngine()
    for mask in MASKS:
        index = shared.filtered_index(full, set(map(tuple, manifest['masks'][mask])))
        weights = weights_for(index)
        for mode in MODES:
            req = make_request(output, model, depth, mask, mode)
            directory = Path(req.extra_options['inversion_output_dir'])
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = directory/'grid_result.json'
            if checkpoint.exists():
                result = json.loads(checkpoint.read_text())
            else:
                result = engine._run_instaseis_grid_search(req, directory, database=solver, window_index=index)
                assert_matched(result, index, weights)
                write_json(checkpoint, result)
            assert_matched(result, index, weights)
    print(f'Finished {model} depth {depth} km (both masks and both objectives)', flush=True)
    return model, depth


def fitted_records(output, req, solver, result, index):
    directory = Path(req.extra_options['inversion_output_dir']).parent/'best'
    directory.mkdir(parents=True, exist_ok=True)
    write_result(directory, req, result, index)
    project = load_project(directory/'project.pyfocal.json')
    assert project.inversion_dir == directory
    engine = InversionEngine()
    dataset = WaveformAppraiser(engine).build(req.event_root, inversion_dir=directory, forward_solver=solver)
    fits, energy, residual = {}, 0., 0.
    for record in dataset.records:
        design, observed, delta = engine._resample_grid_fit_data(record.synthetic[:, None], record.observed, record.delta_s, 2., np)
        synthetic = engine._shift_fixed_support(design[:, 0], int(round(record.initial_shift_s/delta)), np)
        signal = float(observed@observed)
        sse = float((observed-synthetic)@(observed-synthetic))
        norm = float(np.linalg.norm(observed)*np.linalg.norm(synthetic))
        cc = float(observed@synthetic/norm) if norm > 0. else 0.
        energy += record.weight**2*signal
        residual += record.weight**2*sse
        fits[record.station, record.phase] = dict(station=record.station, phase=record.phase,
            distance_deg=record.distance_deg, azimuth_deg=record.azimuth_deg, observed=observed, synthetic=synthetic,
            weight=record.weight, shift_s=record.initial_shift_s, correlation=cc, variance_reduction=1.-sse/signal)
    np.testing.assert_allclose(1.-residual/energy, result['best_solution']['variance_reduction'], atol=1.e-9)
    assert len(fits) == result['waveform_count']
    write_json(directory.parent/'channel_fits.json', [shared.public_fit(row) for row in fits.values()])
    return fits, directory/'project.pyfocal.json'


def component_diagnostics(fits):
    diagnostics = {}
    for component in ('z', 'r', 't'):
        rows = [row for (_, phase), row in fits.items() if phase.endswith('_'+component)]
        if not rows:
            continue
        energy = sum(row['weight']**2*float(row['observed']@row['observed']) for row in rows)
        sse = sum(row['weight']**2*float((row['observed']-row['synthetic'])@(row['observed']-row['synthetic'])) for row in rows)
        diagnostics[component.upper()] = dict(count=len(rows), variance_reduction=1.-sse/energy,
            cc_ge_half_count=sum(row['correlation'] >= .5 for row in rows),
            median_absolute_shift_s=float(np.median([abs(row['shift_s']) for row in rows])))
    return diagnostics


def plot_fits(directory, first, second, title, *, correlation_label='CC'):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    assert first.keys() == second.keys()
    stations = sorted({station for station, _ in first}, key=lambda station: next(row['distance_deg'] for key, row in first.items() if key[0] == station))
    for page, offset in enumerate(range(0, len(stations), 8), 1):
        subset = stations[offset:offset+8]
        figure, axes = plt.subplots(len(subset), 3, figsize=(13., 1.55*len(subset)+1.5), squeeze=False, layout='constrained')
        for i, station in enumerate(subset):
            meta = next(row for key, row in first.items() if key[0] == station)
            for j, phase in enumerate(shared.PHASES):
                ax = axes[i, j]
                if i == 0: ax.set_title(('Rayleigh Z', 'Rayleigh R', 'Love T')[j])
                if j == 0: ax.set_ylabel(f"{station}\n{meta['distance_deg']*111.1949:.0f} km", fontsize=8)
                if (station, phase) not in first:
                    ax.text(.5, .5, 'Outside fixed mask', transform=ax.transAxes, ha='center', color='.6')
                    ax.set(xticks=[], yticks=[])
                    for spine in ax.spines.values(): spine.set_visible(False)
                    continue
                a, b = first[station, phase], second[station, phase]
                np.testing.assert_array_equal(a['observed'], b['observed'])
                assert a['weight'] == b['weight']
                scale = max(np.max(np.abs(a['observed'])), np.max(np.abs(a['synthetic'])), np.max(np.abs(b['synthetic'])), 1.e-30)
                t = np.asarray(a.get('time_s', np.arange(len(a['observed']))*.5))
                assert t.shape == a['observed'].shape
                if 'time_s' in b:
                    np.testing.assert_array_equal(t, b['time_s'])
                ax.plot(t, a['observed']/scale, color='black', lw=.6)
                ax.plot(t, a['synthetic']/scale, color='C0', lw=.8)
                ax.plot(t, b['synthetic']/scale, color='C3', lw=.8, ls='--')
                ax.text(.99, .96, f"{correlation_label} {a['correlation']:.2f}/{b['correlation']:.2f} | shift {a['shift_s']:+.1f}/{b['shift_s']:+.1f} s",
                        transform=ax.transAxes, ha='right', va='top', fontsize=6.5)
                ax.set(xlim=(0, 35), ylim=(-1.15, 1.15), yticks=[])
                ax.grid(alpha=.15)
                if i == len(subset)-1: ax.set_xlabel('Seconds from component window start')
                else: ax.set_xticklabels([])
        figure.suptitle(title+'\nBlack observed; blue CUS 1D; dashed red CRUST1 paths', fontsize=12)
        figure.savefig(directory/f'waveform_fits_{page:02d}.png', dpi=160)
        plt.close(figure)


def summarize(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach

    manifest = json.loads((output/'manifest.json').read_text())
    full = json.loads((output/'inputs/window_index.json').read_text())
    summaries, all_fits = [], {}
    for mask in MASKS:
        index = shared.filtered_index(full, set(map(tuple, manifest['masks'][mask])))
        weights = weights_for(index)
        for model in MODELS:
            for mode in MODES:
                rows = []
                for depth in DEPTHS:
                    req = make_request(output, model, depth, mask, mode)
                    result = json.loads((Path(req.extra_options['inversion_output_dir'])/'grid_result.json').read_text())
                    assert_matched(result, index, weights)
                    rows.append(dict(depth_km=depth, best_solution=result['best_solution'], result=result))
                best = min(rows, key=lambda row: row['best_solution']['joint_misfit']) if mode == 'joint' else max(rows, key=lambda row: row['best_solution']['variance_reduction'])
                req = make_request(output, model, best['depth_km'], mask, mode)
                fits, project = fitted_records(output, req, solver_for(req), best['result'], index)
                all_fits[mask, model, mode] = fits
                summaries.append(dict(mask=mask, model=model, mode=mode, best_depth_km=best['depth_km'],
                    best_solution=best['best_solution'], channel_count=len(weights), station_count=len(index),
                    component_counts=dict(Counter(phase[-1].upper() for _, phase in weights)),
                    component_diagnostics=component_diagnostics(fits),
                    cc_ge_half_count=sum(row['correlation'] >= .5 for row in fits.values()),
                    minimum_cc=min(row['correlation'] for row in fits.values()), project=str(project),
                    depth_results=[dict(depth_km=row['depth_km'], best_solution=row['best_solution']) for row in rows]))
    write_json(output/'summary.json', summaries)
    lookup = {(row['mask'], row['model'], row['mode']): row for row in summaries}
    lines = ['2012 BELLMONT: CONTROLLED PYFK MODEL COMPARISON', '',
        'Both models: 2-10 s velocity; broadband <250 km; depths 2:2:30 km; 5-degree SDR grid; +/-10 s synthetic shifts.',
        'SLU-style 35 s component windows, Rayleigh D/3.3 and Love D/3.6 km/s, -15/+20 s, 10% taper, causal 3-pole HP/LP.',
        'Same copied observations and station-balanced weights for both models and every depth within each mask.',
        'Union of prior masks is the primary test. Their intersection is a sensitivity test. No further CC rejection.',
        'These masks are inherited from previous in-sample screening, not an independent test set.',
        '61 audited P signs/confidences; identical fixed-CUS takeoff geometry at each depth for both models.',
        'This deliberately freezes polarity geometry to isolate waveform Green functions, not a self-consistent path-ray joint test.',
        'Both use PyFK, one receiver per call, dt=.25 s, npt=2048, identical FK controls/flattening/CUS deep continuation.',
        'Waveform-only control maximizes VR; joint minimizes J=.5*(1-VR)+.5*weighted P mismatch.',
        'Fit plots use a shared display scale per panel for observed and both synthetics; no independent synthetic renormalization.',
        'Misfits use physical velocity with one profiled global scalar moment per model/mechanism, not per-channel amplitudes.', '', 'RESULTS', '']
    for mask in MASKS:
        directory = output/mask
        figure, axes = plt.subplots(2, 3, figsize=(13., 8.), layout='constrained')
        for i, mode in enumerate(MODES):
            for j, model in enumerate(MODELS):
                row = lookup[mask, model, mode]
                best = row['best_solution']; sdr = [best[k] for k in ('strike_deg', 'dip_deg', 'rake_deg')]
                ax = axes[i, j]
                ax.add_collection(beach(sdr, xy=(0, 0), width=150, facecolor='C0' if j == 0 else 'C3'))
                ax.set(xlim=(-100, 100), ylim=(-100, 100), aspect='equal'); ax.axis('off')
                ax.set_title(f"{model} | {mode}\n{sdr[0]:g}/{sdr[1]:g}/{sdr[2]:g} | {row['best_depth_km']} km\n"
                             f"Mw {best['moment_magnitude']:.2f} | waveform VR {100*best['variance_reduction']:.1f}%", fontsize=10)
                metric = 'variance_reduction' if mode == 'waveforms' else 'joint_misfit'
                axes[i, 2].plot(DEPTHS, [r['best_solution'][metric]*(100 if mode == 'waveforms' else 1) for r in row['depth_results']],
                                'o-', ms=3, label=model, color='C0' if j == 0 else 'C3')
                lines.extend([f"{mask} | {model} | {mode} | {row['station_count']} stations / {row['channel_count']} channels",
                    f"  SDR {'/'.join(f'{v:g}' for v in sdr)}; {row['best_depth_km']} km; Mw {best['moment_magnitude']:.3f}; waveform VR {100*best['variance_reduction']:.3f}%.",
                    f"  CC>=0.5: {row['cc_ge_half_count']}/{row['channel_count']} (diagnostic only; never removed).",
                    f"  Joint J / P matches: {best.get('joint_misfit')} / {best.get('polarity', {}).get('agreement_count')}.",
                    '  Component diagnostics: '+json.dumps(row['component_diagnostics']),
                    '  Project: '+row['project'], ''])
            axes[i, 2].set(xlabel='Depth (km)', ylabel='Waveform VR (%)' if mode == 'waveforms' else 'Joint misfit')
            axes[i, 2].grid(alpha=.2); axes[i, 2].legend(fontsize=8)
            first_depth = lookup[mask, 'cus_1d', mode]['best_depth_km']
            second_depth = lookup[mask, 'crust1_paths', mode]['best_depth_km']
            plot_fits(directory, all_fits[mask, 'cus_1d', mode], all_fits[mask, 'crust1_paths', mode],
                      f'2012 Bellmont | {mask} | {mode} | CUS {first_depth} km / paths {second_depth} km\nIdentical channels, weights and P geometry')
            # Keep both objectives' fit pages instead of overwriting one another.
            fit_directory = directory/mode
            fit_directory.mkdir(exist_ok=True)
            for path in directory.glob('waveform_fits_*.png'):
                path.replace(fit_directory/path.name)
        figure.suptitle(f"2012 Bellmont | fixed {mask} mask | {len(manifest['masks'][mask])} channels | no CC reselection")
        figure.savefig(directory/'model_comparison.png', dpi=170); plt.close(figure)
    (output/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    write_json(output/'provenance.json', dict(manifest=manifest, script_sha256=sha256(Path(__file__)),
        path_model_source_sha256=sha256(ROOT/'src/pyfocal/services/path_models.py'),
        observation_files_verified=True, matched_channel_weight_checks=120, plotted_vr_reproduced=True,
        previous_runs_modified=False))
    print('Validated 120 depth/objective/mask/model results; '+str(output/'RESULTS.txt'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=6, choices=range(1, 9))
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    prepare(output)
    if not args.summarize_only:
        start = time.monotonic()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_depth, (output, model, depth)) for depth in DEPTHS for model in MODELS]
            for future in as_completed(futures):
                future.result()
        print(f'All grid searches finished in {time.monotonic()-start:.1f} s', flush=True)
    summarize(output)


if __name__ == '__main__':
    main()
