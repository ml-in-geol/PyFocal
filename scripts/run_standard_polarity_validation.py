#!/usr/bin/env python3
"""Controlled Standard 2023 polarity weights, station and grouped holdouts.

Uses the independently checked Bellmont scoring helpers without modifying
that experiment or selecting stations/weights for regional plausibility.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import time

import numpy as np
from obspy import UTCDateTime
from obspy.geodetics import gps2dist_azimuth

from pyfocal.services.forward import load_pyfk_model
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.path_models import discover_crust1_directory
from pyfocal.services.path_rays import first_p_ray
from pyfocal.services.polarity import PolarityObservation
from pyfocal.utils.project_layout import read_event_metadata
from plot_bellmont_fits_10hz import build_fits, DisplayOnlyEngine
from report_bellmont_polarity_validation import metrics
import run_bellmont_model_control as control
import run_bellmont_polarity_validation as validation
from stage_illinois_candidates import ROOT, write_json


EVENT = 'us6000lnhy'
OUTPUT = ROOT/'pyfocal_runs/validation/standard2023_polarity_validation_20261020'
SCHEMES = ('site', 'spatial20', 'sector90')
MASKS = ('union', 'screened')


def grouping_schemes(index, qc):
    """Partitions use location/azimuth only, never measured polarity signs."""
    physical = validation.physical_groups(index, qc)
    coordinates = {s: (e['meta']['station_latitude_deg'], e['meta']['station_longitude_deg'])
                   for s, e in index.items()}
    azimuths = {s: e['meta']['azimuth_deg'] for s, e in index.items()}
    coordinates.update({r['station']: (r['latitude'], r['longitude']) for r in qc})
    azimuths.update({r['station']: r['azimuth_deg'] for r in qc})
    parents = list(range(len(physical)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, first in enumerate(physical):
        for j, second in enumerate(physical[i+1:], i+1):
            distance = gps2dist_azimuth(*coordinates[first['members'][0]],
                                       *coordinates[second['members'][0]])[0]
            if distance <= 20000.:
                parents[root(j)] = root(i)
    spatial, sectors = {}, {}
    for i, group in enumerate(physical):
        spatial.setdefault(root(i), []).append(group)
        angle = azimuths[group['members'][0]]
        sector = int(((angle-45.) % 360.)//90.)
        sectors.setdefault(sector, []).append(group)

    def merged(scheme, groups, label):
        return dict(id=f'{scheme}:{label}', scheme=scheme,
            members=sorted({s for g in groups for s in g['members']}),
            waveform_stations=sorted({s for g in groups for s in g['waveform_stations']}),
            polarity_stations=sorted({s for g in groups for s in g['polarity_stations']}))

    result = [merged('site', [g], g['id']) for g in physical]
    result += [merged('spatial20', gs, min(g['id'] for g in gs)) for gs in spatial.values()]
    result += [merged('sector90', gs, str(sector)) for sector, gs in sorted(sectors.items())]
    for scheme in SCHEMES:
        occurrences = Counter(s for g in result if g['scheme'] == scheme for s in g['members'])
        assert occurrences == Counter({s: 1 for s in coordinates})
    return result


def source_files():
    paths = [control.OLD/'depth_search/summary.json',
             control.PATHS/'inversions'/EVENT/'summary.json']
    for directory in (control.PATHS/'inversions'/EVENT, control.PATHS/'polarities'/EVENT):
        paths.extend(p for p in directory.rglob('*') if p.is_file())
    return {str(p): control.sha256(p) for p in sorted(set(paths))}


def prepare(output):
    source = output/'control'
    old = next(r for r in json.loads((control.OLD/'depth_search/summary.json').read_text())
               if r['event_id'] == EVENT and r['mode'] == 'waveforms_polarities')
    new = json.loads((control.PATHS/'inversions'/EVENT/'summary.json').read_text())
    excluded = set(new['excluded_waveform_stations'])
    union = sorted({tuple(k) for k in old['selected_windows']+new['selected_windows'] if k[0] not in excluded})
    screened = sorted(map(tuple, new['selected_windows']))
    masks = dict(union=[list(k) for k in union], screened=[list(k) for k in screened])
    index_source = json.loads((control.PATHS/'inversions'/EVENT/'all_windows/window_index.json').read_text())
    qc_path = control.PATHS/'polarities'/EVENT/'polarity_qc.json'
    qc = [r for r in json.loads(qc_path.read_text()) if r['accepted']]
    event_root = Path(new['polarity_staging']['event_root'])
    manifest = dict(event_id=EVENT, event_root=str(event_root), depths_km=list(control.DEPTHS),
        period_range_s=[2, 10], units='velocity', models=list(control.MODELS), masks=masks,
        model_path=str(control.MODEL), model_sha256=control.sha256(control.MODEL),
        crust1_data_path=str(discover_crust1_directory()), maximum_shift_s=10., grid_step_deg=5.,
        excluded_waveform_stations=sorted(excluded), polarity_count=len(qc),
        accepted_by_source=dict(Counter(r['source_type'] for r in qc)),
        source_sha256=source_files(), script_sha256=control.sha256(__file__),
        mask_policy='Union of previous joint masks, excluding known DEC05 scale outlier. No further CC pruning.',
        sensitivity_mask='Five-window CRUST1 joint-selected mask; model-favored sensitivity, not neutral selection.',
        polarity_geometry='Common fixed-CUS, depth-dependent rays isolate waveform model effects.',
        integration='One receiver per FK call; dt=.25 s, npt=2048, flattening=true.')
    path = source/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Inputs/code changed; use another output directory.')
    write_json(path, manifest)
    index = {}
    for station, phase in union:
        destination = source/'inputs/windows'/station/f'{phase}.sac'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(index_source[station][phase], destination)
        assert control.sha256(destination) == control.sha256(index_source[station][phase])
        index.setdefault(station, dict(meta=index_source[station]['meta']))[phase] = str(destination)
    write_json(source/'inputs/window_index.json', index)
    write_json(source/'inputs/polarity_qc.json', qc)
    event = read_event_metadata(event_root)
    values = load_pyfk_model(control.MODEL)
    for depth in control.DEPTHS:
        observations = []
        for row in qc:
            ray = first_p_ray(values, depth, row['distance_deg'])
            observations.append(asdict(PolarityObservation(station=row['station'], azimuth_deg=row['azimuth_deg'],
                takeoff_angle_deg=ray['takeoff_angle_deg'], polarity_score=row['polarity_score'],
                phase_probability=row['phase_probability'], pick_time_utc=row['pick_time_utc'],
                predicted_p_time_utc=str(UTCDateTime(event.origin_time)+ray['time_s']),
                pick_residual_s=float(UTCDateTime(row['pick_time_utc'])-UTCDateTime(event.origin_time))-ray['time_s'],
                distance_km=row['distance_km'], distance_deg=row['distance_deg'], snr=row['snr'],
                channel=row['vertical_channel'])))
        write_json(source/'inputs/polarities'/f'depth_{depth:02d}km.json', observations)
    solver = control.solver_for(control.make_request(source, 'crust1_paths', 2, 'union', 'joint'))
    for station, entry in index.items():
        meta = entry['meta']
        path_model = solver.path_model_provider.model_for_path(source_latitude=event.latitude,
            source_longitude=event.longitude, receiver_latitude=meta['station_latitude_deg'],
            receiver_longitude=meta['station_longitude_deg'], receiver_id=station)
        load_pyfk_model(path_model.path)
    groups = grouping_schemes(index, qc)
    write_json(output/'holdouts/manifest.json', dict(groups=groups, source=str(source), weights=list(validation.WEIGHTS),
        schemes=dict(site='Physical-site holdout, colocated sensors/location codes together (100 m).',
            spatial20='Connected physical-site clusters with links <=20 km; whole cluster withheld.',
            sector90='Four fixed azimuth sectors beginning at 45, 135, 225 and 315 degrees; whole sector withheld.'),
        primary_weight=.5, limitations=['Mask selection predates holdout and is not nested.',
            'Six Raspberry Shake first motions are retained with confidence weighting; these merit manual review.',
            'Common 1D takeoff rays are conditional geometry, not a 3D ray uncertainty analysis.',
            'Grouped tests have very few independent blocks; bootstrap intervals are descriptive.',
            'Heldout waveform VR profiles lag on heldout data; heldout polarities do not influence training.']))
    return manifest


def run_depth(arguments):
    output, model, depth = arguments
    source = output/'control'
    manifest = json.loads((source/'manifest.json').read_text())
    full = json.loads((source/'inputs/window_index.json').read_text())
    solver = control.solver_for(control.make_request(source, model, depth, 'union', 'joint'))
    engine = InversionEngine()
    for mask in MASKS:
        index = control.shared.filtered_index(full, set(map(tuple, manifest['masks'][mask])))
        weights = control.weights_for(index)
        for mode in control.MODES:
            req = control.make_request(source, model, depth, mask, mode)
            directory = Path(req.extra_options['inversion_output_dir'])
            directory.mkdir(parents=True, exist_ok=True)
            path = directory/'grid_result.json'
            if path.exists():
                result = json.loads(path.read_text())
            else:
                result = engine._run_instaseis_grid_search(req, directory, database=solver, window_index=index)
                control.assert_matched(result, index, weights)
                write_json(path, result)
            control.assert_matched(result, index, weights)
    validation.evaluate_depth((source, output/'holdouts', model, depth))
    print(f'Standard {model} {depth:02d} km: native controls and all holdout schemes done.', flush=True)


def summarize_holdouts(output):
    manifest = json.loads((output/'holdouts/manifest.json').read_text())
    lookup = {g['id']: g for g in manifest['groups']}
    summaries, subset_rows = [], []
    for scheme in SCHEMES:
        destination = output/'validation'/scheme
        groups = [g for g in manifest['groups'] if g['scheme'] == scheme]
        write_json(destination/'manifest.json', dict(manifest, groups=groups))
        for model in control.MODELS:
            for depth in control.DEPTHS:
                payload = json.loads((output/'holdouts'/model/f'depth_{depth:02d}km.json').read_text())
                rows = [r for r in payload['rows'] if r['fold'] == 'all' or lookup[r['fold']]['scheme'] == scheme]
                write_json(destination/model/f'depth_{depth:02d}km.json', dict(payload, rows=rows))
        summary = validation.summarize(destination)
        summaries.extend(dict(scheme=scheme, **r) for r in summary)
        best = json.loads((destination/'best_by_fold.json').read_text())
        for model in control.MODELS:
            for weight in validation.WEIGHTS:
                full = next(r for r in best if r['model'] == model and r['fold'] == 'all' and r['weight'] == weight)
                for label, predicate in [('all_sites', lambda g: True),
                        ('waveform_and_polarity_sites', lambda g: bool(g['waveform_stations']))]:
                    ids = {g['id'] for g in groups if g['polarity_stations'] and predicate(g)}
                    folds = [r for r in best if r['model'] == model and r['weight'] == weight and r['fold'] in ids]
                    reference = [r for r in best if r['model'] == model and r['weight'] == 0. and r['fold'] in ids]
                    subset_rows.append(dict(scheme=scheme, subset=label, model=model, weight=weight,
                        **metrics(folds, reference, full)))
    write_json(output/'summary.json', summaries)
    write_json(output/'holdout_subsets.json', subset_rows)
    return summaries


def save_projects(output):
    import matplotlib
    matplotlib.use('Agg')
    source = output/'control'
    manifest = json.loads((source/'manifest.json').read_text())
    full = json.loads((source/'inputs/window_index.json').read_text())
    summaries, display = [], {}
    for mask in MASKS:
        index = control.shared.filtered_index(full, set(map(tuple, manifest['masks'][mask])))
        for model in control.MODELS:
            for mode in control.MODES:
                depth_rows = [dict(depth_km=d, result=json.loads((source/mask/model/mode/f'depth_{d:02d}km/grid_result.json').read_text()))
                              for d in control.DEPTHS]
                best = min(depth_rows, key=lambda r: r['result']['best_solution']['joint_misfit']) if mode == 'joint' else max(
                    depth_rows, key=lambda r: r['result']['best_solution']['variance_reduction'])
                req = control.make_request(source, model, best['depth_km'], mask, mode)
                fits, project = control.fitted_records(source, req, control.solver_for(req), best['result'], index)
                row = dict(mask=mask, model=model, mode=mode, best_depth_km=best['depth_km'],
                    best_solution=best['result']['best_solution'], project=str(project),
                    channel_count=len(fits), station_count=len(index),
                    component_counts=dict(Counter(phase[-1].upper() for _, phase in fits)),
                    component_diagnostics=control.component_diagnostics(fits),
                    cc_ge_half_count=sum(r['correlation'] >= .5 for r in fits.values()),
                    depth_results=[dict(depth_km=r['depth_km'], best_solution=r['result']['best_solution']) for r in depth_rows])
                summaries.append(row)
                display[mask, model, mode] = build_fits(row, DisplayOnlyEngine())
                print(f'Saved project and verified 10 Hz display: {mask}/{model}/{mode}', flush=True)
    write_json(output/'control_summary.json', summaries)
    for mask in MASKS:
        for mode in control.MODES:
            a = next(r for r in summaries if (r['mask'], r['model'], r['mode']) == (mask, 'cus_1d', mode))
            b = next(r for r in summaries if (r['mask'], r['model'], r['mode']) == (mask, 'crust1_paths', mode))
            directory = output/'waveform_fits'/mask/mode
            directory.mkdir(parents=True, exist_ok=True)
            control.plot_fits(directory, display[mask, 'cus_1d', mode], display[mask, 'crust1_paths', mode],
                f"Standard 2023 | {mask} | {mode} | CUS {a['best_depth_km']} km / paths {b['best_depth_km']} km\n"
                f"Identical channels and station weights | VR {100*a['best_solution']['variance_reduction']:.1f}% / "
                f"{100*b['best_solution']['variance_reduction']:.1f}% | 10 Hz display, 2 Hz fit",
                correlation_label='CC (2 Hz fit)')
    return summaries


def native_holdout_checks(output):
    source = output/'control'
    manifest = json.loads((output/'holdouts/manifest.json').read_text())
    groups = [next(g for g in manifest['groups'] if g['scheme'] == s and 'N4.L42A.00' in g['members'])
              for s in ('site', 'sector90')]
    index = json.loads((source/'inputs/window_index.json').read_text())
    observations = json.loads((source/'inputs/polarities/depth_06km.json').read_text())
    engine = InversionEngine()
    for model in control.MODELS:
        for group in groups:
            directory = output/'native_holdout_checks'/model/group['scheme']
            path = directory/'result.json'
            if path.exists():
                continue
            train = {s: e for s, e in index.items() if s not in group['members']}
            picks = [p for p in observations if p['station'] not in group['members']]
            write_json(directory/'polarities.json', picks)
            req = control.make_request(source, model, 6, 'union', 'joint')
            req = replace(req, extra_options=dict(req.extra_options, polarity_observations_path=str(directory/'polarities.json')))
            native = engine._run_instaseis_grid_search(req, directory, database=control.solver_for(req), window_index=train)
            expected = next(r for r in json.loads((output/'holdouts'/model/'depth_06km.json').read_text())['rows']
                            if r['fold'] == group['id'] and r['weight'] == .5)
            best = native['best_solution']
            np.testing.assert_allclose([best['joint_misfit'], best['variance_reduction']],
                [expected['objective'], expected['waveform_vr']], atol=2.e-10, rtol=0.)
            angle = validation.kagan_angle(expected['sdr'], [best[f'{s}_deg'] for s in ('strike', 'dip', 'rake')], engine)
            assert angle < .001
            assert not (set(group['members']) & {r['station'] for r in native['used_windows']})
            write_json(path, dict(fold=group, native=native, kagan_deg=angle))
            print(f'Native withheld-data check passed: {model}/{group["scheme"]}', flush=True)


def plot_results(output, summary, controls):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach
    fig, axes = plt.subplots(2, len(validation.WEIGHTS), figsize=(13, 7.4), constrained_layout=True)
    for i, model in enumerate(control.MODELS):
        for j, weight in enumerate(validation.WEIGHTS):
            row = next(r for r in summary if (r['scheme'], r['model'], r['weight']) == ('site', model, weight))
            full, ax = row['full'], axes[i, j]
            ax.add_collection(beach(full['sdr'], xy=(0, 0), width=1.65, linewidth=.8,
                                    facecolor='C0' if i == 0 else 'C3'))
            ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal')
            ax.axis('off')
            ax.set_title(f"w={weight:g}\n"+'/'.join(f'{v:g}' for v in full['sdr'])+f"\n{full['depth_km']} km", fontsize=10)
            ax.text(0, -1.2, f"VR {100*full['waveform_vr']:.1f}%\nHeld-out P {row['heldout_correct']}/{row['heldout_count']}",
                    ha='center', fontsize=10)
        axes[i, 0].text(-1.16, 0, 'Fixed CUS 1D' if i == 0 else 'CRUST1.0 paths', rotation=90, va='center')
    fig.suptitle('2023 Standard | fixed 15-channel union | 2-10 s velocity\nFull-data mechanisms; P counts from physical-site holdouts')
    fig.savefig(output/'mechanism_sweep.png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for model, color in [('cus_1d', 'C0'), ('crust1_paths', 'C3')]:
        rows = [r for r in summary if r['scheme'] == 'site' and r['model'] == model]
        x = [r['weight'] for r in rows]
        axes[0, 0].plot(x, [100*r['full']['waveform_vr'] for r in rows], 'o-', color=color, label=model)
        for ax, scheme in zip([axes[0, 1], axes[1, 0], axes[1, 1]], SCHEMES):
            rows = [r for r in summary if r['scheme'] == scheme and r['model'] == model]
            ax.plot(x, [100*r['heldout_weighted_accuracy'] for r in rows], 'o-', color=color, label=model)
    for ax, title, label in zip(axes.flat, ['Full-data waveform fit', 'Leave physical site out',
                                           'Leave 20 km spatial cluster out', 'Leave 90-degree sector out'],
                                ['Waveform VR (%)']+['Held-out weighted P accuracy (%)']*3):
        ax.set(xlabel='Polarity objective weight', ylabel=label, title=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('2023 Standard: polarity sensitivity and grouped validation\nAll holdouts exclude waveforms and polarities together; mask selection is not nested')
    fig.savefig(output/'validation_summary.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), constrained_layout=True)
    for i, mask in enumerate(MASKS):
        for j, (model, mode) in enumerate((m, o) for m in control.MODELS for o in control.MODES):
            row = next(r for r in controls if (r['mask'], r['model'], r['mode']) == (mask, model, mode))
            best, ax = row['best_solution'], axes[i, j]
            ax.add_collection(beach([best[f'{s}_deg'] for s in ('strike', 'dip', 'rake')], xy=(0, 0), width=1.65,
                                    facecolor='C0' if model == 'cus_1d' else 'C3', linewidth=.8))
            ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal')
            ax.axis('off')
            ax.set_title(f"{mask}: {model}, {mode}\n{row['channel_count']} channels, {row['best_depth_km']} km", fontsize=9)
            ax.text(0, -1.2, '/'.join(f"{best[f'{s}_deg']:g}" for s in ('strike', 'dip', 'rake'))+
                    f" | VR {100*best['variance_reduction']:.1f}%", ha='center', fontsize=9)
    fig.suptitle('Standard: frozen union vs stricter CRUST1-selected waveform mask (selection sensitivity, not cross-validation)')
    fig.savefig(output/'mask_sensitivity.png', dpi=170, bbox_inches='tight')
    plt.close(fig)


def write_report(output, summary, controls):
    manifest = json.loads((output/'control/manifest.json').read_text())
    components = Counter(phase[-1].upper() for _, phase in manifest['masks']['union'])
    lines = ['STANDARD 2023: CONTROLLED WAVEFORM / POLARITY VALIDATION', '',
        'Event us6000lnhy, 2023-11-15, catalog M3.6. PyFK, fixed CUS vs CRUST1.0 paths.',
        '2-10 s velocity; 35 s windows: Rayleigh distance/3.3 km/s and Love distance/3.6 km/s, -15/+20 s.',
        'Same SLU/CPS processing as Bellmont; station-balanced waveform weights.',
        'Fit grid 2 Hz; display 10 Hz only. Synthetic-only +/-10 s waveform CC per candidate/channel.',
        'Depth 2:2:30 km; SDR step 5 degrees. Common fixed-CUS P takeoff rays at each depth.',
        'J=(1-w)*normalized waveform SSE+w*confidence-weighted P mismatch; default w=0.5.',
        'P confidence=abs(score)*P probability; no regional-stress or reference-mechanism prior.',
        'Fixed primary union: 15 windows / 12 station IDs, Z/R/T='+
        '/'.join(str(components[c]) for c in 'ZRT')+'.',
        'Sensitivity: five-window latest CRUST1 joint-selected mask (not model-neutral).',
        'GS.DEC05 waveforms excluded for previously documented amplitude-scale outlier; no rescaling.',
        '19 audited P picks: 13 broadband, 6 Raspberry Shake; all within 250 km.',
        'No additional CC pruning in this experiment. Union-mask CC can fall below 0.5.',
        'Selection is frozen across depths, models, weights and folds, but was not performed inside folds.', '',
        'PRIMARY UNION RESULTS: full-data solutions; P prediction counts refer to separate held-out-site solutions.',
        'Model           w   SDR                depth    WF VR     held-out P   weighted accuracy',
        '--------------------------------------------------------------------------------------']
    for row in summary:
        if row['scheme'] != 'site':
            continue
        full = row['full']
        lines.append(f"{row['model']:13} {row['weight']:4.2f} {'/'.join(f'{v:g}' for v in full['sdr']):18} "
                     f"{full['depth_km']:3} km  {100*full['waveform_vr']:7.2f}%     "
                     f"{row['heldout_correct']:2}/{row['heldout_count']}        {100*row['heldout_weighted_accuracy']:6.2f}%")
    lines += ['', 'GROUPED HOLDOUTS: counts, confidence-weighted accuracy, paired improvement CI against w=0.',
              'All colocated waveforms and polarities are withheld together. Mechanism, M0 and depth reselected.']
    for row in summary:
        if row['weight'] not in (0., .5):
            continue
        lo, hi = [100*v for v in row['paired_accuracy_difference_95ci']]
        lines.append(f"{row['scheme']:10} {row['model']:13} w={row['weight']:g}: "
            f"{row['heldout_correct']}/{row['heldout_count']}, {100*row['heldout_weighted_accuracy']:.2f}%; "
            f"paired 95% CI [{lo:+.1f}, {hi:+.1f}] percentage points; "
            f"holdout Kagan median/max {row['holdout_kagan_deg']['median']:.1f}/{row['holdout_kagan_deg']['maximum']:.1f} deg.")
    lines += ['', 'MASK SENSITIVITY: full-data fit metrics, not held-out validation.']
    for row in controls:
        b = row['best_solution']
        lines.append(f"{row['mask']} {row['model']} {row['mode']}: "
            f"SDR {'/'.join(f'{b[f'{s}_deg']:g}' for s in ('strike', 'dip', 'rake'))}; "
            f"{row['best_depth_km']} km; Mw {b['moment_magnitude']:.2f}; VR {100*b['variance_reduction']:.2f}%; "
            f"CC>=0.5 {row['cc_ge_half_count']}/{row['channel_count']}.")
        lines.append('  Project: '+row['project'])
    lines += ['', 'CAUTIONS',
        'This repeats the Bellmont protocol, not a promise to reproduce regional stress or catalog geometry.',
        'All retained prior masks were selected in-sample. Holdout validation remains conditional on that selection.',
        'Fixed 1D rays, CRUST1 resolution, clock/orientation/polarity mistakes and response amplitudes remain systematic risks.',
        'Six Raspberry Shake picks are automatic, near threshold in some cases; inspect the saved audited raw-pick plots.',
        'Spatial folds use connected links <=20 km; sector folds have only four fixed azimuth blocks.',
        'Confidence intervals resample physical sites/blocks, 10,000 replicates, seed 826. Few blocks limit interpretation.',
        'Held-out polarity predictions do not use held-out signs or waveforms in selecting their solution.',
        'Held-out waveform VR is only diagnostic: lag is profiled using the held-out waveform.',
        'Do not tune the weight on these same held-out results and call its performance independent.',
        'Full-data displayed mechanisms differ from the mechanisms used in individual holdout folds.', '',
        'FILES', 'summary.json: all weights/models/holdout schemes.',
        'holdout_subsets.json: joint waveform/polarity sites vs all sites, balanced accuracy and class diagnostics.',
        'control_summary.json: both waveform masks, best native solutions, component metrics, project paths.',
        'validation/<scheme>/best_by_fold.json: per-fold mechanism/depth and withheld first-motion predictions.',
        'waveform_fits/<mask>/<mode>/: observed black, CUS blue, CRUST1 red dashed; display 10 Hz, fit 2 Hz.',
        'control/<mask>/<model>/<mode>/best/project.pyfocal.json: projects openable in the GUI.', '',
        'REPRODUCE (repository root)',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \\',
        '  .condaenv/bin/python scripts/run_standard_polarity_validation.py --workers 6', '',
        'Source fingerprints: '+str(len(manifest['source_sha256']))+' files. See provenance.json for verification.']
    (output/'RESULTS.txt').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--render-only', action='store_true', help='Replot saved summaries without any inversion or realignment.')
    args = parser.parse_args()
    if args.render_only:
        numerical = sorted(set(args.output.glob('control/**/grid_result.json'))
                           | set(args.output.glob('holdouts/*/depth_*km.json'))
                           | set(args.output.glob('validation/**/best_by_fold.json'))
                           | {args.output/'summary.json', args.output/'control_summary.json'})
        before = {str(p.relative_to(args.output)): control.sha256(p) for p in numerical}
        plot_results(args.output, json.loads((args.output/'summary.json').read_text()),
                     json.loads((args.output/'control_summary.json').read_text()))
        assert before == {str(p.relative_to(args.output)): control.sha256(p) for p in numerical}
        write_json(args.output/'render_provenance.json', dict(script_sha256=control.sha256(__file__),
            numeric_files_verified_unchanged=len(before), inversion_rerun=False, shifts_reoptimized=False,
            saved_inversion_script_sha256=json.loads((args.output/'provenance.json').read_text())['script_sha256']))
        return
    started = time.monotonic()
    manifest = prepare(args.output)
    print('Staged Standard: masks', {k: len(v) for k, v in manifest['masks'].items()},
          'polarities', manifest['polarity_count'], flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_depth, (args.output, model, depth))
                   for model in control.MODELS for depth in control.DEPTHS]
        for future in as_completed(futures):
            future.result()
    native_holdout_checks(args.output)
    summary = summarize_holdouts(args.output)
    controls = save_projects(args.output)
    plot_results(args.output, summary, controls)
    write_report(args.output, summary, controls)
    assert source_files() == manifest['source_sha256'], 'Original Standard results changed!'
    write_json(args.output/'provenance.json', dict(seconds=time.monotonic()-started,
        script_sha256=control.sha256(__file__), original_files_verified_unchanged=len(manifest['source_sha256']),
        native_grid_searches=120, independent_scalar_native_checks=60, native_withheld_data_checks=4,
        display_sample_rate_hz=10., inversion_sample_rate_hz=2., shifts_and_moments_not_refit_for_plotting=True))
    print('Complete:', args.output, flush=True)
    for row in summary:
        if row['scheme'] == 'site':
            print(row['model'], row['weight'], row['full']['sdr'], row['full']['depth_km'],
                  row['full']['waveform_vr'], row['heldout_correct'], row['heldout_count'], flush=True)


if __name__ == '__main__':
    main()
