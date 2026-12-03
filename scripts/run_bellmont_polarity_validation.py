#!/usr/bin/env python3
"""Fixed-mask polarity-weight and physical-station holdout validation.

Profile exactly the same independent per-channel lags and positive scalar
moment as the native grid search. Station contributions can then be removed
without repeating Green's functions or candidate-specific lag selection.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from obspy import read
from obspy.geodetics import gps2dist_azimuth

from pyfocal.services.inversion import InversionEngine
from pyfocal.services.polarity import PolarityObservation, _candidate_arrays
import run_bellmont_model_control as control
from run_bellmont_mtuq_comparison import kagan_angle
from stage_illinois_candidates import ROOT, write_json


SOURCE = control.DEFAULT_OUTPUT
OUTPUT = ROOT/'pyfocal_runs/validation/bellmont2012_polarity_validation_20261020'
WEIGHTS = (0., .1, .25, .5, .75, .9)
VERSION = 1


def physical_groups(index, qc):
    """Withhold colocated sensors and alternate location codes together."""
    coordinates = {name: (entry['meta']['station_latitude_deg'],
                          entry['meta']['station_longitude_deg']) for name, entry in index.items()}
    coordinates.update({row['station']: (row['latitude'], row['longitude']) for row in qc})
    names = sorted(coordinates)
    parents = {name: name for name in names}

    def root(name):
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    for i, first in enumerate(names):
        for second in names[i+1:]:
            if (first.split('.')[:2] == second.split('.')[:2]
                    or gps2dist_azimuth(*coordinates[first], *coordinates[second])[0] <= 100.):
                parents[root(second)] = root(first)
    groups = {}
    for name in names:
        groups.setdefault(root(name), []).append(name)
    picks = {row['station'] for row in qc}
    return [dict(id=min(members), members=members,
                 waveform_stations=sorted(set(members) & index.keys()),
                 polarity_stations=sorted(set(members) & picks))
            for members in groups.values()]


def grid(engine):
    return np.asarray([(s, d, r) for s in engine._grid_values(0., 360., 5., endpoint=False)
                       for d in engine._grid_values(0., 90., 5., endpoint=True)
                       for r in engine._grid_values(-180., 180., 5., endpoint=False)])


def channel_terms(engine, coefficients, design, observed, delta):
    terms = engine._prepare_alignment_terms(design, observed, delta, 10., np)
    numerator, denominator = np.empty(len(coefficients)), np.empty(len(coefficients))
    # Bound peak memory while retaining native lag selection, including ties.
    for start in range(0, len(coefficients), 8192):
        c = coefficients[start:start+8192]
        selected, _ = engine._select_alignment_terms(c, terms, np)
        numerator[start:start+len(c)] = np.einsum('ci,ci->c', c, terms['data_projections'][selected])
        denominator[start:start+len(c)] = np.einsum('ci,cij,cj->c', c, terms['normal_matrices'][selected], c)
    return numerator, denominator, float(observed@observed)


def profile(numerator, denominator, energy):
    with np.errstate(divide='ignore', invalid='ignore'):
        moment = numerator/denominator
        sse = np.maximum(0., energy-numerator*moment)
    valid = (denominator > 0.) & (moment > 0.) & np.isfinite(moment) & np.isfinite(sse)
    return moment, sse, valid


def winner(numerator, denominator, energy, mismatch, weight):
    moment, sse, valid = profile(numerator, denominator, energy)
    objective = (1.-weight)*sse/energy + weight*mismatch
    objective[~valid] = np.inf
    # The engine ranks by 1-J, then SSE, then stable SDR-grid order.
    reduction = 1.-objective
    ties = np.flatnonzero(reduction == np.max(reduction))
    if not len(ties) or not np.isfinite(objective[ties[0]]):
        raise RuntimeError('No positive-moment candidate remained.')
    best = int(ties[np.argmin(sse[ties])])
    return best, float(moment[best]), float(1.-sse[best]/energy), float(objective[best])


def prepare_waveforms(source, model, depth):
    engine = InversionEngine()
    req = control.make_request(source, model, depth, 'union', 'waveforms')
    assert engine._surface_alignment_mode(req) == 'waveform_xcorr'
    assert engine._grid_misfit_mode(req) == 'waveform'
    assert engine._trace_weight_mode(req) == 'station_balanced'
    index = json.loads((source/'inputs/window_index.json').read_text())
    solver = control.solver_for(req)
    origin = engine._event_origin_utc(req)
    lower, upper = engine._inversion_distance_limits(req)
    engine._prepare_forward_solver(solver, index, req, origin, 'velocity', lower, upper)
    points = grid(engine)
    coefficients = engine._double_couple_coefficients(*points.T).T
    per_station = {}
    for station, entry in sorted(index.items()):
        meta = entry['meta']
        greens = solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],
            source_depth_in_m=depth*1000., origin_time=origin, kind='velocity',
            return_obspy_stream=True, receiver_id=station)
        records = []
        for phase in control.shared.PHASES:
            if phase not in entry:
                continue
            trace = read(entry[phase])[0]
            design = engine._forward_design_matrix(solver, greens, phase, trace, origin,
                meta['azimuth_deg'], engine._band_for_window(req, phase), 'velocity',
                engine._regional_processing_style(req))
            observed = engine._trace_array(trace, np)
            design, observed, delta = engine._resample_grid_fit_data(design, observed, trace.stats.delta, 2., np)
            assert np.isfinite(design).all() and np.isfinite(observed).all()
            records.append(dict(phase=phase, design=design, observed=observed, delta_s=delta))
        engine._apply_trace_weights(station, records, meta, req, np)
        n, d, e = np.zeros(len(points)), np.zeros(len(points)), 0.
        for record in records:
            rn, rd, re = channel_terms(engine, coefficients, record['design'], record['observed'], record['delta_s'])
            n += rn
            d += rd
            e += re
        per_station[station] = n, d, e
    return points, per_station


def evaluate_depth(arguments):
    source, output, model, depth = arguments
    destination = output/model/f'depth_{depth:02d}km.json'
    if destination.exists():
        return json.loads(destination.read_text())
    started = time.monotonic()
    manifest = json.loads((output/'manifest.json').read_text())
    points, station_terms = prepare_waveforms(source, model, depth)
    observations = [PolarityObservation(**item) for item in json.loads(
        (source/'inputs/polarities'/f'depth_{depth:02d}km.json').read_text())]
    amplitudes, _ = _candidate_arrays(points, observations, np)
    signs = np.sign(amplitudes).astype(np.int8)
    signs[np.abs(amplitudes) <= 1.e-6] = 0
    measured = np.asarray([item.sign for item in observations])
    confidence = np.asarray([abs(item.effective_score) for item in observations])
    costs = .5*(1.-signs*measured)*confidence
    total_cost = costs.sum(axis=1)
    total_n = sum(item[0] for item in station_terms.values())
    total_d = sum(item[1] for item in station_terms.values())
    total_e = sum(item[2] for item in station_terms.values())
    rows = []
    folds = [dict(id='all', members=[])] + [g for g in manifest['groups'] if g['polarity_stations']]
    for group in folds:
        held = [station_terms[name] for name in group['members'] if name in station_terms]
        hn = sum((item[0] for item in held), np.zeros(len(points)))
        hd = sum((item[1] for item in held), np.zeros(len(points)))
        he = sum(item[2] for item in held)
        test = np.asarray([i for i, obs in enumerate(observations) if obs.station in group['members']], dtype=int)
        train_n, train_d, train_e = total_n-hn, total_d-hd, total_e-he
        train_q = float(confidence.sum()-confidence[test].sum())
        mismatch = (total_cost-costs[:, test].sum(axis=1))/train_q
        for weight in WEIGHTS:
            best, moment, vr, objective = winner(train_n, train_d, train_e, mismatch, weight)
            test_sse = he-2.*moment*hn[best]+moment**2*hd[best]
            rows.append(dict(fold=group['id'], weight=weight, depth_km=depth,
                sdr=points[best].tolist(), scalar_moment_nm=moment, waveform_vr=vr, objective=objective,
                polarity_misfit=float(mismatch[best]), training_waveform_energy=train_e,
                training_polarity_count=len(observations)-len(test),
                predictions=[dict(station=observations[i].station, observed=int(measured[i]),
                    predicted=int(signs[best, i]), confidence=float(confidence[i]),
                    amplitude=float(amplitudes[best, i])) for i in test],
                heldout_waveform_vr=float(1.-test_sse/he) if he else None))
    # Independent check against all 30 saved native grid searches (two objectives).
    checks = []
    engine = InversionEngine()
    for mode, weight in [('waveforms', 0.), ('joint', .5)]:
        native = json.loads((source/'union'/model/mode/f'depth_{depth:02d}km/grid_result.json').read_text())['best_solution']
        actual = next(row for row in rows if row['fold'] == 'all' and row['weight'] == weight)
        np.testing.assert_allclose(actual['waveform_vr'], native['variance_reduction'], atol=2.e-10, rtol=0.)
        expected_j = native.get('joint_misfit', 1.-native['variance_reduction'])
        np.testing.assert_allclose(actual['objective'], expected_j, atol=2.e-10, rtol=0.)
        angle = kagan_angle(actual['sdr'], [native[f'{key}_deg'] for key in ('strike', 'dip', 'rake')], engine)
        if angle > .001:
            raise RuntimeError(f'Unexpected native mechanism discrepancy: {model}/{depth}/{mode}: {angle}')
        checks.append(dict(mode=mode, kagan_deg=angle, vr_difference=actual['waveform_vr']-native['variance_reduction']))
    payload = dict(model=model, depth_km=depth, rows=rows, native_checks=checks,
                   seconds=time.monotonic()-started)
    write_json(destination, payload)
    print(f'{model} {depth:02d} km: {len(folds)-1} holdouts, native checks passed ({payload["seconds"]:.1f}s)', flush=True)
    return payload


def bootstrap_difference(folds, reference, seed=826):
    """Paired physical-site bootstrap; conditional on this event and mask."""
    by_id = {row['fold']: row for row in reference}
    differences, weights = [], []
    for row in folds:
        first, second = row['predictions'], by_id[row['fold']]['predictions']
        assert [p['station'] for p in first] == [p['station'] for p in second]
        differences.append(sum(p['confidence']*(int(p['observed'] == p['predicted'])
                            - int(q['observed'] == q['predicted'])) for p, q in zip(first, second)))
        weights.append(sum(p['confidence'] for p in first))
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(folds), size=(10000, len(folds)))
    boot = np.asarray(differences)[samples].sum(axis=1)/np.asarray(weights)[samples].sum(axis=1)
    return np.percentile(boot, [2.5, 97.5]).tolist()


def summarize(output):
    engine = InversionEngine()
    all_rows = []
    for path in sorted(output.glob('*/depth_*km.json')):
        data = json.loads(path.read_text())
        all_rows.extend(dict(model=data['model'], **row) for row in data['rows'])
    best = {}
    for row in all_rows:
        key = row['model'], row['fold'], row['weight']
        if key not in best or row['objective'] < best[key]['objective']:
            best[key] = row
    write_json(output/'best_by_fold.json', list(best.values()))
    summary = []
    for model in control.MODELS:
        reference = [row for (m, f, w), row in best.items() if m == model and f != 'all' and w == 0.]
        for weight in WEIGHTS:
            full = best[model, 'all', weight]
            folds = [row for (m, f, w), row in best.items() if m == model and f != 'all' and w == weight]
            predictions = [p for row in folds for p in row['predictions']]
            q = np.asarray([p['confidence'] for p in predictions])
            correct = np.asarray([p['observed'] == p['predicted'] for p in predictions])
            angle = [kagan_angle(row['sdr'], full['sdr'], engine) for row in folds]
            summary.append(dict(model=model, weight=weight, full=full,
                heldout_count=len(predictions), heldout_correct=int(correct.sum()),
                heldout_weighted_accuracy=float(q@correct/q.sum()),
                heldout_nodal_count=sum(p['predicted'] == 0 for p in predictions),
                paired_accuracy_difference_95ci=bootstrap_difference(folds, reference),
                holdout_kagan_deg=dict(median=float(np.median(angle)), maximum=float(max(angle)),
                                      p90=float(np.percentile(angle, 90))),
                holdout_depths_km={str(d): sum(row['depth_km'] == d for row in folds) for d in control.DEPTHS},
                wrong_predictions=[dict(fold=row['fold'], **p) for row in folds for p in row['predictions']
                                   if p['observed'] != p['predicted']]))
    write_json(output/'summary.json', summary)
    return summary


def plot_summary(output, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for model, color, label in [('cus_1d', 'tab:blue', 'Fixed CUS 1D'), ('crust1_paths', 'tab:orange', 'CRUST1.0 paths')]:
        rows = [row for row in summary if row['model'] == model]
        x = [row['weight'] for row in rows]
        axes[0, 0].plot(x, [100*row['full']['waveform_vr'] for row in rows], 'o-', color=color, label=label)
        axes[0, 1].plot(x, [100*(1.-row['full']['polarity_misfit']) for row in rows], 'o--', color=color)
        axes[0, 1].plot(x, [100*row['heldout_weighted_accuracy'] for row in rows], 's-', color=color, label=label)
        axes[1, 0].plot(x, [row['holdout_kagan_deg']['median'] for row in rows], 'o-', color=color, label=label)
        axes[1, 0].plot(x, [row['holdout_kagan_deg']['p90'] for row in rows], ':', color=color)
        axes[1, 1].plot(x, [row['full']['depth_km'] for row in rows], 'o-', color=color)
    titles = ['Full-data waveform VR', 'P agreement: training (dashed), held-out (solid)',
              'Holdout rotation from full-data DC (solid median, dotted P90)', 'Best full-data depth']
    labels = ['VR (%)', 'Confidence-weighted agreement (%)', 'Kagan angle (degrees)', 'Depth (km)']
    for ax, title, label in zip(axes.flat, titles, labels):
        ax.set(xlabel='Polarity objective weight', ylabel=label, title=title)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle('2012 Bellmont: fixed channels, waveform settings and 2-30 km depth search\n'
                 'Station holdouts exclude all colocated waveforms and P polarities', fontsize=13)
    fig.savefig(output/'validation_summary.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, len(WEIGHTS), figsize=(13, 5.3), constrained_layout=True)
    for i, model in enumerate(control.MODELS):
        for j, weight in enumerate(WEIGHTS):
            row = next(r for r in summary if r['model'] == model and r['weight'] == weight)
            ax, full = axes[i, j], row['full']
            ax.add_collection(beach(full['sdr'], xy=(0, 0), width=1.7, linewidth=.8,
                                    facecolor='tab:blue' if i == 0 else 'tab:orange'))
            ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal')
            ax.axis('off')
            ax.set_title(f'w={weight:g}\n'+('/'.join(f'{v:g}' for v in full['sdr']))+f"\n{full['depth_km']} km", fontsize=10)
            ax.text(0, -1.2, f"VR {100*full['waveform_vr']:.1f}%\nHeld-out P {row['heldout_correct']}/{row['heldout_count']}",
                    ha='center', fontsize=10)
        axes[i, 0].text(-1.15, 0, 'Fixed CUS 1D' if i == 0 else 'CRUST1.0 paths', rotation=90, va='center')
    fig.suptitle('Weight sensitivity (full-data mechanisms); P counts are independent station-holdout predictions')
    fig.savefig(output/'mechanism_sweep.png', dpi=170, bbox_inches='tight')
    plt.close(fig)


def native_holdout_checks(source, output):
    """Check actual withheld-data native searches, not only full-data fits."""
    engine = InversionEngine()
    manifest = json.loads((output/'manifest.json').read_text())
    group = next(g for g in manifest['groups'] if 'NM.OLIL.--' in g['members'])
    index = json.loads((source/'inputs/window_index.json').read_text())
    index = {name: entry for name, entry in index.items() if name not in group['members']}
    depth = 20
    observations = json.loads((source/'inputs/polarities/depth_20km.json').read_text())
    observations = [row for row in observations if row['station'] not in group['members']]
    for model in control.MODELS:
        directory = output/'native_holdout_checks'/model
        destination = directory/'result.json'
        if destination.exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory/'polarities.json', observations)
        req = control.make_request(source, model, depth, 'union', 'joint')
        req = replace(req, extra_options=dict(req.extra_options,
                      polarity_observations_path=str(directory/'polarities.json')))
        native = engine._run_instaseis_grid_search(req, directory, database=control.solver_for(req), window_index=index)
        expected = next(row for row in json.loads((output/model/'depth_20km.json').read_text())['rows']
                        if row['fold'] == group['id'] and row['weight'] == .5)
        actual = native['best_solution']
        np.testing.assert_allclose(actual['joint_misfit'], expected['objective'], atol=2.e-10, rtol=0.)
        np.testing.assert_allclose(actual['variance_reduction'], expected['waveform_vr'], atol=2.e-10, rtol=0.)
        angle = kagan_angle(expected['sdr'], [actual[f'{key}_deg'] for key in ('strike', 'dip', 'rake')], engine)
        assert angle < .001
        assert not (set(group['members']) & {row['station'] for row in native['used_windows']})
        write_json(destination, dict(fold=group['id'], depth_km=depth, native=native, kagan_deg=angle))
        print(f'Native holdout verified: {model}, {group["id"]}', flush=True)


def snapshot(source):
    return {str(path.relative_to(source)): control.sha256(path) for path in sorted(source.rglob('*')) if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    started = time.monotonic()
    before = snapshot(args.source)
    index = json.loads((args.source/'inputs/window_index.json').read_text())
    qc = [row for row in json.loads((control.PATHS/'polarities/nm609594/polarity_qc.json').read_text()) if row['accepted']]
    manifest = dict(version=VERSION, source=str(args.source), weights=list(WEIGHTS),
        depths_km=list(control.DEPTHS), groups=physical_groups(index, qc),
        source_sha256=before, script_sha256=control.sha256(__file__),
        primary_weight=.5, bootstrap_seed=826,
        settings='Fixed union 39 windows; 2-10 s velocity; 2 Hz; +/-10 s waveform CC; 5-degree DC grid.',
        limitations=['Mask selected before holdout: validation is conditional on preselected channels.',
            'Common fixed-CUS takeoff geometry; not a test of 3D P ray uncertainty.',
            'Single event; nearby sites are spatially correlated. Bootstrap omits shared systematic errors.',
            'Weight 0.5 is the prespecified primary joint result; the sweep is sensitivity, not test-set tuning.',
            'Held-out waveform VR profiles its lag using held-out data; held-out polarity prediction does not.',
            'No weight=1 endpoint: pure polarity has no unique moment and many tied mechanisms.'])
    path = args.output/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError('Inputs or code changed; use a fresh output directory.')
    write_json(path, manifest)
    tasks = [(args.source, args.output, model, depth) for model in control.MODELS for depth in control.DEPTHS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_depth, task) for task in tasks]
        for future in as_completed(futures):
            future.result()
    native_holdout_checks(args.source, args.output)
    summary = summarize(args.output)
    plot_summary(args.output, summary)
    assert snapshot(args.source) == before, 'Original controlled experiment changed!'
    write_json(args.output/'provenance.json', dict(seconds=time.monotonic()-started,
        original_files_verified_unchanged=len(before), native_full_data_checks=60,
        native_holdout_checks=2, folds=sum(bool(g['polarity_stations']) for g in manifest['groups'])))
    for row in summary:
        print(row['model'], row['weight'], row['full']['sdr'], row['full']['depth_km'],
              row['heldout_correct'], row['heldout_count'], row['heldout_weighted_accuracy'], flush=True)


if __name__ == '__main__':
    main()
