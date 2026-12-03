#!/usr/bin/env python3
"""Validate and report the audited CRUST1.0/PyFK joint depth searches."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from pyfocal.services.project import load_project
from stage_illinois_candidates import EVENTS, ROOT, write_json
from stage_illinois_path_polarities import DEFAULT_OUTPUT
from run_illinois_crust1_joint import DEPTHS


def validate(result, directory):
    assert result['depths_km'] == list(DEPTHS)
    assert len(result['depth_results']) == 15
    assert result['minimum_correlation'] >= .5-1.e-12
    iteration = result['selection_history'][-1]['iteration']
    selected = {tuple(key) for key in result['selected_windows']}
    reference_weights = None
    for depth in DEPTHS:
        grid = json.loads((directory/f'selection_{iteration:02d}/depth_{depth:02d}km/grid_result.json').read_text())
        assert {(row['station'], row['window']) for row in grid['used_windows']} == selected
        weights = {(row['station'], row['window']): row['weight'] for row in grid['used_windows']}
        if reference_weights is None:
            reference_weights = weights
        else:
            assert weights == reference_weights
        best = grid['best_solution']
        np.testing.assert_allclose(best['joint_misfit'], .5*(1.-best['variance_reduction'])+.5*best['polarity_misfit'], atol=1.e-12)
        assert grid['synthetic_kind'] == 'velocity'
        assert grid['forward_solver'] == 'pyfk'
        assert grid['forward_model_provenance']['mode'] == 'crust1_path_average'
    minimum = min(row['best_solution']['joint_misfit'] for row in result['depth_results'])
    np.testing.assert_allclose(minimum, result['best_solution']['joint_misfit'], atol=1.e-12)
    project = load_project(Path(result['project']))
    assert project.inversion_dir == directory/'best'
    index = json.loads((project.inversion_dir/'window_index.json').read_text())
    assert {(sta, phase) for sta, entry in index.items() for phase in ('Regional_z', 'Regional_r', 'Regional_t') if phase in entry} == selected
    assert all(Path(entry[phase]).exists() for entry in index.values() for phase in ('Regional_z', 'Regional_r', 'Regional_t') if phase in entry)
    assert list(directory.glob('waveform_fits_*.png'))


def sdr(solution):
    return '/'.join(f'{solution[key]:g}' for key in ('strike_deg', 'dip_deg', 'rake_deg'))


def figures(output, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach
    from pyfocal.services.polarity import predicted_first_motion

    by_id = {row['event_id']: row for row in results}
    fig, axes = plt.subplots(3, 3, figsize=(11., 12.), layout='constrained')
    for ax, (event_id, label) in zip(axes.flat, EVENTS):
        row = by_id.get(event_id)
        if row is None or row.get('status') != 'complete':
            ax.axis('off'); ax.text(.5, .5, label+'\nNot complete', ha='center', transform=ax.transAxes); continue
        best = row['best_solution']
        ax.add_collection(beach([best[k] for k in ('strike_deg', 'dip_deg', 'rake_deg')], xy=(0., 0.), width=150., facecolor='C0', linewidth=.7))
        ax.set(xlim=(-105, 105), ylim=(-115, 105), aspect='equal'); ax.axis('off')
        ax.set_title(label+'\n'+sdr(best), fontsize=11)
        polarity = best['polarity']
        ax.text(0., -90., f"{row['best_depth_km']:g} km | Mw {best['moment_magnitude']:.2f} | VR {100*best['variance_reduction']:.1f}%\n"
                f"P {polarity['agreement_count']}/{polarity['observation_count']} | {row['channel_count']} channels", ha='center', va='top', fontsize=9)
        # Separate first-motion appraisal at the best model/depth.
        observations = json.loads((output/'inversions'/event_id/'ray_geometry'/f"depth_{row['best_depth_km']:02d}km.json").read_text())
        pfig, pax = plt.subplots(figsize=(9., 7.), layout='constrained')
        pax.add_collection(beach([best[k] for k in ('strike_deg', 'dip_deg', 'rake_deg')], xy=(0., 0.), width=200., facecolor='.85', linewidth=.8, zorder=1))
        labels = []
        for observation in observations:
            angle = observation['takeoff_angle_deg']; azimuth = observation['azimuth_deg']
            if angle > 90.: angle = 180.-angle; azimuth += 180.
            radius = 100.*np.sqrt(2.)*np.sin(np.deg2rad(angle)/2.)
            x, y = radius*np.sin(np.deg2rad(azimuth)), radius*np.cos(np.deg2rad(azimuth))
            positive = observation['polarity_score'] > 0.
            expected = predicted_first_motion(best['strike_deg'], best['dip_deg'], best['rake_deg'], observation['azimuth_deg'], observation['takeoff_angle_deg'])
            matched = expected == (1 if positive else -1)
            pax.scatter(x, y, marker='^' if positive else 'v', s=45, facecolor='C0' if positive else 'C1', edgecolor='black' if matched else 'red', linewidth=1.3, zorder=4)
            if len(observations) <= 20: labels.append((x, y, observation['station']))
        for side in (-1, 1):
            subset = sorted((item for item in labels if (1 if item[0] >= 0. else -1) == side), key=lambda item: item[1])
            positions = np.linspace(-100., 100., len(subset)) if len(subset) > 1 else [item[1] for item in subset]
            for (x, y, station), label_y in zip(subset, positions):
                pax.annotate(station, xy=(x, y), xytext=(side*112., label_y),
                    ha='left' if side > 0 else 'right', va='center', fontsize=6.5, zorder=5,
                    arrowprops=dict(arrowstyle='-', color='.55', lw=.4))
        pax.set(xlim=(-170, 170), ylim=(-120, 120), aspect='equal'); pax.axis('off')
        pax.set_title(label+f" | {row['best_depth_km']} km\n"+sdr(best)+' | up: blue triangles; down: orange triangles\nRed outline: predicted sign mismatch', fontsize=11)
        pfig.savefig(output/'inversions'/event_id/'polarity_beachball.png', dpi=160); plt.close(pfig)
    fig.suptitle('Audited PhaseNet+ + 2-10 s velocity | PyFK / CRUST1.0 paths\nDepths 2:2:30 km; CC >=0.5; joint objective 50% waveform + 50% polarity', fontsize=13)
    fig.savefig(output/'mechanism_overview.png', dpi=160); plt.close(fig)
    for metric, ylabel in [('joint_misfit', 'Joint misfit (lower is better)'), ('variance_reduction', 'Waveform VR (%)')]:
        fig, axes = plt.subplots(3, 3, figsize=(12., 10.), layout='constrained')
        for ax, (event_id, label) in zip(axes.flat, EVENTS):
            row = by_id.get(event_id); ax.set_title(label)
            if not row or row.get('status') != 'complete': continue
            values = [entry['best_solution'][metric]*(100. if metric == 'variance_reduction' else 1.) for entry in row['depth_results']]
            ax.plot(DEPTHS, values, 'o-', color='C0', ms=3)
            ax.axvline(row['best_depth_km'], color='.5', ls='--', lw=.7)
            ax.set(xlabel='Depth (km)', ylabel=ylabel); ax.grid(alpha=.2)
        fig.suptitle('Fixed selected channels and station weights across depths; dashed = minimum joint misfit')
        fig.savefig(output/f'{metric}_depth_overview.png', dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args(); output = args.output.resolve()
    results = []
    for event_id, label in EVENTS:
        directory = output/'inversions'/event_id
        if (directory/'summary.json').exists():
            row = json.loads((directory/'summary.json').read_text()); validate(row, directory); results.append(row)
        elif (directory/'failure.json').exists(): results.append(json.loads((directory/'failure.json').read_text()))
    if args.require_complete and (len(results) != 9 or any(row['status'] != 'complete' for row in results)):
        raise RuntimeError('All nine completed, validated inversions are required.')
    audits = [row for path in (output/'polarities').glob('*/previous_sign_audit.json') for row in json.loads(path.read_text())]
    accepted_audits = [row for row in audits if row['previously_accepted']]
    assert all(row.get('waveform_sign_verifiable') and row.get('sign_mismatch') is False for row in accepted_audits)
    flip = json.loads((output/'flip_control/results.json').read_text()) if (output/'flip_control/results.json').exists() else []
    picks = [json.loads(path.read_text()) for path in (output/'polarities').glob('*/complete.json')]
    accepted = [row for path in (output/'polarities').glob('*/polarity_qc.json')
                for row in json.loads(path.read_text()) if row.get('accepted')]
    assert len(accepted) == sum(row['accepted_count'] for row in picks)
    assert all(abs(row['polarity_score']) > .5 and row['phase_probability'] >= .3
               and row['snr'] >= 2. and abs(row['pick_residual_s']) <= 5.
               and row['staged_vertical_signed_correlation'] >= .995 for row in accepted)
    if args.require_complete:
        assert len(flip) == 9 and all(row['passed'] for row in flip)
    sources = {name: sum(row['source_type'] == name for row in accepted)
               for name in ('broadband', 'short_period', 'raspberryshake')}
    write_json(output/'inversion_summary.json', results)
    files = ['src/pyfocal/services/polarity_inputs.py', 'src/pyfocal/services/path_rays.py',
        'src/pyfocal/services/inversion.py', 'src/pyfocal/services/forward.py', 'src/pyfocal/services/path_models.py',
        'scripts/stage_illinois_path_polarities.py', 'scripts/run_illinois_crust1_joint.py', 'scripts/eqnet_phaseplus_predict.py']
    write_json(output/'provenance.json', dict(settings=json.loads((output/'run_manifest.json').read_text()),
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
        versions={name: importlib.metadata.version(name) for name in ('pyfocal', 'pyfk', 'obspy', 'numpy', 'scipy')},
        audited_old_channel_count=len(audits), audited_old_accepted_count=len(accepted_audits),
        audited_old_accepted_waveform_signs_verified=len(accepted_audits),
        previous_sign_mismatch_count=sum(row.get('sign_mismatch') is True for row in audits),
        new_accepted_polarities=len(accepted), new_accepted_by_source=sources,
        new_accepted_positive_down_channels=[row['original_vertical_id'] for row in accepted if row['vertical_dip_deg'] > 0.],
        flip_control=flip))
    lines = ['PYFOCAL: AUDITED POLARITIES + CRUST1.0 PATH-MODEL DEPTH SEARCH', '',
        'All nine original IL candidates. Velocity (m/s), 2-10 s, broadband waveforms <250 km.',
        'Rayleigh Z/R distance/3.3 km/s; Love T distance/3.6 km/s; -15/+20 s windows; synthetic shifts +/-10 s.',
        'Processing: same SLU-style window, linear detrend, 10% taper, causal 3-pole HP 0.1 and LP 0.5 Hz.',
        'PyFK: dt 0.25 s, npt 2048, flattened layered Earth; CRUST1.0 paths sampled every 10 km.',
        'Path-averaged named solid-layer thicknesses and thickness-weighted Vp/Vs/density; not full 3-D propagation.',
        'CRUST1 mantle continued to 60 km, then deep CUS model; depth-specific P rays use the same flattened models.',
        'Depths 2,4,...,30 km. 5-degree SDR grid. Positive scalar moment profiled; inverse station-energy weighting.',
        'Only CC >=0.5 channels retained; one common channel/weight set at all 15 depths after selection converges.',
        'Selection is initialized by waveform-only new path-model catalog-depth CC screening, not old CUS masks.',
        'If that screen rejects all channels, use an all-window full-depth joint pass before pruning; CC stays >=0.5.',
        'J = 0.5*(1 - waveform VR) + 0.5*confidence-weighted P mismatch.',
        'P confidence weight abs(score)*P probability; incorrect sign=1, nodal=0.5. Waveform VR remains separate.', '',
        'POLARITY AUDIT', '',
        f"Audited {len(audits)} previous staged channels, including {sum(r['previously_accepted'] for r in audits)} previously accepted observations.",
        f"Dip/signed-gain bookkeeping AND actual staged-array sign mismatches: {sum(r.get('sign_mismatch') is True for r in audits)}.",
        'SEED dip -90 is up; +90 is down. Negative response sensitivity supplies a separate sign reversal.',
        'Unknown/ambiguous vertical metadata are rejected. Numbered axes are explicitly rotated into ZNE.',
        'All previously accepted picks have verifiable raw-versus-staged sample signs, not just matching flags.',
        'Vertical-only channels remain usable: EQNet fills absent input components with zeros.',
        'No response deconvolution before picking. Full triplets are relatively gain-equalized before metadata rotation.',
        'PhaseNet+ score = P(up)-P(down); abs(score)>0.5, P probability>=0.3, onset RMS SNR>=2, model residual<=5 s.',
        'Retain one colocated observation; conflicting confident colocated signs are rejected for manual review.',
        f"Accepted after rerun and QC: {sum(row['accepted_count'] for row in picks)}.",
        f"Accepted by source: {sources}.",
        'Accepted positive-down sensors (corrected before inference): '+', '.join(row['original_vertical_id'] for row in accepted if row['vertical_dip_deg'] > 0.)+'.',
        f"Sign-reversal diagnostic: {sum(row['passed'] for row in flip)}/{len(flip)} representative cases passed.", '',
        'RESULTS', '']
    for row in results:
        lines.extend([row.get('label', row['event_id'])+' ['+row['event_id']+']', '-'*70])
        if row['status'] != 'complete': lines.append('FAILED: '+row['error']); continue
        best = row['best_solution']; p = best['polarity']; stage = row['polarity_staging']
        components = Counter(phase.rsplit('_', 1)[-1].upper() for _, phase in row['selected_windows'])
        lines.extend([f"SDR {sdr(best)}; best depth {row['best_depth_km']} km; Mw {best['moment_magnitude']:.2f}.",
            f"Weighted waveform VR {100*best['variance_reduction']:.2f}%; joint J {best['joint_misfit']:.4f}.",
            f"P agreement {p['agreement_count']}/{p['observation_count']}; old accepted count {stage['old_accepted_count']}.",
            f"Accepted P sources: {stage['accepted_by_source']}.",
            f"Waveforms: {row['station_count']} station IDs, {row['channel_count']} channels; min CC {row['minimum_correlation']:.4f}.",
            f"Retained component counts Z/R/T: {components['Z']}/{components['R']}/{components['T']}; missing components are not fitted.",
            f"Project: {row['project']}", f"Fits: {output/'inversions'/row['event_id']/'waveform_fits_01.png'}"])
        if row['best_depth_km'] in (2, 30): lines.append('CAUTION: optimum at search boundary; depth not resolved within requested range.')
        if row['channel_count'] < 6 or row['polarity_count'] < 4: lines.append('CAUTION: sparse waveform/polarity constraints; mechanism nonuniqueness is important.')
        if row['excluded_waveform_stations']: lines.append('Waveform amplitude-QC exclusion: '+', '.join(row['excluded_waveform_stations'])+'; raw polarity still eligible.')
        if row.get('seed_strategy') == 'all_windows_full_depth_joint_fallback': lines.append('Catalog screening rejected all channels: initialized selection with a full-depth joint pass on all windows.')
        lines.append('')
    lines.extend(['INTERPRETATION / FILES', '',
        'These are in-sample, model-dependent DC tests, not unique or independently validated source determinations.',
        'In-sample CC pruning can raise VR; new versus previous runs differ in model, ray geometry, P QC and data selection.',
        'The 35 s regional windows may contain body waves at the closest stations; labels do not guarantee pure surface waves.',
        'Do not interpret their VR differences as an isolated test of the 3-D structural correction.',
        'Raspberry Shake timing/installation quality and automatic first motions still merit manual review.',
        'Lyons may be anthropogenic/non-DC and has very sparse first-motion coverage.',
        'polarities/<event>/previous_sign_audit.json: old sign audit; polarity_qc.json: new accepted/rejected picks.',
        'polarities/<event>/previous_pick_comparison.json: old/new retained sign and pick-time comparison.',
        'polarities/<event>/raw_pick_qc_*.png: paginated unfiltered, positive-up first-motion appraisal.',
        'inversions/<event>/waveform_fits_*.png, depth_profile.png, polarity_beachball.png, mechanism.png.',
        'inversions/<event>/best/project.pyfocal.json: open in the PyFocal GUI.',
        'All original inversion runs remain unchanged.'])
    (output/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    figures(output, results)
    print(f'Validated {sum(row["status"] == "complete" for row in results)}/9 inversions. Report: {output/"RESULTS.txt"}')


if __name__ == '__main__': main()
