#!/usr/bin/env python3
"""Report saved Marine IGUANA inversions with the strict 10–20 s filter.

This script reads saved fit products; it never changes the gate, models, or source
solution. It deliberately writes into corrected_10-20s rather than the earlier
Butterworth result directory.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from obspy.imaging.beachball import aux_plane, beach

from report_marine_iguana_surface_inversion import runtime_metadata, tensor_angle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s'
PHASES = [('Rayleigh_z', 'Rayleigh', 'Z', '#176891'),
          ('Love_t', 'Love', 'T', '#793e8d')]
OBS_COLOR = '#253747'
SYN_COLOR = '#da722d'


def read_json(path):
    return json.loads(Path(path).read_text())


def sdr(best, digits=0):
    return '/'.join(f'{best[key]:.{digits}f}' for key in ('strike_deg', 'dip_deg', 'rake_deg'))


def pick_path(output, *names):
    for name in names:
        path = output/name
        if path.exists():
            return path
    raise FileNotFoundError(f'None of {names!r} exists in {output}')


def collect_cases(output, summary):
    cases = {}
    for path in sorted((output/'inversions').glob('*/grid_search.json')):
        result = read_json(path)
        best = result['best_solution']
        alignment = result.get('surface_time_alignment', {})
        limit = float(alignment.get('effective_max_shift_s', 0) or 0)
        shifts = alignment.get('best_solution_shifts', [])
        cases[path.parent.name] = dict(
            label=path.parent.name, depth_km=result['source_depth_km'],
            station_count=result['station_count'], phase_window_count=result['waveform_count'],
            strike_deg=best['strike_deg'], dip_deg=best['dip_deg'], rake_deg=best['rake_deg'],
            moment_magnitude=best['moment_magnitude'], scalar_moment_nm=best['scalar_moment_nm'],
            variance_reduction_percent=100*best['variance_reduction'],
            tensor_cosine_angle_to_primary_deg=tensor_angle(best, summary['primary_solution']),
            lag_limit_s=limit,
            lags_at_limit=sum(abs(float(row['shift_s'])) >= limit-.01 for row in shifts) if limit else 0,
            weighting=result.get('trace_weighting', {}).get('mode', 'unknown'),
            elapsed_seconds=result.get('elapsed_seconds'),
            grid_step_deg=result.get('grid', {}).get('strike_step_deg'),
            result_file=str(path.relative_to(output)),
        )
    expected = set(summary.get('cases', []))
    if not expected.issubset(cases):
        raise ValueError(f'Missing saved inversion files: {sorted(expected-set(cases))}')
    if summary['primary_case'] not in cases:
        raise ValueError('Primary case is missing')
    return cases



def find_competing_solution(output, primary_case):
    """Locate the best opposite dip-slip branch among saved primary candidates."""
    path = output/'inversions'/primary_case/'grid_search.json'
    result = read_json(path); best = result['best_solution']
    direction = np.sin(np.radians(best['rake_deg']))
    candidates = [(rank+1, row) for rank, row in enumerate(result.get('top_solutions', []))
                  if np.sin(np.radians(row['rake_deg']))*direction < -.25]
    if not candidates:
        return None
    rank, candidate = max(candidates, key=lambda item: item[1]['variance_reduction'])
    comparison = dict(source_result_file=str(path.relative_to(output)), source_candidate_rank=rank,
        saved_top_candidate_count=len(result['top_solutions']),
        selection_rule='Highest variance reduction among saved top candidates with sin(rake)*sin(primary rake)<-0.25; opposite dip-slip branch.',
        competing_solution=candidate, primary_solution=best,
        delta_variance_reduction_percentage_points=100*(best['variance_reduction']-candidate['variance_reduction']),
        tensor_cosine_angle_to_primary_deg=tensor_angle(candidate, best),
        common_assumptions='Same selected observations, weights, source depth, path profiles, Green functions, strict filter, and bounded correlation-selected phase-lag rule.',
        interpretation='A close competing faulting family under unchanged assumptions; not a confidence interval or formal significance test.')
    omission_path = output/'inversions/omit_G03/grid_search.json'
    if omission_path.exists():
        omission = read_json(omission_path)
        same_sdr = all(abs(omission['best_solution'][key]-candidate[key]) < 1e-8 for key in ('strike_deg', 'dip_deg', 'rake_deg'))
        if same_sdr:
            primary_lags = {(row['station'], row['window']): row['shift_s'] for row in result['surface_time_alignment']['best_solution_shifts']}
            other_lags = {(row['station'], row['window']): row['shift_s'] for row in omission['surface_time_alignment']['best_solution_shifts']}
            common = sorted(primary_lags.keys() & other_lags.keys())
            differences = [dict(station=station, phase=phase, primary_shift_s=primary_lags[(station, phase)],
                same_tensor_omission_shift_s=other_lags[(station, phase)],
                difference_s=other_lags[(station, phase)]-primary_lags[(station, phase)]) for station, phase in common]
            comparison['same_tensor_omission_lag_comparison'] = dict(
                reference_file=str(omission_path.relative_to(output)), common_window_count=len(common),
                count_absolute_difference_at_least5_s=sum(abs(row['difference_s'])>=5.-1e-8 for row in differences),
                maximum_absolute_difference_s=max(abs(row['difference_s']) for row in differences), windows=differences,
                note='The omission winner has the same strike/dip/rake as the saved competing candidate. Signed per-window correlation lag selection is invariant to positive scalar moment and positive station weight. Retained observed windows, models, and depth are unchanged.')
    (output/'competing_solution.json').write_text(json.dumps(comparison, indent=2)+'\n')
    return comparison


def plot_beachball(output, summary, primary):
    best = summary['primary_solution']
    auxiliary = summary.get('auxiliary_plane')
    if not auxiliary:
        values = aux_plane(best['strike_deg'], best['dip_deg'], best['rake_deg'])
        auxiliary = dict(zip(('strike_deg', 'dip_deg', 'rake_deg'), map(float, values)))
    fig = plt.figure(figsize=(9, 5.5), layout='constrained')
    grid = fig.add_gridspec(1, 2, width_ratios=(1.05, 1.15))
    ax = fig.add_subplot(grid[0])
    collection = beach([best[key] for key in ('strike_deg', 'dip_deg', 'rake_deg')],
                       xy=(0, 0), width=1.8, linewidth=1.3, facecolor='#337da3',
                       edgecolor='#253747')
    ax.add_collection(collection)
    ax.set(aspect='equal', xlim=(-1.15, 1.15), ylim=(-1.15, 1.15))
    ax.text(0, 1.05, 'N', ha='center', va='bottom', fontsize=12)
    ax.text(1.05, 0, 'E', ha='left', va='center', fontsize=12)
    ax.axis('off')
    ax = fig.add_subplot(grid[1]); ax.axis('off')
    ax.text(0, .93, 'Corrected 10–20 s joint trial', fontsize=15, weight='bold', va='top')
    ax.text(0, .80, f"Nodal plane 1: {sdr(best)}°\nNodal plane 2: {sdr(auxiliary, 1)}°",
            fontsize=14, linespacing=1.8, va='top')
    ax.text(0, .54, f"Mw {best['moment_magnitude']:.2f}\n"
            f"Weighted variance reduction {primary['variance_reduction_percent']:.1f}%\n"
            f"{summary['station_count']} stations · {summary['phase_window_count']} phase windows\n"
            f"Fixed depth {primary['depth_km']:.3f} km below sea level\n"
            f"Separate phase lags limited to ±{primary['lag_limit_s']:g} s",
            fontsize=11, linespacing=1.65, va='top')
    ax.text(0, .12, 'Strike / dip / rake; both planes describe the same tensor.\n'
            'Lower hemisphere, equal-area projection.\n'
            'Sensitivity tests below assess the source interpretation.',
            fontsize=9, color='.35', linespacing=1.5, va='top')
    fig.suptitle('Marine IGUANA · Fernandina · 2 March 2024', fontsize=14)
    fig.savefig(output/'trial_beachball.png', dpi=180)
    plt.close(fig)
    return auxiliary



def plot_competing_pair(output, summary, primary, competing):
    if not competing:
        return
    best = summary['primary_solution']; other = competing['competing_solution']
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.4), layout='constrained')
    for ax, best, title in zip(axes, (best, other), ('Fixed-depth primary trial', 'Same-assumption competitor')):
        ax.add_collection(beach([best[key] for key in ('strike_deg', 'dip_deg', 'rake_deg')],
            xy=(0, 0), width=1.7, linewidth=1.2, facecolor='#337da3', edgecolor=OBS_COLOR))
        ax.text(0, 1.01, 'N', ha='center', va='bottom', fontsize=9)
        label = f"{best['strike_deg']:g}/{best['dip_deg']:g}/{best['rake_deg']:+g}°"
        ax.set_title(f"{title}\nSDR {label} · Mw {best['moment_magnitude']:.2f}\n"
                     f"Weighted VR {100*best['variance_reduction']:.2f}%", fontsize=12)
        ax.set(aspect='equal', xlim=(-1.05, 1.05), ylim=(-.99, 1.17)); ax.axis('off')
    fig.suptitle('Marine IGUANA · corrected 10–20 s joint inversion', fontsize=15)
    fig.supxlabel(f"Same data and structure · fixed depth {primary['depth_km']:.3f} km · phase lags limited to ±{primary['lag_limit_s']:g} s\n"
                  f"Only {competing['delta_variance_reduction_percentage_points']:.2f} percentage points apart · exploratory waveform fits", fontsize=10)
    fig.savefig(output/'competing_mechanisms.png', dpi=180); plt.close(fig)


def arrays_for(arrays, row):
    prefix = row['station']+'_'+row['phase']+'_'
    return [np.asarray(arrays[prefix+key]) for key in ('time_s', 'observed', 'synthetic')]


def ordered_stations(fits):
    distance = {row['station']: row['distance_km'] for row in fits}
    return sorted(distance, key=distance.get)


def plot_sections(output, fits, summary, primary):
    stations = ordered_stations(fits)
    lookup = {(row['station'], row['phase']): row for row in fits}
    distance = {row['station']: row['distance_km'] for row in fits}
    fig, axes = plt.subplots(1, 2, figsize=(15, max(8, .31*len(stations)+1.6)),
                             sharey=True, layout='constrained')
    with np.load(output/'fitted_waveforms.npz') as arrays:
        for ax, (phase, name, component, _) in zip(axes, PHASES):
            count = 0
            for i, station in enumerate(stations):
                row = lookup.get((station, phase))
                if row is None:
                    continue
                times, observed, synthetic = arrays_for(arrays, row)
                divisor = max(np.max(np.abs(observed)), np.max(np.abs(synthetic)), 1e-30)
                ax.plot(times, i+.40*observed/divisor, color=OBS_COLOR, lw=.9)
                ax.plot(times, i+.40*synthetic/divisor, color=SYN_COLOR, lw=.9)
                ax.text(298, i-.1, f"CC {row['correlation']:.2f}", ha='right',
                        va='center', fontsize=6.8, color='.35')
                count += 1
            ax.set(xlim=(0, 300), ylim=(len(stations)-.3, -.7),
                   xlabel='Seconds after origin', title=f'{name} · {component} · {count} windows')
            ax.set_yticks(np.arange(len(stations)),
                          [f'{station}  {distance[station]:.0f} km' for station in stations], fontsize=8)
            ax.grid(axis='x', alpha=.20)
            ax.legend(handles=[Line2D([], [], color=OBS_COLOR, label='Observed'),
                               Line2D([], [], color=SYN_COLOR, label='Synthetic')],
                      fontsize=9, ncol=2, loc='upper center')
    best = summary['primary_solution']
    fig.suptitle(f"Marine IGUANA · corrected 10–20 s joint trial · fixed relocated depth {primary['depth_km']:.3f} km\n"
                 f"SDR {sdr(best)}° · Mw {best['moment_magnitude']:.2f} · "
                 f"weighted VR {primary['variance_reduction_percent']:.1f}%", fontsize=14)
    fig.supxlabel('Fitted phase-window samples · a shared amplitude divisor for each observed/synthetic pair\n'
                  f"One joint scalar moment; per-phase lags ≤{primary['lag_limit_s']:g} s · empty rows did not pass that component's gate",
                  fontsize=9)
    fig.savefig(output/'compact_waveform_section.png', dpi=160)
    plt.close(fig)


def plot_fit_pages(output, fits, summary, per_page=6):
    stations = ordered_stations(fits)
    lookup = {(row['station'], row['phase']): row for row in fits}
    pages = output/'individual_fits'; pages.mkdir(exist_ok=True)
    paths = []
    with np.load(output/'fitted_waveforms.npz') as arrays:
        for start in range(0, len(stations), per_page):
            group = stations[start:start+per_page]
            fig, axes = plt.subplots(len(group), 2, figsize=(14, 1.8*len(group)+1.1),
                                     squeeze=False, sharex='row', layout='constrained')
            for i, station in enumerate(group):
                distance = next(row['distance_km'] for row in fits if row['station'] == station)
                row_times = [arrays_for(arrays, lookup[(station, phase)])[0] for phase, _, _, _ in PHASES if (station, phase) in lookup]
                row_xlim = (min(times.min() for times in row_times)-10., max(times.max() for times in row_times)+10.)
                for j, (phase, name, component, _) in enumerate(PHASES):
                    ax = axes[i, j]
                    row = lookup.get((station, phase))
                    if row is None:
                        ax.text(.5, .5, f'{station} · {name}: not in passing selection',
                                transform=ax.transAxes, ha='center', va='center', fontsize=10, color='.45')
                        ax.set_yticks([])
                    else:
                        times, observed, synthetic = arrays_for(arrays, row)
                        ax.plot(times, observed*1e9, color=OBS_COLOR, lw=1.)
                        ax.plot(times, synthetic*1e9, color=SYN_COLOR, lw=1.)
                        ax.axvspan(times.min(), times.max(), color='#cadbe6', alpha=.16, zorder=-2)
                        ax.axhline(0, color='.5', lw=.5, alpha=.4)
                        ax.set_ylabel('Velocity (nm/s)', fontsize=8)
                        ax.set_title(f"{station} · {name} {component} · {distance:.0f} km · "
                            f"SNR {row['snr']:.1f} · CC {row['correlation']:.2f} · "
                            f"VR {100*row['variance_reduction']:.0f}% · lag {row['shift_s']:+g} s", fontsize=9)
                        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 3))
                    ax.set_xlim(*row_xlim); ax.grid(axis='x', alpha=.2); ax.tick_params(labelsize=8, labelbottom=True)
                    ax.set_xlabel('Seconds after origin', fontsize=8)
            fig.suptitle(f"Marine IGUANA · corrected 10–20 s joint fit · stations {start+1}–{start+len(group)}\n"
                         'Observed: dark blue · synthetic: orange · physical amplitudes; fitted support only, shared Z/T time zoom per station', fontsize=11)
            path = pages/f'waveform_fits_{start//per_page+1:02d}.png'
            fig.savefig(path, dpi=150); plt.close(fig); paths.append(path.relative_to(output))
    return paths


def plot_diagnostics(output, cases, fits, primary):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), layout='constrained')
    ax = axes[0, 0]
    labels = [name for name in ('joint_absolute', 'joint_5s', 'joint_10s', 'rayleigh_only', 'love_only') if name in cases]
    pretty = {'joint_absolute': 'Joint\nabsolute', 'joint_5s': 'Joint\n±5 s', 'joint_10s': 'Joint\n±10 s',
              'rayleigh_only': 'Rayleigh\nonly', 'love_only': 'Love\nonly'}
    bars = ax.bar(np.arange(len(labels)), [cases[name]['variance_reduction_percent'] for name in labels], color='#4381a1')
    for bar, name in zip(bars, labels):
        row = cases[name]
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                f"{bar.get_height():.1f}%\nΔMT {row['tensor_cosine_angle_to_primary_deg']:.0f}°", fontsize=8, ha='center')
    ax.set_xticks(np.arange(len(labels)), [pretty[name] for name in labels], fontsize=9)
    ax.set(ylim=(min(0, min((cases[name]['variance_reduction_percent'] for name in labels), default=0)-3), 100),
           ylabel='Weighted variance reduction (%)', title='Timing and phase subsets')
    ax.text(.02, .98, 'Phase-only fits use different observations', transform=ax.transAxes, va='top', fontsize=8, color='.4')
    ax = axes[0, 1]
    depths = sorted((row for name, row in cases.items() if name.startswith('depth_') or name == 'joint_5s'), key=lambda row: row['depth_km'])
    if len(depths) > 1:
        ax.plot([row['depth_km'] for row in depths], [row['variance_reduction_percent'] for row in depths], '-o', color='#4381a1')
        for row in depths:
            ax.annotate(f"{row['variance_reduction_percent']:.1f}%\nΔMT {row['tensor_cosine_angle_to_primary_deg']:.0f}°",
                        (row['depth_km'], row['variance_reduction_percent']), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=8)
        low = min(row['variance_reduction_percent'] for row in depths)
        high = max(row['variance_reduction_percent'] for row in depths)
        ax.set_ylim(low-2, high+4)
    else:
        ax.text(.5, .5, 'No depth-sensitivity cases saved', transform=ax.transAxes, ha='center')
    ax.set(xlabel='Fixed source depth below sea level (km)', ylabel='Weighted variance reduction (%)', title='Fixed-depth sensitivity')
    ax = axes[1, 0]
    omitted = sorted((row for name, row in cases.items() if name.startswith('omit_')), key=lambda row: row['label'])
    if omitted:
        x = np.arange(len(omitted))
        ax.bar(x, [row['tensor_cosine_angle_to_primary_deg'] for row in omitted], color='#8b6592')
        ax.set_xticks(x, [row['label'].replace('omit_', '') for row in omitted], rotation=90, fontsize=6.5)
        ax.set(ylabel='Tensor cosine angle to primary (°)', xlabel='Omitted station', title=f'Leave-one-station-out fits · {len(omitted)} tests')
        right = ax.twinx()
        right.plot(x, [row['variance_reduction_percent'] for row in omitted], 'o-', color='#dd8a3f', lw=.8, ms=3)
        right.axhline(primary['variance_reduction_percent'], color='#dd8a3f', ls=':', lw=.9)
        right.set_ylabel('Weighted variance reduction (%)', color='#a75e24')
    else:
        ax.text(.5, .5, 'No station-omission cases saved', transform=ax.transAxes, ha='center')
    ax = axes[1, 1]
    stations = ordered_stations(fits)
    lookup = {(row['station'], row['phase']): row for row in fits}
    x = np.arange(len(stations))
    for (phase, name, component, color), offset in zip(PHASES, (-.19, .19)):
        values = [100*lookup[(station, phase)]['variance_reduction'] if (station, phase) in lookup else np.nan for station in stations]
        ax.bar(x+offset, values, width=.37, color=color, label=f'{name} {component}')
    ax.axhline(0, color='.4', lw=.7)
    ax.set_xticks(x, stations, rotation=90, fontsize=6.5)
    ax.set(ylabel='Per-window variance reduction (%)', title='Primary fit by station and component')
    ax.legend(fontsize=8, ncol=2)
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Marine IGUANA · corrected 10–20 s source-fit diagnostics\nΔMT is a signed tensor cosine angle, not a Kagan rotation or confidence interval', fontsize=14)
    fig.savefig(output/'compact_diagnostics.png', dpi=160)
    plt.close(fig)





def plot_mechanism_sensitivity(output, cases, competing=None):
    cases = dict(cases)
    if competing is None and (output/'competing_solution.json').exists():
        competing = read_json(output/'competing_solution.json')
    if competing:
        row = dict(cases['joint_5s'])
        row.update(competing['competing_solution'])
        row['variance_reduction_percent'] = 100*row['variance_reduction']
        cases['same_assumption_competitor'] = row
    names = [('joint_5s', 'Joint · fixed relocated-depth primary'), ('joint_absolute', 'Joint · absolute time'),
             ('joint_10s', 'Joint · wider phase lags'), ('rayleigh_only', 'Rayleigh Z only'),
             ('love_only', 'Love T only'),
             ('same_assumption_competitor', 'Same-assumption competitor') if competing else ('robust_noise_halves', 'Stable-noise subset')]
    names += [(name, f"Fixed depth {cases[name]['depth_km']:g} km")
              for name in sorted(cases, key=lambda key: cases[key]['depth_km']) if name.startswith('depth_')]
    available = [(name, title) for name, title in names if name in cases]
    columns = 3; rows = int(np.ceil(len(available)/columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.85*rows+.5),
                             squeeze=False, layout='constrained')
    for ax, (name, title) in zip(axes.flat, available):
        row = cases[name]
        collection = beach([row[key] for key in ('strike_deg', 'dip_deg', 'rake_deg')],
                           xy=(0, 0), width=1.75, linewidth=1., facecolor='#337da3', edgecolor=OBS_COLOR)
        ax.add_collection(collection)
        ax.text(0, 1.04, 'N', ha='center', va='bottom', fontsize=8)
        timing = 'No phase shifts' if not row['lag_limit_s'] else f"Phase lags ±{row['lag_limit_s']:g} s"
        ax.set_title(f"{title}\nSDR {sdr(row)}° · Mw {row['moment_magnitude']:.2f}\n"
                     f"VR {row['variance_reduction_percent']:.1f}% · {timing}", fontsize=9.5, pad=5)
        ax.set(aspect='equal', xlim=(-1.12, 1.12), ylim=(-1.04, 1.2)); ax.axis('off')
        ax.text(0, -1.02, f"{row['station_count']} stations / {row['phase_window_count']} windows · depth {row['depth_km']:.2f} km",
                ha='center', va='top', fontsize=8, color='.35')
    for ax in list(axes.flat)[len(available):]:
        ax.axis('off')
    fig.suptitle('Marine IGUANA · corrected 10–20 s mechanism sensitivity', fontsize=15)
    fig.supxlabel('Lower hemisphere, equal-area beachballs; competitor is a saved candidate under the primary assumptions.\n'
                  'Phase-only VR values refer to different observations; the panels are sensitivity tests, not confidence bounds.', fontsize=9)
    fig.savefig(output/'mechanism_sensitivity.png', dpi=170); plt.close(fig)


def plot_lags(output, fits, primary):
    fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
    limit = primary['lag_limit_s']
    for (phase, name, component, color), marker in zip(PHASES, ('o', '^')):
        rows = [row for row in fits if row['phase'] == phase]
        ax.scatter([row['distance_km'] for row in rows], [row['shift_s'] for row in rows],
                   color=color, marker=marker, s=37, edgecolors='white', lw=.5,
                   label=f'{name} {component} ({len(rows)})', alpha=.85)
        # Label only bound-reaching windows to keep the 45-window plot legible.
        for row in rows:
            if limit and abs(row['shift_s']) >= limit-.01:
                ax.annotate(row['station'], (row['distance_km'], row['shift_s']),
                            xytext=(0, 7 if row['shift_s'] > 0 else -11),
                            textcoords='offset points', fontsize=6.5, color=color, ha='center')
    ax.axhline(0, color='.45', lw=.7)
    if limit:
        for bound in (-limit, limit):
            ax.axhline(bound, color='#c9896f', ls='--', lw=.8)
    ax.set(xlabel='Epicentral distance (km)', ylabel='Fitted synthetic delay (s)',
           ylim=(-limit-1.6, limit+1.6), title='Marine IGUANA · corrected 10–20 s primary phase lags')
    ax.legend(fontsize=9, ncol=2, loc='upper center')
    ax.grid(alpha=.18)
    fig.supxlabel('Positive delay moves the synthetic later; dashed lines are the search bounds.\n'
                  'Bounded waveform lags mix centroid timing, propagation errors, and source radiation; they are not group-velocity measurements.', fontsize=9)
    fig.savefig(output/'lag_distance.png', dpi=170); plt.close(fig)


def collect_path_models(output, selection, stations):
    """Summarize only saved, actually selected source-receiver columns."""
    sidecars = {}
    for path in sorted((output/'path_models').glob('G*.json')):
        model = read_json(path)
        station = model.get('receiver_id')
        if station in stations:
            if station in sidecars and sidecars[station][1]['cache_key'] != model['cache_key']:
                raise ValueError(f'Multiple different path profiles for selected station {station}')
            sidecars[station] = (path, model)
    missing = set(stations)-sidecars.keys()
    if missing:
        raise ValueError(f'Missing path-model sidecars for {sorted(missing)}')
    metadata = {row['station']: row for row in selection['stations']}
    rows = []
    for station in stations:
        path, model = sidecars[station]
        actual = max(0., -metadata[station]['elevation_m']/1000.)
        mean = model['modeled_seafloor_depth_bsl_km']
        rows.append(dict(station=station, distance_km=metadata[station]['distance_km'],
            actual_receiver_depth_bsl_km=actual, modeled_mean_seafloor_depth_bsl_km=mean,
            actual_minus_mean_seafloor_km=actual-mean, gf_receiver_depth_bsl_km=mean+1e-6,
            mean_moho_depth_bsl_km=model['mean_moho_depth_bsl_km'],
            model_path=str(path.with_suffix('.nd').relative_to(output)),
            metadata_path=str(path.relative_to(output)), cache_key=model['cache_key'],
            layers=model['layers'], path_cell_weights=model['sampled_cells'],
            sample_step_km=model['sample_step_km']))
    summary = dict(station_count=len(rows), source_depth_bsl_km=selection['event']['depth_km'],
        structure='Independent path-averaged CRUST1.0 water and solids; global ak135-f below 60 km.',
        receiver_modeling='Solid side of path-mean modeled seafloor plus 1e-6 km; actual OBS depths retained.',
        path_sampling_km=sorted({row['sample_step_km'] for row in rows}), native_crust1_cell_size_deg=1.,
        maximum_absolute_receiver_depth_offset_km=max(abs(row['actual_minus_mean_seafloor_km']) for row in rows),
        crust1_dataset_fingerprints=sorted({model['crust1_sha256'] for _, model in sidecars.values()}),
        stations=rows)
    (output/'path_models/model_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(10, 7), sharey=True, layout='constrained')
    distances = np.array([row['distance_km'] for row in rows])
    norm = matplotlib.colors.Normalize(vmin=distances.min(), vmax=distances.max())
    for row in rows:
        depth = 0.; zz = []; vp = []; vs = []
        for layer in row['layers']:
            end = 60. if layer['name'] == 'uppermost_mantle' else depth+layer['thickness_km']
            zz.extend((depth, end)); vp.extend((layer['vp_km_s'],)*2); vs.extend((layer['vs_km_s'],)*2)
            depth = end
        color = plt.cm.viridis(norm(row['distance_km']))
        axes[0].plot(vp, zz, color=color, lw=.8, alpha=.65)
        axes[1].plot(vs, zz, color=color, lw=.8, alpha=.65)
    for ax, label in zip(axes, ('Vp (km/s)', 'Vs (km/s)')):
        ax.set(xlabel=label, ylim=(40, 0)); ax.grid(alpha=.2)
    axes[0].set_ylabel('Depth below sea level (km)')
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=axes, label='Epicentral distance (km)', shrink=.65)
    fig.suptitle(f'{len(rows)} independent CRUST1.0 path-averaged profiles\nWater retained; global continuation begins below 60 km', fontsize=13)
    fig.savefig(output/'path_models/path_profiles.png', dpi=160); plt.close(fig)
    return summary


def build_report(output):
    output = Path(output).resolve()
    summary = read_json(output/'summary.json')
    selection_path = pick_path(output, 'selection.json', 'selection/selection.json')
    selection = read_json(selection_path)
    fits = read_json(output/'channel_fits.json')
    cases = collect_cases(output, summary)
    primary = cases[summary['primary_case']]
    competing = find_competing_solution(output, summary['primary_case'])
    best = summary['primary_solution']
    models = collect_path_models(output, selection, ordered_stations(fits))
    passing = {(row['station'], row['component']) for row in selection['rows'] if row['keep']}
    used = {(row['station'], 'Z' if row['phase'] == 'Rayleigh_z' else 'T') for row in fits}
    if passing != used:
        raise ValueError(f'Fit windows differ from the copied gate: missing {passing-used}, extra {used-passing}')
    reconstructed_vr = 1-sum(row['weighted_residual'] for row in fits)/sum(row['weighted_energy'] for row in fits)
    np.testing.assert_allclose(100*reconstructed_vr, primary['variance_reduction_percent'], atol=1e-7)
    if len(used) != summary['phase_window_count'] or len({row[0] for row in used}) != summary['station_count']:
        raise ValueError('Summary counts differ from saved fit records')
    ordered_cases = sorted(cases.values(), key=lambda row: (row['label'].startswith('omit_'), row['label']))
    with (output/'sensitivity.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ordered_cases[0]))
        writer.writeheader(); writer.writerows(ordered_cases)
    auxiliary = plot_beachball(output, summary, primary)
    plot_competing_pair(output, summary, primary, competing)
    plot_sections(output, fits, summary, primary)
    pages = plot_fit_pages(output, fits, summary)
    plot_diagnostics(output, cases, fits, primary)
    plot_lags(output, fits, primary)
    plot_mechanism_sensitivity(output, cases, competing)
    source_paths = [Path(__file__), ROOT/'scripts/run_marine_iguana_corrected.py',
                    ROOT/'scripts/report_marine_iguana_surface_inversion.py',
                    ROOT/'scripts/marine_iguana_forward.py', ROOT/'scripts/marine_iguana_phase_gate.py',
                    ROOT/'src/pyfocal/services/inversion.py', ROOT/'src/pyfocal/services/forward.py',
                    ROOT/'src/pyfocal/services/path_models.py', selection_path]
    source_paths += [ROOT/'scripts/marine_iguana_spectral_gate_check.py',
                     ROOT/'scripts/validate_marine_iguana_strict_forward.py',
                     ROOT/'scripts/marine_iguana_strict_forward.py',
                     ROOT/'scripts/test_marine_iguana_corrected_recovery.py',
                     output/'software_validation/summary.json']
    source_paths += list((ROOT/'scripts').glob('*iguana*correct*.py'))
    source_paths += list((output/'validation').rglob('*.json'))
    source_paths += list((output/'prepared').rglob('*.sac'))
    source_paths += [output/'prepared/window_index.json', output/'fitted_waveforms.npz', output/'competing_solution.json']
    source_paths += [Path(selection[key]) for key in ('filtered_context_file', 'unfiltered_context_file') if key in selection]
    runtime = runtime_metadata(output, source_paths)
    (output/'reproducibility.json').write_text(json.dumps(runtime, indent=2)+'\n')
    generated = datetime.now(timezone.utc).isoformat()
    total_energy = sum(row['weighted_energy'] for row in fits)
    total_residual = sum(row['weighted_residual'] for row in fits)
    phase_statistics = {}
    for phase, name, component, _ in PHASES:
        rows = [row for row in fits if row['phase'] == phase]
        energy = sum(row['weighted_energy'] for row in rows)
        residual = sum(row['weighted_residual'] for row in rows)
        phase_statistics[name] = dict(component=component, window_count=len(rows),
            variance_reduction=1-residual/energy, weighted_energy=energy, weighted_residual=residual,
            objective_energy_fraction=energy/total_energy, objective_residual_fraction=residual/total_residual,
            median_correlation=float(np.median([row['correlation'] for row in rows])),
            median_lag_s=float(np.median([row['shift_s'] for row in rows])),
            lags_at_limit=sum(abs(row['shift_s'])>=primary['lag_limit_s']-.01 for row in rows),
            negative_variance_reduction_windows=sum(row['variance_reduction']<0 for row in rows))
    event = summary['event']
    counts = {name: len(selection['passing_stations'][name]) for _, name, _, _ in PHASES}
    run_command = 'OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts .condaenv/bin/python scripts/run_marine_iguana_corrected.py --workers 3 --diagnostics --jackknife'
    depth_scenarios = [row for name, row in cases.items() if name.startswith('depth_') or name == summary['primary_case']]
    best_depth_case = max(depth_scenarios, key=lambda row: row['variance_reduction_percent'])
    depth_label = ', '.join(f"{row['depth_km']:.3f}" for row in sorted(depth_scenarios, key=lambda row: row['depth_km']))
    depth_cases = sorted({row['depth_km'] for name, row in cases.items() if name.startswith('depth_')})
    if depth_cases:
        run_command += ' --depths '+','.join(f'{depth:g}' for depth in depth_cases)
    if primary['grid_step_deg'] != 5.:
        run_command += f" --step {primary['grid_step_deg']:g}"
    lines = ['# Marine IGUANA · corrected 10–20 s waveform inversion', '',
        f"The corrected joint inversion uses **{summary['station_count']} stations and {len(fits)} phase windows** "
        f"({counts['Rayleigh']} vertical Rayleigh and {counts['Love']} transverse Love). "
        f"At fixed depth **{primary['depth_km']:.6f} km below sea level**, the {primary['grid_step_deg']:g}° double-couple grid gives "
        f"**strike/dip/rake {sdr(best)}°, Mw {best['moment_magnitude']:.2f}, weighted variance reduction "
        f"{primary['variance_reduction_percent']:.1f}%**. Separate synthetic delays are limited to "
        f"±{primary['lag_limit_s']:g} s per fitted phase window.", '',
        f"The equivalent auxiliary plane is **{sdr(auxiliary, 1)}°**. The two nodal planes do not determine the actual fault plane.", '',
        *([f"**A competing reverse-style candidate under the same data, weights, depth, model, and ±{primary['lag_limit_s']:g} s lag rule is {sdr(competing['competing_solution'])}°, "
             f"Mw {competing['competing_solution']['moment_magnitude']:.2f}, VR {100*competing['competing_solution']['variance_reduction']:.2f}% — only "
             f"{competing['delta_variance_reduction_percentage_points']:.2f} percentage points below the primary.** "
             'Opposite faulting families fit nearly equally well even before changing the analysis choices. '
             'This numerical comparison is not a confidence bound or significance test.', '',
             '[Saved competing candidate](competing_solution.json)', ''] if competing else []),
        *([f"Among the tested fixed depths ({depth_label} km), "
             f"the largest weighted VR is **{best_depth_case['variance_reduction_percent']:.2f}% at {best_depth_case['depth_km']:.3f} km**, "
             f"SDR **{sdr(best_depth_case)}°**, Mw **{best_depth_case['moment_magnitude']:.2f}**. "
             'The primary remains the fixed relocated-depth trial; the tested-depth maximum is a sensitivity result. '
             'Changing depth can change the preferred dip-slip family and does not supersede the independent relocation or supply a formal depth estimate.', ''] if depth_cases else []),
        '**The joint trial is conditional: separately optimized phase subsets and timing assumptions prefer substantially different tensors. '
        'Read the sensitivity results before interpreting it as the event’s resolved focal mechanism.**', '',
        *(['![Competing mechanisms under the same assumptions](competing_mechanisms.png)', '',
           '[Primary beachball and both equivalent nodal planes](trial_beachball.png)', ''] if competing else
          ['![Corrected trial focal mechanism](trial_beachball.png)', '']),
        '## What changed', '',
        'The earlier four-pole Butterworth bandpass admitted strong approximately 9 s microseismic noise. '
        'It understated station availability and affected the waveform fit. This run uses the corrected strict-band filter: '
        'a zero-phase real-FFT multiplier, zero outside 0.05–0.10 Hz, with raised-cosine transitions '
        '0.050–0.055 and 0.095–0.100 Hz. **Observations and every Green’s-function basis trace are filtered once with the same multiplier**, '
        'before trimming to the original phase windows. There is no second Butterworth filter. '
        'The same analytic frequency transfer is sampled on the native FFT grids; observation and synthetic context lengths differ, and numerical checks assess that finite-context effect.', '',
        'The forward audit found a second issue: PyFK’s native `filter` argument is a **high-pass transition**, not a bandpass pair. '
        'The previous 0.002/0.4 Hz setting attenuated 10–20 s synthetic amplitudes and changed their spectrum. '
        'The corrected transition is 0.002/0.004 Hz, below the fitting band. This correction also changes the fitted scalar moment and magnitude. '
        'Phase shifts now sample the complete filtered synthetic context, preserving the fixed observed window without padding cropped synthetic edges with zeros.', '',
        'The previous 11-station trial was 25°/70°/−40°, Mw 4.60, with approximately 55% weighted variance reduction. '
        'The new and old VR values refer to different filters, selected observations, and weights; they are not a direct measure of improvement on an identical objective.', '',
        '## Observed and predicted waveforms', '',
        '![Corrected observed and synthetic waveforms](compact_waveform_section.png)', '',
        'The section uses one shared amplitude divisor for each observed/synthetic pair. The source has one jointly fitted scalar moment; '
        'no separate station gains are fitted. For each candidate tensor, PyFocal chooses each phase delay by maximum signed waveform correlation within the permitted bounds, '
        'then fits one positive scalar moment by weighted squared error. Reported VR evaluates that candidate with those correlation-selected lags. '
        'The individually paginated plots use physical velocity in nm/s and preserve the observed/synthetic amplitude ratio. '
        'Each station row shares a Z/T time range spanning its fitted windows plus 10 s padding; only fitted support is plotted, not the full waveform context.', '',
        ' · '.join(f'[Fit page {index+1}]({path})' for index, path in enumerate(pages)), '',
        '[Per-window fit scores](channel_fits.json) · [Fitted sample arrays](fitted_waveforms.npz)', '',
        '## Event, selection, and weights', '',
        f"Event `{event['event_id']}`; origin **{event['origin_utc']}**; relocated epicenter "
        f"({event['latitude']:.6f}°, {event['longitude']:.6f}°), from [Bell et al. data](https://zenodo.org/records/16761239).", '',
        f"Rayleigh Z ({counts['Rayleigh']}): **{', '.join(selection['passing_stations']['Rayleigh'])}**.", '',
        f"Love T ({counts['Love']}): **{', '.join(selection['passing_stations']['Love'])}**.", '',
        f"The RMS SNR threshold is **{selection['threshold_rms']:g}**, using noise from "
        f"{selection['noise_window_seconds'][0]:g} to {selection['noise_window_seconds'][1]:g} s. "
        'Provisional Rayleigh group speeds are 2–4 km/s and Love speeds 2.5–4.5 km/s, with ±20 s padding. '
        'The gate uses the full assumed phase window, includes noise in its signal numerator, and does not search for a peak. '
        'Arrival brackets and manual decisions are inherited from the filter comparison. All passing windows enter the primary run. '
        'G28/G39 transverse records remain excluded following the user’s late-energy review.', '',
        'Each station is weighted by the joint observed energy of its passing components. This balances total energy among stations '
        'while retaining relative vertical/transverse amplitudes at a station. With more vertical-only than two-component stations, '
        'the number of selected stations also changes the aggregate Rayleigh/Love weight.', '',
        f'[Copied gate manifest]({selection_path.relative_to(output)}) · [Machine-readable summary](summary.json)', '',
        '## Primary fit by phase', '',
        '| Phase | Windows | Weighted VR within phase | Share of objective energy | Share of residual energy |',
        '|---|---:|---:|---:|---:|',
        *[f"| {name} {stats['component']} | {stats['window_count']} | {100*stats['variance_reduction']:.1f}% | {100*stats['objective_energy_fraction']:.1f}% | {100*stats['objective_residual_fraction']:.1f}% |" for name, stats in phase_statistics.items()], '',
        'These phase-specific scores use the **joint trial’s** moment tensor and weights; they are not the separately optimized phase-only inversions. '
        'Their energy fractions show the relative Rayleigh/Love contribution to the actual objective.', '',
        '## Forward model and processing', '',
        'The baseline observations are instrument-response-corrected velocity in m/s, with no pressure, tilt, or compliance subtraction. '
        'Published OBSIC orientations rotate the aligned horizontal channels into geographic N/E and then transverse. '
        'The local relocated event origin and location are retained.', '',
        'Every station uses its own great-circle path-averaged CRUST1.0 layered column and separate PyFK Green’s functions, '
        'including its path-averaged acoustic water layer. Layer thicknesses are path-length means; solid properties are thickness-weighted path means. '
        'The global ak135-f continuation enters below 60 km. These individual columns approximate propagation through lateral structure; '
        'the calculation does not perform full 3D propagation.', '',
        'The receiver is on the solid side of each modeled mean seafloor, 10⁻⁶ km below the boundary. Actual OBS depths differ from those path means; '
        f"the largest absolute discrepancy is **{models['maximum_absolute_receiver_depth_offset_km']:.2f} km**, preserved in the model metadata. Native CRUST1.0 1° cells do not resolve the Fernandina edifice and local bathymetry. "
        'CRUST1.0 supplies no attenuation: the assumed crustal Qκ/Qμ are 1456/600, uppermost-mantle 1446/600, and water 10⁶/10⁶; '
        'the continuation supplies Q below 60 km. The source time function is impulsive.', '',
        '[Path model summary](path_models/model_summary.json) · [Saved per-station columns](path_models/) · [Green’s-function cache](greens_cache/)', '',
        '![Station-specific path profiles](path_models/path_profiles.png)', '',
        '## Sensitivity checks', '',
        '![Beachball sensitivity to timing, phase, competing source, and depth](mechanism_sensitivity.png)', '',
        '![Timing, phase, depth, and station sensitivity](compact_diagnostics.png)', '',
        '![Primary fitted lags against distance](lag_distance.png)', '',
        'A common offset across distances can reflect centroid timing, while distance-dependent delays can reflect propagation errors. '
        'These fitted lags also depend on mechanism and waveform shape and are bounded; they do not independently determine centroid time or group velocity.', '',
        '| Fit | Depth km | Stations / windows | Strike/dip/rake ° | Mw | Weighted VR | ΔMT ° | Lags at bound |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for row in ordered_cases:
        lines.append(f"| {row['label']} | {row['depth_km']:.3f} | {row['station_count']} / {row['phase_window_count']} | "
            f"{sdr(row)} | {row['moment_magnitude']:.2f} | {row['variance_reduction_percent']:.1f}% | "
            f"{row['tensor_cosine_angle_to_primary_deg']:.1f} | {row['lags_at_limit']} |")
    lines += ['', 'ΔMT is the Frobenius cosine angle between signed moment tensors, with the symmetric off-diagonal terms weighted twice. '
        'It is not the Kagan rotation angle or a confidence interval. Phase-only and station-omission cases change the observations; '
        'their VR values are not directly comparable as fits to one fixed data set.', '']
    absolute = cases.get('joint_absolute')
    if absolute:
        lines += [f"Without phase shifts, the preferred trial is **{sdr(absolute)}°**, "
            f"Mw **{absolute['moment_magnitude']:.2f}**, VR **{absolute['variance_reduction_percent']:.1f}%**, "
            f"a signed-tensor angle of **{absolute['tensor_cosine_angle_to_primary_deg']:.1f}°** from the primary. "
            f"In the primary run, **{primary['lags_at_limit']} of {len(fits)} windows** reach the lag limit. "
            'Timing, path structure, and radiation remain coupled in this approximation.', '']
    omitted = [row for row in ordered_cases if row['label'].startswith('omit_')]
    if omitted:
        angles = [row['tensor_cosine_angle_to_primary_deg'] for row in omitted]
        most = max(omitted, key=lambda row: row['tensor_cosine_angle_to_primary_deg'])
        lines += [f"Across **{len(omitted)} station-omission tests**, the signed-tensor angle ranges "
            f"**{min(angles):.1f}–{max(angles):.1f}°**, with median **{np.median(angles):.1f}°**. "
            f"The largest change follows omission of **{most['label'].removeprefix('omit_')}**. "
            'These measure sensitivity to this selected data set, not formal statistical uncertainty.', '']
        close = sum(angle <= 5.+1e-7 for angle in angles)
        lines += [f"**{close} of {len(omitted)} omissions remain within approximately 5° of the primary signed tensor, but that concentration hides a faulting-family switch.**", '']
        g03 = cases.get('omit_G03')
        if g03 and np.sin(np.radians(g03['rake_deg']))*np.sin(np.radians(best['rake_deg'])) < -.25:
            lines += [f"**Omitting G03 changes the preferred solution to {sdr(g03)}°, Mw {g03['moment_magnitude']:.2f}, "
                f"VR {g03['variance_reduction_percent']:.2f}%**, a signed-tensor angle of "
                f"**{g03['tensor_cosine_angle_to_primary_deg']:.2f}°**. "
                'That single-station omission selects the opposite dip-slip family, consistent with the competing branch already visible in the unchanged primary grid. '
                'The median omission sensitivity therefore understates the important tail of alternatives.', '']
            lag_comparison = (competing or {}).get('same_tensor_omission_lag_comparison')
            if lag_comparison:
                lines += [f"Between the primary and this same-tensor omission winner, **{lag_comparison['count_absolute_difference_at_least5_s']} of "
                    f"{lag_comparison['common_window_count']} common windows change fitted lag by at least 5 s**, "
                    f"with a maximum change of **{lag_comparison['maximum_absolute_difference_s']:g} s**. "
                    'At 10–20 s these are approximately half-cycle differences. This supports the inference that source radiation and phase timing trade off between the two branches. '
                    'Per-window signed-correlation lag selection is invariant to a positive scalar moment and station weight; the retained waveforms and structural profiles are unchanged. '
                    'This is an interpretation of the candidate-dependent lag choices, not validation of either faulting style.', '']
        others = sorted((row for row in omitted if row['label'] != 'omit_G03' and row['tensor_cosine_angle_to_primary_deg'] > 20.),
                        key=lambda row: row['tensor_cosine_angle_to_primary_deg'], reverse=True)
        if others:
            lines += ['Other substantial station-omission changes: '+ '; '.join(
                f"{row['label'].removeprefix('omit_')} → {sdr(row)}° (ΔMT {row['tensor_cosine_angle_to_primary_deg']:.1f}°)" for row in others)+'.', '']
    robust = [row for row in ordered_cases if 'robust' in row['label'] or 'noise' in row['label']]
    for row in robust:
        lines += [f"The additional `{row['label']}` selection uses **{row['station_count']} stations / "
            f"{row['phase_window_count']} windows** and gives **{sdr(row)}°**, Mw **{row['moment_magnitude']:.2f}**, "
            f"VR **{row['variance_reduction_percent']:.1f}%**, ΔMT **{row['tensor_cosine_angle_to_primary_deg']:.1f}°**. "
            'This checks selection sensitivity; it does not replace the primary all-passing selection.', '']
    common_path = output/'common_time_diagnostic/summary.json'
    if common_path.exists():
        common = read_json(common_path)
        winner = common['best']; b = winner['best_solution']
        lines += [f"A shared-delay diagnostic for all phases and stations prefers **{winner['common_delay_s']:+g} s**, "
            f"**{sdr(b)}°**, Mw **{b['moment_magnitude']:.2f}**, VR **{100*b['variance_reduction']:.1f}%**. "
            f"Its signed-tensor angle to the primary is **{winner.get('tensor_angle_to_primary_deg', tensor_angle(b, best)):.1f}°**. "
            'A shared delay can absorb centroid timing, source duration, and structure errors and does not by itself establish an error in the catalog origin.', '',
            '[Shared-delay diagnostic](common_time_diagnostic/summary.json)', '']
    validation_path = output/'validation/native_filter_transfer/native_filter_audit.json'
    if validation_path.exists():
        validation = read_json(validation_path)
        row = next((r for r in validation['basis_comparisons'] if r['native_filter_hz'] == [.002, .004]), None)
        if row:
            lines += ['## Forward-processing validation', '',
                f"For the tested {validation['station']} path at {validation['source_depth_bsl_km']:.6f} km depth, "
                f"the corrected below-band native high-pass gives relative strict-band basis L2 differences "
                f"**{row['Z_relative_L2_difference']:.2g}** (Z) and **{row['T_relative_L2_difference']:.2g}** (T) "
                'against a zero native high-pass. This checks that the native transition no longer shapes the inversion band. '
                'The audit also preserves the earlier transition’s attenuation; it is not corrected by an arbitrary station gain.', '',
                '[Native filter-transfer audit](validation/native_filter_transfer/native_filter_audit.json)', '']
    resolution_path = output/'validation/native_zero_highpass/strict_numerical_validation.json'
    if resolution_path.exists():
        resolution = read_json(resolution_path)
        selected_checks = []
        for row in resolution:
            test = row['test_npt_dk_before']; ref = row['reference_npt_dk_before']
            if test == [2048, .0375, 800] and ref == [2048, .01875, 800]:
                selected_checks.append(('Production dk halved', row))
            elif test == [1024, .01875, 400] and ref == [2048, .01875, 800]:
                selected_checks.append(('Duration/pre-context at finer dk', row))
        if selected_checks:
            lines += ['The nearest/farthest selected paths were checked on their actual UTC grids with Lanczos interpolation. '
                'Production settings are Δt=1 s, npt=2048, 800 pre-arrival samples, and dk=0.0375. '
                'The duration comparison below holds dk at its finer value, separating finite-context effects from the integration grid.', '',
                '| Check | Station | Z basis relative L2 | T basis relative L2 |',
                '|---|---|---:|---:|']
            for label, row in selected_checks:
                lines.append(f"| {label} | {row['station']} | {100*row['Z_relative_L2']:.5g}% | {100*row['T_relative_L2']:.5g}% |")
            lines += ['', 'The checks characterize these tested paths and do not quantify structural-model uncertainty.', '',
                '[Complete resolution checks](validation/native_zero_highpass/strict_numerical_validation.json)', '']
    software_path = output/'software_validation/summary.json'
    if software_path.exists():
        software = read_json(software_path)
        checks = software['checks']; source = software['true_source']
        lines += [f"The noise-free known-source software test **{software['status']}**: "
            f"{software['station_count']} stations, {software['waveform_count']} phase windows and "
            f"{software['recovered']['sample_count']} actual UTC-grid samples recovered SDR **{sdr(source)}°**, "
            f"the **{source['delay_s']:+g} s** phase delay, and scalar moment to relative error "
            f"**{checks['moment_relative_error']:.2g}**. "
            'This exercises physical amplitude units, station-specific design matrices, SAC export, weights, full-context lag bookkeeping, and fit reconstruction. '
            'Generation and inversion use the same physics, so it does not validate Earth structure, real-event phase identity, noise robustness, or mechanism uncertainty.', '',
            '[Known-source software test](software_validation/summary.json)', '']
    lines += ['The fitted double couple remains conditional on source depth, the provisional phase windows, calibration/orientation, '
        'and the path-averaged structural approximation. High SNR establishes a visible packet and does not independently validate a focal mechanism.', '',
        '## Reproduce and audit', '',
        '```bash',
        run_command,
        'OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts .condaenv/bin/python scripts/report_marine_iguana_corrected.py',
        '```', '',
        'The input gate is frozen from the strict-filter comparison. All per-case configurations, solution grids, per-station '
        'profiles, Green’s-function caches, channel fits, and fitted arrays are saved. '
        'The reporter verifies that every copied passing station/component is used and independently reconstructs weighted VR from the saved residuals and energies.', '',
        '[Sensitivity table](sensitivity.csv) · [Environment and SHA-256 manifest](reproducibility.json) · '
        '[Workflow documentation](../../../../../docs/marine_iguana_corrected_inversion.md)', '',
        f'Report generated {generated}. The environment manifest describes the runtime executing this reporter.', '']
    (output/'report.md').write_text('\n'.join(lines))
    machine = dict(generated_at_utc=generated, primary_case=summary['primary_case'],
                   station_count=summary['station_count'], phase_window_count=len(fits), phase_counts=counts,
                   primary_solution=best, auxiliary_plane=auxiliary,
                   verified_reconstructed_variance_reduction=reconstructed_vr,
                   primary_diagnostics=primary, primary_phase_statistics=phase_statistics, cases=cases,
                   competing_solution_comparison=competing, best_tested_depth_case=best_depth_case, station_omission_count=len(omitted), fit_pages=[str(path) for path in pages])
    (output/'reported_summary.json').write_text(json.dumps(machine, indent=2)+'\n')
    print(json.dumps(dict(report=str(output/'report.md'), station_count=summary['station_count'],
                         phase_window_count=len(fits), case_count=len(cases), fit_pages=len(pages),
                         verified_reconstructed_vr=reconstructed_vr), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    build_report(args.output)


if __name__ == '__main__':
    main()
