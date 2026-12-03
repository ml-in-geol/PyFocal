#!/usr/bin/env python3
"""Render the saved fixed-lag Marine IGUANA full-moment-tensor solutions.

Read-only with respect to observations, Green functions, lags and solutions.
Only derived report, CSV and figure products are written in the supplied output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s/fixed_lag_full_mt'
ORDER = ('m_tt', 'm_pp', 'm_rr', 'm_tp', 'm_rt', 'm_rp')
OBS = '#243444'
COLORS = {'dc': '#8c9298', 'deviatoric': '#337fa2', 'full': '#d66c28'}
LABELS = {'dc': 'Saved DC, fixed shifts', 'deviatoric': 'Deviatoric, 5 parameters', 'full': 'Full tensor, 6 parameters'}


def load(path):
    return json.loads(Path(path).read_text())


def write_manifest(directory, inputs, outputs):
    def hashes(paths):
        return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in paths if path.exists()}
    payload = dict(reporter_file=str(Path(__file__).resolve()),
        reporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256=hashes(inputs), rendered_sha256=hashes(outputs),
        generated_utc=datetime.now(timezone.utc).isoformat(),
        note='Report products only. Saved source solutions, observations, Green functions, weights and shifts are read without modification.')
    (directory/'reporting_provenance.json').write_text(json.dumps(payload, indent=2)+'\n')


def components(solution):
    payload = solution.get('moment_components_nm', solution)
    return {key: float(payload[key]) for key in ORDER}


def rtp_matrix(solution):
    m = components(solution)
    return np.array([[m['m_rr'], m['m_rt'], m['m_rp']],
                     [m['m_rt'], m['m_tt'], m['m_tp']],
                     [m['m_rp'], m['m_tp'], m['m_pp']]])


def beach_components(solution):
    m = components(solution)
    scale = max(abs(value) for value in m.values()) or 1.
    return [m[key]/scale for key in ('m_rr', 'm_tt', 'm_pp', 'm_rt', 'm_rp', 'm_tp')]


def draw_tensor(ax, solution, color):
    """Contour n.T M n on the lower equal-area hemisphere, retaining ISO.

    ObsPy beach() removes isotropic moment for a mixed tensor. This direct
    radiation contour uses the solved six coefficients and explicit NED axes.
    """
    values = components(solution)
    scale = max(abs(value) for value in values.values()) or 1.
    m = {key: value/scale for key, value in values.items()}
    x, y = np.meshgrid(np.linspace(-1, 1, 601), np.linspace(-1, 1, 601))
    radius2 = x*x+y*y
    horizontal = np.sqrt(np.maximum(0., 2-radius2))
    north, east, down = y*horizontal, x*horizontal, 1-radius2
    # N=-theta, E=phi, D=-r: M_NE=-M_tp, M_ND=M_rt, M_ED=-M_rp.
    amplitude = (m['m_tt']*north*north + m['m_pp']*east*east + m['m_rr']*down*down
                 - 2*m['m_tp']*north*east + 2*m['m_rt']*north*down
                 - 2*m['m_rp']*east*down)
    edge = Circle((0, 0), .85, fill=False, edgecolor=OBS, linewidth=1.15, zorder=5)
    ax.add_patch(edge)
    bound = float(np.max(np.abs(amplitude)))+1.
    filled = ax.contourf(.85*x, .85*y, amplitude, levels=[-bound, 0., bound],
                         colors=['white', color], antialiased=True)
    filled.set_clip_path(edge)
    inside = amplitude[radius2 < 1.]
    if inside.min() < 0 < inside.max():
        contour = ax.contour(.85*x, .85*y, amplitude, levels=[0.], colors=[OBS], linewidths=1.15)
        contour.set_clip_path(edge)



def decomposition(solution):
    if 'source_type_decomposition' in solution:
        return solution['source_type_decomposition']
    tensor = rtp_matrix(solution)
    iso = np.trace(tensor)/3
    eigenvalues = np.linalg.eigvalsh(tensor-np.eye(3)*iso)
    mdev = max(abs(eigenvalues))
    k = iso/(abs(iso)+mdev) if abs(iso)+mdev else 0.
    epsilon = -eigenvalues[1]/mdev if mdev else 0.
    clvd = (1-abs(k))*min(1., 2*abs(epsilon))
    dc = max(0., 1-abs(k)-clvd)
    return dict(signed_isotropic_percent=100*k, double_couple_percent=100*dc,
                clvd_percent=100*clvd, epsilon=float(epsilon),
                isotropic_amplitude_nm=float(iso), deviatoric_eigenvalues_nm=eigenvalues.tolist())


def source_line(solution):
    dec = decomposition(solution)
    return (f"ISO {dec['signed_isotropic_percent']:+.1f}% · "
            f"DC {dec['double_couple_percent']:.1f}% · CLVD {dec['clvd_percent']:.1f}%")


def find_cases(output, requested=None):
    found = {}
    for path in output.glob('*/summary.json'):
        payload = load(path)
        if 'solutions' in payload:
            found[path.parent.name] = (path.parent, payload)
    if requested:
        found = {name: found[name] for name in requested}
    if not found:
        raise FileNotFoundError(f'No case summary with solutions found under {output}')
    return dict(sorted(found.items(), key=lambda item: (item[0] != 'joint_10s', item[0])))


def draw_beachballs(case_dir, summary):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.7), layout='constrained')
    for ax, key in zip(axes, ('dc', 'deviatoric', 'full')):
        sol = summary['solutions'][key]
        draw_tensor(ax, sol, COLORS[key])
        ax.text(0, 1.02, 'N', va='bottom', ha='center', fontsize=9)
        ax.set(xlim=(-1.02, 1.02), ylim=(-1.04, 1.16), aspect='equal')
        ax.axis('off')
        ax.set_title(f"{LABELS[key]}\nVR {100*sol['variance_reduction']:.2f}% · Mw {sol['moment_magnitude']:.2f}", fontsize=11)
        dec = decomposition(sol)
        ax.text(0, -1.0, f"ISO {dec['signed_isotropic_percent']:+.1f}%\n"
                f"DC {dec['double_couple_percent']:.1f}% · CLVD {dec['clvd_percent']:.1f}%",
                ha='center', va='top', fontsize=9, linespacing=1.5)
    fig.suptitle(f"Marine IGUANA · fixed-lag tensor inversion · 10–20 s\n"
                 f"Source run {summary['source_case']} · depth {summary['depth_km']:.3f} km · "
                 f"{summary['station_count']} stations / {summary['phase_window_count']} windows", fontsize=13)
    fig.supxlabel('Lower hemisphere, equal-area projection · filled/white regions indicate opposite radiation signs\n'
                  'All solutions use the same saved DC shifts, data, weights and path models; source-type percentages depend on the stated convention.', fontsize=9)
    fig.savefig(case_dir/'moment_tensor_comparison.png', dpi=180)
    fig.savefig(case_dir/'moment_tensor_comparison.pdf')
    plt.close(fig)


def get_arrays(arrays, row):
    prefix = row['station']+'_'+row['phase']+'_'
    # Source DC carries the frozen shift, not an unshifted reference synthetic.
    return {key: np.asarray(arrays[prefix+key]) for key in ('time_s', 'observed', 'source_dc', 'deviatoric', 'full')}


def phase_name(phase):
    return 'Rayleigh' if phase.lower().startswith('rayleigh') else 'Love'


def fit_records(case_dir):
    fits = load(case_dir/'channel_fits.json')
    if isinstance(fits, dict):
        fits = fits.get('channels', fits.get('fits', fits.get('windows', fits)))
    if not isinstance(fits, list):
        raise ValueError('channel_fits.json must be a list or an object containing channels/fits/windows')
    return fits


def draw_section(case_dir, summary, fits):
    distances = {row['station']: float(row['distance_km']) for row in fits}
    stations = sorted(distances, key=distances.get)
    fig, axes = plt.subplots(1, 2, figsize=(14, max(8, .30*len(stations)+1.9)),
                             sharey=True, layout='constrained')
    with np.load(case_dir/'fitted_waveforms.npz') as arrays:
        for ax, phase in zip(axes, ('Rayleigh', 'Love')):
            count = 0
            for row in fits:
                if phase_name(row['phase']) != phase:
                    continue
                i = stations.index(row['station'])
                a = get_arrays(arrays, row)
                divisor = max(np.max(np.abs(a[key])) for key in ('observed', 'source_dc', 'full')) or 1.
                ax.plot(a['time_s'], i+.39*a['source_dc']/divisor, color=COLORS['dc'], lw=1.1, ls='--')
                ax.plot(a['time_s'], i+.39*a['observed']/divisor, color=OBS, lw=.95)
                ax.plot(a['time_s'], i+.39*a['full']/divisor, color=COLORS['full'], lw=.95)
                count += 1
            ax.set(xlim=(0, 300), ylim=(len(stations)-.2, -.7), xlabel='Seconds after origin',
                   title=f"{phase} · {'Z' if phase == 'Rayleigh' else 'T'} · {count} fitted windows")
            ax.set_yticks(np.arange(len(stations)), [f'{sta}  {distances[sta]:.0f} km' for sta in stations], fontsize=8)
            ax.grid(axis='x', alpha=.18)
    handles = [Line2D([], [], color=OBS, label='Observed velocity'),
               Line2D([], [], color=COLORS['dc'], ls='--', label='Saved DC, same shifts'),
               Line2D([], [], color=COLORS['full'], label='Full tensor, same shifts')]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, fontsize=10,
               title='Fitted samples only · one amplitude divisor per window for all curves · saved shifts unchanged', title_fontsize=8)
    sol = summary['solutions']
    fig.suptitle(f"Marine IGUANA · fixed-lag 10–20 s waveform fits · {summary['source_case']}\n"
                 f"Weighted VR: saved DC {100*sol['dc']['variance_reduction']:.2f}% → "
                 f"full tensor {100*sol['full']['variance_reduction']:.2f}% · depth {summary['depth_km']:.3f} km", fontsize=13)
    fig.savefig(case_dir/'compact_waveform_section.png', dpi=170)
    plt.close(fig)


def draw_fit_pages(case_dir, summary, fits, per_page=6):
    distances = {row['station']: float(row['distance_km']) for row in fits}
    stations = sorted(distances, key=distances.get)
    lookup = {(row['station'], phase_name(row['phase'])): row for row in fits}
    out = case_dir/'individual_fits'
    out.mkdir(exist_ok=True)
    pages = []
    with np.load(case_dir/'fitted_waveforms.npz') as arrays:
        for start in range(0, len(stations), per_page):
            group = stations[start:start+per_page]
            fig, axes = plt.subplots(len(group), 2, squeeze=False, figsize=(14, 1.8*len(group)+1.2), layout='constrained')
            for i, station in enumerate(group):
                for j, phase in enumerate(('Rayleigh', 'Love')):
                    ax = axes[i, j]
                    row = lookup.get((station, phase))
                    if row is None:
                        ax.text(.5, .5, f'{station} · no {phase} window selected', transform=ax.transAxes, ha='center', color='.5', fontsize=9)
                        ax.axis('off')
                        continue
                    a = get_arrays(arrays, row)
                    ax.plot(a['time_s'], 1e9*a['observed'], color=OBS, lw=1.1)
                    for key, npzkey, ls in [('dc', 'source_dc', '--'), ('deviatoric', 'deviatoric', ':'), ('full', 'full', '-')]:
                        ax.plot(a['time_s'], 1e9*a[npzkey], color=COLORS[key], lw=1.1, ls=ls)
                    ax.set_title(f"{station} · {phase} · {distances[station]:.0f} km · frozen shift {row['shift_s']:+g} s\n"
                                 f"VR DC {100*row['source_dc_vr']:.1f}% / DEV {100*row['deviatoric_vr']:.1f}% / FULL {100*row['full_vr']:.1f}%", fontsize=9)
                    ax.set_ylabel('Velocity [nm/s]', fontsize=8)
                    ax.grid(alpha=.18)
                    ax.tick_params(labelsize=8)
                    if i == len(group)-1:
                        ax.set_xlabel('Seconds after origin')
            fig.suptitle(f"{summary['source_case']} · 10–20 s · fixed-lag tensor fits · stations {start+1}–{start+len(group)}", fontsize=13)
            fig.legend(handles=[Line2D([], [], color=OBS, label='Observed'),
                Line2D([], [], color=COLORS['dc'], ls='--', label='Saved DC'),
                Line2D([], [], color=COLORS['deviatoric'], ls=':', label='Deviatoric'),
                Line2D([], [], color=COLORS['full'], label='Full tensor')], loc='outside lower center', ncol=4, fontsize=9)
            path = out/f'fits_{start//per_page+1:02d}.png'
            fig.savefig(path, dpi=160)
            pages.append(path.relative_to(case_dir).as_posix())
            plt.close(fig)
    return pages


def phase_summary(case_dir, fits):
    output = {}
    with np.load(case_dir/'fitted_waveforms.npz') as arrays:
        for phase in ('Rayleigh', 'Love'):
            group = [row for row in fits if phase_name(row['phase']) == phase]
            data_energy = 0.
            residual = dict.fromkeys(('dc', 'deviatoric', 'full'), 0.)
            for row in group:
                a = get_arrays(arrays, row)
                weight = float(row['weight'])
                data_energy += np.sum((weight*a['observed'])**2)
                for key, npzkey in [('dc', 'source_dc'), ('deviatoric', 'deviatoric'), ('full', 'full')]:
                    residual[key] += np.sum((weight*(a['observed']-a[npzkey]))**2)
            output[phase] = dict(window_count=len(group), weighted_data_energy=float(data_energy),
                                 variance_reduction={key: float(1-value/data_energy) for key, value in residual.items()})
    return output


def matrix_block(solution):
    matrix = rtp_matrix(solution)/1e15
    return '\n'.join('  ['+', '.join(f'{value: .6f}' for value in row)+']' for row in matrix)


def render_case(case_dir, summary):
    fits = fit_records(case_dir)
    source_path = case_dir.parent.parent/'inversions'/summary['source_case']/'grid_search.json'
    source_lag_limit = None
    if source_path.exists():
        source_lag_limit = load(source_path).get('surface_time_alignment', {}).get('effective_max_shift_s')
    frozen_shift_range = [float(min(row['shift_s'] for row in fits)), float(max(row['shift_s'] for row in fits))]
    lag_description = (f"The source DC used a ±{float(source_lag_limit):g} s shift-search limit; " if source_lag_limit is not None else '')
    lag_description += (f"the saved shifts span {frozen_shift_range[0]:+g} to {frozen_shift_range[1]:+g} s. "
                        "These are historical DC alignment choices, held fixed in every tensor solution below.")
    source_sdr = summary.get('source_dc_sdr', {})
    if source_sdr:
        lag_description += (' The saved DC reference has strike/dip/rake '
                            + '/'.join(f"{source_sdr[key]:g}" for key in ('strike_deg', 'dip_deg', 'rake_deg'))+'°.')
    draw_beachballs(case_dir, summary)
    draw_section(case_dir, summary, fits)
    pages = draw_fit_pages(case_dir, summary, fits)
    phases = phase_summary(case_dir, fits)
    total_energy = sum(row['weighted_data_energy'] for row in phases.values())
    for key in ('dc', 'deviatoric', 'full'):
        aggregate_vr = sum(row['weighted_data_energy']*row['variance_reduction'][key] for row in phases.values())/total_energy
        np.testing.assert_allclose(aggregate_vr, summary['solutions'][key]['variance_reduction'], atol=2e-10, rtol=0.)
    diagnostics = summary.get('matrix_diagnostics', summary.get('matrix', {}))
    phase_ranks = {}
    if (case_dir/'linear_system.npz').exists():
        with np.load(case_dir/'linear_system.npz') as linear:
            row_phases = np.array([phase_name(str(value)) for value in linear['row_phase']])
            kelvin_design = linear['G_weighted']/np.sqrt([1., 1., 1., 2., 2., 2.])*1e15
            for phase in ('Rayleigh', 'Love'):
                selected = kelvin_design[row_phases == phase]
                phase_ranks[phase] = int(np.linalg.matrix_rank(selected))
    jackknife = load(case_dir/'station_jackknife.json') if (case_dir/'station_jackknife.json').exists() else []
    if jackknife:
        angles = [row['tensor_cosine_angle_to_full_deg'] for row in jackknife]
        iso = [decomposition(row['solution'])['signed_isotropic_percent'] for row in jackknife]
        jmw = [row['solution']['moment_magnitude'] for row in jackknife]
        jack_summary = dict(count=len(jackknife), minimum_rank=min(row['rank'] for row in jackknife),
            median_tensor_angle_deg=float(np.median(angles)), maximum_tensor_angle_deg=float(max(angles)),
            signed_iso_percent_min=float(min(iso)), signed_iso_percent_max=float(max(iso)),
            mw_min=float(min(jmw)), mw_max=float(max(jmw)),
            largest_angle_omission=max(jackknife, key=lambda row: row['tensor_cosine_angle_to_full_deg'])['omitted_station'])
    else:
        jack_summary = None
    rows = []
    for key in ('dc', 'deviatoric', 'full'):
        solution = summary['solutions'][key]
        dec = decomposition(solution)
        rows.append(dict(solution=key, variance_reduction_percent=100*solution['variance_reduction'],
                         scalar_moment_nm=solution['scalar_moment_nm'], moment_magnitude=solution['moment_magnitude'],
                         signed_isotropic_percent=dec['signed_isotropic_percent'], double_couple_percent=dec['double_couple_percent'],
                         clvd_percent=dec['clvd_percent'], epsilon=dec['epsilon'], **components(solution)))
    with (case_dir/'solution_comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    vr = {key: 100*solution['variance_reduction'] for key, solution in summary['solutions'].items()}
    lines = [f"# Marine IGUANA: fixed-lag full tensor, {summary['source_case']}", '',
        f"The full tensor improves weighted variance reduction from **{vr['dc']:.3f}%** for the saved double couple to **{vr['full']:.3f}%** "
        f"(**+{vr['full']-vr['dc']:.3f} percentage points**). The trace-free, five-parameter solution gives **{vr['deviatoric']:.3f}%**; "
        f"allowing isotropic moment adds **{vr['full']-vr['deviatoric']:.3f} points** beyond that.", '',
        f"All {summary['phase_window_count']} selected phase windows at {summary['station_count']} stations are retained. "
        f"Depth is fixed at {summary['depth_km']:.6f} km below sea level. Each window uses its saved shift from `{summary['source_case']}`; "
        "no lag, station selection, structure, or data filter is optimized in the linear inversion.", '', lag_description, '',
        '![Tensor comparison](moment_tensor_comparison.png)', '',
        '| Solution | Weighted VR | Frobenius Mw | Signed ISO | DC | CLVD | ε |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {LABELS[row['solution']]} | {row['variance_reduction_percent']:.3f}% | {row['moment_magnitude']:.3f} | "
                     f"{row['signed_isotropic_percent']:+.2f}% | {row['double_couple_percent']:.2f}% | {row['clvd_percent']:.2f}% | {row['epsilon']:+.4f} |")
    lines += ['', 'The scalar moment used for Mw is √(M:M/2), including the isotropic term. "Frobenius Mw" specifies that convention; '
        'for a general tensor it is not the deviatoric eigenvalue norm used in the source-type percentages.', '',
        'The beachballs contour nᵀMn on the lower, equal-area hemisphere using all solved coefficients. They retain the isotropic part; no zero-trace projection is applied. The signed ISO fraction is the Hudson parameter k = Miso/(|Miso| + M0dev), with Miso = trace(M)/3 and '
        'M0dev = max|λdev|. The deviatoric eigenvalues are sorted λ1 ≤ λ2 ≤ λ3 and ε = −λ2/M0dev. '
        'The displayed fractions use |ISO| = |k|, CLVD = (1−|k|)·2|ε| and DC = (1−|k|)·(1−2|ε|). '
        'Thus |ISO| + DC + CLVD = 100%; the ISO sign denotes expansion (+) or contraction (−). These are decomposition fractions, not probabilities.', '',
        '## Linear system', '',
        'The saved double-couple shifts are frozen before building G. Its six independent tensor responses include an explicit isotropic (explosion) Green function. The data and each Green-function column receive the same original station-balanced weight. '
        'The five- and six-parameter solutions minimize ‖Gm−d‖² using singular-value decomposition. '
        'They preserve the selected sample windows and use the same strict 0.050–0.100 Hz filter as the DC reference.', '',
        'The saved physical linear system can also be solved directly without parameter scaling (all six columns have full rank). The station weights are already folded into `G_weighted` and `d_weighted`; do not apply them again. This solve needs only NumPy and the saved arrays, with no native Green-function calculation:', '',
        '```python', 'import numpy as np', 'a = np.load("linear_system.npz")',
        'M, residuals, rank, singular_values = np.linalg.lstsq(a["G_weighted"], a["d_weighted"], rcond=None)',
        'print(dict(zip(a["component_order"], M)))  # N m', '```', '',
        f"The full matrix has rank **{diagnostics.get('rank', '?')}/6**. Its Kelvin-coordinate condition number is **{diagnostics.get('condition_number_kelvin', float('nan')):.4g}**; "
        f"the independently column-normalized matrix has condition number **{diagnostics.get('column_scaled_condition_number', float('nan')):.4g}**. "
        "Kelvin coordinates multiply the off-diagonal tensor coefficients by √2 so coefficient length equals the tensor Frobenius norm. "
        "The physical tensor solution is unchanged by this parameter scaling; no damping or source-type constraint is applied in the full solve.", '',
        f"Singular values for responses to 10¹⁵ N m Kelvin coefficients: `{diagnostics.get('singular_values_kelvin', [])}`.", '',
        (f"The same matrix restricted to Rayleigh rows has rank {phase_ranks['Rayleigh']}/6 and to Love rows has rank {phase_ranks['Love']}/6. "
         "The primary run was selected by the highest VR among the complete-network joint trials. A Love-only VR uses a different, smaller data objective; "
         "Love waves alone cannot resolve all six tensor components.") if phase_ranks else '', '',
        'Positive shift delays the synthetic. Coordinates for the numerical matrices below are (r, θ, φ) = (up, south, east). '
        'All entries are in 10¹⁵ N m; off-diagonal entries appear twice in the tensor, but only once in the six independent coefficients.', '']
    for key in ('dc', 'deviatoric', 'full'):
        lines += [f"**{LABELS[key]}**, M(r,θ,φ)/(10¹⁵ N m):", '', '```text', matrix_block(summary['solutions'][key]), '```', '']
    lines += ['## Waveform fits', '',
        '![Observed, saved DC and full-tensor fits](compact_waveform_section.png)', '',
        '| Component | Windows | DC VR | Deviatoric VR | Full-tensor VR |', '|---|---:|---:|---:|---:|']
    for phase, data in phases.items():
        pvr = data['variance_reduction']
        lines.append(f"| {phase} | {data['window_count']} | {100*pvr['dc']:.3f}% | {100*pvr['deviatoric']:.3f}% | {100*pvr['full']:.3f}% |")
    lines += ['', 'The phase rows evaluate the joint solution within that phase; they are not separate inversions. '
        'The compact section uses a single amplitude divisor per window for all displayed curves. Detail pages retain physical velocity units and also show the deviatoric solution.', '']
    lines += [f"[Fit page {i+1}]({path})" for i, path in enumerate(pages)]
    if jack_summary:
        j = jack_summary
        lines += ['', '## Frozen-alignment station removal', '',
            f"All {j['count']} leave-one-station-out linear solves retain rank {j['minimum_rank']}. "
            f"The tensor cosine angle to the complete-data full tensor has median **{j['median_tensor_angle_deg']:.2f}°** and maximum **{j['maximum_tensor_angle_deg']:.2f}°** "
            f"(omitting {j['largest_angle_omission']}). Signed ISO ranges **{j['signed_iso_percent_min']:+.2f}% to {j['signed_iso_percent_max']:+.2f}%**, "
            f"and Mw ranges **{j['mw_min']:.3f}–{j['mw_max']:.3f}**.", '',
            'The original shifts and weights remain fixed when a station is omitted. These ranges describe this deletion experiment; '
            'they do not include alignment, noise, depth or Earth-model uncertainty and are not confidence intervals. '
            '[All station-removal solutions](station_jackknife.json).', '']
    lines += ['', '## Interpretation limits', '',
        'The shifts were selected for a double-couple source, so this is a tensor inversion conditional on that alignment. '
        'It does not jointly optimize a general tensor and time shifts. A better fit is expected when adding source parameters; '
        'the VR gain alone does not establish a physical isotropic or CLVD source. '
        'The 10–20 s narrow band, correlated noise, source depth, station orientation and path-averaged layered Green functions can trade off with non-DC moment. '
        'No formal confidence interval or significance claim is assigned from the number of one-second samples. '
        'The data have no tilt/compliance subtraction. CRUST1.0 supplies a separate layered path-averaged profile per station, sampled every 2 km along the path, with ak135-f continuation below 60 km and the established receiver-depth approximation.', '',
        '[Saved numerical result](summary.json) · [Six coefficients and source-type comparison](solution_comparison.csv) · [Per-window metrics](channel_fits.json) · [Complete weighted and physical linear system](linear_system.npz)', '']
    (case_dir/'report.md').write_text('\n'.join(lines))
    derived = dict(source_case=summary['source_case'], depth_km=summary['depth_km'], source_dc_lag_limit_s=source_lag_limit, frozen_shift_range_s=frozen_shift_range, solutions=rows,
                   phase_summary=phases, phase_matrix_ranks=phase_ranks, station_jackknife_summary=jack_summary, detail_pages=pages,
                   figures=['moment_tensor_comparison.png', 'compact_waveform_section.png'],
                   generated_utc=datetime.now(timezone.utc).isoformat())
    (case_dir/'reported_summary.json').write_text(json.dumps(derived, indent=2)+'\n')
    write_manifest(case_dir,
        [case_dir/name for name in ('summary.json', 'channel_fits.json', 'fitted_waveforms.npz', 'linear_system.npz', 'station_jackknife.json')]+[source_path],
        [case_dir/name for name in ('report.md', 'reported_summary.json', 'solution_comparison.csv', 'moment_tensor_comparison.png', 'moment_tensor_comparison.pdf', 'compact_waveform_section.png')]+[case_dir/page for page in pages])
    return derived


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--case', action='append')
    args = parser.parse_args()
    cases = find_cases(args.output, args.case)
    rendered = {}
    for name, (directory, summary) in cases.items():
        rendered[name] = render_case(directory, summary)
        print(f'Rendered {name}', flush=True)
    lines = ['# Marine IGUANA fixed-lag moment-tensor inversions', '',
        'Each solution solves the weighted linear system Gm=d with the saved double-couple shifts held fixed. '
        'The primary case uses the highest-VR complete-network joint DC run (`joint_10s`); '
        'the 10 km case tests the best depth trial with its own saved shifts. Thus the secondary comparison changes both depth and its previously fitted DC alignment; it is not a depth-only perturbation.', '',
        '| Source run | Depth | Original DC shift limit | DC VR | Deviatoric VR | Full MT VR | ΔVR full−DC | Signed ISO |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, result in rendered.items():
        rows = {row['solution']: row for row in result['solutions']}
        dc, dev, full = (rows[key] for key in ('dc', 'deviatoric', 'full'))
        limit_label = f"±{result['source_dc_lag_limit_s']:g} s" if result['source_dc_lag_limit_s'] is not None else 'See case'
        lines.append(f"| [{name}]({name}/report.md) | {result['depth_km']:.3f} km | {limit_label} | {dc['variance_reduction_percent']:.3f}% | "
                     f"{dev['variance_reduction_percent']:.3f}% | {full['variance_reduction_percent']:.3f}% | "
                     f"{full['variance_reduction_percent']-dc['variance_reduction_percent']:+.3f} points | {full['signed_isotropic_percent']:+.2f}% |")
    if 'joint_10s' in rendered:
        lines += ['', '![Primary tensor comparison](joint_10s/moment_tensor_comparison.png)', '',
                  '![Primary fits](joint_10s/compact_waveform_section.png)', '']
    lines += ['', 'Reproduce the primary six-component solve from the saved matrix (NumPy only; weights are already included in both arrays):', '',
        '```python', 'import numpy as np', 's = np.load("joint_10s/linear_system.npz")',
        'M = np.linalg.lstsq(s["G_weighted"], s["d_weighted"], rcond=None)[0]',
        'print(dict(zip(s["component_order"], M)))  # N m', '```', '',
        'The six independent RTP coefficients are ordered by `component_order`: Mθθ, Mφφ, Mrr, Mθφ, Mrθ, Mrφ. '
        'The archive also includes `G_unweighted`, `d_unweighted` and the per-sample `row_weight` for auditing.', '',
        'Non-DC fractions are conditional on fixed DC-derived shifts and the adopted Green functions. '
              'They are not proof of source volume change. See each case report for the coordinate/decomposition conventions and numerical conditioning.', '']
    (args.output/'report.md').write_text('\n'.join(lines))
    (args.output/'reported_summary.json').write_text(json.dumps(rendered, indent=2)+'\n')
    write_manifest(args.output, [args.output/'summary.json']+[directory/'reporting_provenance.json' for directory, _ in cases.values()],
        [args.output/'report.md', args.output/'reported_summary.json'])


if __name__ == '__main__':
    main()
