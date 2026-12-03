#!/usr/bin/env python3
"""Build a portable report from saved Marine IGUANA surface-wave inversions.

Run after run_marine_iguana_surface_inversion.py finishes. This reads saved
results only; it does not recalculate Green's functions or refit the source.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion'
MT_KEYS = ('m_tt', 'm_pp', 'm_rr', 'm_tp', 'm_rt', 'm_rp')


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tensor_angle(a, b):
    """Signed-tensor Frobenius cosine angle, not Kagan fault-rotation angle."""
    x, y = np.array([a[k] for k in MT_KEYS]), np.array([b[k] for k in MT_KEYS])
    metric = np.array([1,1,1,2,2,2])
    cosine = np.sum(metric*x*y)/np.sqrt(np.sum(metric*x*x)*np.sum(metric*y*y))
    return float(np.degrees(np.arccos(np.clip(cosine,-1,1))))


def sdr(b):
    return '/'.join(f'{b[k]:g}' for k in ('strike_deg','dip_deg','rake_deg'))


def collect_cases(output, summary):
    cases = {}
    reference = summary['primary_solution']
    for path in sorted((output/'inversions').glob('*/grid_search.json')):
        result = read_json(path)
        label = path.parent.name
        b = result['best_solution']
        align = result['surface_time_alignment']
        limit = float(align.get('effective_max_shift_s',0))
        shifts = align.get('best_solution_shifts',[])
        cases[label] = dict(label=label, depth_km=result['source_depth_km'],
            station_count=result['station_count'], phase_window_count=result['waveform_count'],
            strike_deg=b['strike_deg'], dip_deg=b['dip_deg'], rake_deg=b['rake_deg'],
            moment_magnitude=b['moment_magnitude'], scalar_moment_nm=b['scalar_moment_nm'],
            variance_reduction_percent=100*b['variance_reduction'],
            tensor_cosine_angle_to_primary_deg=tensor_angle(b,reference),
            lag_limit_s=limit, lags_at_limit=sum(abs(float(r['shift_s']))>=limit-.01 for r in shifts) if limit>0 else 0,
            weighting=result['trace_weighting']['mode'], elapsed_seconds=result.get('elapsed_seconds'),
            grid_step_deg=result['grid']['strike_step_deg'],
            result_file=str(path.relative_to(output)))
    expected = set(summary['cases'])
    if not expected.issubset(cases):
        raise ValueError(f'Missing saved case files: {expected-set(cases)}')
    return cases


def runtime_metadata(output, source_paths):
    packages = {}
    for name in ('numpy','scipy','obspy','matplotlib','pyfk','PyFocal'):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
        try:
            spec = util.find_spec({'PyFocal':'pyfocal'}.get(name,name))
            location = str(spec.origin) if spec else None
        except (ImportError,ValueError):
            location = None
        packages[name] = dict(version=version,module_path=location)
    tracked = set(source_paths)
    for pattern in ('inversions/*/grid_search.json', 'inversions/*/config.json',
                    'inversions/*/fingerprint.txt', 'path_models/*.nd','path_models/*.json',
                    'greens_cache/*.json','greens_cache/*.npz', 'selection/*.json',
                    'common_time_diagnostic/summary.json'):
        tracked.update(output.glob(pattern))
    tracked.update(p for p in (output/'summary.json',output/'channel_fits.json',
                              output/'selection/3H.ZRT.velocity.unfiltered_context.mseed') if p.exists())
    files = []
    for path in sorted(tracked):
        if not path.is_file():
            continue
        try:
            rel = path.relative_to(output)
            anchor = 'report_directory'
        except ValueError:
            try:
                rel,anchor = path.relative_to(ROOT),'repository_root'
            except ValueError:
                rel,anchor = path,'absolute_external'
        files.append(dict(anchor=anchor,path=str(rel),size_bytes=path.stat().st_size,sha256=sha256(path)))
    spec = util.find_spec('pyfk')
    compiled = []
    if spec and spec.origin:
        for path in Path(spec.origin).parent.rglob('*.so'):
            compiled.append(dict(path=str(path),sha256=sha256(path),size_bytes=path.stat().st_size))
    return dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),
        python_version=sys.version,python_executable=sys.executable,platform=platform.platform(),
        machine=platform.machine(),packages=packages,compiled_pyfk_extensions=compiled,
        file_hashes=files,
        portability='Artifact paths are relative to report directory or repository. Original input locations remain recorded in selection and GF sidecars. Native CRUST1.0 grids are external prerequisites; their dataset fingerprint is recorded, and all derived path columns are saved.',
        provenance_note='Versions describe the runtime executing this report. Use the same .condaenv Python used for inversion to capture its environment.')


def plot_diagnostics(output,cases,fits,primary):
    fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    ax=axes[0,0]
    labels=[s for s in ('joint_absolute','joint_5s','joint_10s','rayleigh_only','love_only') if s in cases]
    names={'joint_absolute':'Joint\nabsolute time','joint_5s':'Joint\n±5 s / phase','joint_10s':'Joint\n±10 s / phase','rayleigh_only':'Rayleigh\nonly','love_only':'Love\nonly'}
    bars=ax.bar(range(len(labels)),[cases[s]['variance_reduction_percent'] for s in labels],
                color=['#c4c9cc' if s=='joint_absolute' else '#407e9c' if s.startswith('joint') else '#84628f' for s in labels])
    for bar,label in zip(bars,labels):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f"{bar.get_height():.1f}%\nΔMT {cases[label]['tensor_cosine_angle_to_primary_deg']:.0f}°",ha='center',va='bottom',fontsize=8)
    ax.set_xticks(range(len(labels)),[names[s] for s in labels],fontsize=8)
    ax.set(ylim=(0,100),ylabel='Weighted variance reduction (%)',title='Timing and phase subsets change the preferred source')
    ax.text(.02,.97,'Separate-phase fits use different data subsets',transform=ax.transAxes,va='top',fontsize=8,color='.4')
    ax=axes[0,1]
    depths=[r for key,r in cases.items() if key.startswith('depth_') or key=='joint_5s']
    depths.sort(key=lambda r:r['depth_km'])
    ax.plot([r['depth_km'] for r in depths],[r['variance_reduction_percent'] for r in depths],'-o',color='#407e9c')
    for r in depths:
        ax.annotate(f"{r['variance_reduction_percent']:.1f}%\nΔMT {r['tensor_cosine_angle_to_primary_deg']:.0f}°",(r['depth_km'],r['variance_reduction_percent']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    ax.set(xlabel='Fixed source depth below sea level (km)',ylabel='Weighted variance reduction (%)',
           title='Depth sensitivity · same 15 phase windows')
    if depths:
        lo=min(r['variance_reduction_percent'] for r in depths);hi=max(r['variance_reduction_percent'] for r in depths)
        ax.set_ylim(lo-2,hi+4)
    ax=axes[1,0]
    omitted=sorted([r for key,r in cases.items() if key.startswith('omit_')],key=lambda r:r['label'])
    if omitted:
        x=np.arange(len(omitted))
        ax.bar(x,[r['tensor_cosine_angle_to_primary_deg'] for r in omitted],color='#84628f',alpha=.8,label='Tensor angle')
        ax.set_xticks(x,[r['label'].replace('omit_','') for r in omitted],rotation=45,fontsize=8)
        ax.set(ylabel='Tensor cosine angle to primary (°)',xlabel='Station omitted',title='Leave-one-station-out fits')
        right=ax.twinx();right.plot(x,[r['variance_reduction_percent'] for r in omitted],'o-',color='#dc8a45',lw=1.2,label='VR')
        right.axhline(primary['variance_reduction_percent'],color='#dc8a45',ls=':',lw=.8)
        right.set_ylabel('Weighted variance reduction (%)',color='#aa642b')
        ax.text(.02,.97,'Bars: tensor angle; orange: VR\nAngle is not Kagan fault rotation',transform=ax.transAxes,va='top',fontsize=8)
    else:
        ax.text(.5,.5,'No station omission fits saved',ha='center',va='center',transform=ax.transAxes)
    ax=axes[1,1]
    stations=sorted({r['station'] for r in fits},key=lambda s:next(r['distance_km'] for r in fits if r['station']==s))
    x=np.arange(len(stations));lookup={(r['station'],r['phase']):r for r in fits}
    for phase,offset,color,label in [('Rayleigh_z',-.18,'#287b9e','Rayleigh Z'),('Love_t',.18,'#84628f','Love T')]:
        values=[100*lookup[(s,phase)]['variance_reduction'] if (s,phase) in lookup else np.nan for s in stations]
        ax.bar(x+offset,values,width=.35,color=color,label=label)
    ax.set_xticks(x,stations,rotation=45,fontsize=8);ax.axhline(0,color='.4',lw=.6)
    ax.set(ylabel='Individual phase-window variance reduction (%)',title='Primary fit by station and component')
    ax.legend(fontsize=8,ncol=2)
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.15)
    fig.suptitle('Marine IGUANA · 10–20 s inversion diagnostics\nSensitivity of the fitted double couple limits source interpretation',fontsize=15)
    fig.savefig(output/'compact_diagnostics.png',dpi=160)
    plt.close(fig)


def plot_compact_waveforms(output, fits, primary):
    with np.load(output/'fitted_waveforms.npz') as arrays:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), layout='constrained')
        for ax, phase, title in zip(axes, ['Rayleigh_z','Love_t'], ['Rayleigh · vertical Z','Love · transverse T']):
            rows = sorted([r for r in fits if r['phase']==phase], key=lambda r:r['distance_km'])
            for i, row in enumerate(rows):
                prefix = row['station']+'_'+phase+'_'
                times, obs, syn = [arrays[prefix+key] for key in ('time_s','observed','synthetic')]
                scale=max(np.max(np.abs(obs)),np.max(np.abs(syn)),1e-30)
                ax.plot(times, i+.40*obs/scale, color='#263746', lw=1., label='Observed' if i==0 else None)
                ax.plot(times, i+.40*syn/scale, color='#d26828', lw=1., label='Synthetic' if i==0 else None)
            ax.set_yticks(range(len(rows)), [f"{r['station']}  CC {r['correlation']:.2f}" for r in rows], fontsize=9)
            ax.set(xlim=(0,160),ylim=(-.65,len(rows)-.35),xlabel='Seconds after origin',title=title)
            ax.grid(axis='x',alpha=.2)
            ax.legend(loc='upper right',fontsize=8,ncol=2)
        fig.suptitle(f"Exploratory Marine IGUANA · 10–20 s surface-wave inversion\nSDR {primary['strike_deg']:g}/{primary['dip_deg']:g}/{primary['rake_deg']:g}° · Mw {primary['moment_magnitude']:.2f} · weighted VR {primary['variance_reduction_percent']:.1f}%",fontsize=14)
        fig.supxlabel('Saved phase-window samples only · one amplitude divisor per observed/synthetic pair · independent phase lags ≤5 s\nMechanism changes with timing assumptions and station omission; source is not uniquely resolved',fontsize=9)
        fig.savefig(output/'compact_waveform_section.png',dpi=160)
        plt.close(fig)


def build_report(output):
    output=Path(output).resolve()
    summary_path=output/'summary.json'
    if not summary_path.exists():
        raise FileNotFoundError('Run the inversion workflow to completion before generating this report: '+str(summary_path))
    summary=read_json(summary_path)
    selection=read_json(output/'selection/selection.json')
    fits=read_json(output/'channel_fits.json')
    models=read_json(output/'path_models/model_summary.json')
    cases=collect_cases(output,summary)
    primary=cases[summary['primary_case']]
    # Reconstruct the reported objective independently from the saved channel fits.
    vr=1-sum(r['weighted_residual'] for r in fits)/sum(r['weighted_energy'] for r in fits)
    np.testing.assert_allclose(100*vr,primary['variance_reduction_percent'],atol=1e-7)
    passing={(r['station'],r['component']) for r in selection['rows'] if r['keep']}
    used={(r['station'],'Z' if r['phase']=='Rayleigh_z' else 'T') for r in fits}
    if passing!=used:
        raise ValueError('Saved fit windows differ from gate selection')
    rows=sorted(cases.values(),key=lambda r:(r['label'].startswith('omit_'),r['label']))
    with (output/'sensitivity.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    source_paths=[Path(__file__),ROOT/'scripts/marine_iguana_phase_gate.py',ROOT/'scripts/marine_iguana_forward.py',
                  ROOT/'scripts/run_marine_iguana_surface_inversion.py',ROOT/'src/pyfocal/services/forward.py',
                  ROOT/'src/pyfocal/services/inversion.py',ROOT/'src/pyfocal/services/path_models.py']
    source_paths += [p for p in (ROOT/'scripts/marine_iguana_common_time.py',) if p.exists()]
    runtime=runtime_metadata(output,source_paths)
    (output/'reproducibility.json').write_text(json.dumps(runtime,indent=2)+'\n')
    plot_diagnostics(output,cases,fits,primary)
    plot_compact_waveforms(output,fits,primary)
    g03=next(r for r in selection['rows'] if r['station']=='G03' and r['phase']=='Rayleigh')
    g31=next(r for r in selection['rows'] if r['station']=='G31' and r['phase']=='Rayleigh')
    max_offset=max(abs(r['actual_minus_mean_seafloor_km']) for r in models['stations'])
    event=summary['event'];best=summary['primary_solution']
    lines=[f"# Marine IGUANA · Fernandina · 10–20 s surface-wave inversion",'',
        f"The joint fit uses **{summary['station_count']} stations and {summary['phase_window_count']} phase windows**: "
        f"{len(selection['passing_stations']['Rayleigh'])} vertical Rayleigh candidates and {len(selection['passing_stations']['Love'])} transverse Love candidates. "
        f"At the relocated depth of {event['depth_km']:.6f} km below sea level, the primary {primary['grid_step_deg']:g}° double-couple grid fit is "
        f"**strike/dip/rake {sdr(best)}°, Mw {best['moment_magnitude']:.2f}, weighted VR {100*best['variance_reduction']:.1f}%**. "
        "It permits a separate synthetic lag of at most ±5 s for each phase window.", '',
        '**This is an exploratory, conditional waveform fit. The mechanisms are sensitive to timing, phase subset, and individual stations; the present data/model combination does not establish a unique focal mechanism.**','',
        '![Observed and predicted waveforms](compact_waveform_section.png)','',
        '## Event and selection','',
        f"Event `{event['event_id']}`; origin **{event['origin_utc']}**, local relocated epicenter "
        f"({event['latitude']:.6f}°, {event['longitude']:.6f}°). Location source: [Bell et al. data](https://zenodo.org/records/16761239).",'',
        f"Rayleigh Z: **{', '.join(selection['passing_stations']['Rayleigh'])}**. "
        f"Love T: **{', '.join(selection['passing_stations']['Love'])}**.",'',
        'The gate is RMS velocity within an assumed phase window divided by RMS velocity in −600 to −120 s pre-event noise, requiring a ratio ≥3. '
        'Rayleigh windows use 2–4 km/s and Love windows 2.5–4.5 km/s, both padded by 20 s. These are provisional brackets rather than measured dispersion or fitted arrivals. '
        'The numerator includes background noise; no noise-power subtraction or peak search is used. '
        'All automatic passes are included. G28/G39 transverse traces remain excluded following the user’s late-energy review; G25/G27 are additional unreviewed Love candidates.','',
        f"G03 is borderline: Rayleigh RMS SNR **{g03['snr_rms']:.6f}**. "
        f"G31 scores **{g31['snr_rms']:.3f}** and fails this RMS criterion despite a visible packet. "
        'Noise stability is stored as the ratio between the two pre-event half-window RMS values and is diagnostic only.','',
        '[Gate manifest](selection/selection.json) · [Gated Z/T sections](selection/rayleigh_love_snr_gated.png) · [SNR score plot](selection/phase_snr_scores.png)','',
        '## Processing and forward calculation','',
        'Responses are removed to physical velocity (m/s). Published OBSIC horizontal orientations rotate H1/H2 into geographic N/E and then radial/transverse components; '
        'horizontal traces are aligned on a common UTC sample grid before rotation. The vertical retains its native UTC grid. '
        'No tilt, compliance, or pressure subtraction is applied. Observations and synthetic basis traces receive the same fourth-order zero-phase 0.05–0.10 Hz Butterworth bandpass on their full contexts before phase trimming. '
        'Regenerated filtered observations match the previous displayed Z/T samples exactly.','',
        f"Each of the {models['station_count']} receivers has an independent great-circle path-averaged CRUST1.0 column and its own Green’s functions. "
        'Named layer thicknesses are path-length means; solid properties and water density/Vp are thickness-weighted path means. Water is retained with Vs=0. '
        f"Paths are sampled every {models['path_sampling_km']:g} km on native {models['native_crust1_cell_size_deg']:g}° cells. "
        'The global ak135-f continuation enters only below 60 km; CRUST1.0 uppermost mantle occupies the intervening depth. '
        'The resulting per-path layered columns approximate propagation through lateral structure; they do not perform a full 3D propagation calculation.','',
        'CRUST1.0 supplies no attenuation. Assumptions are crust Qκ=1456/Qμ=600, CRUST1.0 uppermost mantle Qκ=1446/Qμ=600, water Qκ=Qμ=10⁶, and ak135-f Q below the splice. '
        f"The receiver is placed 10⁻⁶ km inside the solid side of each modeled mean seafloor. Actual OBS depths differ by up to **{max_offset:.2f} km**; "
        'those depths and offsets are preserved in the model summary. Native 1° cells do not resolve the Fernandina edifice or local bathymetry.','',
        'The source is an impulsive double couple. A single positive scalar moment is fitted jointly; no independent station gains are fitted. '
        'Each station receives a common energy weight across its passing Z/T windows, so relative Z/T amplitudes are preserved while total observed energy is balanced among stations. '
        'The plotted observed/synthetic pair shares one display divisor; synthetic amplitudes are not independently normalized.','',
        '[Path and receiver summary](path_models/model_summary.json) · [Station paths](station_paths.png) · [Green’s-function audit](greens_cache/audit.json)','',
        '## Sensitivity','',
        '![Sensitivity diagnostics](compact_diagnostics.png)','',
        '| Fit | Depth km | Stations/windows | SDR ° | Mw | Weighted VR | ΔMT ° | Lags at limit |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['label']} | {r['depth_km']:.3f} | {r['station_count']}/{r['phase_window_count']} | "
            f"{r['strike_deg']:g}/{r['dip_deg']:g}/{r['rake_deg']:g} | {r['moment_magnitude']:.2f} | "
            f"{r['variance_reduction_percent']:.1f}% | {r['tensor_cosine_angle_to_primary_deg']:.1f} | {r['lags_at_limit']} |")
    lines += ['', 'ΔMT is the Frobenius cosine angle between signed moment tensors, weighted for symmetric off-diagonal entries. It is **not** the Kagan rotation angle or a formal confidence bound. '
        'Phase-only VR values refer to different data subsets, and station-omission fits change the objective’s data set; their larger VR values are not evidence of a better common model.','']
    absolute=cases.get('joint_absolute')
    if absolute:
        lines += [f"With no fitted time shifts, the best joint solution changes to **{absolute['strike_deg']:g}/{absolute['dip_deg']:g}/{absolute['rake_deg']:g}°** and VR falls to **{absolute['variance_reduction_percent']:.1f}%**. "
                  f"In the primary fit, **{primary['lags_at_limit']} of {summary['phase_window_count']} windows** reach the ±{primary['lag_limit_s']:g} s lag bound. "
                  'Arrival timing and source radiation remain coupled under this structure approximation.','']
    omitted=[r for r in rows if r['label'].startswith('omit_')]
    if omitted:
        most=max(omitted,key=lambda r:r['tensor_cosine_angle_to_primary_deg'])
        lines += [f"Leave-one-station-out tensor changes range from {min(r['tensor_cosine_angle_to_primary_deg'] for r in omitted):.1f}° to {most['tensor_cosine_angle_to_primary_deg']:.1f}° "
                  f"(largest change when omitting {most['label'].replace('omit_','')}). "
                  + (f"Removing borderline G03 changes the tensor by {cases['omit_G03']['tensor_cosine_angle_to_primary_deg']:.1f}°. " if 'omit_G03' in cases else '')
                  + 'These are sensitivity tests, not statistical error estimates.','']
    common_path=output/'common_time_diagnostic/summary.json'
    if common_path.exists():
        common=read_json(common_path);c=common['best'];b=c['best_solution']
        lines += [f"A diagnostic with **one shared delay for every phase and station**, searched over "
            f"{min(r['common_delay_s'] for r in common['profile']):g}–{max(r['common_delay_s'] for r in common['profile']):g} s, "
            f"prefers **+{c['common_delay_s']:g} s**, SDR **{sdr(b)}°**, Mw **{b['moment_magnitude']:.2f}**, VR **{100*b['variance_reduction']:.1f}%**. "
            f"Its tensor differs from the primary by {c['tensor_angle_to_primary_deg']:.1f}°. "
            'A shared delay can absorb source duration, centroid timing, or structural phase errors; this does not establish that the catalog origin is wrong.','',
            '[Shared-delay profile](common_time_diagnostic/common_delay_profile.png) · [Shared-delay waveform fits](common_time_diagnostic/best_common_delay_fits.png) · [Shared-delay metadata](common_time_diagnostic/summary.json)','']
    lines += ['## Numerical checks','',
        'The production FK settings are Δt=1 s, npt=512, dk=0.0375, with 120 pre-arrival samples and a 200 km model cutoff. '
        'Saved nearest/farthest-path checks against dk=0.01875 give at most 0.324% relative basis L2 difference in the fitting windows. '
        'Extending npt from 512 to 2048 changes the corresponding basis by approximately 1.8%. '
        'These comparisons characterize the tested paths and frequency band rather than every possible model. '
        'Path averaging at 2 km versus 0.25 km changes water thickness by at most 0.0126 km and Moho depth by at most 0.0414 km across the selected paths.','',
        'The receiver solid-side offset is numerically stable. A matched wet/dry physical check gives a full transverse waveform difference of approximately 3%; '
        'the complete transverse Green’s function contains P–SV near-field terms as well as the SH contribution. Water loading need not leave the complete transverse waveform exactly unchanged.','',
        '[Production-resolution checks](greens_cache/short_context_validation.json) · [Acoustic consistency check](path_models/acoustic_limit_validation.json)','',
        '## Reproduce and inspect','',
        'From the repository root, using the Python environment with working compiled PyFK and ObsPy:', '',
        '```bash',
        'PYTHONPATH=src:scripts .condaenv/bin/python scripts/run_marine_iguana_surface_inversion.py --prepare --diagnostics --jackknife',
        'PYTHONPATH=src:scripts .condaenv/bin/python scripts/marine_iguana_common_time.py',
        'PYTHONPATH=src:scripts .condaenv/bin/python scripts/report_marine_iguana_surface_inversion.py',
        '```','',
        'Native CRUST1.0 files `crust1.bnds`, `crust1.vp`, `crust1.vs`, and `crust1.rho` must be available through `PYFOCAL_CRUST1_DATA` or a discovered local directory. '
        'Waveform downloads and response metadata are reused from the event directory. The report generator reads saved results and can be rerun without Green’s-function calculations. '
        'Derived path profiles, all case grids/configurations, fitted samples, selection details, and Green’s-function caches are saved under this directory.','',
        '[Machine-readable summary](summary.json) · [All fit sensitivities](sensitivity.csv) · [Per-window fit scores](channel_fits.json) · [Fitted waveform arrays](fitted_waveforms.npz) · [Environment and SHA-256 manifest](reproducibility.json)','',
        f"Report generated {runtime['generated_at_utc']} with Python {platform.python_version()}. "
        'The manifest records package versions, compiled PyFK hashes, workflow/service hashes, calibrated input hashes, per-path models, and saved inversion/cache artifacts. '
        'Relative artifact paths keep this report usable when its directory is copied; original external data locations and fingerprints remain available in source metadata.','']
    if (output/'corrected_10-20s/report.md').exists():
        lines[2:2] = ['**Superseded result:** The [corrected 10–20 s inversion](corrected_10-20s/report.md) is complete, using 35 Rayleigh Z and 10 Love T windows at 36 stations. It fixes observed-band noise leakage, native PyFK high-pass amplitude calibration, and cropped-window lag handling. The earlier result below is retained for historical audit; its mechanism and Mw are superseded by the corrected analysis and its documented source ambiguity.', '']
    (output/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(output/'report.md'),case_count=len(cases),station_count=summary['station_count'],
                          phase_window_count=len(fits),verified_reconstructed_vr=vr,
                          environment_manifest=str(output/'reproducibility.json')),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args()
    build_report(args.output)

if __name__=='__main__':main()
