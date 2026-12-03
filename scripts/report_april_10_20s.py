#!/usr/bin/env python3
"""Report the saved 13 April 2023 Marine IGUANA 10–20 s DC inversions.

Reads saved solutions and fitted samples. It never changes a selection or fit.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from obspy.imaging.beachball import aux_plane, beach

from report_marine_iguana_corrected import collect_cases, collect_path_models
from report_marine_iguana_surface_inversion import runtime_metadata, tensor_angle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'downloads/MarineIGUANA/fernandina_candidate_screen/full_network/20230413T093327/inversion_10-20s'
PHASES = [('Rayleigh_z', 'Rayleigh', 'Z', '#176891'),
          ('Love_t', 'Love', 'T', '#793e8d')]
OBS = '#253747'; SYN = '#da722d'


def read(path):
    return json.loads(Path(path).read_text())


def sdr(best, digits=0):
    return '/'.join(f'{best[key]:.{digits}f}' for key in ('strike_deg', 'dip_deg', 'rake_deg'))


def save(fig, output, name, dpi=170):
    fig.savefig(output/(name+'.png'), dpi=dpi)
    fig.savefig(output/(name+'.pdf'))
    plt.close(fig)


def stations_by_distance(fits):
    distance = {row['station']: row['distance_km'] for row in fits}
    return sorted(distance, key=distance.get)


def array_pair(arrays, row):
    key = row['station']+'_'+row['phase']+'_'
    return tuple(np.asarray(arrays[key+kind], float) for kind in ('time_s', 'observed', 'synthetic'))


def phase_stats(fits, limit):
    total_energy = sum(row['weighted_energy'] for row in fits)
    stats = {}
    for phase, name, component, _ in PHASES:
        rows = [row for row in fits if row['phase']==phase]
        energy = sum(row['weighted_energy'] for row in rows)
        residual = sum(row['weighted_residual'] for row in rows)
        stats[name] = dict(component=component, window_count=len(rows),
            stations=[row['station'] for row in rows],
            variance_reduction_percent=100*(1-residual/energy) if energy else None,
            weighted_energy=energy, weighted_residual=residual,
            objective_energy_fraction=energy/total_energy,
            median_correlation=float(np.median([row['correlation'] for row in rows])) if rows else None,
            lags_at_limit=sum(abs(row['shift_s'])>=limit-.01 for row in rows) if limit else 0,
            negative_vr_windows=sum(row['variance_reduction']<0 for row in rows))
    return stats


def beachball(ax, best, color='#337da3', size=1.8):
    ax.add_collection(beach([best[key] for key in ('strike_deg', 'dip_deg', 'rake_deg')],
        xy=(0,0), width=size, linewidth=1.1, facecolor=color, edgecolor=OBS))
    ax.text(0,1.04,'N',ha='center',va='bottom',fontsize=9)
    ax.text(1.04,0,'E',ha='left',va='center',fontsize=9)
    ax.set(aspect='equal', xlim=(-1.18,1.18), ylim=(-1.05,1.2)); ax.axis('off')


def plot_primary(output, summary, primary, stats):
    best = summary['primary_solution']
    auxiliary = dict(zip(('strike_deg','dip_deg','rake_deg'), map(float,
        aux_plane(best['strike_deg'],best['dip_deg'],best['rake_deg']))))
    fig = plt.figure(figsize=(10.8,5.4), layout='constrained')
    grid = fig.add_gridspec(1,2,width_ratios=(1,1.55))
    ax=fig.add_subplot(grid[0]); beachball(ax,best)
    ax=fig.add_subplot(grid[1]); ax.axis('off')
    ax.text(0,.98,f"Strike / dip / rake: {sdr(best)}°\nAuxiliary plane: {sdr(auxiliary,1)}°",
            fontsize=16,weight='bold',va='top',linespacing=1.7)
    ax.text(0,.69,f"Mw {best['moment_magnitude']:.2f} · weighted VR {primary['variance_reduction_percent']:.1f}%\n"
        f"Fixed depth {primary['depth_km']:.3f} km below sea level\n"
        f"{summary['station_count']} stations · {summary['phase_window_count']} fitted phase windows\n"
        f"Per-window synthetic delays bounded by ±{primary['lag_limit_s']:g} s",
        fontsize=12,va='top',linespacing=1.7)
    phase_lines=[]
    for _,name,component,_ in PHASES:
        row=stats[name]
        vr='—' if row['variance_reduction_percent'] is None else f"{row['variance_reduction_percent']:.1f}%"
        phase_lines.append(f"{name} {component}: {row['window_count']} windows · joint-solution VR {vr}")
    ax.text(0,.35,'\n'.join(phase_lines),fontsize=11,va='top',linespacing=1.8)
    ax.text(0,.12,'Double-couple grid fit; either nodal plane represents the same tensor.\n'
        'Sparse transverse coverage and depth/timing sensitivity limit interpretation.',
        fontsize=9,color='.35',va='top',linespacing=1.5)
    fig.suptitle('Marine IGUANA · Fernandina · 13 April 2023, 09:33:27.508 UTC\n'
                 'Joint Rayleigh Z + Love T · 10–20 s',fontsize=14)
    save(fig,output,'trial_beachball')
    return auxiliary


def plot_section(output, fits, summary, primary):
    stations=stations_by_distance(fits)
    lookup={(row['station'],row['phase']):row for row in fits}
    distance={row['station']:row['distance_km'] for row in fits}
    all_times=[]
    with np.load(output/'fitted_waveforms.npz') as arrays:
        for row in fits:
            all_times.extend(array_pair(arrays,row)[0][[0,-1]])
        limits=(max(0,min(all_times)-10),max(all_times)+15)
        fig,axes=plt.subplots(1,2,figsize=(15,max(7,.58*len(stations)+1.4)),sharey=True,layout='constrained')
        for ax,(phase,name,component,_) in zip(axes,PHASES):
            count=0
            for i,station in enumerate(stations):
                row=lookup.get((station,phase))
                if row is None:
                    ax.text(np.mean(limits),i,'No passing window',ha='center',va='center',fontsize=8,color='.65')
                    continue
                times,observed,synthetic=array_pair(arrays,row)
                divisor=max(np.max(np.abs(observed)),np.max(np.abs(synthetic)),1e-30)
                ax.plot(times,i+.36*observed/divisor,color=OBS,lw=1)
                ax.plot(times,i+.36*synthetic/divisor,color=SYN,lw=1)
                ax.text(limits[1]-2,i-.26,f"CC {row['correlation']:.2f} · VR {100*row['variance_reduction']:.0f}% · lag {row['shift_s']:+g} s",
                        ha='right',va='center',fontsize=7,color='.35')
                count+=1
            ax.set(xlim=limits,ylim=(len(stations)-.4,-.7),xlabel='Seconds after origin',
                   title=f'{name} {component} · {count} fitted windows')
            ax.set_yticks(range(len(stations)),[f'{s}  {distance[s]:.0f} km' for s in stations],fontsize=8)
            ax.grid(axis='x',alpha=.18)
            ax.legend(handles=[Line2D([],[],color=OBS,label='Observed'),Line2D([],[],color=SYN,label='Synthetic')],
                      ncol=2,loc='lower left',fontsize=9)
        best=summary['primary_solution']
        fig.suptitle(f"Fernandina · 13 April 2023 · 10–20 s joint double-couple fit\n"
            f"SDR {sdr(best)}° · Mw {best['moment_magnitude']:.2f} · weighted VR {primary['variance_reduction_percent']:.1f}%",fontsize=14)
        fig.supxlabel('Only fitted time windows are drawn. Each observed/synthetic pair shares one amplitude divisor.\n'
            'One joint scalar moment; no fitted station gains. Plotted synthetics include the reported per-window delay.',fontsize=9)
        save(fig,output,'compact_waveform_section')


def plot_pages(output,fits,per_page=5):
    stations=stations_by_distance(fits)
    lookup={(row['station'],row['phase']):row for row in fits}
    directory=output/'individual_fits';directory.mkdir(exist_ok=True)
    paths=[]
    with np.load(output/'fitted_waveforms.npz') as arrays:
        for start in range(0,len(stations),per_page):
            group=stations[start:start+per_page]
            fig,axes=plt.subplots(len(group),2,figsize=(14,2.05*len(group)+1),squeeze=False,layout='constrained')
            for i,station in enumerate(group):
                pairs=[array_pair(arrays,lookup[(station,p)]) for p,_,_,_ in PHASES if (station,p) in lookup]
                limits=(min(a[0].min() for a in pairs)-8,max(a[0].max() for a in pairs)+8)
                for ax,(phase,name,component,_) in zip(axes[i],PHASES):
                    row=lookup.get((station,phase))
                    if row is None:
                        ax.text(.5,.5,f'{station} · {name}: no passing window',transform=ax.transAxes,ha='center',va='center',color='.55')
                        ax.set_yticks([])
                    else:
                        times,observed,synthetic=array_pair(arrays,row)
                        ax.plot(times,observed*1e9,color=OBS,lw=1)
                        ax.plot(times,synthetic*1e9,color=SYN,lw=1)
                        ax.axhline(0,color='.6',lw=.5)
                        ax.set_ylabel('Velocity (nm/s)',fontsize=8)
                        ax.set_title(f"{station} · {name} {component} · {row['distance_km']:.0f} km · gate SNR {row.get('gate_snr',row['snr']):.1f}\n"
                            f"CC {row['correlation']:.2f} · VR {100*row['variance_reduction']:.1f}% · delay {row['shift_s']:+g} s",fontsize=9)
                    ax.set_xlim(limits);ax.grid(axis='x',alpha=.18);ax.tick_params(labelsize=8)
                    ax.set_xlabel('Seconds after origin',fontsize=8)
            fig.suptitle('Fernandina · 13 April 2023 · 10–20 s · primary joint fit\n'
                'Observed: dark blue · synthetic: orange · physical velocities, with one joint scalar moment',fontsize=12)
            name=f'waveform_fits_{start//per_page+1:02d}'
            save(fig,directory,name,150);paths.append('individual_fits/'+name+'.png')
    return paths


def pretty_case(name,case):
    names={'joint_5s':'Joint · ±5 s (primary)','joint_absolute':'Joint · absolute time',
           'joint_10s':'Joint · ±10 s','rayleigh_only':'Rayleigh Z only','love_only':'Love T only'}
    return names.get(name,f"Depth {case['depth_km']:g} km" if name.startswith('depth_') else name.replace('omit_','Omit '))


def plot_sensitivity(output,cases,summary):
    names=[name for name in ('joint_5s','joint_absolute','joint_10s','rayleigh_only','love_only') if name in cases]
    names+=sorted((name for name in cases if name.startswith('depth_')),key=lambda name:cases[name]['depth_km'])
    nrows=int(np.ceil(len(names)/3))
    fig,axes=plt.subplots(nrows,3,figsize=(12,3.75*nrows+.5),squeeze=False,layout='constrained')
    for ax,name in zip(axes.flat,names):
        row=cases[name];beachball(ax,row,size=1.6)
        ax.set_title(f"{pretty_case(name,row)}\nSDR {sdr(row)}° · Mw {row['moment_magnitude']:.2f}\n"
            f"VR {row['variance_reduction_percent']:.1f}% · ΔMT {row['tensor_cosine_angle_to_primary_deg']:.0f}°",fontsize=9.5)
        ax.text(0,-1.03,f"{row['phase_window_count']} windows · depth {row['depth_km']:.2f} km",ha='center',fontsize=8,color='.4')
    for ax in list(axes.flat)[len(names):]:ax.axis('off')
    fig.suptitle('Fernandina · 13 April 2023 · 10–20 s mechanism sensitivity',fontsize=15)
    fig.supxlabel('Phase-only VR values refer to different data subsets. ΔMT is a signed tensor cosine angle, not a Kagan rotation.\n'
                  'These tests change assumptions; they are not confidence bounds.',fontsize=9)
    save(fig,output,'mechanism_sensitivity')
    omitted=sorted((name for name in cases if name.startswith('omit_')))
    if omitted:
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained');x=np.arange(len(omitted))
        ax.bar(x,[cases[name]['tensor_cosine_angle_to_primary_deg'] for name in omitted],color='#8b6592')
        ax.set_xticks(x,[name.replace('omit_','') for name in omitted],fontsize=9)
        ax.set(xlabel='Omitted station',ylabel='Signed tensor cosine angle to primary (°)')
        ax.grid(axis='y',alpha=.18)
        right=ax.twinx();right.plot(x,[cases[name]['variance_reduction_percent'] for name in omitted],'o-',color=SYN)
        right.axhline(cases[summary['primary_case']]['variance_reduction_percent'],color=SYN,ls=':',lw=1)
        right.set_ylabel('Weighted variance reduction (%)',color=SYN)
        fig.suptitle('Fernandina · 13 April 2023 · station omission sensitivity',fontsize=14)
        fig.supxlabel('Remaining stations retain station-energy normalization; omitted-station VR uses different observations.\n'
                      'Angle is not a confidence interval or a Kagan rotation.',fontsize=9)
        save(fig,output,'station_omission_sensitivity')




def plot_ambiguity(output,cases):
    names=[('joint_5s','Primary · phase lags ±5 s'),('joint_10s','Phase lags ±10 s'),
           ('omit_G47','Omit G47 · phase lags ±5 s'),('omit_G09','Omit G09 · phase lags ±5 s')]
    names=[(name,title) for name,title in names if name in cases]
    if len(names)<2:return False
    fig,axes=plt.subplots(1,len(names),figsize=(3.9*len(names),5.6),squeeze=False,layout='constrained')
    for ax,(name,title) in zip(axes.flat,names):
        row=cases[name];beachball(ax,row,size=1.7)
        ax.set_title(f"{title}\nSDR {sdr(row)}° · Mw {row['moment_magnitude']:.2f}\nVR {row['variance_reduction_percent']:.1f}% · ΔMT {row['tensor_cosine_angle_to_primary_deg']:.0f}°",fontsize=10)
        ax.text(0,-1.03,f"{row['station_count']} stations / {row['phase_window_count']} windows",ha='center',fontsize=9,color='.4')
    fig.suptitle('Fernandina · 13 April 2023 · 10–20 s mechanism ambiguity',fontsize=15)
    fig.supxlabel('Good waveform fits do not resolve a unique mechanism.\n'
                  'All are fixed at the relocated 4.585 km depth. Omission fits use fewer observations; their VR values are different objectives.\n'
                  'ΔMT is a signed tensor cosine angle to the primary, not a Kagan rotation or a confidence interval.',fontsize=10)
    save(fig,output,'ambiguity_comparison')
    return True


def plot_common_delay(output,summary):
    path=output/'common_time_diagnostic/summary.json'
    if not path.exists():return None
    result=read(path);profile=result['profile']
    delays=[row['common_delay_s'] for row in profile]
    vr=[100*row['best_solution']['variance_reduction'] for row in profile]
    angles=[tensor_angle(row['best_solution'],summary['primary_solution']) for row in profile]
    fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
    ax.plot(delays,vr,color='.6',lw=1)
    dots=ax.scatter(delays,vr,c=angles,cmap='viridis',vmin=0,vmax=180,s=50,zorder=3)
    ax.axvline(0,color='.5',ls=':',lw=1)
    best=result['best'];b=best['best_solution']
    ax.annotate(f"Best common delay {best['common_delay_s']:+g} s\nSDR {sdr(b)}° · Mw {b['moment_magnitude']:.2f}\nVR {100*b['variance_reduction']:.1f}%",
        (best['common_delay_s'],100*b['variance_reduction']),xytext=(15,-55),textcoords='offset points',fontsize=10)
    ax.set(xlabel='One common synthetic delay for all selected windows (s)',ylabel='Weighted variance reduction (%)')
    ax.grid(alpha=.18);fig.colorbar(dots,ax=ax,label='Signed tensor cosine angle to primary (°)',shrink=.8)
    fig.suptitle('Fernandina · 13 April 2023 · common timing / mechanism tradeoff',fontsize=14)
    fig.supxlabel('Same fixed observed windows and station weights; mechanism and one scalar moment refitted at each common delay.\n'
                  'Positive delay moves the synthetic later. This is a diagnostic, not an independent origin-time estimate.',fontsize=9)
    save(fig,output,'common_delay_diagnostic')
    return result


def build(output):
    output=Path(output).resolve();summary=read(output/'summary.json');fits=read(output/'channel_fits.json')
    selection=read(output/'selection.json');cases=collect_cases(output,summary);primary=cases[summary['primary_case']]
    expected={(row['station'],row['component']) for row in selection['rows'] if row['keep']}
    used={(row['station'],'Z' if row['phase']=='Rayleigh_z' else 'T') for row in fits}
    if used!=expected:raise ValueError(f'Saved selection differs from fit: expected={expected}, used={used}')
    if len(fits)!=summary['phase_window_count'] or len({row['station'] for row in fits})!=summary['station_count']:
        raise ValueError('Summary station/window counts do not agree with fit records')
    energy=sum(row['weighted_energy'] for row in fits);residual=sum(row['weighted_residual'] for row in fits)
    np.testing.assert_allclose(100*(1-residual/energy),primary['variance_reduction_percent'],atol=1e-7)
    last_sample=-np.inf
    with np.load(output/'fitted_waveforms.npz') as arrays:
        for row in fits:
            time,obs,syn=array_pair(arrays,row)
            last_sample=max(last_sample,float(time[-1]))
            assert len(time)==len(obs)==len(syn) and np.all(np.isfinite(obs)) and np.all(np.isfinite(syn))
            np.testing.assert_allclose(1-np.sum((obs-syn)**2)/np.sum(obs**2),row['variance_reduction'],atol=1e-9)
    gate_lookup={(row['station'],row['component']):row for row in selection['rows'] if row['keep']}
    for row in fits:
        gate_row=gate_lookup[(row['station'],'Z' if row['phase']=='Rayleigh_z' else 'T')]
        row['gate_snr']=float(gate_row['snr_conservative'])
    stats=phase_stats(fits,primary['lag_limit_s']);aux=plot_primary(output,summary,primary,stats)
    plot_section(output,fits,summary,primary);pages=plot_pages(output,fits);plot_sensitivity(output,cases,summary)
    common=plot_common_delay(output,summary)
    ambiguity=plot_ambiguity(output,cases)
    models=collect_path_models(output,selection,stations_by_distance(fits))
    rows=sorted(cases.values(),key=lambda row:(row['label'].startswith('omit_'),row['label']))
    with (output/'sensitivity.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report_stats=dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),primary_case=summary['primary_case'],
        phase_statistics=stats,auxiliary_plane=aux,joint_vr_reconstructed_percent=100*(1-residual/energy),
        validation='Selection, saved arrays, per-window VR and joint weighted VR agree.',
        sensitivity_cases=cases,source_model_summary='path_models/model_summary.json',common_delay_diagnostic=common)
    (output/'report_statistics.json').write_text(json.dumps(report_stats,indent=2)+'\n')
    sources=[Path(__file__),output/'summary.json',output/'selection.json',output/'fitted_waveforms.npz',output/'channel_fits.json']
    sources+=list((output/'workflow').glob('*.py'))+list(output.glob('*.py'))
    sources+=[output/'independent_fit_audit.json',output/'common_time_diagnostic/summary.json',output/'verification.json',output/'run_complete.json']
    (output/'report_reproducibility.json').write_text(json.dumps(runtime_metadata(output,sources),indent=2)+'\n')
    best=summary['primary_solution'];event=summary['event']
    phase_rows=''.join(f"<tr><td>{name} {row['component']}</td><td>{row['window_count']}</td><td>{row['variance_reduction_percent']:.1f}%</td>"
        f"<td>{100*row['objective_energy_fraction']:.1f}%</td><td>{escape(', '.join(row['stations']))}</td></tr>" for name,row in stats.items())
    case_rows=''.join(f"<tr><td>{escape(pretty_case(row['label'],row))}</td><td>{row['depth_km']:.3f}</td><td>{sdr(row)}</td>"
        f"<td>{row['moment_magnitude']:.2f}</td><td>{row['variance_reduction_percent']:.2f}%</td>"
        f"<td>{row['tensor_cosine_angle_to_primary_deg']:.1f}°</td><td>{row['phase_window_count']}</td></tr>" for row in rows)
    next_time=151.6312
    metadata_file=output.parent/'metadata.json'
    if metadata_file.exists():next_time=read(metadata_file)['event'].get('next_relocated_event_dt_s',next_time)
    noise=selection.get('noise_window_seconds')
    if noise is None:
        first=selection['rows'][0];noise=[float(first['noise_start_s']),float(first['noise_end_s'])]
    omission_note=''
    omissions=sorted((row for name,row in cases.items() if name.startswith('omit_')),key=lambda row:row['tensor_cosine_angle_to_primary_deg'],reverse=True)
    if omissions and omissions[0]['tensor_cosine_angle_to_primary_deg']>30:
        worst=omissions[0]
        omission_note=f" Station omission is also influential: removing {worst['label'].replace('omit_','')} moves the winner {worst['tensor_cosine_angle_to_primary_deg']:.1f}° in signed tensor angle."
    timing_note=''
    if 'joint_10s' in cases:
        wider=cases['joint_10s']
        timing_note=f" <b>Timing ambiguity:</b> widening the permitted per-window delays to ±{wider['lag_limit_s']:g} s gives SDR {sdr(wider)}°, VR {wider['variance_reduction_percent']:.2f}%, with a signed tensor angle of {wider['tensor_cosine_angle_to_primary_deg']:.1f}° to the primary. A near-180° angle means nearly reversed source polarity; the good waveform fit does not establish a unique slip sense." if wider['tensor_cosine_angle_to_primary_deg']>120 else ''
    ambiguity_html='<a href="ambiguity_comparison.pdf"><img src="ambiguity_comparison.png" alt="Timing and influential station mechanism ambiguity"></a>' if ambiguity else ''
    common_html='<a href="common_delay_diagnostic.pdf"><img src="common_delay_diagnostic.png" alt="Common delay and mechanism diagnostic"></a>' if common else ''
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Fernandina · 13 April 2023 · 10–20 s inversion</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1150px;margin:36px auto;padding:0 22px;color:#253747}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:8px 10px;border-bottom:1px solid #d4dde2;text-align:left}}th{{background:#edf3f6}}a{{color:#176891}}.note{{background:#f4f0e9;padding:15px;border-left:4px solid #b8834d}}h1{{line-height:1.2}}code{{background:#eef2f4;padding:2px 4px}}.small{{font-size:14px;color:#52606a}}</style>
<h1>Fernandina · 13 April 2023</h1><p>Joint Rayleigh Z + Love T inversion at <b>10–20 s</b> (0.05–0.10 Hz). Origin <b>{escape(event['origin_utc'])} UTC</b>, epicenter {event['latitude']:.6f}°, {event['longitude']:.6f}°. Catalog ML ≈3.87; catalog depth error ≈2.9 km.</p>
<p>The fixed relocated-depth double-couple fit gives <b>strike/dip/rake {sdr(best)}°, Mw {best['moment_magnitude']:.2f}, weighted variance reduction {primary['variance_reduction_percent']:.2f}%</b>, at <b>{primary['depth_km']:.3f} km below sea level</b>. The equivalent auxiliary plane is {sdr(aux,1)}°. The two planes do not identify the physical fault plane.</p>
<a href="trial_beachball.pdf"><img src="trial_beachball.png" alt="Primary double-couple beachball and source parameters"></a>
<p class="note">This is a trial double-couple solution. Only <b>{stats['Love']['window_count']} transverse windows</b> pass at 10–20 s; Love-only coverage cannot independently establish a robust mechanism. Timing, depth, and station-omission results below assess sensitivity rather than confidence limits. No full moment tensor or isotropic component was fitted.{timing_note}{omission_note}</p>{ambiguity_html}
<h2>Observed and fitted waveforms</h2><a href="compact_waveform_section.pdf"><img src="compact_waveform_section.png" alt="Observed and synthetic fitted windows"></a>
<p>Dark blue is observed velocity; orange is synthetic. The section preserves the observed/synthetic amplitude ratio using one shared plotting divisor per pair. One scalar moment is fitted jointly, with no separate station gains. Synthetics include their correlation-selected phase delay, limited to ±{primary['lag_limit_s']:g} s. Only fitted support is drawn. Physical-amplitude plots in nm/s: {' · '.join(f'<a href="{path}">page {i+1}</a>' for i,path in enumerate(pages))}.</p>
<table><tr><th>Component</th><th>Windows</th><th>Joint-solution VR</th><th>Objective energy</th><th>Stations</th></tr>{phase_rows}</table>
<p class="small">Phase VR here evaluates the same joint solution. It is distinct from independently optimized phase-only solutions below. The station-energy weights balance each station's combined selected components; they do not force equal Rayleigh and Love contributions.</p>
<h2>Selection and processing</h2><p>{summary['station_count']} stations and {summary['phase_window_count']} phase windows passed the saved gate. The requested 10–20 s band is used for both Z and T, including stations whose transverse data looked better in 8–16 s in the screening exercise. No traces were selected by their synthetic fit.</p>
<p>Selection requires padded-window RMS divided by the larger of two fixed noise-half RMS values ≥3, plus the largest 0–600 s envelope peak inside the unpadded arrival bracket. Nominal Rayleigh brackets use 2–4 km/s; Love brackets use 2.5–4.5 km/s. Fit windows extend these brackets by ±20 s, clipped to 0–600 s. The fit-page gate SNR is this conservative noise-half ratio. The saved noise interval is {escape(str(noise))} s relative to origin. The full selection, including failures, is in <a href="selection.json">selection.json</a>. The next relocated earthquake starts {next_time:.3f} s later; the latest fitted sample is {last_sample:.1f} s. Long-period zero-phase filtering is nonlocal in time, so this separation is not by itself proof of zero contamination.</p>
<p>Calibrated velocity and OBSIC horizontal orientations are inherited from the downloaded three-component context. Data and Green functions use the same strict zero-phase cosine FFT band: 0.050/0.055/0.095/0.100 Hz. PyFK's native high-pass transition is 0.002–0.004 Hz, below the fitting band. Synthetic phase shifts sample the full filtered context, avoiding zero-filled cropped edges. Tilt/compliance corrections are not applied.</p>
<h2>Structure and Green functions</h2><p>Each selected station has its own path-averaged CRUST1.0 water and solid profile, with a global ak135-f continuation below 60 km. These profiles are calculated independently for each source–receiver path; the complete array does not share one common column. Each path is represented by a 1D column for Green-function calculation, so this is not a full 3D propagation model. Native 1° CRUST1.0 cells do not resolve the volcanic edifice. Receivers are placed at the solid side of the path-mean modeled seafloor; actual OBS depths are retained in metadata. Maximum actual-minus-modeled receiver-depth offset: {models['maximum_absolute_receiver_depth_offset_km']:.2f} km.</p>
<a href="path_models/path_profiles.png"><img src="path_models/path_profiles.png" alt="Station-specific path-averaged crustal profiles"></a>
<h2>Sensitivity</h2>{common_html}<a href="mechanism_sensitivity.pdf"><img src="mechanism_sensitivity.png" alt="Mechanism sensitivity to timing, component subset and depth"></a>
<p>All solutions use a {primary['grid_step_deg']:g}° strike/dip/rake grid and one positive scalar moment. Each candidate's per-window delay is selected by signed waveform correlation, then its scalar moment is fitted by weighted squared error. A higher VR from a different phase subset or station omission is evaluated on different observations and is not direct improvement on the primary objective. ΔMT is the signed tensor Frobenius cosine angle, not a Kagan fault rotation.</p>
<table><tr><th>Case</th><th>Depth (km)</th><th>Strike/dip/rake (°)</th><th>Mw</th><th>Weighted VR</th><th>ΔMT</th><th>Windows</th></tr>{case_rows}</table>
{('<a href="station_omission_sensitivity.pdf"><img src="station_omission_sensitivity.png" alt="Station omission sensitivity"></a>' if any(name.startswith('omit_') for name in cases) else '')}
<h2>Saved numerical products</h2><p><a href="summary.json">Summary</a> · <a href="channel_fits.json">Per-window fit scores</a> · <a href="fitted_waveforms.npz">Fitted sample arrays</a> · <a href="sensitivity.csv">Sensitivity table</a> · <a href="report_statistics.json">Phase statistics and report checks</a> · <a href="independent_fit_audit.json">Independent fit audit</a> · <a href="verification.json">All-case and Green-function verification</a> · <a href="report_reproducibility.json">Software versions and file fingerprints</a> · <a href="path_models/model_summary.json">Path-model metadata</a></p>
<p class="small">Event location and local magnitude: <a href="https://zenodo.org/records/16761239">Bell et al. released catalog</a>. Report generated {report_stats['generated_at_utc']}. Numerical checks verified that the saved selection matches fitted windows, waveform arrays reproduce their per-window scores, and their weighted residuals reproduce the reported joint VR.</p></html>'''
    (output/'index.html').write_text(html)
    print(json.dumps(dict(report=str(output/'index.html'),primary_beachball=str(output/'trial_beachball.png'),
        phase_statistics=stats,validation=report_stats['validation']),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=DEFAULT)
    build(parser.parse_args().output)
