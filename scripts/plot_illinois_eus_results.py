#!/usr/bin/env python3
"""Render EUS experiment summaries and saved fixed-solution fits; no searches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from obspy.imaging.beachball import beach

import run_illinois_eus_dgr as batch
import run_standard_eus_validation as standard
from plot_bellmont_fits_10hz import DisplayOnlyEngine, build_fits
from run_bellmont_mtuq_comparison import kagan_angle
from pyfocal.services.project import save_project_for_inversion
from stage_illinois_candidates import EVENTS, write_json


def sdr(best):
    return [best[f'{k}_deg'] for k in ('strike', 'dip', 'rake')]


def label_sdr(values):
    return '/'.join(f'{v:g}' for v in values)


def plot_fits(summary, title):
    fits = build_fits(summary, DisplayOnlyEngine())
    destination = Path(summary['project']).parent.parent
    stations = sorted({s for s, _ in fits}, key=lambda s: next(r['distance_deg'] for (name, _), r in fits.items() if name == s))
    for page, offset in enumerate(range(0, len(stations), 8), 1):
        subset = stations[offset:offset+8]
        fig, axes = plt.subplots(len(subset), 3, figsize=(12, 1.4*len(subset)+1.3), squeeze=False, layout='constrained')
        for i, station in enumerate(subset):
            meta = next(r for (name, _), r in fits.items() if name == station)
            for j, phase in enumerate(batch.control.shared.PHASES):
                ax = axes[i, j]; r = fits.get((station, phase))
                if i == 0:
                    ax.set_title(('Rayleigh Z', 'Rayleigh R', 'Love T')[j])
                if j == 0:
                    ax.set_ylabel(f"{station}\n{meta['distance_deg']*111.1949:.0f} km / {meta['azimuth_deg']:.0f} deg", fontsize=8)
                if r is None:
                    ax.set(xticks=[], yticks=[])
                    ax.text(.5,.5,'Not selected',transform=ax.transAxes,ha='center',color='.6',fontsize=9)
                    for spine in ax.spines.values(): spine.set_visible(False)
                    continue
                scale = max(np.max(np.abs(r['observed'])), np.max(np.abs(r['synthetic'])), 1.e-30)
                ax.plot(r['time_s'], r['observed']/scale, color='black', lw=.65)
                ax.plot(r['time_s'], r['synthetic']/scale, color='C0', lw=.8)
                ax.text(.99,.97,f"CC {r['correlation']:.2f} | {r['shift_s']:+.1f} s",transform=ax.transAxes,
                        ha='right',va='top',fontsize=8)
                ax.set(xlim=(0,35),ylim=(-1.2,1.2),yticks=[])
                ax.grid(alpha=.15)
                if i == len(subset)-1: ax.set_xlabel('Seconds from window start')
                else: ax.set_xticklabels([])
        best = summary['best_solution']
        fig.suptitle(f"{title} | SDR {label_sdr(sdr(best))} | {summary['best_depth_km']} km | weighted VR {100*best['variance_reduction']:.1f}%\n"
                     '2-10 s velocity | observed black / synthetic blue | 10 Hz display only, original 2 Hz inversion', fontsize=11)
        fig.savefig(destination/f'waveform_fits_{page:02d}.png', dpi=160); plt.close(fig)


def overview(output, rows):
    columns = [('CRUST1 joint', None), ('EUS waveform', 'waveforms'),
               ('EUS joint, fixed P rays', 'joint_fixed_rays'), ('EUS joint, EUS P rays', 'joint'),
               ('EUS CC-screened joint', 'screened')]
    fig, axes = plt.subplots(len(EVENTS), len(columns), figsize=(15, 2.25*len(EVENTS)), layout='constrained')
    table = []
    for i, (event_id, label) in enumerate(EVENTS):
        old = json.loads((batch.PREVIOUS/'inversions'/event_id/'summary.json').read_text())
        matched = {r['mode']: r for r in rows if r['event_id'] == event_id and r.get('mask') == 'matched' and 'selection' not in r}
        screened = next(r for r in rows if r['event_id'] == event_id and r.get('selection') == 'screened' and r['mode'] == 'joint')
        items = [old, matched['waveforms'], matched['joint_fixed_rays'], matched['joint'], screened]
        for j, ((title, _), item) in enumerate(zip(columns, items)):
            ax = axes[i,j]; ax.axis('off'); ax.set(xlim=(-1,1),ylim=(-1,1),aspect='equal')
            if i == 0: ax.set_title(title,fontsize=10)
            if 'best_solution' not in item:
                ax.text(0,0,'No windows survive\nCC >= 0.5',ha='center',fontsize=10)
                continue
            best = item['best_solution']; values = sdr(best)
            ax.add_collection(beach(values,xy=(0,.05),width=1.4,facecolor='tab:orange' if j == 0 else 'C0',linewidth=.65))
            ax.text(0,-.76,f"{label_sdr(values)} | {item['best_depth_km']} km\nVR {100*best['variance_reduction']:.1f}% | {item['channel_count']} windows",ha='center',va='top',fontsize=8.5)
            if j == 0: ax.text(-1.15,0,label,rotation=90,ha='right',va='center',fontsize=10)
        table.append(dict(event_id=event_id,label=label,channel_count=old['channel_count'],
            crust1_joint_vr=old['best_solution']['variance_reduction'],
            eus_joint_fixed_rays_vr=matched['joint_fixed_rays']['best_solution']['variance_reduction'],
            eus_joint_vr=matched['joint']['best_solution']['variance_reduction'],
            eus_waveform_vr=matched['waveforms']['best_solution']['variance_reduction'],
            eus_joint_depth_km=matched['joint']['best_depth_km'],
            eus_joint_sdr=sdr(matched['joint']['best_solution']),
            kagan_crust1_eus_fixed_rays_deg=kagan_angle(sdr(old['best_solution']),sdr(matched['joint_fixed_rays']['best_solution']),DisplayOnlyEngine()),
            cc_screened_joint=screened))
    fig.suptitle('Illinois reruns: identical prior waveform masks in the first four columns\nCC-screened column uses different data; its VR is not a matched-model comparison',fontsize=13)
    fig.savefig(output/'mechanism_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)
    write_json(output/'comparison.json',table)
    fig, axes = plt.subplots(3,3,figsize=(13,10),layout='constrained')
    for ax,(event_id,label) in zip(axes.flat,EVENTS):
        old=json.loads((batch.PREVIOUS/'inversions'/event_id/'summary.json').read_text())
        for item,name,color in [(old,'CRUST1 joint','tab:orange')]+[(next(r for r in rows if r['event_id']==event_id and r.get('mask')=='matched' and r['mode']==mode and 'selection' not in r),name,color)
                for mode,name,color in [('waveforms','EUS waveform','C0'),('joint_fixed_rays','EUS joint / fixed rays','C2'),('joint','EUS joint / EUS rays','C3')]]:
            curve=item['depth_results']
            ax.plot([r['depth_km'] for r in curve],[100*r['best_solution']['variance_reduction'] for r in curve],'.-',label=name,color=color,lw=1)
        ax.set(title=label,xlabel='Depth (km)',ylabel='Weighted waveform VR (%)');ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle('Matched waveform masks and weights at every depth; joint curves are optimized for the joint objective')
    fig.savefig(output/'depth_profiles.png',dpi=170);plt.close(fig)
    return table


def standard_plots(output):
    destination=output/'standard_validation'
    new=json.loads((destination/'summary.json').read_text())
    old=json.loads((standard.SOURCE/'summary.json').read_text())
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for model,label,color in [('cus_1d','Fixed CUS','C0'),('crust1_paths','CRUST1 paths','tab:orange'),('eus_dgr_paths','EUS-DGR paths','C2')]:
        source=new if model=='eus_dgr_paths' else old
        rows=[r for r in source if r['model']==model and r['scheme']=='site']
        x=[r['weight'] for r in rows]
        axes[0,0].plot(x,[100*r['full']['waveform_vr'] for r in rows],'o-',color=color,label=label)
        axes[0,1].plot(x,[r['full']['depth_km'] for r in rows],'o-',color=color)
        rotations=[r.get('kagan_deg',r.get('holdout_kagan_deg')) for r in rows]
        axes[0,2].plot(x,[0. if r['median']<1.e-4 else r['median'] for r in rotations],'o-',color=color)
        axes[0,2].plot(x,[0. if r['p90']<1.e-4 else r['p90'] for r in rotations],':',color=color)
        for j,scheme in enumerate(standard.SCHEMES):
            selected=[r for r in source if r['model']==model and r['scheme']==scheme]
            axes[1,j].plot([r['weight'] for r in selected],[100*r.get('weighted_accuracy',r.get('heldout_weighted_accuracy')) for r in selected],'o-',color=color,label=label)
    titles=['Full-data waveform VR','Full-data depth','Site Kagan rotation: median / P90 dotted','Held-out P: physical site','Held-out P: 20 km clusters','Held-out P: 90 deg sectors']
    ys=['VR (%)','Depth (km)','Degrees','Confidence-weighted accuracy (%)','Confidence-weighted accuracy (%)','Confidence-weighted accuracy (%)']
    for ax,title,y in zip(axes.flat,titles,ys):
        ax.set(title=title,xlabel='Polarity weight',ylabel=y);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=9)
    fig.suptitle('2023 Standard: same 15 windows, 19 audited polarities and fixed-CUS rays in all three models\n2-30 km depth search | Mask is fixed before validation; holdout tests are conditional on it',fontsize=13)
    fig.savefig(destination/'validation_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(3,6,figsize=(14,7.5),layout='constrained')
    for i,(model,label,color) in enumerate([('cus_1d','Fixed CUS','C0'),('crust1_paths','CRUST1 paths','tab:orange'),('eus_dgr_paths','EUS-DGR paths','C2')]):
        source=new if model=='eus_dgr_paths' else old
        for j,weight in enumerate(standard.validation.WEIGHTS):
            r=next(r for r in source if r['model']==model and r['scheme']=='site' and r['weight']==weight)
            full=r['full'];ax=axes[i,j]
            ax.add_collection(beach(full['sdr'],xy=(0,0),width=1.5,facecolor=color,linewidth=.7))
            ax.set(xlim=(-1,1),ylim=(-1,1),aspect='equal');ax.axis('off')
            count=r.get('correct',r.get('heldout_correct'));n=r.get('count',r.get('heldout_count'))
            ax.set_title(f"w={weight:g} | {full['depth_km']} km\n{label_sdr(full['sdr'])}",fontsize=9)
            ax.text(0,-1.2,f"VR {100*full['waveform_vr']:.1f}% | held-out P {count}/{n}",ha='center',fontsize=8)
        axes[i,0].text(-1.25,0,label,rotation=90,va='center',ha='right',fontsize=10)
    fig.suptitle('Standard weight sensitivity: no weight selected by regional-stress similarity')
    fig.savefig(destination/'mechanism_sweep.png',dpi=170,bbox_inches='tight');plt.close(fig)


def report(output, table):
    delta=np.asarray([100*(r['eus_joint_fixed_rays_vr']-r['crust1_joint_vr']) for r in table])
    lines=['EUS-DGR-2022 Illinois reruns','===========================','',
        'Nine events, PyFK path-averaged models; 2-10 s velocity; +/-10 s shifts;',
        '35 s regional windows; station-balanced weights; 5-degree SDR grids;',
        'source depths 2-30 km every 2 km. Joint polarity weight = 0.5.',
        'Main joint results use EUS P rays. Fixed-ray controls retain prior CRUST1 geometry.',
        'Prior CRUST1-selected waveform masks are frozen for the model comparison.',
        'CC>=0.5 sensitivities prune only within those masks and have separate projects.',
        'Do not compare VR from different masks as evidence of better Earth structure.','',
        'Matched-mask comparison:','Event | windows | CRUST1 joint VR | EUS fixed-ray joint VR | EUS joint VR | EUS WF VR | EUS joint depth/SDR']
    for r in table:
        lines.append(f"{r['label']} | {r['channel_count']} | {100*r['crust1_joint_vr']:.2f}% | {100*r['eus_joint_fixed_rays_vr']:.2f}% | "
            f"{100*r['eus_joint_vr']:.2f}% | {100*r['eus_waveform_vr']:.2f}% | {r['eus_joint_depth_km']} km / {label_sdr(r['eus_joint_sdr'])}")
    lines+=['',f"Same-mask/same-ray EUS joint VR improves in {int((delta>0).sum())}/9 events; median change {np.median(delta):+.2f} percentage points.",
        'These masks were previously selected with CRUST1 and can favor it; this is a conditional matched-data test,',
        'not a fresh model-neutral search over every downloaded station.',
        'Screened joint cases with only one retained waveform window: '+', '.join(r['label'] for r in table
            if r['cc_screened_joint'].get('channel_count')==1)+'.',
        'A high VR on a one-window subset is not evidence of a robust regional waveform mechanism.',
        'Matched EUS joint depths at a search boundary: '+', '.join(f"{r['label']} ({r['eus_joint_depth_km']} km)" for r in table
            if r['eus_joint_depth_km'] in (min(batch.DEPTHS),max(batch.DEPTHS)))+'.']
    lines+=['','Standard controlled validation (fixed union of 15 windows; identical fixed-CUS P rays):',
            'Model | polarity weight | WF VR | depth | SDR | site P correct | 20-km P correct | sector P correct']
    new=json.loads((output/'standard_validation/summary.json').read_text());old=json.loads((standard.SOURCE/'summary.json').read_text())
    for model in ('cus_1d','crust1_paths','eus_dgr_paths'):
        source=new if model=='eus_dgr_paths' else old
        for w in (0.,.5):
            row=next(r for r in source if r['model']==model and r['scheme']=='site' and r['weight']==w)
            counts=[next(r for r in source if r['model']==model and r['scheme']==scheme and r['weight']==w) for scheme in standard.SCHEMES]
            full=row['full'];p=['%s/%s'%(r.get('correct',r.get('heldout_correct')),r.get('count',r.get('heldout_count'))) for r in counts]
            lines.append(f"{model} | {w:g} | {100*full['waveform_vr']:.2f}% | {full['depth_km']} | {label_sdr(full['sdr'])} | "+' | '.join(p))
    lines+=['','Interpretation limits:',
        'No reference mechanism or stress prior was used. Higher VR alone does not identify a unique mechanism.',
        'Standard tests keep old CUS P rays to isolate waveform GFs; native nine-event joint tests update rays.',
        'The waveform mask was selected before holdout testing, not independently within each fold.',
        'Four azimuth blocks and spatially correlated picks provide limited independent validation.',
        'EUS is a 1-degree model constrained by 3-250 s dispersion; 2 s and local sediments remain extrapolations.',
        'Simple 1D path averages cannot model full 3D propagation. Upper-60-km Q is assumed, not measured by EUS.',
        'The initial unsuffixed EUS diagnostic directory was interrupted after exposing PyFK critical-slowness roundoff.',
        'The v2 run uses the rebuilt fix, fresh numerical GF cache, unchanged signs and observations.',
        'Fit figures are 10 Hz display-only interpolation of saved fixed solutions; the inversion remains 2 Hz.','',
        'Files: summary.json, comparison.json, mechanism_comparison.png, depth_profiles.png,',
        'standard_validation/validation_comparison.png, standard_validation/mechanism_sweep.png.',
        'Every completed result has a GUI-loadable best/project.pyfocal.json and waveform_fits_XX.png.',
        'Load the CC-screened projects for CC>=0.5 retained fits; matched projects intentionally include failing channels.']
    lines+=['','Verification:',
        '207 PyFocal tests passed, 8 skipped, 11 subtests passed; 36 upstream PyFK CPU tests passed.',
        'Hidden Tk setup creation, default EUS discovery, and saved-config restoration passed.',
        'Standard: 30 full-data native-score checks plus four independent native heldout-data checks passed.',
        '226 nine-event source files and 33 Standard control input files verified unchanged.',
        'All 3375 prior CRUST1 P rays rechecked after the runtime repair: no material time/angle changes.',
        'Every rendered fixed solution reproduces its saved 2 Hz weighted VR; rendering does not search or realign.',
        'See verification.json, critical_fix_crust1_ray_audit.json, provenance.json, and render_provenance.json.']
    (output/'RESULTS.txt').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=batch.OUTPUT)
    parser.add_argument('--summaries-only',action='store_true')
    args=parser.parse_args();output=args.output.resolve()
    rows=json.loads((output/'summary.json').read_text())
    files={str(p):batch.control.sha256(p) for p in output.rglob('grid_result.json')}
    table=overview(output,rows);standard_plots(output);report(output,table)
    if not args.summaries_only:
        seen=set()
        for row in rows+json.loads((output/'standard_validation/control_summary.json').read_text()):
            if not row.get('project') or row['project'] in seen:continue
            seen.add(row['project'])
            title=row.get('event_id','Standard validation')+' | '+row['mode']+' | '+row.get('selection',row['mask'])
            plot_fits(row,title)
        aliases=[]
        for row in rows:
            if not row.get('project'):
                continue
            selection=row.get('selection','matched')
            name=f"{row['event_id']}_{selection}_{row['mode']}"
            target=output/'projects'/f'{name}.pyfocal.json'
            target.parent.mkdir(parents=True,exist_ok=True)
            save_project_for_inversion(Path(row['project']).parent,path=target,name=name)
            aliases.append(dict(event_id=row['event_id'],selection=selection,mode=row['mode'],project=str(target)))
        for row in json.loads((output/'standard_validation/control_summary.json').read_text()):
            name=f"standard_validation_{row['mask']}_{row['mode']}"
            target=output/'projects'/f'{name}.pyfocal.json'
            save_project_for_inversion(Path(row['project']).parent,path=target,name=name)
            aliases.append(dict(event_id='us6000lnhy',selection='standard_validation_'+row['mask'],mode=row['mode'],project=str(target)))
        write_json(output/'projects/index.json',aliases)
    assert all(batch.control.sha256(p)==digest for p,digest in files.items())
    write_json(output/'render_provenance.json',dict(inversion_rerun=False, original_grid_files_verified=len(files),
        display_rate_hz=10., script_sha256=batch.control.sha256(__file__)))


if __name__=='__main__':main()
