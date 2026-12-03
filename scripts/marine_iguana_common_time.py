#!/usr/bin/env python3
"""Profile one shared centroid delay for all passing Marine IGUANA Z/T windows.

Reuses the frozen ocean-aware forward helper and existing numerical GF cache.
Each trial retains the same windows, station weights, and single scalar moment.
A fitted delay is a timing diagnostic, not a revision of the catalog origin.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime, read

from marine_iguana_forward import make_solver
from run_marine_iguana_surface_inversion import DEFAULT_BASE, request_for, tensor_angle
from pyfocal.services.inversion import InversionEngine


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def render_common_fits(records, req, best, output):
    stations=sorted({r['station'] for r in records},key=lambda station:next(r['distance_km'] for r in records if r['station']==station))
    lookup={(r['station'],r['phase']):r for r in records}
    fig,axes=plt.subplots(len(stations),2,figsize=(13,1.38*len(stations)+1.7),squeeze=False,layout='constrained')
    for i,station in enumerate(stations):
        meta=next(r for r in records if r['station']==station)
        for j,phase in enumerate(('Rayleigh_z','Love_t')):
            ax=axes[i,j]
            if i==0:ax.set_title('Rayleigh · vertical Z' if j==0 else 'Love · transverse T')
            if j==0:ax.set_ylabel(f"{station}\n{meta['distance_km']:.0f} km / {meta['azimuth_deg']:.0f}°",fontsize=8)
            r=lookup.get((station,phase))
            if r is None:
                ax.text(.5,.5,'Did not pass phase SNR gate',transform=ax.transAxes,ha='center',va='center',color='.6',fontsize=9)
                ax.set(xticks=[],yticks=[]);continue
            scale=max(np.max(np.abs(r['observed'])),np.max(np.abs(r['synthetic'])),1e-30)
            ax.plot(r['time_s'],r['observed']/scale,color='#263746',lw=1,label='Observed')
            ax.plot(r['time_s'],r['synthetic']/scale,color='#d26828',lw=1,label='Synthetic')
            ax.set(ylim=(-1.2,1.4),yticks=[],xlim=(r['time_s'][0],r['time_s'][-1]))
            ax.text(.99,.97,f"SNR {r['snr']:.2f} · CC {r['correlation']:.2f} · VR {100*r['variance_reduction']:.0f}%\nscale {scale*1e9:.1f} nm/s",transform=ax.transAxes,ha='right',va='top',fontsize=7)
            ax.grid(alpha=.15)
            if i==len(stations)-1:ax.set_xlabel('Seconds after catalog origin')
    axes[0,0].legend(loc='lower right',fontsize=7,ncol=2)
    b=best['best_solution'];delay=best['common_delay_s']
    fig.suptitle(f"One shared +{delay:g} s centroid delay · Marine IGUANA · 10–20 s velocity\nAll {len(records)} passing phase windows · SDR {b['strike_deg']:g}/{b['dip_deg']:g}/{b['rake_deg']:g} · Mw {b['moment_magnitude']:.2f} · weighted VR {100*b['variance_reduction']:.1f}%",fontsize=12)
    fig.supxlabel('Every synthetic has the same delay · no independent phase shifts or station gains · one shared amplitude scale per observed/synthetic pair',fontsize=9)
    fig.savefig(output/'best_common_delay_fits.png',dpi=150);fig.savefig(output/'best_common_delay_fits.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=DEFAULT_BASE/'surface_wave_inversion')
    parser.add_argument('--step',type=float,default=5.)
    args=parser.parse_args()
    parent=args.parent.resolve()
    output=parent/'common_time_diagnostic'
    output.mkdir(parents=True,exist_ok=True)
    selection=json.loads((parent/'selection/selection.json').read_text())
    primary=json.loads((parent/'inversions/joint_5s/grid_search.json').read_text())
    index=json.loads((parent/'inversions/joint_5s/window_index.json').read_text())
    # Never write the main workflow's audit or cache while it may still run.
    cache=output/'greens_cache';cache.mkdir(exist_ok=True)
    for source in (parent/'greens_cache').iterdir():
        if source.suffix in {'.npz','.json'} and source.name!='audit.json':
            target=cache/source.name
            if not target.exists():shutil.copy2(source,target)
    solver=make_solver(output,selection['stations'])
    engine=InversionEngine()
    req=request_for(selection,output/'inversions/common',selection['event']['depth_km'],0.,args.step)
    origin=UTCDateTime(req.event.origin_time)
    started=time.monotonic()
    engine._prepare_forward_solver(solver,index,req,origin,'velocity',0.,10.)
    records=[]
    for station,entry in sorted(index.items()):
        meta=entry['meta']
        greens=solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],
            source_depth_in_m=req.event.depth_km*1000.,origin_time=origin,kind='velocity',
            return_obspy_stream=True,receiver_id=station)
        station_records=[]
        for phase,filename in entry.items():
            if phase=='meta':continue
            tr=read(filename)[0]
            design=engine._forward_design_matrix(solver,greens,phase,tr,origin,meta['azimuth_deg'],(.05,.1),'velocity','pyfocal')
            design,observed,delta=engine._resample_grid_fit_data(design,engine._trace_array(tr,np),tr.stats.delta,1.,np)
            assert np.isfinite(design).all() and np.isfinite(observed).all()
            station_records.append(dict(station=station,phase=phase,design=design,observed=observed,
                delta_s=delta,time_s=float(tr.stats.starttime-origin)+np.arange(len(observed))*delta,
                distance_km=meta['distance_km'],azimuth_deg=meta['azimuth_deg'],snr=meta[phase]['snr']))
        factor=1./np.sqrt(sum(float(r['observed']@r['observed']) for r in station_records))
        for record in station_records:record['weight']=float(factor)
        records.extend(station_records)
    expected={(s,p) for s,e in index.items() for p in e if p!='meta'}
    assert expected=={(r['station'],r['phase']) for r in records}
    grid=np.array([(s,d,r) for s in engine._grid_values(0.,360.,args.step,endpoint=False)
        for d in engine._grid_values(0.,90.,args.step,endpoint=True)
        for r in engine._grid_values(-180.,180.,args.step,endpoint=False)])
    coefficients=engine._double_couple_coefficients(*grid.T).T
    energy=sum(r['weight']**2*float(r['observed']@r['observed']) for r in records)
    sample_count=sum(len(r['observed']) for r in records)
    trials=[]
    for delay in range(9):
        normal=np.zeros((6,6));projection=np.zeros(6)
        for r in records:
            design=engine._shift_fixed_support(r['design'],int(round(delay/r['delta_s'])),np)*r['weight']
            observed=r['observed']*r['weight']
            normal+=design.T@design;projection+=design.T@observed
        numerator=coefficients@projection
        denominator=np.einsum('ci,ij,cj->c',coefficients,normal,coefficients,optimize=True)
        moment=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
        valid=np.isfinite(moment)&(moment>0)
        residual=np.where(valid,np.maximum(0.,energy-numerator*moment),np.inf)
        best_index=int(np.argmin(residual));sdr=grid[best_index]
        solution=engine._solution_payload(*sdr,float(moment[best_index]),float(residual[best_index]),energy,sample_count,
            coefficient=coefficients[best_index])
        trials.append(dict(common_delay_s=delay,best_solution=solution,
            tensor_angle_to_primary_deg=tensor_angle(solution,primary['best_solution'])))
        print(f"COMMON {delay:+d}s: SDR {sdr[0]:g}/{sdr[1]:g}/{sdr[2]:g}, Mw {solution['moment_magnitude']:.3f}, VR {100*solution['variance_reduction']:.2f}%",flush=True)
    best=max(trials,key=lambda r:r['best_solution']['variance_reduction'])
    delay=best['common_delay_s'];b=best['best_solution']
    coeff=engine._double_couple_coefficients(*[b[k] for k in ('strike_deg','dip_deg','rake_deg')])*b['scalar_moment_nm']
    fits=[]
    for r in records:
        raw=r['design']@coeff
        syn=engine._shift_fixed_support(raw,int(round(delay/r['delta_s'])),np)
        obs=r['observed'];signal=float(obs@obs);residual=float((obs-syn)@(obs-syn))
        denominator=float(np.linalg.norm(obs)*np.linalg.norm(syn))
        fits.append({k:v for k,v in r.items() if k not in {'design','delta_s'}}|dict(
            synthetic=syn,unshifted_synthetic=raw,shift_s=float(delay),
            correlation=float(obs@syn/denominator) if denominator else None,
            variance_reduction=1-residual/signal,rms_amplitude_ratio=float(np.linalg.norm(syn)/np.linalg.norm(obs)),
            weighted_energy=r['weight']**2*signal,weighted_residual=r['weight']**2*residual))
    fitted_vr=1-sum(r['weighted_residual'] for r in fits)/sum(r['weighted_energy'] for r in fits)
    np.testing.assert_allclose(fitted_vr,b['variance_reduction'],atol=1e-10)
    render_common_fits(fits,req,best,output)
    fig,ax=plt.subplots(figsize=(9,5.6),layout='constrained')
    ax.plot([r['common_delay_s'] for r in trials],[100*r['best_solution']['variance_reduction'] for r in trials],'o-',color='#236e94')
    for r in trials:
        s=r['best_solution'];ax.annotate(f"{s['strike_deg']:g}/{s['dip_deg']:g}/{s['rake_deg']:g}",
            (r['common_delay_s'],100*s['variance_reduction']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7)
    ax.axhline(100*primary['best_solution']['variance_reduction'],color='#b46b38',ls='--',label='Independent phase lags, ±5 s (main fit)')
    ax.set(xlabel='One common synthetic delay relative to catalog origin (s)',ylabel='Station-balanced waveform variance reduction (%)',xticks=range(9),
        title=f"Marine IGUANA · shared centroid-delay diagnostic · 10–20 s Z/T\n{len(records)} fixed phase windows, {len(index)} stations; depth {req.event.depth_km:.3f} km; {args.step:g}° SDR grid")
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'common_delay_profile.png',dpi=160);fig.savefig(output/'common_delay_profile.pdf');plt.close(fig)
    np.savez_compressed(output/'best_common_delay_waveforms.npz',**{r['station']+'_'+r['phase']+'_'+key:r[key] for r in fits for key in ('time_s','observed','synthetic','unshifted_synthetic')})
    write_json(output/'channel_fits.json',[{k:v for k,v in r.items() if not isinstance(v,np.ndarray)} for r in fits])
    summary=dict(description='One shared centroid-delay profile; no independently fitted station or phase shifts.',
        delay_convention='Positive delays all synthetic phases and stations relative to the fixed local catalog origin.',
        interpretation='A common fitted delay can absorb source duration, centroid timing, or structural phase errors; it does not establish an incorrect catalog origin.',
        event=selection['event'],period_s=[10,20],station_count=len(index),phase_window_count=len(records),
        fixed_windows=sorted([list(key) for key in expected]),weighting='station_balanced, one common Z/T factor per station',
        grid_step_deg=args.step,profile=trials,best=best,primary_independent_phase_solution=primary['best_solution'],
        primary_independent_phase_vr=primary['best_solution']['variance_reduction'],
        verification=dict(reconstructed_variance_reduction=fitted_vr,data_energy=energy,all_passing_windows_used=True),
        elapsed_seconds=time.monotonic()-started,
        provenance=dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            primary_result_sha256=hashlib.sha256((parent/'inversions/joint_5s/grid_search.json').read_bytes()).hexdigest(),
            solver_options=solver.options,forward_model=solver.provenance()))
    write_json(output/'summary.json',summary)
    print(json.dumps(dict(best=best,primary_vr=summary['primary_independent_phase_vr'],elapsed_seconds=summary['elapsed_seconds']),indent=2),flush=True)

if __name__=='__main__':main()
