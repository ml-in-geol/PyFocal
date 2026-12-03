#!/usr/bin/env python3
"""Redo the Marine IGUANA DC inversion with corrected10–20s data and GFs."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import time
import numpy as np
from obspy import read,UTCDateTime
from obspy.imaging.beachball import aux_plane
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.project import save_project_for_inversion
from pyfocal.utils.project_layout import write_event_metadata
from marine_iguana_strict_forward import make_solver,CorrectedEngine
from marine_iguana_spectral_gate_check import apply_filter
from run_marine_iguana_surface_inversion import write_json,request_for as old_request,copy_index,tensor_angle

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion'
PHASE_KEYS={'Rayleigh':'Rayleigh_z','Love':'Love_t'}


def request_for(selection,directory,depth,lag,step):
    req=old_request(selection,directory,depth,lag,step)
    req.extra_options.update(pyfk_model_mode='marine_crust1_strict',
        processing_note='Strict cosineFFT0.050/0.055/0.095/0.100Hz on fulldata/GF contexts; nativeFK highpass0.002–0.004Hz is unity in measurement band; no second observation filter.',
        surface_lag_support='Full filtered synthetic context sampled at t-lag, fixed observed windows, no zero-filled cropped edges',
        synthetic_interpolation='Lanczos a20 onto actual UTC grids')
    return req


def stage(selection,output):
    filtered=read(selection['filtered_context_file']);index={}
    origin=UTCDateTime(selection['event']['origin_utc'])
    unfiltered=read(selection['unfiltered_context_file'])
    for row in selection['rows']:
        if not row['keep']:continue
        station=row['station'];phase=PHASE_KEYS[row['phase']]
        tr=filtered.select(station=station,channel='LH'+row['component'])[0].copy()
        # Prove the export contains exactly the specified single filtering step.
        raw=unfiltered.select(station=station,channel=tr.stats.channel)[0]
        regenerated=apply_filter(raw.data,'10-20s','cosine_inside')
        np.testing.assert_array_equal(tr.data,regenerated)
        t=tr.times(reftime=origin);indices=np.flatnonzero((t>=row['signal_start_s'])&(t<=row['signal_end_s']))
        assert len(indices)==row['signal_samples'] and np.all(np.diff(indices)==1)
        tr.stats.starttime+=int(indices[0]);tr.data=tr.data[indices].copy()
        tr.stats.sac=dict(stla=row['latitude'],stlo=row['longitude'],stel=row['elevation_m'],
            evla=selection['event']['latitude'],evlo=selection['event']['longitude'],evdp=selection['event']['depth_km'],
            dist=row['distance_km'],az=row['azimuth_deg'],baz=row['back_azimuth_deg'],idep=7)
        filename=output/'prepared/windows'/station/f'{phase}.sac';filename.parent.mkdir(parents=True,exist_ok=True)
        tr.write(str(filename),format='SAC');saved=read(str(filename))[0]
        np.testing.assert_allclose(saved.data,tr.data,rtol=1e-7,atol=1e-17)
        entry=index.setdefault(station,{'meta':dict(distance_deg=row['distance_km']/111.19492664455873,
            distance_km=row['distance_km'],azimuth_deg=row['azimuth_deg'],station_latitude_deg=row['latitude'],
            station_longitude_deg=row['longitude'],station_elevation_m=row['elevation_m'],waveform_units='VEL')})
        entry['meta'][phase]=dict(snr=row['snr_rms'],noise_rms=row['noise_rms_m_s'],
            phase_window_seconds=[row['signal_start_s'],row['signal_end_s']],
            window_start_utc=str(saved.stats.starttime),samples=len(saved),review_status=row['review_status'],
            passes_both_noise_halves=row['passes_both_noise_halves'])
        entry[phase]=str(filename.resolve())
    write_json(output/'prepared/window_index.json',index)
    write_json(output/'selection.json',selection)
    event_root=output/'event';(event_root/'metadata').mkdir(parents=True,exist_ok=True)
    req=request_for(selection,output/'inversions/joint_5s',selection['event']['depth_km'],5.,5.)
    write_event_metadata(event_root,req.event)
    write_json(event_root/'waveforms/processing.json',dict(response_output='VEL',units='m/s',
        bandpass_applied=False,source=selection['unfiltered_context_file'],note='Response-only canonical inputs; strict staged windows are separate.'))
    wanted={(r['station'],r['component']) for r in selection['rows'] if r['keep']}
    for tr in unfiltered:
        if (tr.stats.station,tr.stats.channel[-1]) in wanted:
            filename=event_root/'waveforms/processed'/f'3H.{tr.stats.station}.--.{tr.stats.channel}.sac'
            filename.parent.mkdir(parents=True,exist_ok=True);tr.write(str(filename),format='SAC')
    assert len(index)==36 and sum(len(e)-1 for e in index.values())==45
    return index


def prefetch_one(task):
    output,row,event,depth,options=task
    solver=make_solver(Path(output),[row],options)
    receiver=dict(receiver_id=row['station'],distance_deg=row['distance_km']/111.19492664455873,
        latitude=row['latitude'],longitude=row['longitude'])
    solver.prepare([receiver['distance_deg']],depth,UTCDateTime(event['origin_utc']),'velocity',receivers=[receiver],
        source_latitude=event['latitude'],source_longitude=event['longitude'])
    return dict(station=row['station'],audit=solver.gf_audit)


def prefetch(selection,index,output,depth,options,workers):
    selected={r['station']:r for r in selection['stations'] if r['station'] in index}
    tasks=[(str(output),r,selection['event'],depth,options) for r in selected.values()]
    records=[];start=time.monotonic()
    print(f'PREFETCH depth{depth:g}: {len(tasks)} station-specific GFs, {workers} workers',flush=True)
    if workers==1:
        records=[prefetch_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(prefetch_one,task) for task in tasks]
            for future in as_completed(futures):
                records.append(future.result())
                print(f"PREFETCH {len(records)}/{len(tasks)} done · {records[-1]['station']} · {time.monotonic()-start:.0f}s",flush=True)
    write_json(output/'prefetch'/f'depth_{depth:g}.json',dict(depth_bsl_km=depth,elapsed_s=time.monotonic()-start,records=records))


def run_case(selection,index,solver,output,label,depth,lag,step,phases=None,omit=None):
    directory=output/'inversions'/label;active=copy_index(index,directory,phases,omit)
    req=request_for(selection,directory,depth,lag,step)
    req.extra_options.update(selected_stations=','.join(sorted(active)),
        selected_windows=','.join(f'{station}:{phase}' for station,e in sorted(active.items()) for phase in e if phase!='meta'))
    paths=[Path(__file__),ROOT/'scripts/marine_iguana_strict_forward.py',ROOT/'scripts/marine_iguana_forward.py',
        ROOT/'scripts/marine_iguana_spectral_gate_check.py',ROOT/'src/pyfocal/services/inversion.py',ROOT/'src/pyfocal/services/forward.py',ROOT/'scripts/run_marine_iguana_surface_inversion.py']
    provenance=solver.path_model_provider.provenance();provenance.pop('generated_models',None)
    signature=hashlib.sha256(json.dumps(dict(selection=selection,active=active,options=req.extra_options,depth=depth,
        solver=solver.options,models=provenance,script_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        filtered_sha256=hashlib.sha256(Path(selection['filtered_context_file']).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
    result_path=directory/'grid_search.json';fingerprint=directory/'fingerprint.txt'
    engine=CorrectedEngine(solver)
    if result_path.exists() and fingerprint.exists() and fingerprint.read_text()==signature:
        result=json.loads(result_path.read_text())
    else:
        print(f'RUN {label}: {len(active)} stations/{sum(len(e)-1 for e in active.values())} windows · depth{depth:g} · lag±{lag:g}',flush=True)
        start=time.monotonic();result=engine._run_instaseis_grid_search(req,directory,database=solver,window_index=active)
        result['elapsed_seconds']=time.monotonic()-start
        result['processing_corrections']=dict(strict_filter_hz=[.05,.055,.095,.1],nativeFK_highpass_hz=solver.options['marine_native_highpass_hz'],
            phase_lag_support='Samples from full filtered synthetic halos, never zero-filled cropped windows',interpolation='Lanczos a20')
        write_json(result_path,result);fingerprint.write_text(signature)
    expected={(s,p) for s,e in active.items() for p in e if p!='meta'}
    assert expected=={(r['station'],r['window']) for r in result['used_windows']}
    assert not result['skipped_station_details'],result['skipped_station_details']
    write_json(directory/'window_index.json',active);engine._write_config(req,directory)
    write_json(directory/'results.json',dict(status='ok',summary='Corrected strict-band Marine IGUANA waveform inversion',grid_search=result))
    save_project_for_inversion(directory)
    b=result['best_solution'];print(f"DONE {label}: SDR{b['strike_deg']:g}/{b['dip_deg']:g}/{b['rake_deg']:g}, Mw{b['moment_magnitude']:.3f}, VR{100*b['variance_reduction']:.2f}%",flush=True)
    return req,result,active


def fitted_records(req,result,index,solver):
    engine=CorrectedEngine(solver);origin=UTCDateTime(req.event.origin_time)
    engine._prepare_forward_solver(solver,index,req,origin,'velocity',0.,10.)
    b=result['best_solution'];coeff=engine._double_couple_coefficients(*[b[k] for k in ('strike_deg','dip_deg','rake_deg')])*b['scalar_moment_nm']
    lags={(r['station'],r['window']):r['shift_s'] for r in result['surface_time_alignment']['best_solution_shifts']}
    weights={(r['station'],r['window']):r['weight'] for r in result['used_windows']}
    records=[]
    for station,e in index.items():
        meta=e['meta'];gf=solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],source_depth_in_m=req.event.depth_km*1000.,
            origin_time=origin,kind='velocity',return_obspy_stream=True,receiver_id=station)
        for phase,filename in e.items():
            if phase=='meta':continue
            tr=read(filename)[0];observed=np.asarray(tr.data,float);lag=lags.get((station,phase),0.)
            raw=engine._forward_design_matrix(solver,gf,phase,tr,origin,meta['azimuth_deg'],(.05,.1),'velocity','pyfocal')@coeff
            shifted=tr.copy();shifted.stats.starttime-=lag
            synthetic=engine._forward_design_matrix(solver,gf,phase,shifted,origin,meta['azimuth_deg'],(.05,.1),'velocity','pyfocal')@coeff
            energy=float(observed@observed);residual=float((observed-synthetic)@(observed-synthetic));weight=weights[(station,phase)]
            denom=np.linalg.norm(observed)*np.linalg.norm(synthetic)
            records.append(dict(station=station,phase=phase,distance_km=meta['distance_km'],azimuth_deg=meta['azimuth_deg'],
                snr=meta[phase]['snr'],shift_s=lag,time_s=float(tr.stats.starttime-origin)+tr.times(),observed=observed,synthetic=synthetic,
                unshifted_synthetic=raw,weight=weight,correlation=float(observed@synthetic/denom),variance_reduction=1-residual/energy,
                rms_amplitude_ratio=float(np.linalg.norm(synthetic)/np.linalg.norm(observed)),weighted_energy=weight**2*energy,weighted_residual=weight**2*residual))
    vr=1-sum(r['weighted_residual'] for r in records)/sum(r['weighted_energy'] for r in records)
    np.testing.assert_allclose(vr,b['variance_reduction'],atol=2e-9)
    return records


def common_delay(selection,index,solver,output,step):
    directory=output/'common_time_diagnostic';directory.mkdir(exist_ok=True)
    req=request_for(selection,output/'inversions/joint_absolute',selection['event']['depth_km'],0.,step)
    engine=CorrectedEngine(solver);origin=UTCDateTime(req.event.origin_time)
    engine._prepare_forward_solver(solver,index,req,origin,'velocity',0.,10.)
    grid=np.array([(s,d,r) for s in engine._grid_values(0,360,step,endpoint=False) for d in engine._grid_values(0,90,step,endpoint=True) for r in engine._grid_values(-180,180,step,endpoint=False)])
    coeff=engine._double_couple_coefficients(*grid.T).T;records=[]
    for station,e in index.items():
        meta=e['meta'];gf=solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],source_depth_in_m=req.event.depth_km*1000.,origin_time=origin,kind='velocity',return_obspy_stream=True,receiver_id=station)
        station_records=[]
        for phase,f in e.items():
            if phase=='meta':continue
            tr=read(f)[0];data=np.asarray(tr.data,float);halo=tr.copy();halo.stats.starttime-=12;halo.data=np.zeros(len(tr)+24)
            matrix=engine._forward_design_matrix(solver,gf,phase,halo,origin,meta['azimuth_deg'],(.05,.1),'velocity','pyfocal')
            station_records.append(dict(data=data,halo=matrix,n=len(tr)))
        weight=1/np.sqrt(sum(float(r['data']@r['data']) for r in station_records))
        for r in station_records:r.update(weight=weight)
        records+=station_records
    trials=[];energy=sum(float(r['data']@r['data'])*r['weight']**2 for r in records);samples=sum(r['n'] for r in records)
    for delay in range(-10,11):
        normal=np.zeros((6,6));projection=np.zeros(6)
        for r in records:
            a=r['halo'][12-delay:12-delay+r['n']]*r['weight'];y=r['data']*r['weight'];normal+=a.T@a;projection+=a.T@y
        numerator=coeff@projection;denom=np.einsum('ci,ij,cj->c',coeff,normal,coeff,optimize=True)
        moment=np.divide(numerator,denom,out=np.full_like(numerator,np.nan),where=denom>0)
        error=np.where(np.isfinite(moment)&(moment>0),np.maximum(0.,energy-numerator*moment),np.inf)
        k=int(np.argmin(error));b=engine._solution_payload(*grid[k],float(moment[k]),float(error[k]),energy,samples,coefficient=coeff[k])
        trials.append(dict(common_delay_s=delay,best_solution=b))
    best=max(trials,key=lambda r:r['best_solution']['variance_reduction'])
    result=dict(profile=trials,best=best,station_count=len(index),phase_window_count=len(records),
        processing='Full filtered synthetic contexts at t-delay; one common delay, scalar moment and mechanism; fixed station weights and observed support.')
    write_json(directory/'summary.json',result)
    print(f"COMMON bestdelay{best['common_delay_s']:+g}s · VR{100*best['best_solution']['variance_reduction']:.2f}%",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PARENT/'corrected_10-20s')
    parser.add_argument('--selection',type=Path,default=PARENT/'band_comparison_10-30s/spectral_check/10-20s/selection.json')
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--step',type=float,default=5.)
    parser.add_argument('--diagnostics',action='store_true');parser.add_argument('--jackknife',action='store_true')
    parser.add_argument('--depths',default='',help='Additional fixed-depth tests, comma-separatedkm; e.g.6,10,12')
    parser.add_argument('--prefetch-only',action='store_true')
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    selection=json.loads(args.selection.read_text());index=stage(selection,output)
    options=dict(pyfk_npt='2048',pyfk_samples_before_first_arrival='800',pyfk_dk='0.0375',marine_native_highpass_hz='0.002,0.004')
    depth=selection['event']['depth_km'];prefetch(selection,index,output,depth,options,args.workers)
    if args.prefetch_only:return
    solver=make_solver(output,selection['stations'],options)
    specs=[('joint_5s',depth,5.,None,None)]
    if args.diagnostics:specs+=[('joint_absolute',depth,0.,None,None),('joint_10s',depth,10.,None,None),('rayleigh_only',depth,5.,{'Rayleigh_z'},None),('love_only',depth,5.,{'Love_t'},None)]
    specs += [(f'depth_{float(d):g}km',float(d),5.,None,None) for d in args.depths.split(',') if d.strip()]
    if args.jackknife:specs += [('omit_'+station,depth,5.,None,station) for station in index]
    cases={};primary=None;prepared_depths={depth}
    for label,d,lag,phases,omit in specs:
        if d not in prepared_depths:
            prefetch(selection,index,output,d,options,args.workers);prepared_depths.add(d)
        req,result,active=run_case(selection,index,solver,output,label,d,lag,args.step,phases,omit);cases[label]=result
        if label=='joint_5s':
            records=fitted_records(req,result,active,solver)
            write_json(output/'channel_fits.json',[{k:v for k,v in r.items() if not isinstance(v,np.ndarray)} for r in records])
            np.savez_compressed(output/'fitted_waveforms.npz',**{r['station']+'_'+r['phase']+'_'+k:r[k] for r in records for k in ('time_s','observed','synthetic','unshifted_synthetic')})
            primary=result
    if args.diagnostics:
        robust={s:{k:v for k,v in e.items() if k=='meta' or e['meta'][k]['passes_both_noise_halves']} for s,e in index.items()}
        robust={s:e for s,e in robust.items() if len(e)>1}
        req,result,active=run_case(selection,robust,solver,output,'robust_noise_halves',depth,5.,args.step);cases['robust_noise_halves']=result
        common=common_delay(selection,index,solver,output,args.step)
        absolute=cases['joint_absolute']['best_solution'];zero=next(r['best_solution'] for r in common['profile'] if r['common_delay_s']==0)
        np.testing.assert_allclose(zero['variance_reduction'],absolute['variance_reduction'],atol=1e-12)
    summary=dict(event=selection['event'],period_s=[10,20],selected=selection['passing_stations'],station_count=len(index),phase_window_count=sum(len(e)-1 for e in index.values()),
        primary_case='joint_5s',primary_solution=primary['best_solution'],auxiliary_plane=dict(zip(('strike_deg','dip_deg','rake_deg'),[float(v) for v in aux_plane(*[primary['best_solution'][k] for k in ('strike_deg','dip_deg','rake_deg')])])),
        cases={label:dict(best_solution=r['best_solution'],station_count=r['station_count'],waveform_count=r['waveform_count'],depth_km=r['source_depth_km'],
            tensor_angle_to_primary_deg=tensor_angle(r['best_solution'],primary['best_solution']),lags_at_limit=sum(abs(x['shift_s'])>=r['surface_time_alignment']['effective_max_shift_s']-.01 for x in r['surface_time_alignment']['best_solution_shifts'])) for label,r in cases.items()},
        forward_model_provenance=solver.provenance(),processing_corrections=primary['processing_corrections'],
        selected_input=str(args.selection.resolve()),selected_input_sha256=hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        command='.condaenv/bin/python scripts/run_marine_iguana_corrected.py --diagnostics --jackknife --depths 6,10,12',
        assumptions=['Path-specificCRUST1.0inclwater andmeanseafloorreceivers; ak135-fbelow60km.',
            'AllstrictSNRpasses retained; noCCscreen orindependentstationgain.',
            'Common stationenergyweight acrossZ/T; primaryfixedcatalogdepthandboundedindependentphaselags.',
            'NativeFKhighpasscorrected tobelowband; exactmatchinganalyticstrictspectraltransfer; fullsyntheticcontextlags.'])
    write_json(output/'summary.json',summary)
    print(json.dumps(dict(primary=summary['primary_solution'],auxiliary_plane=summary['auxiliary_plane'],counts=[len(index),summary['phase_window_count']]),indent=2),flush=True)

if __name__=='__main__':main()
