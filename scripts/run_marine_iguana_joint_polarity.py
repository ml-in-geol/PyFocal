#!/usr/bin/env python3
"""Frozen-lag Marine IGUANA surface-wave + one PAYG first-motion experiment.

Preserves the exact corrected OBS matrix. PAYG, if supplied, receives its own
all-solid path-averaged CRUST1.0 model and free-surface receiver. A sign is a
feasibility condition, never a contribution to the reported waveform VR.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from obspy import UTCDateTime, read
from obspy.imaging.beachball import MomentTensor, mt2plane, aux_plane
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.polarity import double_couple_coefficients_rtp, ray_vector_rtp, p_radiation_amplitude
from pyfocal.services.path_models import PathModel
from pyfocal.services.forward import _PyFKGreens, load_pyfk_model
from marine_iguana_full_mt_forward import FullMarineSolver, make_full_solver
from run_marine_iguana_fixed_mt import ORDER, KELVIN, MOMENT_SCALE, matrix_rtp, matrix_ned
from run_marine_iguana_surface_inversion import write_json

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_BASE=ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s/fixed_lag_full_mt/joint_10s'
DEFAULT_OUT=ROOT/'downloads/MarineIGUANA/us7000m3wt/joint_surface_polarity/inversions'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def scalar(m): return float(np.linalg.norm(m*KELVIN)/np.sqrt(2))
def tensor_angle(a,b): return float(np.degrees(np.arccos(np.clip((a*KELVIN)@(b*KELVIN)/np.linalg.norm(a*KELVIN)/np.linalg.norm(b*KELVIN),-1,1))))
def polarity_row(azimuth,takeoff):
    n=ray_vector_rtp(azimuth,takeoff);t,p,r=n
    return np.array([t*t,p*p,r*r,2*t*p,2*t*r,2*p*r])


def solve_halfspace(g,d,p,sign=0,margin_nm=0.):
    """Exact convex least-squares solve in Frobenius-isometric coordinates."""
    a=g/KELVIN*MOMENT_SCALE
    x,_,rank,s=np.linalg.lstsq(a,d,rcond=None)
    if rank != 6: raise ValueError(f'Full MT requires rank6, found{rank}')
    v=p/KELVIN*MOMENT_SCALE*sign
    active=False
    if sign and v@x < margin_nm:
        _,sv,vt=np.linalg.svd(a,full_matrices=False)
        h_inv_v=vt.T@((vt@v)/(sv*sv))
        x += h_inv_v*((margin_nm-v@x)/(v@h_inv_v))
        active=True
    m=MOMENT_SCALE*x/KELVIN
    residual=d-g@m
    if sign: assert sign*(p@m) >= margin_nm-1e-7*max(scalar(m),1.)
    return m,dict(rank=int(rank),singular_values_kelvin=s.tolist(),condition_number_kelvin=float(s[0]/s[-1]),
        constraint_active=active,normal_equation_residual_relative=float(np.linalg.norm(a.T@residual)/(np.linalg.norm(a)*np.linalg.norm(d))),
        constrained_normal_equation_note='Nonzero normal-equation residual is expected when the inequality is active.')


def closest_dc(m):
    mat=matrix_rtp(m);mat-=np.eye(3)*np.trace(mat)/3
    w,v=np.linalg.eigh(mat);amplitude=(w[-1]-w[0])/2
    dc=v@np.diag([-amplitude,0,amplitude])@v.T
    mt=MomentTensor(dc,0);plane=mt2plane(mt)
    sdr=dict(strike_deg=float(plane.strike),dip_deg=float(plane.dip),rake_deg=float((plane.rake+180)%360-180))
    return dict(plane1=sdr,plane2=dict(zip(('strike_deg','dip_deg','rake_deg'),map(float,aux_plane(*sdr.values())))),
        note='Closest DC of the deviatoric tensor; the complete six-component tensor is used for polarity and waveform calculations.')


def payload(m,g,d,p,baseline_m,sign,margin,diagnostics=None):
    residual=d-g@m;energy=float(d@d);sse=float(residual@residual)
    engine=InversionEngine();basic=engine._moment_tensor_payload(m,sse,energy,len(d))
    rad=float(p@m);m0=scalar(m)
    return dict(moment_components_nm=dict(zip(ORDER,map(float,m))),
        **{k:v for k,v in basic.items() if k not in ORDER},
        moment_tensor_rtp_nm=matrix_rtp(m).tolist(),moment_tensor_ned_nm=matrix_ned(m).tolist(),
        source_type_decomposition=engine._moment_tensor_decomposition(m,np),closest_double_couple=closest_dc(m),
        tensor_angle_to_original_full_mt_deg=tensor_angle(m,baseline_m),
        polarity=dict(observed='Up',requested_sign=sign,radiation_coefficient_nm=rad,
            radiation_over_current_m0=rad/m0 if m0 else None,
            predicted='Up' if rad>1e-7*m0 else 'Down' if rad < -1e-7*m0 else 'Nodal',
            minimum_radiation_nm=float(margin),waveform_vr_excludes_polarity=True),
        numerical_diagnostics=diagnostics or {})


def candidates(points,g,d,p):
    points=np.asarray(points,float).reshape(-1,3)
    c=double_couple_coefficients_rtp(*points.T).T
    a=g*MOMENT_SCALE;h=a.T@a;b=a.T@d;energy=float(d@d)
    projection=c@b;norm=np.einsum('ci,ij,cj->c',c,h,c,optimize=True)
    amplitude=np.maximum(projection/norm,0.)
    sse=np.maximum(0.,energy-2*amplitude*projection+amplitude*amplitude*norm)
    radiation=c@p
    return points,c,amplitude,1-sse/energy,radiation


def run_dc(g,d,p,baseline_m):
    """Global5degree DC grid followed by local1degree refinement on each sign."""
    mesh=np.meshgrid(np.arange(0,360,5.),np.arange(0,91,5.),np.arange(-180,180,5.),indexing='ij')
    points=np.column_stack([a.ravel() for a in mesh])
    pp,cc,amp,vr,rad=candidates(points,g,d,p)
    refined=set()
    for sign in (0,1,-1):
        valid=(amp>0)&((rad*sign>.02) if sign else True)
        best=np.flatnonzero(valid)[np.argsort(vr[valid])[-20:]]
        for idx in best:
            s,di,r=pp[idx]
            for ns in np.arange(s-5,s+5.001,1.):
                for nd in np.arange(max(0,di-5),min(90,di+5)+.001,1.):
                    for nr in np.arange(r-5,r+5.001,1.): refined.add((ns%360,nd,(nr+180)%360-180))
    fine=candidates(sorted(refined),g,d,p)
    pp=np.vstack((pp,fine[0]));cc=np.vstack((cc,fine[1]));amp=np.r_[amp,fine[2]];vr=np.r_[vr,fine[3]];rad=np.r_[rad,fine[4]]
    out={};tensors={}
    for name,sign in [('surface_only',0),('up',1),('down',-1)]:
        valid=(amp>0)&((rad*sign>.02) if sign else True)
        indices=np.flatnonzero(valid);idx=indices[np.argmax(vr[valid])]
        m=cc[idx]*amp[idx]*MOMENT_SCALE
        result=payload(m,g,d,p,baseline_m,sign,.02*scalar(m) if sign else 0.)
        result.update(strike_deg=float(pp[idx,0]),dip_deg=float(pp[idx,1]),rake_deg=float(pp[idx,2]),
            grid=dict(global_step_deg=5,refinement_step_deg=1,global_candidates=len(points),refined_candidates=len(refined),
                lag_policy='Frozen saved OBS DC shifts, plus frozen PAYG-only shifts if added',
                radiation_margin='Signed unit DC radiation >0.02, equivalent to >0.02*M0'))
        out[name]=result;tensors[name]=m
    order=np.argsort(vr)[::-1][:1000]
    return out,tensors,dict(sdr_deg=pp[order],variance_reduction=vr[order],unit_radiation=rad[order],scalar_moment_nm=amp[order]*MOMENT_SCALE)


class FixedLandProvider:
    name='fixed_path_averaged_solid_land'
    def __init__(self,geom):
        self.geom=geom;self.model=PathModel(Path(geom['model_path']),Path(geom['model_metadata_path']),
            sha(geom['model_path']),load(geom['model_metadata_path']))
    def model_for_path(self,**kwargs): return self.model
    def provenance(self): return dict(provider=self.name,model_path=str(self.model.path),model_sha256=sha(self.model.path),
        model_metadata_path=str(self.model.metadata_path),description='Path-averaged CRUST1.0 solids plus documented land surface cap; see saved geometry model definition',
        model_source_depth_km=self.geom['model_source_depth_km'],datum_note=self.geom.get('datum_note','See geometry JSON'))


class LandFullSolver(FullMarineSolver):
    """Preserve strict GF/filter definitions while placing PAYG at free surface."""
    def prepare(self,distances_deg,source_depth_km,origin,kind,*,receivers=None,source_latitude=None,source_longitude=None):
        for receiver in receivers:
            rid=str(receiver['receiver_id']);distance=round(float(receiver['distance_deg']),8)
            key=self._greens_key(source_depth_km,distance,rid)
            if key in self._greens: continue
            model=self.path_model_provider.model_for_path(receiver_id=rid)
            self._receiver_depth_km=float(self.path_model_provider.geom.get('model_receiver_depth_km',0.));self._active_receiver=rid;self._active_model_key=model.cache_key
            values=load_pyfk_model(model.path,maximum_depth_km=self.nd_max_depth_km)
            config,streams=self._calculate_greens([distance],source_depth_km,values)
            greens=_PyFKGreens(stream=streams[0],config=config,distance_deg=distance,source_depth_km=float(source_depth_km),receiver_id=rid,model_path=model.path)
            self._greens[key]=greens
            self.gf_audit[-1].update(receiver_boundary='Land solid receiver below free surface',receiver_depth_km=self._receiver_depth_km,model_path=str(model.path))
            self._ensure_explosion_greens(greens)
    def _ensure_explosion_greens(self,greens):
        if greens.explosion_stream is not None: self._check_native_grids(greens);return
        self._receiver_depth_km=float(self.path_model_provider.geom.get('model_receiver_depth_km',0.));self._active_receiver=str(greens.receiver_id)
        self._active_model_key=self.path_model_provider.model.cache_key
        config,streams=self._calculate_greens([greens.distance_deg],greens.source_depth_km,self._model_values_for_greens(greens),source_type='ep')
        greens.explosion_config=config;greens.explosion_stream=streams[0]
        self._check_native_grids(greens);greens.basis_cache.clear();self._filtered_basis_cache.clear()
        self.gf_audit[-1].update(receiver_boundary='Land solid receiver below free surface',receiver_depth_km=self._receiver_depth_km,native_grid_matches_dc=True)
    def provenance(self):
        result=super().provenance();result['land_receiver_override']=dict(receiver_depth_km=float(self.path_model_provider.geom.get('model_receiver_depth_km',0.)),boundary='Land solid receiver below free surface',
            source_depth_km=self.path_model_provider.geom['model_source_depth_km'],path_model=self.path_model_provider.provenance(),
            approximation='One all-solid path-average column cannot represent the actual ocean-to-island lateral transition. Model cap and sea-level interface treatment are documented in the geometry model metadata.')
        result['full_moment_tensor']['receiver_state']='Land borehole receiver depth restored before both DC and EP calculation.'
        return result


def payg_records(directory,geom,payg_index,baseline_m,phases=None):
    output=directory/'PAYG_forward';output.mkdir(parents=True,exist_ok=True)
    original=make_full_solver(output)
    solver=LandFullSolver(original.path,original.options,path_model_provider=FixedLandProvider(geom),output=output)
    solver.enable_full_moment_tensor_basis()
    index=load(payg_index);entry=index['PAYG'];meta=entry['meta']
    depth=float(geom['model_source_depth_km']);origin=UTCDateTime('2024-03-02T07:07:08.596')
    solver.prepare([meta['distance_deg']],depth,origin,'velocity',receivers=[dict(receiver_id='PAYG',distance_deg=meta['distance_deg'],
        latitude=meta['station_latitude_deg'],longitude=meta['station_longitude_deg'])],source_latitude=-.365195,source_longitude=-91.528354)
    gf=solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],source_depth_in_m=depth*1000,
        origin_time=origin,kind='velocity',return_obspy_stream=True,receiver_id='PAYG')
    records=[];alignment=[]
    for phase,filename in entry.items():
        if phase=='meta' or (phases is not None and phase not in phases):continue
        tr=read(filename)[0];component='Z' if phase.lower().startswith('rayleigh') else 'T'
        observed=np.asarray(tr.data,float);designs=[];cc=[];vr=[]
        for lag in range(-10,11):
            shifted=tr.copy();shifted.stats.starttime-=lag
            design=solver.design_matrix(gf,phase,shifted,origin,float(meta['azimuth_deg']),(.05,.1),component,'velocity')
            synthetic=design@baseline_m;denom=np.linalg.norm(observed)*np.linalg.norm(synthetic)
            cc.append(float(observed@synthetic/denom) if denom else -np.inf)
            vr.append(float(1-(observed-synthetic)@(observed-synthetic)/(observed@observed)))
            designs.append(design)
        # Consistent with baseline: signed waveform correlation profiles timing;
        # no synthetic amplitude fitting is used in selecting this new lag.
        idx=int(np.argmax(cc));lag=idx-10
        alignment.append(dict(station='PAYG',phase=phase,shift_s=lag,shift_at_limit=abs(lag)==10,
            profiled_using='Original OBS-only six-component tensor; fixed in all subsequent inversions',
            lags_s=list(range(-10,11)),cc=cc,variance_reduction=vr))
        records.append(dict(station='PAYG',phase=phase,distance_km=meta['distance_km'],azimuth_deg=meta['azimuth_deg'],
            shift_s=lag,weight=None,time_s=float(tr.stats.starttime-origin)+tr.times(),design=designs[idx],observed=observed,
            observed_file=str(Path(filename).resolve()),observed_sha256=sha(filename),instrument='IU.PAYG.00; colocated10usedonlyforQC'))
    weight=1/np.sqrt(sum(float(r['observed']@r['observed']) for r in records))
    for r in records:r['weight']=weight
    np.testing.assert_allclose(sum(float(r['observed']@r['observed'])*weight**2 for r in records),1.,atol=1e-12)
    write_json(output/'alignment.json',alignment);write_json(output/'provenance.json',dict(forward_model=solver.provenance(),gf_audit=solver.gf_audit,
        input_index_sha256=sha(payg_index),geometry=geom,phase_windows=alignment,station_energy_normalization=weight))
    return records


def read_baseline(directory):
    a=np.load(directory/'linear_system.npz');summary=load(directory/'summary.json');fits=load(directory/'channel_fits.json')
    records=[]
    for fit in fits:
        keep=(a['row_station']==fit['station'])&(a['row_phase']==fit['phase'])
        weights=np.unique(a['row_weight'][keep]);assert len(weights)==1
        records.append(dict(**fit,time_s=a['row_time_s'][keep],design=a['G_unweighted'][keep],observed=a['d_unweighted'][keep]))
    g=np.vstack([r['design']*r['weight'] for r in records]);d=np.concatenate([r['observed']*r['weight'] for r in records])
    np.testing.assert_array_equal(g,a['G_weighted']);np.testing.assert_array_equal(d,a['d_weighted'])
    return records,a,summary


def run_case(name,records,output,p,baseline_m,reference_m0,baseline_summary):
    directory=output/name;directory.mkdir(parents=True,exist_ok=True)
    g=np.vstack([r['design']*r['weight'] for r in records]);d=np.concatenate([r['observed']*r['weight'] for r in records])
    solutions={};moments={}
    definitions=[('surface_only',0,0.),('up',1,.02*reference_m0),('down',-1,.02*reference_m0),
        ('up_boundary',1,0.),('down_boundary',-1,0.),('up_margin05',1,.05*reference_m0),('down_margin05',-1,.05*reference_m0)]
    for label,sign,margin in definitions:
        m,diagnostics=solve_halfspace(g,d,p,sign,margin)
        solutions[label]=payload(m,g,d,p,baseline_m,sign,margin,diagnostics);moments[label]=m
    dc,dc_m,top=run_dc(g,d,p,baseline_m);np.savez_compressed(directory/'dc_best_candidates.npz',**top)
    for key,m in dc_m.items():moments['dc_'+key]=m
    # Soft sign-error sensitivity is kept separate from waveform VR. Lambda
    # multiplies a Bernoulli NLL in normalized-waveform-misfit units.
    soft=[]
    for error in (.1,.2,.35,.49):
        for lam in (0.,.005,.02,.05,.1,.25):
            scores={label:1-solutions[label]['variance_reduction']+lam*(-np.log((1-error) if label=='up' else error)) for label in ('up','down')}
            selected=min(scores,key=scores.get)
            soft.append(dict(sign_error_probability=error,polarity_nll_weight=lam,selected=selected,objective=scores[selected],
                alternatives=scores,waveform_variance_reduction=solutions[selected]['variance_reduction'],
                note='Compares positive/negative nonnodal hypotheses; Bernoulli term is never included in waveform VR.'))
    rows=[];arrays={};row_station=[];row_phase=[];row_time=[];row_weight=[]
    for r in records:
        key=r['station']+'_'+r['phase'];base={k:v for k,v in r.items() if k not in ('design','observed','time_s')}
        arrays[key+'_observed']=r['observed'];arrays[key+'_time_s']=r['time_s']
        energy=float(r['observed']@r['observed'])
        for label,m in moments.items():
            syn=r['design']@m;arrays[key+'_'+label]=syn
            base[label+'_vr']=float(1-(r['observed']-syn)@(r['observed']-syn)/energy)
            denom=np.linalg.norm(r['observed'])*np.linalg.norm(syn)
            base[label+'_cc']=float(r['observed']@syn/denom) if denom else None
        rows.append(base)
        row_station.extend([r['station']]*len(r['observed']));row_phase.extend([r['phase']]*len(r['observed']))
        row_time.extend(r['time_s']);row_weight.extend([r['weight']]*len(r['observed']))
    row_station=np.array(row_station);row_phase=np.array(row_phase)
    phase_fits={}
    for group in ('Rayleigh','Love','OBS','PAYG'):
        keep=np.char.startswith(row_phase,group) if group in ('Rayleigh','Love') else row_station!='PAYG' if group=='OBS' else row_station=='PAYG'
        if not np.any(keep):continue
        phase_fits[group]={label:float(1-np.sum((d[keep]-g[keep]@m)**2)/np.sum(d[keep]**2)) for label,m in moments.items()}
    np.savez_compressed(directory/'fitted_waveforms.npz',**arrays)
    np.savez_compressed(directory/'linear_system.npz',G_weighted=g,d_weighted=d,
        G_unweighted=np.vstack([r['design'] for r in records]),d_unweighted=np.concatenate([r['observed'] for r in records]),
        row_station=row_station,row_phase=row_phase,row_time_s=row_time,row_weight=row_weight,component_order=ORDER,
        polarity_design=p,**{'moment_'+label+'_nm':m for label,m in moments.items()})
    write_json(directory/'channel_fits.json',rows)
    summary=dict(case=name,period_s=[10,20],station_count=len(set(row_station)),phase_window_count=len(records),sample_count=len(d),
        depth_bsl_km=baseline_summary['depth_km'],solutions=solutions,dc_solutions=dc,soft_sign_error_sensitivity=soft,phase_variance_reductions=phase_fits,
        constraint_note='One tentative PAYG Up observation, as requested. The prior OBS candidate polarities are not used. Positive P radiation predicts upward land first motion.',
        margin_note='Hard sign cases require signed P radiation >=0.02 times the ORIGINAL OBS-only scalar moment. Boundary cases saved separately and may be nodal. 0.05 margin sensitivity also saved.',
        waveform_policy='Exact prior corrected10–20s observations/windows/weights/pathGFs and saved per-window shifts. All OBS rows unchanged. PAYG is one new unit-energy station; all included phases share one weight.',
        lag_policy='OBS frozen from saved joint10s DC run. PAYG lags profiled once using original OBS-only fullMT signed waveform CC within±10s; then frozen for surface-only/Up/Down and DC/fullMT cases.',
        equation='min ||G M-d||^2 subject to signed (a^T M)>=margin; six independent components; analytic active-set solution',
        statistical_note='No formal confidence intervals; effective sample count is much smaller than time-sample count for filtered data. Soft objective weights are sensitivity settings, not posterior probabilities.')
    write_json(directory/'summary.json',summary)
    print(f"DONE {name}: fullMT VR "+', '.join(f"{k}={100*v['variance_reduction']:.4f}% ({v['polarity']['predicted']})" for k,v in solutions.items() if k in ('surface_only','up','down')),flush=True)
    return summary


def validate(p,geom):
    # Coordinate-level independent physical sign test, including all offdiagonals.
    az=np.deg2rad(geom['azimuth_deg']);i=np.deg2rad(geom['takeoff_angle_deg'])
    n=np.array([np.sin(i)*np.cos(az),np.sin(i)*np.sin(az),np.cos(i)])
    rng=np.random.default_rng(20240302);errors=[]
    for m in rng.normal(size=(20,6)):
        errors.append(abs(p@m-n@matrix_ned(m)@n))
    assert max(errors)<1e-12
    assert p@np.array([1.,1.,1.,0.,0.,0.])>0
    for sdr in [(165,30,-105),(0,45,90),(40,70,-30)]:
        np.testing.assert_allclose(p@double_couple_coefficients_rtp(*sdr),p_radiation_amplitude(*sdr,geom['azimuth_deg'],geom['takeoff_angle_deg']),atol=1e-12)
    # A nontrivial constrained synthetic recovery check through KKT conditions.
    gg=rng.normal(size=(80,6))*1e-15;truth=rng.normal(size=6)*1e15;dd=gg@truth
    sign=1 if p@truth<0 else -1;m,diag=solve_halfspace(gg,dd,p,sign,.02*scalar(truth))
    q=sign*p;grad=gg.T@(gg@m-dd);ratio=(grad@q)/(q@q)
    kkt=float(np.linalg.norm(grad-ratio*q)/(np.linalg.norm(grad)+1e-30))
    assert diag['constraint_active'] and ratio>=0 and kkt<1e-10
    return dict(independent_ned_coordinate_max_error=max(errors),positive_isotropic_explosion_predicts_up=True,
        three_dc_radiation_equation_checks_passed=True,active_halfspace_synthetic_kkt_relative_error=kkt)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT);parser.add_argument('--geometry',type=Path,required=True)
    parser.add_argument('--payg-index',type=Path);parser.add_argument('--payg-phases',default='Rayleigh_z,Love_t');args=parser.parse_args();started=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True);geom=load(args.geometry)
    p=polarity_row(geom['azimuth_deg'],geom['takeoff_angle_deg']);validation=validate(p,geom)
    records,a,baseline=read_baseline(args.baseline);original=a['moment_full_nm'];m0=scalar(original)
    reproduced,_=solve_halfspace(a['G_weighted'],a['d_weighted'],p)
    np.testing.assert_allclose(reproduced,original,rtol=1e-10,atol=10.)
    cases={'obs_only':run_case('obs_only',records,args.output,p,original,m0,baseline)}
    if args.payg_index:
        added=payg_records(args.output,geom,args.payg_index,original,set(args.payg_phases.split(',')))
        cases['obs_plus_payg']=run_case('obs_plus_payg',records+added,args.output,p,original,m0,baseline)
    inputs=[Path(__file__),args.geometry,args.baseline/'linear_system.npz',args.baseline/'summary.json',args.baseline/'channel_fits.json']
    if args.payg_index: inputs.append(args.payg_index)
    write_json(args.output/'summary.json',dict(generated_utc=datetime.now(timezone.utc).isoformat(),event_origin_utc='2024-03-02T07:07:08.596Z',
        primary_case='obs_plus_payg' if args.payg_index else 'obs_only',cases=cases,polarity_geometry=geom,
        polarity_design_order=list(ORDER),polarity_design_row=p.tolist(),validation=validation,payg_phase_selection=args.payg_phases,
        baseline=str(args.baseline.resolve()),baseline_full_mt_variance_reduction=baseline['solutions']['full']['variance_reduction'],
        input_sha256={str(f.resolve()):sha(f) for f in inputs},elapsed_s=time.monotonic()-started))

if __name__=='__main__':main()
