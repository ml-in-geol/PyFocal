#!/usr/bin/env python3
"""Independent saved-array audit of the Marine IGUANA joint experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'downloads/MarineIGUANA/us7000m3wt/joint_surface_polarity'
BASE=ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s/fixed_lag_full_mt/joint_10s'
ORDER=('m_tt','m_pp','m_rr','m_tp','m_rt','m_rp')
K=np.sqrt([1.,1.,1.,2.,2.,2.])


def load(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def m0(m):return float(np.linalg.norm(m*K)/np.sqrt(2.))

def ned_matrix(m):
    tt,pp,rr,tp,rt,rp=m
    return np.array([[tt,-tp,rt],[-tp,pp,-rp],[rt,-rp,rr]])

def dc_ned(s,d,r):
    # Fault geometry, independent of the inversion's component equations.
    s,d,r=np.radians([s,d,r])
    along=np.array([np.cos(s),np.sin(s),0.])
    down_dip=np.array([-np.sin(s)*np.cos(d),np.cos(s)*np.cos(d),np.sin(d)])
    normal=-np.cross(along,down_dip)
    slip=np.cos(r)*along-np.sin(r)*down_dip
    return np.outer(slip,normal)+np.outer(normal,slip)


def audit_case(path,baseline,baseline_fits,baseline_summary,geom):
    summary=load(path/'summary.json');data=np.load(path/'linear_system.npz')
    station=data['row_station'];phase=data['row_phase'];obs=station!='PAYG';payg=~obs
    checks={}
    for field in ('G_weighted','d_weighted','G_unweighted','d_unweighted','row_station','row_phase','row_time_s','row_weight'):
        checks['exact_OBS_'+field]=bool(np.array_equal(data[field][obs],baseline[field]))
    checks['component_order']=list(data['component_order'])==list(ORDER)
    checks['row_count_matches_summary']=len(station)==summary['sample_count']
    checks['station_count_matches_summary']=len(set(station))==summary['station_count']
    pairs={(str(s),str(p)) for s,p in zip(station,phase)}
    checks['phase_window_count_matches_summary']=len(pairs)==summary['phase_window_count']
    checks['weighted_G_matches_raw_G']=bool(np.array_equal(data['G_weighted'],data['G_unweighted']*data['row_weight'][:,None]))
    checks['weighted_d_matches_raw_d']=bool(np.array_equal(data['d_weighted'],data['d_unweighted']*data['row_weight']))
    energies={str(s):float(data['d_weighted'][station==s]@data['d_weighted'][station==s]) for s in sorted(set(station))}
    checks['unit_station_energy']=max(abs(v-1.) for v in energies.values())<1e-12
    original_shifts={(x['station'],x['phase']):x['shift_s'] for x in baseline_fits}
    current=load(path/'channel_fits.json');current_shifts={(x['station'],x['phase']):x['shift_s'] for x in current}
    checks['exact_OBS_shifts']=all(current_shifts[k]==v for k,v in original_shifts.items())
    p=data['polarity_design'];az=np.radians(geom['azimuth_deg']);inc=np.radians(geom['takeoff_angle_deg'])
    n=np.array([np.sin(inc)*np.cos(az),np.sin(inc)*np.sin(az),np.cos(inc)])
    expected=np.array([n[0]**2,n[1]**2,n[2]**2,-2*n[0]*n[1],2*n[0]*n[2],-2*n[1]*n[2]])
    checks['P_row_independent_NED']=bool(np.allclose(p,expected,atol=1e-14,rtol=0.))
    g=data['G_weighted'];d=data['d_weighted'];energy=float(d@d);a=g/K*1e15
    fit_audit={}
    for field in data.files:
        if not field.startswith('moment_') or not field.endswith('_nm'):continue
        label=field[len('moment_'):-len('_nm')];m=data[field]
        result=summary['dc_solutions'][label[3:]] if label.startswith('dc_') else summary['solutions'][label]
        residual=d-g@m;vr=1-float(residual@residual)/energy
        rad=float(n@ned_matrix(m)@n);r0=m0(m)
        check=dict(vr=vr,vr_error=vr-result['variance_reduction'],radiation_nm=rad,radiation_over_m0=rad/r0,
            independent_NED_vs_saved_radiation_relative_error=abs(rad-result['polarity']['radiation_coefficient_nm'])/r0)
        checks[label+'_VR']=abs(check['vr_error'])<1e-12
        checks[label+'_NED_radiation']=check['independent_NED_vs_saved_radiation_relative_error']<1e-13
        sign=result['polarity']['requested_sign'];margin=result['polarity']['minimum_radiation_nm']
        check['signed_constraint_slack_nm']=None if not sign else float(sign*rad-margin)
        if sign:checks[label+'_feasible']=sign*rad>=margin-1e-10*r0
        if label.startswith('dc_'):
            mat=dc_ned(*[result[k] for k in ('strike_deg','dip_deg','rake_deg')])*r0
            check['SDR_reproduction_relative_error']=float(np.linalg.norm(mat-ned_matrix(m))/np.linalg.norm(ned_matrix(m)))
            checks[label+'_SDR']=check['SDR_reproduction_relative_error']<1e-12
        else:
            x=m*K/1e15;grad=a.T@(a@x-d)
            if result['numerical_diagnostics']['constraint_active']:
                normal=sign*p/K*1e15;multiplier=float(grad@normal/(normal@normal))
                relative=float(np.linalg.norm(grad-multiplier*normal)/np.linalg.norm(grad))
                check.update(kkt_multiplier=multiplier,kkt_stationarity_relative_error=relative)
                checks[label+'_active_KKT']=multiplier>=0. and relative<1e-10
            else:
                relative=float(np.linalg.norm(grad)/(np.linalg.norm(a)*np.linalg.norm(d)))
                check['unconstrained_normal_equation_relative_error']=relative
                checks[label+'_inactive_normal_equations']=relative<1e-12
        groups={}
        for group in summary['phase_variance_reductions']:
            mask=np.char.startswith(phase,group) if group in ('Rayleigh','Love') else obs if group=='OBS' else payg
            group_vr=1-float(np.sum(residual[mask]**2))/float(np.sum(d[mask]**2))
            expected_vr=summary['phase_variance_reductions'][group][label]
            groups[group]=group_vr;checks[label+'_'+group+'_VR']=abs(group_vr-expected_vr)<1e-12
        check['group_VRs']=groups;fit_audit[label]=check
    checks['original_OBS_full_MT_reproduced']=bool(np.allclose(np.linalg.lstsq(baseline['G_weighted']/K*1e15,baseline['d_weighted'],rcond=None)[0]*1e15/K,baseline['moment_full_nm'],rtol=1e-12,atol=1.))
    failed=[k for k,v in checks.items() if not v]
    return dict(path=str(path),station_count=len(set(station)),phase_window_count=len(pairs),sample_count=len(station),
        obs_samples=int(obs.sum()),payg_samples=int(payg.sum()),payg_windows=sorted([p for s,p in pairs if s=='PAYG']),
        checks=checks,failed_checks=failed,passed=not failed,fit_audit=fit_audit,
        frozen_shifts={s+':'+p:v for (s,p),v in current_shifts.items()},station_weighted_energies=energies,
        input_hashes={str((path/name).resolve()):sha(path/name) for name in ('summary.json','linear_system.npz','channel_fits.json')})


def main():
    baseline=np.load(BASE/'linear_system.npz');baseline_fits=load(BASE/'channel_fits.json');base_summary=load(BASE/'summary.json')
    geometry=load(PARENT/'polarity_geometry/PAYG_geometry.json')
    cases={}
    for path in sorted((PARENT/'inversions').glob('**/linear_system.npz')):
        directory=path.parent
        if not (directory/'summary.json').exists():continue
        cases[str(directory.relative_to(PARENT))]=audit_case(directory,baseline,baseline_fits,base_summary,geometry)
    primary=cases.get('inversions/obs_plus_payg')
    if primary is not None:assert (primary['station_count'],primary['phase_window_count'],primary['sample_count'])==(37,47,4607)
    model_checks={}
    for name,scenario in geometry['scenarios'].items():
        metadata=load(Path(scenario['model_metadata_path']));model_checks[name]=dict(path=scenario['model_path'],
            source_depth_km=scenario['model_source_depth_km'],receiver_depth_km=scenario['model_receiver_depth_km'],
            first_p_time_s=scenario['time_s'],takeoff_angle_deg=scenario['takeoff_angle_deg'])
        if name!='collapsed_waterfree':
            model_checks[name].update(cap_thickness_km=metadata['solid_cap_thickness_km'],mean_water_thickness_km=metadata['average_water_thickness_km'],
                mean_moho_depth_bsl_km=metadata['mean_moho_depth_bsl_km'],cap_property_source=metadata['cap_property_source'],
                interfaces_preserved=metadata['solid_interface_depths_preserved'])
            assert abs(metadata['solid_cap_thickness_km']-(metadata['average_water_thickness_km']+.270))<1e-12
            assert abs(metadata['mean_moho_depth_bsl_km']-17.)<1e-10
    upper=np.loadtxt(geometry['scenarios']['land_upper_crust_cap']['model_path'])
    soft=np.loadtxt(geometry['scenarios']['land_soft_sediment_cap']['model_path'])
    assert np.array_equal(upper[2:],soft[2:]),'Only cap properties may differ between land models'
    assert np.array_equal(upper[:,0],soft[:,0]),'Land-boundary model interfaces must be identical'
    assert abs(upper[1,0]-(.270+.7976388888888889))<1e-9
    manifest_checks={}
    for filename in sorted((PARENT/'inversions').glob('**/summary.json')):
        contents=load(filename)
        if 'input_sha256' not in contents:continue
        manifest_checks[str(filename.relative_to(PARENT))]={source:sha(Path(source))==expected for source,expected in contents['input_sha256'].items()}
    all_fits=[fit for case in cases.values() for fit in case['fit_audit'].values()]
    global_metrics=dict(case_count=len(cases),check_count=sum(len(c['checks']) for c in cases.values()),
        max_absolute_VR_reproduction_error=max(abs(f['vr_error']) for f in all_fits),
        max_NED_radiation_relative_error=max(f['independent_NED_vs_saved_radiation_relative_error'] for f in all_fits),
        max_DC_SDR_reproduction_relative_error=max(f.get('SDR_reproduction_relative_error',0.) for f in all_fits),
        max_active_KKT_stationarity_relative_error=max(f.get('kkt_stationarity_relative_error',0.) for f in all_fits),
        matching_model_interfaces=True,only_cap_properties_change=True,
        all_input_manifest_hashes_match=all(all(values.values()) for values in manifest_checks.values()))
    assert global_metrics['all_input_manifest_hashes_match']
    result=dict(passed=all(c['passed'] for c in cases.values()),global_metrics=global_metrics,input_manifest_hash_checks=manifest_checks,cases=cases,path_model_audit=model_checks,
        geometry_path=str(PARENT/'polarity_geometry/PAYG_geometry.json'),
        datum_check=dict(model_top_elevation_km=.270,source_depth_bsl_km=7.884478,model_source_depth_km=8.154478,
            receiver_depth_below_ground_km=.086,sensor_elevation_bsl_km=-.184,source_sensor_vertical_separation_km=8.068478),
        baseline_hashes={str((BASE/name).resolve()):sha(BASE/name) for name in ('linear_system.npz','summary.json','channel_fits.json')},
        script_sha256=sha(Path(__file__)),note='Independent read of persisted matrices, observations, source tensors, weights, and shifts; no inversion result is modified.')
    output=PARENT/'independent_inversion_audit.json';output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],global_metrics=global_metrics,cases={k:dict(passed=v['passed'],counts=[v['station_count'],v['phase_window_count'],v['sample_count']],failed=v['failed_checks']) for k,v in cases.items()}),indent=2))
    assert result['passed']

if __name__=='__main__':main()
