#!/usr/bin/env python3
"""Workflow-local PAYG path model / P-ray audit; no prior results are altered."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from obspy import UTCDateTime, read_inventory
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from pyfocal.services.path_models import Crust1PathModelProvider, discover_crust1_directory
from pyfocal.services.forward import load_pyfk_model
from pyfocal.services.polarity import ray_vector_rtp, p_radiation_amplitude

ROOT = Path(__file__).resolve().parents[1]
EVENT = ROOT/'downloads/MarineIGUANA/us7000m3wt'
BASE = EVENT/'surface_wave_inversion/corrected_10-20s'
OUT = EVENT/'joint_surface_polarity/polarity_geometry'
ORDER = ('m_tt','m_pp','m_rr','m_tp','m_rt','m_rp')


def write(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2)+'\n')


def ray(values, source_depth, receiver_depth, distance_deg):
    import pyfk
    from pyfk.taup.taup import taup
    model=pyfk.SeisModel(model=np.asarray(values,float).copy(),flattening=True)
    config=pyfk.Config(model=model, source=pyfk.SourceModel(sdep=float(source_depth),srcType='dc'),
        rdep=float(receiver_depth), receiver_distance=np.asarray([distance_deg]),degrees=True,npt=1024,dt=.25)
    first,direct,p,pdirect=taup(config.src_layer,config.rcv_layer,config.model.th.astype(float),config.model.vp.astype(float),config.receiver_distance.astype(float))
    if not all(np.isfinite(x).all() for x in (first,direct,p,pdirect)):
        raise ValueError('Nonfinite P-ray result')
    down=float(first[0])<float(direct[0])-1e-7
    parameter=float(p[0] if down else pdirect[0])
    angle=float(np.degrees(np.arcsin(np.clip(config.model.vp[config.src_layer]*parameter,0.,1.))))
    return dict(time_s=float(first[0]),direct_time_s=float(direct[0]),takeoff_angle_deg=angle if down else 180.-angle,
        branch='downgoing_refracted' if down else 'upgoing_direct',ray_parameter_s_km=parameter,
        flattening=True, model_source_depth_km=source_depth, model_receiver_depth_km=receiver_depth)


def flat_layer_ray(values, source_depth, receiver_depth, distance_deg):
    import pyfk
    from scipy.optimize import brentq
    config=pyfk.Config(model=pyfk.SeisModel(model=np.asarray(values,float).copy(),flattening=True),
        source=pyfk.SourceModel(sdep=float(source_depth),srcType='dc'),rdep=float(receiver_depth),
        receiver_distance=np.asarray([distance_deg]),degrees=True,npt=1024,dt=.25)
    h=np.asarray(config.model.th,float);v=np.asarray(config.model.vp,float)
    src=int(config.src_layer);rcv=int(config.rcv_layer);distance=float(config.receiver_distance[0])
    assert src>rcv
    length=np.zeros_like(h);length[rcv:src]=h[rcv:src]
    used=length>0
    def horizontal(p):
        return float(np.sum(length[used]*p/np.sqrt(1./v[used]**2-p*p)))
    p=brentq(lambda p:horizontal(p)-distance,0.,float(np.min(1./v[used]))*(1.-1e-14),xtol=1e-15)
    def travel(p,length):
        used=length>0
        return float(distance*p+np.sum(length[used]*np.sqrt(np.maximum(0.,1./v[used]**2-p*p))))
    candidates=[dict(time_s=travel(p,length),takeoff_angle_deg=180.-float(np.degrees(np.arcsin(p*v[src]))),
        ray_parameter_s_km=float(p),branch='upgoing_direct',refracting_layer=None)]
    for j in range(src+1,len(v)):
        length=np.zeros_like(h);length[rcv:src]=h[rcv:src];length[src:j]=2.*h[src:j]
        used=length>0;p=1./v[j]
        if np.any(p>=1./v[used]):continue
        critical_distance=float(np.sum(length[used]*p/np.sqrt(1./v[used]**2-p*p)))
        if critical_distance>distance:continue
        candidates.append(dict(time_s=travel(p,length),takeoff_angle_deg=float(np.degrees(np.arcsin(p*v[src]))),
            ray_parameter_s_km=float(p),branch='downgoing_refracted',refracting_layer=j,
            critical_distance_km=critical_distance,refractor_vp_km_s=float(v[j])))
    first=min(candidates,key=lambda x:x['time_s'])
    return first|dict(model_source_depth_km=source_depth,model_receiver_depth_km=receiver_depth,
        geometry_solver='Independent analytic direct/critical-head-wave calculation in the same flattened constant-layer PyFK model',
        admissible_branches=candidates,flattening=True)


def oracle_ray(model_path, source_depth, receiver_depth, distance_deg):
    # An independent spherical ray oracle is necessary here. The native PyFK
    # taup implementation carries a deep min_p2 into its above-receiver loop
    # for rdep>0 and can return an impossible nonstationary early branch.
    from obspy.taup.velocity_model import VelocityModel
    from obspy.taup.slowness_model import SlownessModel
    from obspy.taup.tau_model import TauModel
    from obspy.taup import TauPyModel
    velocity=VelocityModel.read_nd_file(str(model_path))
    slowness=SlownessModel(velocity)
    tau=TauModel(slowness,radius_of_planet=velocity.radius_of_planet)
    oracle=TauPyModel.__new__(TauPyModel)
    oracle.model=tau;oracle.verbose=False;oracle.planet_flattening=0.
    arrivals=oracle.get_travel_times(source_depth_in_km=source_depth,
        receiver_depth_in_km=receiver_depth,distance_in_degree=distance_deg,phase_list=['P','p','Pn'])
    first=min(arrivals,key=lambda a:a.time)
    result = dict(time_s=float(first.time), takeoff_angle_deg=float(first.takeoff_angle),
        incident_angle_deg=float(first.incident_angle),ray_parameter_s_degree=float(first.ray_param_sec_degree),
        branch='downgoing_refracted' if first.takeoff_angle<90 else 'upgoing_direct',
        selected_phase=first.name,geometry_solver='ObsPy TauP, spherical, independent of PyFK native taup',
        model_source_depth_km=source_depth,model_receiver_depth_km=receiver_depth,
        all_p_arrivals=[dict(phase=a.name,time_s=float(a.time),takeoff_angle_deg=float(a.takeoff_angle)) for a in arrivals],
        native_pyfk_untrusted_diagnostic=ray(load_pyfk_model(Path(model_path)),source_depth,receiver_depth,distance_deg),
        native_pyfk_issue='Native taup above-receiver loop reuses min_p2 from deep layers, giving a nonstationary early branch for buried receivers. Its first-P time and takeoff are not used.')
    flat=flat_layer_ray(load_pyfk_model(Path(model_path)),source_depth,receiver_depth,distance_deg)
    if abs(flat['time_s']-result['time_s'])>.2 or abs(flat['takeoff_angle_deg']-result['takeoff_angle_deg'])>1.:
        raise ValueError('Independent flat-layer and spherical TauP first-P rays disagree excessively')
    flat['independent_spherical_taup_validation']=result
    flat['flat_vs_spherical_time_difference_s']=flat['time_s']-result['time_s']
    flat['flat_vs_spherical_takeoff_difference_deg']=flat['takeoff_angle_deg']-result['takeoff_angle_deg']
    return flat


def radiation(moment,azimuth,takeoff):
    v=ray_vector_rtp(azimuth,takeoff)
    q=np.asarray([v[0]**2,v[1]**2,v[2]**2,2*v[0]*v[1],2*v[0]*v[2],2*v[1]*v[2]])
    tt,pp,rr,tp,rt,rp=moment
    matrix=np.asarray([[tt,-tp,rt],[-tp,pp,-rp],[rt,-rp,rr]])
    ned=np.asarray([-v[0],v[1],-v[2]])
    direct=float(q@moment); independently=float(ned@matrix@ned)
    np.testing.assert_allclose(direct,independently,rtol=2e-14,atol=1.)
    return dict(amplitude_nm=direct,amplitude_over_scalar_moment=float(direct/np.sqrt(.5*np.sum(np.asarray(moment)**2*np.asarray([1,1,1,2,2,2])))),
        predicted_first_motion='Up' if direct>0 else 'Down' if direct<0 else 'Nodal',
        direct_rtp_vs_ned_absolute_error_nm=abs(direct-independently),polarity_design_row=q.tolist())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    selection=json.loads((BASE/'selection.json').read_text());event=selection['event'];origin=UTCDateTime(event['origin_utc'])
    inventory_file=EVENT/'phasenet_plus_polarity/land/metadata/IU.PAYG.00.HHx.stationxml'
    inv=read_inventory(str(inventory_file));station=inv[0][0];channel=next(c for c in station if c.code=='HHZ')
    ground_m=channel.elevation+channel.depth;ground=ground_m/1000.;receiver_depth=channel.depth/1000.
    assert abs(ground_m-station.elevation)<1e-6
    source_depth=event['depth_km']+ground
    distance_m,azimuth,baz=gps2dist_azimuth(event['latitude'],event['longitude'],channel.latitude,channel.longitude)
    deg=kilometers2degrees(distance_m/1000.)
    provider=Crust1PathModelProvider(discover_crust1_directory(),BASE/'path_models/ak135f_continuation.nd',OUT/'path_models',sample_step_km=2.,mantle_splice_depth_km=60.)
    _,cells=provider._sample_cells(event['latitude'],event['longitude'],channel.latitude,channel.longitude)
    solids=provider._average_layers(cells)
    water=sum(float(c['path_fraction'])*float(provider.dataset.profile(c['latitude_index'],c['longitude_index'])['boundaries'][0]-provider.dataset.profile(c['latitude_index'],c['longitude_index'])['boundaries'][1]) for c in cells)
    top_crust=next(layer for layer in solids if layer['name']=='upper_crust')
    scenarios={}
    for name,cap_properties in [('land_upper_crust_cap',top_crust),('land_soft_sediment_cap',solids[0])]:
        cap=dict(cap_properties,name='solid_replacement_of_path_averaged_water',thickness_km=water+ground)
        layers=[cap,*solids];rows=[];depth=0.
        for layer in layers:
            props=[float(layer[k]) for k in ('vp_km_s','vs_km_s','density_g_cm3','qkappa','qmu')]
            rows.append([depth,*props])
            if layer['name']!='uppermost_mantle':
                depth+=float(layer['thickness_km']);rows.append([depth,*props])
        splice=60.+ground;rows.append([splice,*rows[-1][1:]])
        rows.extend([[row[0]+ground,*row[1:]] for row in provider._continuation_rows(60.)])
        filename=OUT/'path_models'/f'PAYG_{name}.nd';filename.parent.mkdir(parents=True,exist_ok=True)
        filename.write_text('# depth below local ground km; Vp Vs rho Qkappa Qmu\n'+'\n'.join(' '.join(f'{v:.10f}' for v in row) for row in rows)+'\n')
        metadata=dict(name=name,source=event,receiver=dict(latitude=channel.latitude,longitude=channel.longitude,
            ground_elevation_m=ground_m,sensor_elevation_m=channel.elevation,sensor_burial_m=channel.depth),
            model_top_elevation_m=ground_m,model_source_depth_km=source_depth,model_receiver_depth_km=receiver_depth,
            average_water_thickness_km=water,solid_cap_thickness_km=water+ground,layers=layers,sampled_cells=cells,
            sample_step_km=2.,mean_moho_depth_bsl_km=water+sum(float(x['thickness_km']) for x in solids),
            mantle_splice_depth_bsl_km=60.,crust1_sha256=provider.dataset.fingerprint,
            continuation_sha256=provider._continuation_fingerprint,
            approximation='The ocean-crossing path has one station-specific layered solid column with a solid land receiver boundary. The path-averaged water thickness is replaced by this explicit cap; original averaged solid interfaces retain sea-level depths. True mixed land/ocean propagation and island geometry are not represented.',
            cap_property_source=cap_properties['name'],solid_interface_depths_preserved=True)
        write(filename.with_suffix('.json'),metadata)
        scenarios[name]=dict(model_path=str(filename),model_metadata_path=str(filename.with_suffix('.json')),
            model_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),**oracle_ray(filename,source_depth,receiver_depth,deg))
    collapsed=provider.model_for_path(source_latitude=event['latitude'],source_longitude=event['longitude'],
        receiver_latitude=channel.latitude,receiver_longitude=channel.longitude,receiver_id='PAYG_collapsed_waterfree')
    scenarios['collapsed_waterfree']=dict(model_path=str(collapsed.path),model_metadata_path=str(collapsed.metadata_path),
        approximation='Additional sensitivity only: excludes water and moves all solid interfaces upwards by the omitted mean water thickness relative to the primary model.',
        **oracle_ray(collapsed.path,source_depth,receiver_depth,deg))
    solutions=json.loads((BASE/'fixed_lag_full_mt/joint_10s/summary.json').read_text())['solutions']
    for scenario in scenarios.values():
        scenario.update(azimuth_deg=azimuth,back_azimuth_deg=baz,distance_deg=deg,distance_km=distance_m/1000.,
            predicted_p_time_utc=str(origin+scenario['time_s']))
        scenario['baseline_predictions']={name:radiation(np.asarray([row['moment_components_nm'][k] for k in ORDER]),azimuth,scenario['takeoff_angle_deg']) for name,row in solutions.items()}
        dc=solutions['dc']['moment_components_nm'];dc_m=np.asarray([dc[k] for k in ORDER]);scalar=np.sqrt(.5*np.sum(dc_m**2*np.asarray([1,1,1,2,2,2])))
        np.testing.assert_allclose(scenario['baseline_predictions']['dc']['amplitude_nm']/scalar,
            p_radiation_amplitude(165.,30.,-105.,azimuth,scenario['takeoff_angle_deg']),rtol=1e-12)
        scenario['takeoff_sensitivity_predictions']=[dict(takeoff_angle_deg=float(a),**radiation(np.asarray([solutions['full']['moment_components_nm'][k] for k in ORDER]),azimuth,float(a))) for a in np.arange(max(0.,scenario['takeoff_angle_deg']-10),min(180.,scenario['takeoff_angle_deg']+10)+.001,2.)]
    primary=scenarios['land_upper_crust_cap']
    payload=dict(station='IU.PAYG',channel='IU.PAYG.00.HHZ',origin_utc=str(origin),observed_first_motion='Up',observed_first_motion_status='Tentative manually reviewed; one station, colocated sensors are not independent constraints.',
        primary_model='land_upper_crust_cap',**primary,scenarios=scenarios,inventory_path=str(inventory_file),
        coordinates=dict(latitude=channel.latitude,longitude=channel.longitude,station_ground_elevation_m=ground_m,
            channel_sensor_elevation_m=channel.elevation,channel_burial_m=channel.depth),
        source_depth_bsl_km=event['depth_km'],takeoff_angle_convention='Degrees from downward vertical, source-to-receiver branch',
        polarity_convention='Positive q^T M q predicts positive-up vertical first motion for the arriving P phase at land receiver. RTP thetaSouth/phiEast/rUp; independent NED quadratic form agrees.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(OUT/'PAYG_geometry.json',payload)
    print(json.dumps({name:{k:v[k] for k in ('time_s','takeoff_angle_deg','branch','model_source_depth_km','model_receiver_depth_km','baseline_predictions')} for name,v in scenarios.items()},indent=2))

if __name__=='__main__':main()
