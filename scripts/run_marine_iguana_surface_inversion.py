#!/usr/bin/env python3
"""Marine IGUANA: phase-SNR-selected 10–20 s Z/T PyFocal DC inversion.

Per-station CRUST1.0 great-circle averages, including water, drive PyFK.
The primary result is at the relocated depth, with +/-5 s phase lags.
Absolute-time, +/-10 s, separate-phase and depth fits are diagnostics.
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
from obspy.imaging.beachball import beach, aux_plane
from scipy.signal import butter, sosfiltfilt

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.project import save_project_for_inversion
from pyfocal.utils.project_layout import write_event_metadata
from marine_iguana_forward import make_solver
from marine_iguana_phase_gate import prepare_phase_selection

PHASE_KEYS = {'Rayleigh': 'Rayleigh_z', 'Love': 'Love_t'}
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT/'downloads/MarineIGUANA/us7000m3wt'


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')


def stage(selection, directory):
    """Filter full response-only context once, then cut the gate's exact samples."""
    origin = UTCDateTime(selection['event']['origin_utc'])
    full = read(selection['unfiltered_context_file'])
    sos = butter(4, [.05, .1], btype='bandpass', fs=1., output='sos')
    index = {}
    for row in selection['rows']:
        if not row['keep']:
            continue
        station, phase = row['station'], PHASE_KEYS[row['phase']]
        tr = full.select(station=station, channel='LH'+row['component'])[0].copy()
        tr.data = sosfiltfilt(sos, np.asarray(tr.data, float))
        t = tr.times(reftime=origin)
        samples = np.flatnonzero((t >= row['signal_start_s']) & (t <= row['signal_end_s']))
        assert len(samples) == row['signal_samples'] and np.all(np.diff(samples) == 1)
        tr.stats.starttime += int(samples[0])*tr.stats.delta
        tr.data = tr.data[samples].copy()
        tr.stats.sac = dict(stla=row['latitude'], stlo=row['longitude'], stel=row['elevation_m'],
            evla=selection['event']['latitude'], evlo=selection['event']['longitude'],
            evdp=selection['event']['depth_km'], dist=row['distance_km'], az=row['azimuth_deg'],
            baz=row['back_azimuth_deg'], idep=7)
        path = directory/'windows'/station/f'{phase}.sac'
        path.parent.mkdir(parents=True, exist_ok=True)
        tr.write(str(path), format='SAC')
        saved = read(str(path))[0]
        np.testing.assert_allclose(saved.data, tr.data, rtol=1e-7, atol=1e-17)
        meta = index.setdefault(station, {'meta': dict(distance_deg=row['distance_km']/111.19492664455873,
            distance_km=row['distance_km'], azimuth_deg=row['azimuth_deg'],
            station_latitude_deg=row['latitude'], station_longitude_deg=row['longitude'],
            station_elevation_m=row['elevation_m'], waveform_units='VEL')})
        meta['meta'][phase] = dict(snr=row['snr_rms'], noise_rms=row['noise_rms_m_s'],
            phase_window_seconds=[row['signal_start_s'], row['signal_end_s']],
            samples=len(tr), review_status=row['review_status'])
        meta[phase] = str(path.resolve())
    write_json(directory/'window_index.json', index)
    event_root = directory.parent/'event'
    req = request_for(selection, directory.parent/'inversions/joint_5s', selection['event']['depth_km'], 5., 5.)
    (event_root/'metadata').mkdir(parents=True, exist_ok=True)
    write_event_metadata(event_root, req.event)
    write_json(event_root/'waveforms/processing.json', dict(response_output='VEL', units='m/s', bandpass_applied=False, source=selection['unfiltered_context_file']))
    for tr in full:
        if any(r['keep'] and r['station']==tr.stats.station and r['component']==tr.stats.channel[-1] for r in selection['rows']):
            path = event_root/'waveforms/processed'/f'3H.{tr.stats.station}.--.{tr.stats.channel}.sac'
            path.parent.mkdir(parents=True, exist_ok=True)
            tr.write(str(path), format='SAC')
    return index


def request_for(selection, output, depth, lag, step, weighting='station_balanced'):
    e = selection['event']
    event = SeismicEvent(e['event_id'], UTCDateTime(e['origin_utc']).datetime,
        e['latitude'], e['longitude'], depth, 4.4, 'Fernandina, Galapagos; local relocation')
    return InversionRequest(event, output.parents[1]/'event', 'grid_search', 'CRUST1.0 station path averages + water', '.05-.1', dict(
        forward_solver='pyfk', pyfk_model_mode='marine_iguana_crust1_ocean',
        inversion_output_dir=str(output), waveform_units='VEL',
        windowing_mode='phase_windows', rayleigh_period_range_s='10-20', love_period_range_s='10-20',
        trace_weight_mode=weighting, use_p='false', use_s='false', use_rayleigh='true', use_love='true',
        minimum_inversion_distance_deg='0', maximum_inversion_distance_deg='10',
        surface_time_alignment='waveform_xcorr' if lag else 'none', surface_max_time_shift_s=str(lag or 5),
        grid_fit_sample_rate_hz='1', grid_top_n='100', grid_strike_step_deg=str(step),
        grid_dip_step_deg=str(step), grid_rake_step_deg=str(step),
        minimum_window_snr='0', processing_note='Already filtered once on full context using scipy 4-pole zero-phase; custom solver uses identical filter.'))


def copy_index(index, directory, phases=None, omit=None):
    result = {}
    for station, entry in index.items():
        if station == omit:
            continue
        active = {phase: filename for phase, filename in entry.items()
                  if phase != 'meta' and (phases is None or phase in phases)}
        if not active:
            continue
        result[station] = {'meta': entry['meta']}
        for phase, filename in active.items():
            target = directory/'windows'/station/f'{phase}.sac'
            target.parent.mkdir(parents=True, exist_ok=True)
            if Path(filename).resolve() != target.resolve():
                shutil.copy2(filename, target)
            result[station][phase] = str(target.resolve())
    return result


def run_case(selection, index, solver, output, label, depth, lag=5., step=5., phases=None, omit=None, weighting='station_balanced'):
    directory = output/'inversions'/label
    active = copy_index(index, directory, phases=phases, omit=omit)
    req = request_for(selection, directory, depth, lag, step, weighting)
    req.extra_options['selected_stations'] = ','.join(sorted(active))
    req.extra_options['selected_windows'] = ','.join(f'{s}:{p}' for s,e in sorted(active.items()) for p in e if p != 'meta')
    stable_provenance = dict(solver.path_model_provider.provenance())
    stable_provenance.pop('generated_models', None)
    signature = hashlib.sha256(json.dumps(dict(selection=selection, request=req.extra_options,
        depth=depth, active=active, solver_options=solver.options, model_provenance=stable_provenance, context_sha256=hashlib.sha256(Path(selection['unfiltered_context_file']).read_bytes()).hexdigest(), scripts={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), Path(__file__).with_name('marine_iguana_forward.py'), ROOT/'src/pyfocal/services/forward.py', ROOT/'src/pyfocal/services/inversion.py']}), sort_keys=True).encode()).hexdigest()
    saved = directory/'grid_search.json'
    if saved.exists() and (directory/'fingerprint.txt').exists() and (directory/'fingerprint.txt').read_text() == signature:
        result = json.loads(saved.read_text())
    else:
        print(f'RUN {label}: {len(active)} stations; {sum(len(e)-1 for e in active.values())} windows; depth {depth:g}; lag +/-{lag:g}', flush=True)
        engine = InversionEngine()
        start = time.monotonic()
        result = engine._run_instaseis_grid_search(req, directory, database=solver, window_index=active)
        result['elapsed_seconds'] = time.monotonic()-start
        assert not result['skipped_station_details'], result['skipped_station_details']
        expected = {(station, phase) for station, entry in active.items() for phase in entry if phase != 'meta'}
        actual = {(r['station'], r['window']) for r in result['used_windows']}
        assert expected == actual, (expected-actual, actual-expected)
        write_json(saved, result)
        (directory/'fingerprint.txt').write_text(signature)
    assert not result['skipped_station_details'], result['skipped_station_details']
    expected = {(station, phase) for station, entry in active.items() for phase in entry if phase != 'meta'}
    assert expected == {(r['station'],r['window']) for r in result['used_windows']}
    write_json(directory/'window_index.json', active)
    InversionEngine()._write_config(req, directory)
    write_json(directory/'results.json', dict(status='ok', summary='Exploratory Marine IGUANA 10–20 s surface-wave double-couple inversion', grid_search=result))
    # Saved results/windows are portable. Re-running GFs requires this ocean-aware workflow.
    save_project_for_inversion(directory)
    b = result['best_solution']
    print(f"DONE {label}: SDR {b['strike_deg']:g}/{b['dip_deg']:g}/{b['rake_deg']:g}, Mw {b['moment_magnitude']:.2f}, VR {100*b['variance_reduction']:.1f}% ({result.get('elapsed_seconds',0):.1f}s)", flush=True)
    return req, result, active


def fitted_records(req, result, index, solver):
    engine = InversionEngine()
    origin = UTCDateTime(req.event.origin_time)
    engine._prepare_forward_solver(solver, index, req, origin, 'velocity', 0., 10.)
    b = result['best_solution']
    coeff = engine._double_couple_coefficients(b['strike_deg'], b['dip_deg'], b['rake_deg'])*b['scalar_moment_nm']
    shifts = {(r['station'], r['window']): r['shift_s'] for r in result['surface_time_alignment']['best_solution_shifts']}
    weights = {(r['station'], r['window']): r['weight'] for r in result['used_windows']}
    records = []
    for station, entry in index.items():
        meta = entry['meta']
        greens = solver.get_greens_function(epicentral_distance_in_degree=meta['distance_deg'],
            source_depth_in_m=req.event.depth_km*1000., origin_time=origin, kind='velocity',
            return_obspy_stream=True, receiver_id=station)
        for phase, filename in entry.items():
            if phase == 'meta':
                continue
            tr = read(filename)[0]
            design = engine._forward_design_matrix(solver, greens, phase, tr, origin, meta['azimuth_deg'], (.05,.1), 'velocity', 'pyfocal')
            design, observed, delta = engine._resample_grid_fit_data(design, engine._trace_array(tr, np), tr.stats.delta, 1., np)
            shift = shifts.get((station, phase), 0.)
            raw_syn = design@coeff
            synthetic = engine._shift_fixed_support(raw_syn, int(round(shift/delta)), np)
            signal = float(observed@observed)
            residual = float((observed-synthetic)@(observed-synthetic))
            cc = float(observed@synthetic/(np.linalg.norm(observed)*np.linalg.norm(synthetic)))
            records.append(dict(station=station, phase=phase, distance_km=meta['distance_km'],
                azimuth_deg=meta['azimuth_deg'], snr=meta[phase]['snr'], shift_s=shift,
                time_s=float(tr.stats.starttime-origin)+np.arange(len(observed))*delta,
                observed=observed, synthetic=synthetic, unshifted_synthetic=raw_syn,
                weight=weights[(station,phase)], correlation=cc,
                variance_reduction=1-residual/signal,
                rms_amplitude_ratio=float(np.linalg.norm(synthetic)/np.linalg.norm(observed)),
                weighted_energy=weights[(station,phase)]**2*signal,
                weighted_residual=weights[(station,phase)]**2*residual))
    vr = 1-sum(r['weighted_residual'] for r in records)/sum(r['weighted_energy'] for r in records)
    np.testing.assert_allclose(vr, b['variance_reduction'], atol=1e-9)
    return records


def render_fits(records, req, result, output, name='waveform_fits'):
    stations = sorted({r['station'] for r in records}, key=lambda s: next(r['distance_km'] for r in records if r['station']==s))
    lookup = {(r['station'],r['phase']):r for r in records}
    fig, axes = plt.subplots(len(stations),2,figsize=(13,1.38*len(stations)+1.7),squeeze=False,layout='constrained')
    for i,station in enumerate(stations):
        meta = next(r for r in records if r['station']==station)
        for j,phase in enumerate(('Rayleigh_z','Love_t')):
            ax = axes[i,j]
            if i == 0:
                ax.set_title('Rayleigh · vertical Z' if j == 0 else 'Love · transverse T')
            if j == 0:
                ax.set_ylabel(f"{station}\n{meta['distance_km']:.0f} km / {meta['azimuth_deg']:.0f}°",fontsize=8)
            r = lookup.get((station,phase))
            if r is None:
                ax.text(.5,.5,'Did not pass phase SNR gate',transform=ax.transAxes,ha='center',va='center',color='.6',fontsize=9)
                ax.set(xticks=[],yticks=[])
                continue
            scale = max(np.max(np.abs(r['observed'])),np.max(np.abs(r['synthetic'])),1e-30)
            ax.plot(r['time_s'],r['observed']/scale,color='#263746',lw=1,label='Observed')
            ax.plot(r['time_s'],r['synthetic']/scale,color='#d26828',lw=1,label='Synthetic')
            ax.set(ylim=(-1.2,1.4),yticks=[],xlim=(r['time_s'][0],r['time_s'][-1]))
            ax.text(.99,.97,f"SNR {r['snr']:.2f} · CC {r['correlation']:.2f} · VR {100*r['variance_reduction']:.0f}% · lag {r['shift_s']:+.0f}s\nscale {scale*1e9:.1f} nm/s",transform=ax.transAxes,ha='right',va='top',fontsize=7)
            ax.grid(alpha=.15)
            if i == len(stations)-1:
                ax.set_xlabel('Seconds after origin')
    axes[0,0].legend(loc='lower right',fontsize=7,ncol=2)
    b = result['best_solution']
    fig.suptitle(f"Marine IGUANA · 10–20 s velocity · station-specific CRUST1.0 + water / PyFK\nAll {len(records)} passing phase windows · depth {req.event.depth_km:.2f} km · SDR {b['strike_deg']:g}/{b['dip_deg']:g}/{b['rake_deg']:g} · Mw {b['moment_magnitude']:.2f} · weighted VR {100*b['variance_reduction']:.1f}%",fontsize=12)
    fig.supxlabel('One amplitude divisor per observed/synthetic pair; no fitted station gains · positive lag delays synthetic · station-balanced joint objective',fontsize=9)
    fig.savefig(output/(name+'.png'),dpi=150);fig.savefig(output/(name+'.pdf'));plt.close(fig)


def tensor_angle(best, reference):
    engine = InversionEngine()
    c = engine._double_couple_coefficients(*[best[k] for k in ('strike_deg','dip_deg','rake_deg')])
    r = engine._double_couple_coefficients(*[reference[k] for k in ('strike_deg','dip_deg','rake_deg')])
    metric = np.array([1,1,1,2,2,2])
    return float(np.degrees(np.arccos(np.clip(np.sum(metric*c*r)/np.sqrt(np.sum(metric*c*c)*np.sum(metric*r*r)),-1,1))))


def render_summary(selection, cases, output):
    primary = cases['joint_5s']['best_solution']
    labels = [k for k in cases if not k.startswith('omit_')]
    fig,axes = plt.subplots(2,len(labels),figsize=(max(12,2.2*len(labels)),6.8),layout='constrained',squeeze=False)
    for j,label in enumerate(labels):
        result = cases[label];b=result['best_solution'];sdr=[b[k] for k in ('strike_deg','dip_deg','rake_deg')]
        ax=axes[0,j];ax.add_collection(beach(sdr,xy=(0,0),width=1.6,facecolor='#53829b',linewidth=.8));ax.set(xlim=(-1,1),ylim=(-1,1),aspect='equal');ax.axis('off')
        ax.set_title(f"{label}\n{sdr[0]:g}/{sdr[1]:g}/{sdr[2]:g}\nMw {b['moment_magnitude']:.2f} · VR {100*b['variance_reduction']:.1f}%",fontsize=9)
        ax=axes[1,j]
        shifts=result['surface_time_alignment']['best_solution_shifts']
        ax.hist([r['shift_s'] for r in shifts],bins=np.arange(-10.5,11,1),color='#8dabc0')
        ax.set(xlim=(-11,11),xlabel='Synthetic lag (s)',ylabel='Phase windows' if j==0 else '')
        ax.grid(alpha=.15)
    fig.suptitle('Mechanism sensitivity · diagnostic fits use the same SNR selection\n5° SDR grid · lag freedom and coarse Earth structure limit interpretation',fontsize=13)
    fig.savefig(output/'mechanism_sensitivity.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,7),layout='constrained')
    e=selection['event'];ax.scatter(e['longitude'],e['latitude'],s=180,marker='*',color='#c15b31',label='Local epicenter',zorder=5)
    used=set(selection['passing_station_union'])
    for r in selection['stations']:
        if r['station'] not in used:continue
        ax.plot([e['longitude'],r['longitude']],[e['latitude'],r['latitude']],color='#c0c7cd',lw=.6)
        z=r['station'] in selection['passing_stations']['Rayleigh'];t=r['station'] in selection['passing_stations']['Love']
        ax.scatter(r['longitude'],r['latitude'],marker='o' if z else '^',s=70,color='#236e94' if z else '#844b91',edgecolors='#844b91' if t else 'white',linewidths=2,zorder=4)
        ax.annotate(r['station'],(r['longitude'],r['latitude']),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Longitude (°)',ylabel='Latitude (°)',title='Passing stations and source-to-station paths\nBlue circle: Z; purple triangle: T only; purple rim: Z and T',aspect='equal');ax.grid(alpha=.2);ax.legend()
    fig.savefig(output/'station_paths.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--diagnostics',action='store_true')
    parser.add_argument('--jackknife',action='store_true')
    parser.add_argument('--step',type=float,default=5.)
    args=parser.parse_args()
    output=(args.output or args.base/'surface_wave_inversion').resolve();output.mkdir(parents=True,exist_ok=True)
    path=output/'selection/selection.json'
    if args.prepare or not path.exists():
        selection=prepare_phase_selection(args.base,output/'selection')
    else:selection=json.loads(path.read_text())
    index=stage(selection,output/'prepared')
    solver=make_solver(output,selection['stations'])
    depth=selection['event']['depth_km']
    specs=[('joint_5s',depth,5.,None,None)]
    if args.diagnostics:
        specs += [('joint_absolute',depth,0.,None,None),('joint_10s',depth,10.,None,None),
                  ('rayleigh_only',depth,5.,{'Rayleigh_z'},None),('love_only',depth,5.,{'Love_t'},None)]
        specs += [(f'depth_{d:g}km',d,5.,None,None) for d in (6.,10.,12.)]
    if args.jackknife:
        specs += [('omit_'+station,depth,5.,None,station) for station in index]
    cases={};primary=None
    for label,d,lag,phases,omit in specs:
        req,result,active=run_case(selection,index,solver,output,label,d,lag,args.step,phases,omit)
        cases[label]=result
        if label=='joint_5s':
            records=fitted_records(req,result,active,solver)
            public=[{k:v for k,v in r.items() if not isinstance(v,np.ndarray)} for r in records]
            write_json(output/'channel_fits.json',public)
            np.savez_compressed(output/'fitted_waveforms.npz',**{r['station']+'_'+r['phase']+'_'+key:r[key] for r in records for key in ('time_s','observed','synthetic','unshifted_synthetic')})
            render_fits(records,req,result,output)
            primary=result
    summary=dict(event=selection['event'],period_s=[10,20],selected=selection['passing_stations'],
        station_count=len(index),phase_window_count=sum(len(e)-1 for e in index.values()),
        primary_case='joint_5s',primary_solution=primary['best_solution'],
        auxiliary_plane=dict(zip(('strike_deg','dip_deg','rake_deg'),aux_plane(*[primary['best_solution'][k] for k in ('strike_deg','dip_deg','rake_deg')]))),
        cases={label:dict(best_solution=result['best_solution'],station_count=result['station_count'],
            waveform_count=result['waveform_count'],depth_km=result['source_depth_km'],
            tensor_angle_to_primary_deg=tensor_angle(result['best_solution'],primary['best_solution']),
            lags_at_limit=sum(abs(r['shift_s'])>=result['surface_time_alignment']['effective_max_shift_s']-.01 for r in result['surface_time_alignment']['best_solution_shifts'])) for label,result in cases.items()},
        assumptions=['Fixed local relocated origin/epicenter; primary source depth7.884478 km below sea level.',
            'Station-specific great-circle CRUST1.0 layer averages including water; layered path approximations, not a full3D solver.',
            'Receiver at modeled path-average seafloor, not local bathymetry; actual elevation retained in model metadata.',
            'Response-only calibrated m/s; no tilt/compliance subtraction; OBSIC horizontal orientations.',
            'Identical fourth-order zero-phase .05–.1Hz bandpass on observations and synthetics before phase trimming.',
            'All phase-window SNR passes retained; no correlation rejection or independently fitted station gains.',
            'One common station energy weight preserves relative Z/T amplitudes; one positive scalar moment fits all stations.',
            'SNR window velocities are provisional; SNR is not proof of phase identity.',
            'DC point source with impulsive STF; primary permits independent phase lags of at most5s; diagnostics test timing and depth.'],
        reproducibility=dict(command='.condaenv/bin/python scripts/run_marine_iguana_surface_inversion.py --diagnostics --jackknife',
            selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        forward_model_provenance=solver.provenance())
    write_json(output/'summary.json',summary)
    render_summary(selection,cases,output)
    print(json.dumps({k:summary[k] for k in ('station_count','phase_window_count','primary_solution','auxiliary_plane')},indent=2),flush=True)

if __name__=='__main__':main()
