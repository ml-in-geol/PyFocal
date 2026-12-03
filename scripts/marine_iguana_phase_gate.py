"""Prepare calibrated Marine IGUANA Z/R/T and screen assumed surface-wave windows.

The velocity bounds are provisional arrival brackets, not measured dispersion.
The cache contains response-only velocity, before the scoring bandpass, so the
inversion can apply its own single bandpass consistently to data and synthetics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, Trace, UTCDateTime, read, read_inventory
from obspy.signal.rotate import rotate_ne_rt
from scipy.signal import butter, sosfiltfilt

GOOD_T = {'G47', 'G26', 'G59', 'G21', 'G22', 'G58'}
BAD_T = {'G28', 'G39'}
PHASES = {'Rayleigh': {'component': 'Z', 'group_min': 2.0, 'group_max': 4.0, 'color': '#176891'},
          'Love': {'component': 'T', 'group_min': 2.5, 'group_max': 4.5, 'color': '#793e8d'}}


def _rms(data):
    return float(np.sqrt(np.mean(np.square(data))))


def _calibrate(trace, inventory):
    tr = trace.copy().detrend('linear')
    if tr.stats.sampling_rate != 1.0:
        raise ValueError(f'{tr.id}: expected native 1 Hz samples')
    tr.remove_response(inventory=inventory, output='VEL', pre_filt=(.002, .004, .4, .49),
                       water_level=None, zero_mean=True, taper=True, taper_fraction=.01)
    if not np.isfinite(tr.data).all():
        raise ValueError(f'{tr.id}: nonfinite response-corrected velocity')
    return tr


def _same_samples(regenerated, prior, station, component):
    if abs((prior.stats.starttime-regenerated.stats.starttime)
           - round(prior.stats.starttime-regenerated.stats.starttime)) > 1e-5:
        raise ValueError(f'{station} {component}: previous plot is on a different sample grid')
    offset = int(round(prior.stats.starttime-regenerated.stats.starttime))
    match = regenerated.data[offset:offset+len(prior)]
    error = float(np.max(np.abs(match-prior.data)))
    if not np.allclose(match, prior.data, rtol=1e-12, atol=1e-20):
        raise ValueError(f'{station} {component}: regeneration differs from previous section, {error}')
    return error


def prepare_phase_selection(base: Path, output: Path, snr_min=3., margin=20.) -> dict:
    """Write selection JSON and unfiltered calibrated Z/R/T context, return manifest."""
    if not np.isfinite(snr_min) or snr_min <= 1 or margin < 0:
        raise ValueError('SNR threshold must exceed one and padding must be nonnegative')
    base, output = Path(base).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    zp, hp = base/'all_vertical_10-20s', base/'all_transverse_10-20s'
    zmeta = json.loads((zp/'processing_600s.json').read_text())
    hmeta = json.loads((hp/'processing.json').read_text())
    event = dict(zmeta['event'])
    event['event_id'] = 'us7000m3wt'
    origin = UTCDateTime(event['origin_utc'])
    stations = {r['station']: dict(r) for r in zmeta['rows']}
    for row in hmeta['rows']:
        stations[row['station']].update({k: row[k] for k in (
            'back_azimuth_deg', 'orientation_h1_deg', 'orientation_error_deg')})
    input_files = [zp/'3H.LHZ.context.mseed', zp/'3H.LHZ.stationxml',
                   hp/'3H.LH12.context.mseed', hp/'3H.LH12.stationxml', hp/'processing.json']
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_files}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    cache = output/'3H.ZRT.velocity.unfiltered_context.mseed'
    provenance = output/'unfiltered_context_provenance.json'
    cached = (cache.exists() and provenance.exists()
              and json.loads(provenance.read_text()).get('input_fingerprint') == fingerprint)
    if cached:
        full = read(str(cache))
    else:
        zraw, hraw = read(str(input_files[0])), read(str(input_files[2]))
        zinv, hinv = read_inventory(str(input_files[1])), read_inventory(str(input_files[3]))
        if zraw.get_gaps() or hraw.get_gaps():
            raise ValueError('Raw context contains gaps or overlaps')
        full = Stream()
        for station, row in stations.items():
            zsel = zraw.select(station=station)
            if len(zsel) != 1:
                raise ValueError(f'{station}: expected one vertical trace')
            z = _calibrate(zsel[0], zinv)
            channel = zinv.select(network=z.stats.network, station=station,
                                  location=z.stats.location, channel=z.stats.channel, time=origin)[0][0][0]
            if abs(channel.dip+90.) > .5:
                raise ValueError(f'{station}: vertical upward sign unverified')
            full += z
            axes = {}
            for channel in ['LH1', 'LH2']:
                selection = hraw.select(station=station, channel=channel)
                if len(selection) != 1:
                    raise ValueError(f'{station}: expected one {channel} trace')
                axes[channel] = _calibrate(selection[0], hinv)
            start = UTCDateTime(np.ceil(max(tr.stats.starttime.timestamp for tr in axes.values())))
            end = min(tr.stats.endtime for tr in axes.values())
            npts = int(np.floor(end-start))+1
            for tr in axes.values():
                tr.interpolate(1., method='lanczos', starttime=start, npts=npts, a=20)
            theta = np.deg2rad(row['orientation_h1_deg'])
            h1, h2 = axes['LH1'].data, axes['LH2'].data
            north = h1*np.cos(theta)-h2*np.sin(theta)
            east = h1*np.sin(theta)+h2*np.cos(theta)
            radial, transverse = rotate_ne_rt(north, east, row['back_azimuth_deg'])
            header = dict(network='3H', station=station, location='', starttime=start, sampling_rate=1.)
            for component, data in [('R', radial), ('T', transverse)]:
                full += Trace(data.copy(), header=dict(header, channel='LH'+component))
        full.write(str(cache), format='MSEED', encoding='FLOAT64')
        provenance.write_text(json.dumps(dict(input_fingerprint=fingerprint, input_sha256=hashes,
            units='m/s', noise_subtraction='none', bandpass_applied=False,
            horizontal_orientation='OBSIC H1 clockwise from north, H2=H1+90 degrees; geographic N/E then ObsPy rotate_ne_rt(station-to-event backazimuth)',
            horizontal_alignment='Lanczos a=20 onto common integer UTC-second grid before rotation',
            response=dict(output='VEL', pre_filt_hz=[.002,.004,.4,.49], water_level=None,
                          zero_mean=True, taper_fraction=.01),
            vertical_grid='Original fractional-second UTC grid; no vertical resampling'), indent=2))
    print(f'Prepared {len(full)} response-only Z/R/T traces', flush=True)
    sos = butter(4, [.05, .1], btype='bandpass', fs=1., output='sos')
    filtered = full.copy()
    for tr in filtered:
        tr.data = sosfiltfilt(sos, tr.data)
    previous = {'Z': read(str(zp/'3H.vertical_velocity_10-20s_600s.mseed')),
                'T': read(str(hp/'3H.transverse_velocity_10-20s_600s.mseed'))}
    rows, records, errors = [], {}, {'Z': [], 'T': []}
    for station, m in sorted(stations.items(), key=lambda item: item[1]['distance_km']):
        for phase, config in PHASES.items():
            component = config['component']
            tr = filtered.select(station=station, channel='LH'+component)[0]
            times, data = tr.times(reftime=origin), tr.data
            nominal = [m['distance_km']/config['group_max'], m['distance_km']/config['group_min']]
            window = [max(0., nominal[0]-margin), min(600., nominal[1]+margin)]
            noise = (times >= -600.) & (times <= -120.)
            signal = (times >= window[0]) & (times <= window[1])
            if noise.sum() < 470 or signal.sum() < 30:
                raise ValueError(f'{station} {component}: insufficient scoring samples')
            noise_rms, signal_rms = _rms(data[noise]), _rms(data[signal])
            early = _rms(data[(times >= -600.) & (times < -360.)])
            late = _rms(data[(times >= -360.) & (times <= -120.)])
            if min(noise_rms, early, late) <= 0:
                raise ValueError(f'{station} {component}: nonpositive noise RMS')
            snr = signal_rms/noise_rms
            review = ('accepted_by_user_phase_review' if component == 'T' and station in GOOD_T
                      else 'rejected_by_user_late_energy' if component == 'T' and station in BAD_T
                      else 'unreviewed')
            keep = snr >= snr_min and not(component == 'T' and station in BAD_T)
            row = dict(station=station, phase=phase, component=component, trace_id=tr.id,
                latitude=m['latitude'], longitude=m['longitude'], elevation_m=m['elevation_m'],
                distance_km=m['distance_km'], azimuth_deg=m['azimuth_deg'],
                back_azimuth_deg=m['back_azimuth_deg'], orientation_h1_deg=m['orientation_h1_deg'],
                orientation_error_deg=m['orientation_error_deg'], keep=bool(keep),
                passes_snr=bool(snr >= snr_min), review_status=review,
                snr_rms=snr, snr_db=float(20*np.log10(snr)), threshold_rms=snr_min,
                noise_start_s=-600., noise_end_s=-120., signal_start_s=window[0], signal_end_s=window[1],
                nominal_signal_start_s=nominal[0], nominal_signal_end_s=nominal[1],
                group_min_km_s=config['group_min'], group_max_km_s=config['group_max'], padding_s=margin,
                noise_rms_m_s=noise_rms, signal_rms_m_s=signal_rms,
                noise_first_half_rms_m_s=early, noise_second_half_rms_m_s=late,
                noise_half_rms_ratio=max(early,late)/min(early,late), noise_samples=int(noise.sum()),
                signal_samples=int(signal.sum()))
            rows.append(row)
            prior = previous[component].select(station=station)[0]
            errors[component].append(_same_samples(tr, prior, station, component))
            show = (times >= -60.) & (times <= 600.)
            records[(station, component)] = dict(x=times[show], y=data[show]*1e9)
    passing = {phase: [r['station'] for r in rows if r['phase'] == phase and r['keep']] for phase in PHASES}
    manifest = dict(schema_version=1, event=event, units='m/s', unfiltered_context_file=str(cache),
        unfiltered_components=['Z', 'R', 'T'], context_seconds=[-2400,2400],
        filter_hz=[.05,.1], filter='fourth-order Butterworth zero-phase sosfiltfilt on full context',
        threshold_rms=snr_min, noise_window_seconds=[-600,-120],
        gate_definition='RMS in assumed phase window / RMS in pre-event noise, with no noise-power subtraction or peak search.',
        timing_note='Provisional group-velocity brackets, not measured regional dispersion or phase identification. Window padding is one longest period.',
        phase_settings=PHASES, padding_s=margin, noise_subtraction='none',
        response_output='VEL', input_sha256=hashes,
        orientation_source='https://obsic-metrics.whoi.edu/3H/csv',
        user_review_accepted_love=sorted(GOOD_T), user_review_rejected_love=sorted(BAD_T),
        passing_stations=passing,
        passing_station_union=sorted(set(sum(passing.values(),[])), key=lambda s: stations[s]['distance_km']),
        new_unreviewed_love_candidates=[s for s in passing['Love'] if s not in GOOD_T],
        counts={phase: len(passing[phase]) for phase in PHASES}, total_stations=len(stations),
        max_absolute_prior_plot_difference_m_s={c:max(vals) for c,vals in errors.items()},
        stations=sorted(stations.values(), key=lambda r:r['distance_km']), rows=rows)
    (output/'selection.json').write_text(json.dumps(manifest, indent=2))
    selected = Stream([tr.copy() for tr in filtered if any(
        r['station']==tr.stats.station and r['component']==tr.stats.channel[-1] and r['keep'] for r in rows)])
    selected.trim(origin-60,origin+600)
    selected.write(str(output/'3H.ZT.velocity.10-20s.passing.mseed'), format='MSEED', encoding='FLOAT64')
    _plot_records(rows, records, output, snr_min)
    _plot_scores(rows, output, snr_min)
    print(json.dumps({k: manifest[k] for k in ('counts','passing_stations','passing_station_union',
                                              'max_absolute_prior_plot_difference_m_s')}, indent=2), flush=True)
    return manifest


def _plot_records(rows, records, output, snr_min):
    for phases, name in [(['Rayleigh'], 'rayleigh_vertical_snr_gated'),
                         (list(PHASES), 'rayleigh_love_snr_gated')]:
        nmax = max(sum(r['phase']==p and r['keep'] for r in rows) for p in phases)
        fig, axes = plt.subplots(1,len(phases),figsize=(15 if len(phases)>1 else 12,max(6,nmax*.43+2.5)), squeeze=False, layout='constrained')
        for ax, phase in zip(axes[0], phases):
            selected = [r for r in rows if r['phase']==phase and r['keep']]
            for i,r in enumerate(selected):
                rec = records[(r['station'],r['component'])]
                y = i+.42*rec['y']/max(np.max(np.abs(rec['y'])),1e-20)
                ax.fill_betweenx([i-.46,i+.46],r['signal_start_s'],r['signal_end_s'],color='#e3edf4',alpha=.7)
                ax.fill_betweenx([i-.46,i+.46],r['nominal_signal_start_s'],r['nominal_signal_end_s'],color='#c7dcec',alpha=.7)
                ax.plot(rec['x'],y,color='#a7afb6',lw=.6)
                mask=(rec['x']>=r['signal_start_s'])&(rec['x']<=r['signal_end_s'])
                ax.plot(rec['x'][mask],y[mask],color=PHASES[phase]['color'],lw=1.2)
            labels=[f"{r['station']}  {r['distance_km']:.0f} km  SNR {r['snr_rms']:.1f}"+(' *' if r['phase']=='Love' and r['review_status']=='unreviewed' else '') for r in selected]
            ax.set_yticks(range(len(selected)),labels=labels,fontsize=9)
            ax.set_ylim(-.7,max(1,len(selected))-.3); ax.set_xlim(-60,600)
            ax.set_xticks(np.arange(-60,601,60)); ax.axvline(0,color='#ae4343',ls='--',lw=.8)
            ax.grid(axis='x',alpha=.2); ax.set_xlabel('Seconds after origin · 2024-03-02 07:07:08.596 UTC')
            ax.set_title(f"{phase} · {'vertical Z' if phase=='Rayleigh' else 'transverse T'} · {len(selected)}/49 pass\nAssumed {PHASES[phase]['group_min']:g}–{PHASES[phase]['group_max']:g} km/s ±20 s",fontsize=12)
        fig.suptitle(f'Marine IGUANA · 10–20 s velocity · phase-window RMS SNR ≥ {snr_min:g}',fontsize=15)
        fig.supxlabel('Individually normalized over −60 to +600 s · no time shifts or noise subtraction\nColored: scoring samples; shading: assumed arrival bracket and padding · * additional unreviewed Love candidate',fontsize=9)
        fig.savefig(output/(name+'.png'),dpi=160);fig.savefig(output/(name+'.pdf'));plt.close(fig)


def _plot_scores(rows,output,snr_min):
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,(phase,config) in zip(axes,PHASES.items()):
        phase_rows=[r for r in rows if r['phase']==phase]
        for r in phase_rows:
            ax.scatter(r['distance_km'],r['snr_rms'],s=26,color=config['color'] if r['keep'] else '#b8bec3')
            if r['keep'] or r['station'] in BAD_T:
                ax.annotate(r['station'],(r['distance_km'],r['snr_rms']),xytext=(3,3),textcoords='offset points',fontsize=8)
        ax.axhline(snr_min,color='#ae4343',ls='--',label=f'RMS SNR={snr_min:g}')
        ax.set_yscale('log');ax.set_xlabel('Epicentral distance (km)');ax.set_ylabel('RMS signal / pre-event noise')
        ax.set_title(phase+' phase-window scores');ax.grid(alpha=.15,which='both');ax.legend()
    fig.savefig(output/'phase_snr_scores.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]/'downloads/MarineIGUANA/us7000m3wt')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--snr-min',type=float,default=3.)
    parser.add_argument('--margin',type=float,default=20.)
    args=parser.parse_args()
    output=args.output or args.base/'surface_wave_inversion/selection'
    prepare_phase_selection(args.base,output,args.snr_min,args.margin)

if __name__=='__main__':
    main()
