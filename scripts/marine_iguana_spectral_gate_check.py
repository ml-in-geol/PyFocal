"""Independent strict-spectral 10–20/10–30 s phase-window SNR comparison.

This audit preserves calibrated velocity, UTC sample grids, noise/phase windows,
and review exclusions. It changes only the filtering transfer function. Results
are candidates for phase review, not proof of Rayleigh or Love phase identity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, UTCDateTime, read
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
from scipy.signal import butter, sosfiltfilt, sosfreqz, hilbert
from scipy.signal.windows import tukey

BANDS = {'10-20s': (.05, .1), '10-30s': (1/30, .1)}
METHODS = ('cosine_external', 'cosine_inside', 'butter4', 'butter8')


def cosine_transfer(f, lo, hi, inside=False):
    a, b, c, d = (lo, lo+.005, hi-.005, hi) if inside else (lo*.8, lo, hi, hi*1.2)
    h = np.zeros_like(f)
    rising = (f > a) & (f < b)
    falling = (f > c) & (f < d)
    h[rising] = .5-.5*np.cos(np.pi*(f[rising]-a)/(b-a))
    h[(f >= b) & (f <= c)] = 1.
    h[falling] = .5+.5*np.cos(np.pi*(f[falling]-c)/(d-c))
    return h, [a,b,c,d]


def apply_filter(data, band, method):
    lo,hi = BANDS[band]
    if method.startswith('butter'):
        n = int(method[6:])
        return sosfiltfilt(butter(n,[lo,hi],btype='bandpass',fs=1.,output='sos'),data)
    tapered = data*tukey(len(data),alpha=.1)
    nfft = next_fast_len(len(data)+9600)
    offset=(nfft-len(data))//2
    padded=np.zeros(nfft);padded[offset:offset+len(data)]=tapered
    f=rfftfreq(nfft,1.)
    h,_ = cosine_transfer(f,lo,hi,inside=(method=='cosine_inside'))
    return irfft(rfft(padded)*h,nfft)[offset:offset+len(data)]


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion')
    args=parser.parse_args()
    base=args.base.resolve();out=base/'band_comparison_10-30s/spectral_check';out.mkdir(parents=True,exist_ok=True)
    selection=json.loads((base/'selection/selection.json').read_text())
    cache=Path(selection['unfiltered_context_file']); full=read(str(cache));origin=UTCDateTime(selection['event']['origin_utc'])
    records={};rows=[]
    for original in selection['rows']:
        tr=full.select(station=original['station'],channel='LH'+original['component'])[0]
        t=tr.times(reftime=origin)
        masks={
            'signal':(t>=original['signal_start_s'])&(t<=original['signal_end_s']),
            'noise':(t>=-600)&(t<=-120),
            'early':(t>=-600)&(t< -360),
            'late':(t>=-360)&(t<=-120)}
        for method in METHODS:
            for band in BANDS:
                y=apply_filter(tr.data,band,method)
                vals={k:rms(y[v]) for k,v in masks.items()}
                snr=vals['signal']/vals['noise']
                numeric=bool(snr>=3.)
                keep=bool(numeric and original['review_status']!='rejected_by_user_late_energy')
                row={k:original[k] for k in ('station','phase','component','distance_km','review_status','signal_start_s','signal_end_s','nominal_signal_start_s','nominal_signal_end_s')}
                row.update(method=method,band=band,snr=snr,passes_snr=numeric,keep=keep,
                    snr_early_noise=vals['signal']/vals['early'],snr_late_noise=vals['signal']/vals['late'],
                    noise_half_ratio=max(vals['early'],vals['late'])/min(vals['early'],vals['late']),
                    passes_both_noise_halves=bool(vals['signal']/max(vals['early'],vals['late'])>=3.),
                    noise_rms_m_s=vals['noise'],signal_rms_m_s=vals['signal'])
                rows.append(row)
                records[(original['station'],original['component'],method,band)]=(t,y)
    summaries={}
    for method in METHODS:
        summaries[method]={}
        for phase in ('Rayleigh','Love'):
            summaries[method][phase]={}
            for band in BANDS:
                rr=[r for r in rows if r['method']==method and r['phase']==phase and r['band']==band]
                summaries[method][phase][band]={
                    'numeric_pass_count':sum(r['passes_snr'] for r in rr),
                    'reviewed_keep_count':sum(r['keep'] for r in rr),
                    'passing_stations':[r['station'] for r in rr if r['keep']],
                    'passing_both_noise_halves':[r['station'] for r in rr if r['keep'] and r['passes_both_noise_halves']]}
        summaries[method]['station_union']={band:{
            'numeric_count':len({r['station'] for r in rows if r['method']==method and r['band']==band and r['passes_snr']}),
            'review_policy_count':len({r['station'] for r in rows if r['method']==method and r['band']==band and r['keep']})}
            for band in BANDS}
        summaries[method]['band_change']={}
        for phase in ('Rayleigh','Love'):
            a={r['station']:r for r in rows if r['method']==method and r['phase']==phase and r['band']=='10-20s'}
            b={r['station']:r for r in rows if r['method']==method and r['phase']==phase and r['band']=='10-30s'}
            ratios=np.array([b[s]['snr']/a[s]['snr'] for s in a])
            summaries[method]['band_change'][phase]=dict(median_individual_snr_ratio=float(np.median(ratios)),
                improved_station_count=int(np.sum(ratios>1)),
                median_snr_10_20s=float(np.median([r['snr'] for r in a.values()])),
                median_snr_10_30s=float(np.median([r['snr'] for r in b.values()])),
                newly_numeric_passing_stations=[s for s in a if b[s]['passes_snr'] and not a[s]['passes_snr']])
    old={(r['station'],r['phase']):r['snr_rms'] for r in selection['rows']}
    original_error=max(abs(r['snr']-old[(r['station'],r['phase'])]) for r in rows if r['method']=='butter4' and r['band']=='10-20s')
    assert original_error<1e-12, original_error
    print(json.dumps({m:{p:{b:v['reviewed_keep_count'] for b,v in summaries[m][p].items()}
        for p in ('Rayleigh','Love')} for m in METHODS},indent=2),flush=True)
    with (out/'station_scores.csv').open('w') as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    diagnostics={}
    f=np.linspace(0,.5,50001)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for ax,(band,(lo,hi)) in zip(axes,BANDS.items()):
        for method in METHODS:
            if method.startswith('butter'):
                _,h=sosfreqz(butter(int(method[6:]),[lo,hi],btype='bandpass',fs=1.,output='sos'),worN=f,fs=1.)
                h=abs(h)**2
                coords=None
            else:
                h,coords=cosine_transfer(f,lo,hi,inside=method=='cosine_inside')
            diagnostics[f'{method}_{band}']=dict(transfer_corners_hz=coords,equivalent_noise_bandwidth_hz=float(np.trapezoid(h*h,f)),
                energy_fraction_outside_advertised_passband=float(np.trapezoid(np.where((f<lo)|(f>hi),h*h,0.),f)/np.trapezoid(h*h,f)))
            ax.plot(f,h,label=method)
        ax.axvspan(lo,hi,color='.5',alpha=.1);ax.set(xlim=(.015,.16),ylim=(-.02,1.05),xlabel='Frequency (Hz)',ylabel='Zero-phase amplitude transfer',title=band);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Transfer functions used for independent SNR audit · Butterworth shown after forward/backward application')
    fig.savefig(out/'filter_diagnostics.png',dpi=160);plt.close(fig)
    manifest=dict(event=selection['event'],input_cache=str(cache),input_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        units='m/s',noise_subtraction='none',noise_window_s=[-600,-120],same_fixed_phase_windows_as_selection=True,padding_s=20.,
        threshold_rms=3.,review_exclusions=selection['user_review_rejected_love'],
        max_absolute_original_butter4_snr_difference=original_error,
        fft_settings=dict(context_taper='Tukey alpha=0.1: 5% of full context at either edge',
            zero_pad_min_samples_each_edge=4800,fft_length='scipy.fft.next_fast_len(npts+9600)',
            phase='zero phase; real nonnegative amplitude transfer',
            cosine_external='0 below 0.8*fmin; raised-cosine up to fmin; 1 through fmax; cosine down to 1.2*fmax; 0 above',
            cosine_inside='0 below fmin; cosine up to fmin+0.005 Hz; 1 through fmax-0.005 Hz; cosine down to fmax; 0 above'),
        diagnostics=diagnostics,summary=summaries,
        warning='RMS candidates require phase review; a high phase-window SNR alone does not establish phase identity. Earlier manual Love rejections are retained as policy exclusions, but a changed band warrants fresh review.',
        g39_transverse_review=make_station_review(rows,records,out,'G39'),
        g28_transverse_review=make_station_review(rows,records,out,'G28'),
        strict_filtered_exports=export_strict_bands(selection,full,rows,records,out),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    make_sections(rows,records,out)


def export_strict_bands(original,full,rows,records,out):
    """Export new datasets without changing the earlier trial inversion inputs."""
    exported={}
    original_rows={(r['station'],r['component']):r for r in original['rows']}
    for band,(lo,hi) in BANDS.items():
        directory=out/band;directory.mkdir(exist_ok=True)
        scored=[r for r in rows if r['method']=='cosine_inside' and r['band']==band]
        merged=[]
        for score in scored:
            row=dict(original_rows[(score['station'],score['component'])])
            row.update(score)
            row.update(snr_rms=score['snr'],snr_db=float(20*np.log10(score['snr'])),
                noise_rms_m_s=score['noise_rms_m_s'],signal_rms_m_s=score['signal_rms_m_s'],
                noise_first_half_rms_m_s=score['signal_rms_m_s']/score['snr_early_noise'],
                noise_second_half_rms_m_s=score['signal_rms_m_s']/score['snr_late_noise'],
                noise_half_rms_ratio=score['noise_half_ratio'],review_inherited_from_original_10_20s=True)
            merged.append(row)
        all_traces=Stream()
        for tr in full:
            component=tr.stats.channel[-1]
            if component not in ('Z','T'):
                continue
            filtered=tr.copy();filtered.data=records[(tr.stats.station,component,'cosine_inside',band)][1].astype(np.float64)
            all_traces+=filtered
        passing_ids={(r['station'],r['component']) for r in merged if r['keep']}
        passing=Stream([tr.copy() for tr in all_traces if (tr.stats.station,tr.stats.channel[-1]) in passing_ids])
        all_file=directory/'3H.ZT.velocity.filtered.full_context.mseed'
        passing_file=directory/'3H.ZT.velocity.filtered.passing.full_context.mseed'
        all_traces.write(str(all_file),format='MSEED',encoding='FLOAT64')
        passing.write(str(passing_file),format='MSEED',encoding='FLOAT64')
        selection=dict(original)
        selection.pop('max_absolute_prior_plot_difference_m_s',None)
        passing_stations={phase:[r['station'] for r in merged if r['phase']==phase and r['keep']] for phase in ('Rayleigh','Love')}
        distances={r['station']:r['distance_km'] for r in merged}
        selection.update(rows=merged,filter_hz=[lo,hi],band=band,bandpass_applied=True,
            filter='Zero-phase real FFT multiplier, raised-cosine transitions strictly inside advertised band.',
            filter_transfer_corners_hz=[lo,lo+.005,hi-.005,hi],
            filter_transition_width_hz=.005,
            context_taper='Tukey alpha 0.1: outer 5% at each end of full +/-2400 s context',
            minimum_fft_zero_padding_each_edge_samples=4800,
            filtered_components=['Z','T'],
            filtered_context_file=str(all_file),passing_filtered_context_file=str(passing_file),
            filtered_context_trace_count=len(all_traces),passing_filtered_context_trace_count=len(passing),
            passing_stations=passing_stations,counts={p:len(v) for p,v in passing_stations.items()},
            passing_station_union=sorted(set(sum(passing_stations.values(),[])),key=distances.get),
            new_unreviewed_love_candidates=[r['station'] for r in merged if r['phase']=='Love' and r['keep'] and r['review_status']=='unreviewed'],
            review_note='Original 10–20 s manual review flags are inherited as a conservative policy. A changed band warrants fresh phase review. These RMS passes are candidates, not confirmed phase identifications.',
            timing_note='Original fixed provisional timing brackets and +/-20 s padding retained in both bands to isolate filter effects; not re-fitted or enlarged.',
            inversion_note='No inversion performed with these exports. Match this exact filter on Green functions before a later inversion; exported MSEED is already filtered. The original response-only unfiltered cache remains available for controlled processing.',
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        outfile=directory/'selection.json';outfile.write_text(json.dumps(selection,indent=2))
        # Verify encoded sample values survive export with exact UTC start times.
        reread=read(str(all_file)); maxerr=0.
        for tr in all_traces:
            check=reread.select(id=tr.id)[0]
            assert check.stats.starttime==tr.stats.starttime
            maxerr=max(maxerr,float(np.max(abs(check.data-tr.data))))
        assert maxerr==0.,maxerr
        exported[band]=dict(selection_file=str(outfile),selection_sha256=hashlib.sha256(outfile.read_bytes()).hexdigest(),
            all_filtered_context_file=str(all_file),all_filtered_context_sha256=hashlib.sha256(all_file.read_bytes()).hexdigest(),
            passing_filtered_context_file=str(passing_file),passing_filtered_context_sha256=hashlib.sha256(passing_file.read_bytes()).hexdigest(),
            all_trace_count=len(all_traces),passing_trace_count=len(passing),max_float64_mseed_roundtrip_sample_difference_m_s=maxerr)
    return exported


def make_station_review(rows,records,out,station):
    """Show new-band energy without silently reclassifying the user's rejection."""
    details={}
    fig,axes=plt.subplots(2,2,figsize=(15,7),layout='constrained',sharey=True)
    for j,band in enumerate(BANDS):
        r=next(r for r in rows if r['station']==station and r['component']=='T' and r['method']=='cosine_inside' and r['band']==band)
        t,y=records[(station,'T','cosine_inside',band)]; env=abs(hilbert(y))
        regions={'nominal_window':(t>=r['nominal_signal_start_s'])&(t<=r['nominal_signal_end_s']),
            'padded_scoring_window':(t>=r['signal_start_s'])&(t<=r['signal_end_s']),
            'all_post_origin':(t>=0)&(t<=600)}
        d={k:r[k] for k in ('snr','noise_half_ratio','snr_early_noise','snr_late_noise','signal_start_s','signal_end_s','nominal_signal_start_s','nominal_signal_end_s')}
        for label,mask in regions.items():
            indices=np.flatnonzero(mask); p=indices[np.argmax(abs(y[mask]))]; e=indices[np.argmax(env[mask])]
            d[label]={'peak_time_s':float(t[p]),'peak_amplitude_m_s':float(abs(y[p])),
                'envelope_peak_time_s':float(t[e]),'envelope_peak_amplitude_m_s':float(env[e]),'rms_m_s':rms(y[mask])}
        d['status']=('Numeric SNR pass; requires fresh phase review after band change. Earlier rejection retained in policy count.'
            if r['passes_snr'] else 'Does not pass numeric SNR screen; earlier rejection retained in policy count.')
        details[band]=d
        for col,(lo,hi) in enumerate([(-600,-120),(-60,600)]):
            ax=axes[j,col]; m=(t>=lo)&(t<=hi)
            ax.plot(t[m],y[m]*1e9,color='#793e8d',lw=.9)
            ax.plot(t[m],env[m]*1e9,color='#cc8b33',lw=.65,label='Hilbert envelope')
            if col==1:
                ax.axvspan(r['signal_start_s'],r['signal_end_s'],color='#e3edf4',alpha=.65,label='Padded scoring window')
                ax.axvspan(r['nominal_signal_start_s'],r['nominal_signal_end_s'],color='#c7dcec',alpha=.7,label='Nominal Love bracket')
                ax.axvline(0,color='#ae4343',ls='--',lw=.8);ax.legend(fontsize=8)
            ax.grid(alpha=.2);ax.set(xlim=(lo,hi),xlabel='Seconds after origin',ylabel='Transverse velocity (nm/s)',
                title=f'{band} · '+('pre-event noise' if col==0 else f"event: SNR {r['snr']:.2f}"))
    fig.suptitle(f'{station} transverse · strict within-band filter · original Love timing windows\nSame physical amplitude scale, no shifts or noise subtraction · new band requires fresh phase review',fontsize=13)
    fig.savefig(out/f'{station}_transverse_fresh_review.png',dpi=160);plt.close(fig)
    return details


def make_sections(rows,records,out):
    for method in ('cosine_external','cosine_inside'):
        for phase,comp,color in [('Rayleigh','Z','#176891'),('Love','T','#793e8d')]:
            candidates=sorted({r['station'] for r in rows if r['method']==method and r['phase']==phase and r['keep']},
                key=lambda sta:next(r['distance_km'] for r in rows if r['station']==sta))
            fig,axes=plt.subplots(1,2,figsize=(15,max(6,len(candidates)*.31+2.6)),sharey=True,layout='constrained')
            for i,sta in enumerate(candidates):
                visible={band:records[(sta,comp,method,band)] for band in BANDS}
                peak=max(np.max(np.abs(y[(t>=-60)&(t<=600)])) for t,y in visible.values())
                for ax,band in zip(axes,BANDS):
                    rr=next(r for r in rows if r['station']==sta and r['component']==comp and r['method']==method and r['band']==band)
                    t,y=visible[band];mask=(t>=-60)&(t<=600)
                    ax.fill_betweenx([i-.46,i+.46],rr['signal_start_s'],rr['signal_end_s'],color='#dde7ec',alpha=.75)
                    ax.fill_betweenx([i-.46,i+.46],rr['nominal_signal_start_s'],rr['nominal_signal_end_s'],color='#c9dce6',alpha=.75)
                    ax.plot(t[mask],i+.43*y[mask]/peak,color='.7',lw=.55)
                    sig=(t>=rr['signal_start_s'])&(t<=rr['signal_end_s'])
                    ax.plot(t[sig],i+.43*y[sig]/peak,color=color,lw=.95)
                    ax.text(600,i+.12,f" {rr['snr']:.1f}"+(' ✓' if rr['keep'] else ''),fontsize=7,va='center')
            labels=[f"{sta}  {next(r['distance_km'] for r in rows if r['station']==sta):.0f} km" for sta in candidates]
            for ax,band in zip(axes,BANDS):
                n=sum(r['keep'] for r in rows if r['method']==method and r['phase']==phase and r['band']==band)
                ax.set(xlim=(-60,635),ylim=(-.7,len(candidates)-.3),title=f'{band}: {n}/49 pass RMS SNR ≥3',xlabel='Seconds after event origin')
                ax.set_yticks(range(len(candidates)),labels,fontsize=7.5);ax.axvline(0,color='#ae4343',ls='--',lw=.7);ax.grid(axis='x',alpha=.2)
            fig.suptitle(f'Marine IGUANA {phase} {comp} velocity · {method.replace("_"," ")}\nUnion of passing candidates · SNR labels at right · same amplitude multiplier per station in both panels',fontsize=13)
            fig.supxlabel('No time shifts or noise subtraction · gray: full record · colored: scoring window · shading: fixed provisional arrival brackets ±20 s\nCandidate phase identity has not been confirmed by this RMS screen.',fontsize=9)
            fig.savefig(out/f'{phase.lower()}_{method}_band_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
