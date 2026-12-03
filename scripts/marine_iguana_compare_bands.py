#!/usr/bin/env python3
"""Compare Marine IGUANA phase-window velocity SNR at10–20s and10–30s.

Primary comparison fixes phase/noise windows, order, calibration and review
policy. Padding30s is a separate sensitivity applied to BOTH frequency bands.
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
from obspy import UTCDateTime, read
from scipy.signal import butter, sosfiltfilt

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion'
BANDS={'10-20s':(.05,.1),'10-30s':(1/30,.1),'20-30s':(1/30,.05)}
COLORS={'10-20s':'#344e63','10-30s':'#cc6631'}

def rms(y):return float(np.sqrt(np.mean(np.square(y))))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=DEFAULT)
    args=parser.parse_args();parent=args.parent.resolve()
    output=parent/'band_comparison_10-30s';output.mkdir(parents=True,exist_ok=True)
    source=parent/'selection/selection.json';selection=json.loads(source.read_text())
    origin=UTCDateTime(selection['event']['origin_utc'])
    full=read(selection['unfiltered_context_file'])
    data={}
    for band,frequencies in BANDS.items():
        data[band]={}
        for tr in full:
            if tr.stats.channel[-1] not in 'ZT':continue
            sos=butter(4,frequencies,btype='bandpass',fs=tr.stats.sampling_rate,output='sos')
            data[band][(tr.stats.station,tr.stats.channel[-1])]=(tr.times(reftime=origin),sosfiltfilt(sos,np.asarray(tr.data,float)))
    rows=[];summaries={};mismatches=[]
    bad=set(selection['user_review_rejected_love'])
    for padding in (20.,30.):
        for old in selection['rows']:
            for band in BANDS:
                x,y=data[band][(old['station'],old['component'])]
                begin=max(0.,old['nominal_signal_start_s']-padding)
                end=min(600.,old['nominal_signal_end_s']+padding)
                noise=(x>=-600)&(x<=-120);signal=(x>=begin)&(x<=end)
                noise_rms,event_rms=rms(y[noise]),rms(y[signal])
                snr=event_rms/noise_rms
                review_excluded=old['phase']=='Love' and old['station'] in bad
                row=dict(station=old['station'],phase=old['phase'],component=old['component'],
                    distance_km=old['distance_km'],azimuth_deg=old['azimuth_deg'],band=band,
                    period_min_s=10. if band!='20-30s' else 20.,period_max_s=20. if band=='10-20s' else 30.,
                    padding_s=padding,signal_start_s=begin,signal_end_s=end,noise_start_s=-600.,noise_end_s=-120.,
                    noise_rms_m_s=noise_rms,event_window_rms_m_s=event_rms,snr_rms=snr,passes_snr=bool(snr>=3),
                    review_excluded=review_excluded,keep=bool(snr>=3 and not review_excluded),
                    noise_half_rms_ratio=max(rms(y[(x>=-600)&(x< -360)]),rms(y[(x>=-360)&(x<=-120)]))/min(rms(y[(x>=-600)&(x< -360)]),rms(y[(x>=-360)&(x<=-120)])))
                rows.append(row)
                if padding==20 and band=='10-20s':
                    np.testing.assert_allclose(snr,old['snr_rms'],rtol=1e-12,atol=1e-12)
                    assert row['keep']==old['keep']
                    mismatches.append(abs(snr-old['snr_rms']))
        for band in BANDS:
            passing={phase:[r['station'] for r in rows if r['padding_s']==padding and r['band']==band and r['phase']==phase and r['keep']] for phase in ('Rayleigh','Love')}
            summaries[f'{band}_padding{padding:g}s']=dict(band=band,padding_s=padding,passing=passing,
                counts={phase:len(stations) for phase,stations in passing.items()},
                station_union=sorted(set(sum(passing.values(),[]))),
                total_phase_windows=sum(map(len,passing.values())),
                numeric_pass_review_excluded=[r['station'] for r in rows if r['padding_s']==padding and r['band']==band and r['passes_snr'] and r['review_excluded']])
    comparisons=[];stats={}
    for phase in ('Rayleigh','Love'):
        oldrows=[r for r in rows if r['padding_s']==20 and r['phase']==phase and r['band']=='10-20s']
        lookup={(r['station'],r['band']):r for r in rows if r['padding_s']==20 and r['phase']==phase}
        for old in oldrows:
            new=lookup[(old['station'],'10-30s')]
            comparisons.append(dict(station=old['station'],phase=phase,component=old['component'],distance_km=old['distance_km'],
                snr_10_20=old['snr_rms'],snr_10_30=new['snr_rms'],noise_rms_ratio=new['noise_rms_m_s']/old['noise_rms_m_s'],
                event_rms_ratio=new['event_window_rms_m_s']/old['event_window_rms_m_s'],snr_ratio=new['snr_rms']/old['snr_rms'],
                keep_10_20=old['keep'],keep_10_30=new['keep'],review_excluded=old['review_excluded'],
                transition='retained' if old['keep'] and new['keep'] else 'lost' if old['keep'] else 'gained' if new['keep'] else 'neither'))
        phase_rows=[r for r in comparisons if r['phase']==phase]
        stats[phase]={}
        for subset,active in [('all49',phase_rows),('previously_passing',[r for r in phase_rows if r['keep_10_20']])]:
            stats[phase][subset]=dict(count=len(active),median_noise_rms_ratio=float(np.median([r['noise_rms_ratio'] for r in active])),
                median_event_rms_ratio=float(np.median([r['event_rms_ratio'] for r in active])),
                median_snr_ratio=float(np.median([r['snr_ratio'] for r in active])),
                improved_snr=sum(r['snr_10_30']>r['snr_10_20'] for r in active))
        stats[phase]['newly_passing']=[r['station'] for r in phase_rows if r['transition']=='gained']
        stats[phase]['lost']=[r['station'] for r in phase_rows if r['transition']=='lost']
    summary=dict(analysis_scope='Legacy four-pole Butterworth processing; see spectral_check/manifest.json for corrected strict-band comparison.', event=selection['event'],threshold_rms=3.,primary_padding_s=20.,
        bands_hz={k:list(v) for k,v in BANDS.items()},
        method='Response-only physical velocity, identical fourth-order zero-phase Butterworth filter on full +/-2400s; score RMS(event including noise)/RMS(-600:-120s). Primary uses unchanged phase brackets and padding20s. Padding30s is applied to both bands as a separate sensitivity.',
        phase_bounds_km_s={'Rayleigh':[2.,4.],'Love':[2.5,4.5]},
        review_policy='G28/G39 T review exclusion held fixed across bands for comparability; numeric passes are also reported so new-band evidence is visible.',
        no_new_station_passes=not any(stats[p]['newly_passing'] for p in stats),
        results=summaries,statistics=stats,comparison=comparisons,
        baseline_max_absolute_snr_difference=max(mismatches),
        caveats=['Bands have different effective degrees of freedom; same RMS threshold is a consistent screen, not equal false-alarm probability.',
                 'Provisional phase brackets do not prove phase identity or focal-inversion suitability.',
                 'Noise increase is measured empirically; these Z/T records alone do not identify tilt, compliance, or another noise mechanism.',
                 'Original10–20s selection and inversion are preserved. No10–30s inversion was run.'],
        input_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest(),selection['unfiltered_context_file']:hashlib.sha256(Path(selection['unfiltered_context_file']).read_bytes()).hexdigest()},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for filename,table in [('all_band_scores.csv',rows),('station_comparison.csv',comparisons)]:
        with (output/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    plot_scores(output,comparisons)
    plot_sections(output,data,selection,comparisons)
    lines=['# Legacy four-pole processing:10–20s versus10–30s SNR','',
        'These are legacy four-pole filter results; read report.md for the corrected strict-band comparison. The wider band reduces the number of passing phase windows. No new station passes with the original arrival/noise windows and SNR≥3.', '',
        '| Phase |10–20s passes |10–30s passes |10–30s passing stations |','|---|---:|---:|---|']
    for phase in ('Rayleigh','Love'):
        a=summaries['10-20s_padding20s'];b=summaries['10-30s_padding20s']
        lines.append(f"| {phase} | {a['counts'][phase]} | {b['counts'][phase]} | {', '.join(b['passing'][phase])} |")
    lines+=['',f"Unique stations: {len(summaries['10-20s_padding20s']['station_union'])} → {len(summaries['10-30s_padding20s']['station_union'])}.",'',
        'For previously passing records:','', '| Phase | Median noise RMS ratio | Median event-window RMS ratio | Median SNR ratio |','|---|---:|---:|---:|']
    for phase in ('Rayleigh','Love'):
        r=stats[phase]['previously_passing'];lines.append(f"| {phase} | {r['median_noise_rms_ratio']:.2f}× | {r['median_event_rms_ratio']:.2f}× | {r['median_snr_ratio']:.2f}× |")
    lines+=['','![SNR comparison](snr_comparison.png)','','[Matched-scale waveform comparison](paired_band_sections.png) · [All station scores](station_comparison.csv) · [Complete metadata and padding sensitivity](comparison.json)','',
        summary['method'],'',
        'At30s padding applied to BOTH bands,10–20s retains6Z/8T and10–30s retains0Z/3T. Window dilation dilutes finite wave packets; this is a separate sensitivity, not a change to the primary band-only comparison.','',
        'Added long-period pre-event noise outweighs the small increase in event-window RMS. This observation does not establish the physical noise mechanism. Broader windows, lower bandwidth, and RMS threshold crossings do not independently establish phase identity. G28/G39 review exclusions remain in force; their numeric scores are retained.','',
        'Reproduce: `.condaenv/bin/python scripts/marine_iguana_compare_bands.py`. Existing inversion outputs remain unchanged.']
    (output/'legacy_butterworth4_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(results=summaries,statistics=stats,baseline_difference=max(mismatches)),indent=2),flush=True)


def plot_scores(output,rows):
    fig,axes=plt.subplots(1,2,figsize=(13,6.2),layout='constrained')
    for ax,phase in zip(axes,('Rayleigh','Love')):
        active=[r for r in rows if r['phase']==phase]
        limits=(min(min(r['snr_10_20'],r['snr_10_30']) for r in active)*.8,max(max(r['snr_10_20'],r['snr_10_30']) for r in active)*1.35)
        ax.plot(limits,limits,color='.6',lw=1,label='Unchanged SNR')
        for r in active:
            color='#22866b' if r['transition']=='retained' else '#c46632' if r['transition']=='lost' else '#8e99a1'
            ax.scatter(r['snr_10_20'],r['snr_10_30'],s=35,c=color,marker='x' if r['review_excluded'] else 'o')
            if r['keep_10_20'] or r['keep_10_30'] or r['station']=='G31':
                ax.annotate(r['station'],(r['snr_10_20'],r['snr_10_30']),xytext=(3,3),textcoords='offset points',fontsize=8)
        ax.axhline(3,color='#a24444',ls='--');ax.axvline(3,color='#a24444',ls='--')
        ax.set(xscale='log',yscale='log',xlim=limits,ylim=limits,xlabel='10–20s RMS SNR',ylabel='10–30s RMS SNR',title=phase+(' · vertical Z' if phase=='Rayleigh' else ' · transverse T'),aspect='equal')
        ax.grid(alpha=.2,which='both');ax.legend(loc='upper left',fontsize=8)
    fig.suptitle('Marine IGUANA · wider period band adds noise and loses passing traces\nSame phase windows, noise window, filter order and SNR≥3 threshold',fontsize=13)
    fig.supxlabel('Green: passes both · orange: loses pass at10–30s · gray: passes neither · × prior manual exclusion',fontsize=9)
    fig.savefig(output/'snr_comparison.png',dpi=160);fig.savefig(output/'snr_comparison.pdf');plt.close(fig)


def plot_sections(output,data,selection,comparison):
    fig,axes=plt.subplots(2,2,figsize=(15,11),layout='constrained')
    oldrows={(r['station'],r['phase']):r for r in selection['rows']}
    for i,phase in enumerate(('Rayleigh','Love')):
        active=[r for r in comparison if r['phase']==phase and (r['keep_10_20'] or r['keep_10_30'])]
        for j,band in enumerate(('10-20s','10-30s')):
            ax=axes[i,j]
            for k,r in enumerate(active):
                original=oldrows[(r['station'],phase)]
                shared_peak=max(np.max(np.abs(data[b][(r['station'],r['component'])][1][(data[b][(r['station'],r['component'])][0]>=-60)&(data[b][(r['station'],r['component'])][0]<=600)])) for b in ('10-20s','10-30s'))
                x,y=data[band][(r['station'],r['component'])];show=(x>=-60)&(x<=300)
                ax.plot(x[show],k+.42*y[show]/shared_peak,color='#aab2b9',lw=.7)
                signal=(x>=original['signal_start_s'])&(x<=original['signal_end_s'])
                ax.fill_betweenx([k-.46,k+.46],original['signal_start_s'],original['signal_end_s'],color='#e0eaf1',alpha=.65)
                ax.plot(x[signal],k+.42*y[signal]/shared_peak,color=COLORS[band],lw=1.1)
            ax.set_yticks(range(len(active)),[f"{r['station']} SNR {r['snr_10_20'] if j==0 else r['snr_10_30']:.2f}" for r in active],fontsize=8)
            ax.set(xlim=(-60,300),ylim=(-.7,len(active)-.3),xlabel='Seconds after origin',title=f'{phase} · {band}')
            ax.axvline(0,color='#a24444',ls='--',lw=.8);ax.grid(axis='x',alpha=.2)
    fig.suptitle('Marine IGUANA · paired velocity sections for originally passing records\nEach station has the SAME amplitude multiplier in both period bands',fontsize=14)
    fig.supxlabel('Scoring windows unchanged (colored/shaded) · no time shifts or noise subtraction · common per-station normalization over −60:+600s',fontsize=9)
    fig.savefig(output/'paired_band_sections.png',dpi=150);fig.savefig(output/'paired_band_sections.pdf');plt.close(fig)

if __name__=='__main__':main()
