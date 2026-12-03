#!/usr/bin/env python3
"""Audit actual out-of-band microseism leakage in Marine IGUANA SNR filters."""
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime, read
from scipy.signal import butter,sosfiltfilt,welch,sosfreqz
from marine_iguana_spectral_gate_check import apply_filter

root=Path(__file__).resolve().parents[1]
parent=root/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion'
out=parent/'band_comparison_10-30s/filter_audit';out.mkdir(parents=True,exist_ok=True)
selection=json.loads((parent/'selection/selection.json').read_text())
full=read(selection['unfiltered_context_file']);origin=UTCDateTime(selection['event']['origin_utc'])
bands={'10-20s':(.05,.1),'10-30s':(1/30,.1)}
rows=[];spectra={};counts={}
for original in selection['rows']:
    tr=full.select(station=original['station'],channel='LH'+original['component'])[0]
    t=tr.times(reftime=origin);noise=(t>=-600)&(t<=-120);event=(t>=original['signal_start_s'])&(t<=original['signal_end_s'])
    for band,(lo,hi) in bands.items():
        for order in (4,6,8):
            y=sosfiltfilt(butter(order,[lo,hi],btype='bandpass',fs=1,output='sos'),tr.data)
            f,p=welch(y[noise],fs=1,window='hann',nperseg=240,noverlap=120,nfft=4096,detrend='constant')
            total=float(np.sum(p));snr=float(np.sqrt(np.mean(y[event]**2)/np.mean(y[noise]**2)))
            keep=bool(snr>=3 and original['review_status']!='rejected_by_user_late_energy')
            rows.append(dict(station=original['station'],phase=original['phase'],original_keep=original['keep'],
                band=band,order=order,snr=snr,keep=keep,psd_peak_hz=float(f[np.argmax(p)]),
                target_noise_power_fraction=float(np.sum(p[(f>=lo)&(f<=hi)])/total),
                high_side_noise_power_fraction=float(np.sum(p[f>hi])/total),
                low_side_noise_power_fraction=float(np.sum(p[f<lo])/total)))
            if original['station']=='G47':spectra[(original['component'],band,f'butter{order}')]=(f,p)
        if original['station']=='G47':
            y=apply_filter(tr.data,band,'cosine_inside')
            spectra[(original['component'],band,'strict cosine')]=welch(y[noise],fs=1,window='hann',nperseg=240,noverlap=120,nfft=4096,detrend='constant')
for order in (4,6,8):
    counts[order]={b:{p:sum(r['keep'] for r in rows if r['order']==order and r['band']==b and r['phase']==p) for p in ('Rayleigh','Love')} for b in bands}
medians={}
for phase in ('Rayleigh','Love'):
    medians[phase]={}
    for band in bands:
        medians[phase][band]={}
        for order in (4,6,8):
            active=[r for r in rows if r['phase']==phase and r['band']==band and r['order']==order and r['original_keep']]
            medians[phase][band][order]={k:float(np.median([r[k] for r in active])) for k in ('target_noise_power_fraction','high_side_noise_power_fraction','low_side_noise_power_fraction','psd_peak_hz')}
with (out/'station_filter_scores.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
result=dict(method='Welch on actual filtered pre-event -600:-120s samples;240s Hann segments,120s overlap,4096 FFT,constant detrend. PSD fractions are finite-window estimates, not exact transfer-function support.',
    finding='Strong microseism near0.112Hz (~9s) leaks through the high-side transition of the original Butterworth bandpass. Widening its low-frequency edge also changes high-side rejection; the original band-only comparison is confounded by this leakage.',
    counts=counts,medians_over_original_passing_records=medians,rows=rows,
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(Path(selection['unfiltered_context_file']).read_bytes()).hexdigest())
(out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
for i,comp in enumerate(('Z','T')):
    for j,band in enumerate(bands):
        ax=axes[i,j]
        for method in ('butter4','butter8','strict cosine'):
            f,p=spectra[(comp,band,method)]
            ax.semilogy(f,p*1e18,label=method,lw=1.2)
        ax.axvspan(*bands[band],color='#c4dce6',alpha=.4,label='Advertised band')
        ax.axvline(.112,color='#b94d40',ls=':',lw=1.2,label='~9s microseism')
        ax.set(xlim=(.025,.16),xlabel='Frequency (Hz)',ylabel='Velocity noise PSD ((nm/s)²/Hz)',title=f'G47 {comp} · {band}')
        ax.grid(alpha=.18,which='both');ax.legend(fontsize=8)
fig.suptitle('Earlier filter admitted strong noise above the advertised0.1Hz cutoff\nActual pre-event samples · strict cosine filter has identical high-frequency edge in both bands',fontsize=13)
fig.savefig(out/'noise_spectra_filter_audit.png',dpi=160);fig.savefig(out/'noise_spectra_filter_audit.pdf');plt.close(fig)
print(json.dumps(dict(counts=counts,medians=medians),indent=2))
