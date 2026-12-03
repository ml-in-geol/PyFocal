#!/usr/bin/env python3
"""Consolidate strict-band SNR comparison and legacy-filter leakage audit."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
p=root/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/band_comparison_10-30s'
m=json.loads((p/'spectral_check/manifest.json').read_text());s=m['summary']['cosine_inside'];rows=m['rows']
audit=json.loads((p/'filter_audit/audit.json').read_text())
bands=('10-20s','10-30s');phases=('Rayleigh','Love')
fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
for ax,phase in zip(axes[:2],phases):
    active=[r for r in rows if r['method']=='cosine_inside' and r['phase']==phase]
    lookup={(r['station'],r['band']):r for r in active}
    for station in sorted({r['station'] for r in active}):
        a,b=(lookup[(station,band)] for band in bands)
        color='#20846c' if a['keep'] and b['keep'] else '#c66a35' if a['keep'] else '#a2adb5'
        ax.scatter(a['snr'],b['snr'],s=24,color=color,marker='x' if a['review_status']=='rejected_by_user_late_energy' else 'o')
        if station in {'G31','G47','G28','G25','G52','G13','G10','G08','G06'}:
            ax.annotate(station,(a['snr'],b['snr']),xytext=(3,3),textcoords='offset points',fontsize=7)
    limits=(.5,20)
    ax.plot(limits,limits,color='.6',lw=.7);ax.axhline(3,color='#a34c4c',ls='--');ax.axvline(3,color='#a34c4c',ls='--')
    ax.set(xscale='log',yscale='log',xlim=limits,ylim=limits,xlabel='10–20s SNR',ylabel='10–30s SNR',title=phase+(' Z' if phase=='Rayleigh' else ' T'),aspect='equal');ax.grid(alpha=.2,which='both')
ax=axes[2];x=np.arange(3)
for offset,band,color in [(-.18,bands[0],'#28799a'),(.18,bands[1],'#c9723f')]:
    values=[s['Rayleigh'][band]['reviewed_keep_count'],s['Love'][band]['reviewed_keep_count'],s['station_union'][band]['review_policy_count']]
    rects=ax.bar(x+offset,values,width=.35,color=color,label=band)
    ax.bar_label(rects,padding=3)
ax.set(xticks=x,xticklabels=['Rayleigh Z','Love T','Unique\nstations'],ylabel='Retained SNR candidates',ylim=(0,42),title='Corrected band comparison');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
fig.suptitle('Extending to30s does not add retained stations\nStrict spectral filters with identical0.095–0.100Hz upper transition · SNR≥3 · same phase/noise windows',fontsize=13)
fig.supxlabel('The earlier four-pole filter leaked strong ~9s microseism noise and underestimated station availability; new candidates require phase review.',fontsize=9)
fig.savefig(p/'corrected_band_summary.png',dpi=160);fig.savefig(p/'corrected_band_summary.pdf');plt.close(fig)
lines=['# Marine IGUANA: corrected10–20s versus10–30s SNR comparison','',
    '**Extending to30s does not improve station availability. Correcting insufficient rejection above0.1Hz greatly improves the vertical screen in both bands.**','',
    '| Strict spectral band | Rayleigh Z candidates | Love T candidates | Unique stations |','|---|---:|---:|---:|']
for band in bands:
    lines.append(f"| {band} | {s['Rayleigh'][band]['reviewed_keep_count']} | {s['Love'][band]['reviewed_keep_count']} | {s['station_union'][band]['review_policy_count']} |")
lines+=['','These counts use the same RMS SNR≥3 criterion, pre-event noise interval−600:−120s, station-specific Rayleigh2–4km/s/Love2.5–4.5km/s windows, and20s padding. Published OBSIC orientation and response calibration are unchanged. No tilt/compliance subtraction or time shift is used. All49 stations were evaluated.','',
    '![Corrected SNR comparison](corrected_band_summary.png)','','## Why this differs from the previous screen','',
    'The original fourth-order forward/backward Butterworth filter has a finite high-frequency transition. Strong microseism noise around0.112Hz (about9s) leaked into nominal10–20s records. Across the previously passing verticals, roughly76% of filtered pre-event noise power was above0.1Hz (median finite-window Welch estimate). Widening this same Butterworth band also changes its high-frequency transition, admitting even more of that noise. Therefore the original7→2Z,8→4T comparison confounds the requested low-frequency extension with changed high-frequency leakage. It remains saved as a legacy-processing audit.','',
    'The corrected comparison uses real, nonnegative Fourier transfer functions with exact zero outside the advertised bands, fixed0.005Hz raised-cosine tapers inside each band, and the SAME0.095–0.100Hz upper transition. The lower transitions are0.050–0.055Hz and0.033333–0.038333Hz. Full±2400s data contexts are tapered only at their outer5% edges and zero-padded by at least4800 samples on either side before filtering. This isolates added longer-period energy without changing the upper-edge response.','',
    '[Measured noise spectra](filter_audit/noise_spectra_filter_audit.png) · [Filter transfer functions](spectral_check/filter_diagnostics.png) · [Numerical filter audit](filter_audit/audit.json)','','## Waveforms and station changes','',
    '![Matched-scale vertical sections](spectral_check/rayleigh_cosine_inside_band_comparison.png)','',
    '[Transverse comparison](spectral_check/love_cosine_inside_band_comparison.png) · [All per-station/filter scores](spectral_check/station_scores.csv) · [Complete manifest](spectral_check/manifest.json)','']
for phase in phases:
    a,b=(set(s[phase][band]['passing_stations']) for band in bands)
    change=s['band_change'][phase]
    lines.append(f"{phase}: median per-station SNR ratio10–30/10–20 is {change['median_individual_snr_ratio']:.3f} across49 records. Lost retained candidates: {', '.join(sorted(a-b)) or 'none'}. New retained candidates: {', '.join(sorted(b-a)) or 'none'}.")
    lines.append('')
g31={r['band']:r for r in rows if r['method']=='cosine_inside' and r['phase']=='Rayleigh' and r['station']=='G31'}
lines += [f"G31 vertical now passes in both bands: SNR {g31['10-20s']['snr']:.2f} and {g31['10-30s']['snr']:.2f}. This helps explain why its visible earthquake packet disagreed with the earlier RMS classification.",'',
    'G28 transverse narrowly crosses the numerical threshold at10–30s (SNR≈3.04), but remains held out under the earlier phase review: its much stronger packet is near+358s, outside the Love window, and its early-window SNR drops below3 using the first noise half. G39 remains below threshold. G28 already passes on Z, so this does not add a unique station.','',
    '[G28 fresh review](spectral_check/G28_transverse_fresh_review.png) · [G39 fresh review](spectral_check/G39_transverse_fresh_review.png)','','## Robustness and implications','',
    'The corrected Rayleigh record section shows coherent distance-dependent wave packets across many more stations. These are still phase-window SNR candidates, not independently confirmed mode identifications. Requiring SNR≥3 against BOTH pre-event noise halves retains32 versus30Z and10 versus6T; the comparative conclusion persists.','',
    'The earlier focal-mechanism trial used the smaller selection and the legacy filter. Its timing/station sensitivity should not be treated as a final assessment of this network’s resolving power. A new inversion must filter observations AND synthetic Green functions identically with the corrected transfer before using the expanded station set. No new inversion was run for this band comparison.','',
    'Reproduce from repository root:','','```bash','.condaenv/bin/python scripts/marine_iguana_compare_bands.py','.condaenv/bin/python scripts/marine_iguana_spectral_gate_check.py','.condaenv/bin/python scripts/marine_iguana_filter_audit.py','.condaenv/bin/python scripts/marine_iguana_band_report.py','```','',
    'The original selection, waveform fits, and inversion grids are preserved. The new strict-band manifests identify their exact filter and review policy. Differences between filter transfer functions and effective bandwidths are explicit; a common RMS threshold is a consistent screen, not an identical false-alarm probability.','',
    'Generated '+datetime.now(timezone.utc).isoformat()+'.']
(p/'report.md').write_text('\n'.join(lines)+'\n')
print('Saved corrected comparison report and summary figure:',p)
