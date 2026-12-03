#!/usr/bin/env python3
"""Readable raw first-motion appraisal pages for the audited IL picks."""
import argparse
import json
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read

from stage_illinois_candidates import EVENTS
from stage_illinois_path_polarities import DEFAULT_OUTPUT


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(); root = args.output.resolve()
    for event_id, label in EVENTS:
        directory = root/'polarities'/event_id
        rows = sorted([row for row in json.loads((directory/'polarity_qc.json').read_text()) if row.get('accepted')],
                      key=lambda row: row['distance_km'])
        for page, offset in enumerate(range(0, len(rows), 20), 1):
            subset = rows[offset:offset+20]
            nrow = (len(subset)+3)//4
            figure, axes = plt.subplots(nrow, 4, figsize=(16., 2.4*nrow+1.2), squeeze=False, layout='constrained')
            for axis, row in zip(axes.flat, subset):
                trace = read(row['input_file']).select(channel=row['vertical_channel'])[0]
                pick = UTCDateTime(row['pick_time_utc'])
                noise = trace.slice(pick-.5, pick-.05).data
                work = trace.slice(pick-.5, pick+1.)
                y = np.asarray(work.data, float)-float(np.median(noise))
                y /= max(float(np.max(np.abs(y))), 1.e-30)
                x = work.times()+float(work.stats.starttime-pick)
                axis.plot(x, y, color='black', lw=.7)
                axis.axvline(0., color='C0', ls='--', lw=.8)
                axis.axhline(0., color='.7', lw=.5)
                axis.set(xlim=(-.5, 1.), ylim=(-1.15, 1.15), yticks=[-1, 0, 1], xlabel='Seconds from PhaseNet+ P pick')
                axis.grid(alpha=.15)
                axis.set_title(f"{row['station']} | {row['distance_km']:.0f} km | {row['polarity']} ({row['polarity_score']:+.3f})", fontsize=9)
                gain = '-' if row['gain_reversed'] else '+'
                axis.text(.99, .97, f"P {row['phase_probability']:.2f}; SNR {row['snr']:.1f}\n"
                    f"dip {row['vertical_dip_deg']:g}; gain {gain}; raw-to-up x{row['raw_to_positive_up_sign']:+d}",
                    transform=axis.transAxes, ha='right', va='top', fontsize=7)
            for axis in axes.flat[len(subset):]: axis.axis('off')
            figure.suptitle(label+f' | accepted raw P first motions | page {page}\n'
                'Positive-up staged counts; baseline removed and normalized for display only; no filter or response deconvolution', fontsize=12)
            figure.savefig(directory/f'raw_pick_qc_{page:02d}.png', dpi=150); plt.close(figure)
        print(label, len(rows), 'accepted onsets plotted', flush=True)


if __name__ == '__main__': main()
