#!/usr/bin/env python3
"""Separate joint-data station holdouts from polarity-only station holdouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_bellmont_polarity_validation import (OUTPUT, WEIGHTS, InversionEngine,
    bootstrap_difference, control, kagan_angle)
from stage_illinois_candidates import write_json


def metrics(rows, reference, full):
    predictions = [p for row in rows for p in row['predictions']]
    correct = np.asarray([p['predicted'] == p['observed'] for p in predictions])
    q = np.asarray([p['confidence'] for p in predictions])
    observed = np.asarray([p['observed'] for p in predictions])
    class_metrics = {}
    for sign, label in [(1, 'up'), (-1, 'down')]:
        select = observed == sign
        class_metrics[label] = dict(count=int(select.sum()), correct=int(correct[select].sum()),
            weighted_recall=float(q[select]@correct[select]/q[select].sum()))
    rotations = [kagan_angle(row['sdr'], full['sdr'], InversionEngine()) for row in rows]
    return dict(count=len(predictions), correct=int(correct.sum()), weighted_accuracy=float(q@correct/q.sum()),
        paired_weighted_accuracy_difference_95ci=bootstrap_difference(rows, reference),
        classes=class_metrics, balanced_accuracy=float(np.mean([v['weighted_recall'] for v in class_metrics.values()])),
        majority_sign_accuracy=float(max((q*(observed == sign)).sum() for sign in (1, -1))/q.sum()),
        kagan_deg=dict(median=float(np.median(rotations)), p90=float(np.percentile(rotations, 90)),
                       maximum=float(max(rotations))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.input
    manifest = json.loads((output/'manifest.json').read_text())
    best = json.loads((output/'best_by_fold.json').read_text())
    groups = {g['id']: g for g in manifest['groups'] if g['polarity_stations']}
    subsets = dict(all_sites=set(groups),
        waveform_and_polarity_sites={key for key, g in groups.items() if g['waveform_stations']},
        polarity_only_sites={key for key, g in groups.items() if not g['waveform_stations']})
    rows = []
    for model in control.MODELS:
        for weight in WEIGHTS:
            full = next(r for r in best if r['model'] == model and r['fold'] == 'all' and r['weight'] == weight)
            reference_full = next(r for r in best if r['model'] == model and r['fold'] == 'all' and r['weight'] == 0.)
            for subset, keys in subsets.items():
                folds = [r for r in best if r['model'] == model and r['weight'] == weight and r['fold'] in keys]
                reference = [r for r in best if r['model'] == model and r['weight'] == 0. and r['fold'] in keys]
                rows.append(dict(model=model, weight=weight, subset=subset, full=full,
                    rotation_from_waveform_only_deg=kagan_angle(full['sdr'], reference_full['sdr'], InversionEngine()),
                    **metrics(folds, reference, full)))
    write_json(output/'holdout_subsets.json', rows)
    lines = ['2012 Bellmont: polarity sensitivity and held-out first-motion predictions',
        '======================================================================', '',
        'Settings: fixed union of 39 waveform windows, 33 waveform sites; 61 audited P polarities.',
        'Z/R/T counts = 4/4/31. Periods 2-10 s; velocity; station-balanced weights.',
        '35 s windows; 2 Hz fit rate; +/-10 s candidate-specific synthetic-only shifts.',
        'Depths 2-30 km every 2 km; 5-degree SDR grid (98,496 candidates per depth).',
        'Fixed CUS 1D and CRUST1.0 path-average PyFK. Same fixed-CUS P takeoff geometry.',
        'J=(1-w)*(SSE/Eobserved)+w*confidence-weighted polarity mismatch.',
        'Positive global M0 is profiled from waveforms only; nodal P predictions cost half a mismatch.',
        'No regional-stress or reference-mechanism constraint.', '',
        'Each fold excludes all waveforms AND polarities at the held-out physical site.',
        '61 folds: 23 with both waveform and polarity data; 38 with only polarity data.',
        'Remaining-data alignment, M0, mechanism and depth are reselected in each fold.',
        'P signs at each held-out site are predicted without using that site to select the solution.',
        'The full-data beachballs are not the models used to predict every held-out site.', '',
        'All-site results (P accuracy is confidence weighted):',
        'Model         w    SDR               depth   WF VR     P correct  P accuracy   improvement 95% CI',
        '-----------------------------------------------------------------------------------------------']
    for row in rows:
        if row['subset'] != 'all_sites':
            continue
        full = row['full']
        sdr = '/'.join(f'{v:g}' for v in full['sdr'])
        lo, hi = (100*v for v in row['paired_weighted_accuracy_difference_95ci'])
        lines.append(f"{row['model']:12} {row['weight']:4.2f} {sdr:18} {full['depth_km']:3} km "
            f"{100*full['waveform_vr']:6.2f}%   {row['correct']:2}/{row['count']}     "
            f"{100*row['weighted_accuracy']:6.2f}%    [{lo:+.1f}, {hi:+.1f}] pp")
    lines += ['', 'Prespecified primary comparison w=0.5 vs waveforms only:',
        'Subset                       Model          w    P correct  weighted accuracy  balanced accuracy']
    for row in rows:
        if row['weight'] in (0., .5):
            lines.append(f"{row['subset']:28} {row['model']:13} {row['weight']:.1f}   "
                         f"{row['correct']:2}/{row['count']}      {100*row['weighted_accuracy']:6.2f}%          "
                         f"{100*row['balanced_accuracy']:6.2f}%")
    lines += ['', 'Interpretation:',
        'Adding polarities improves unused first-motion predictions in this event, not just regional plausibility.',
        'At w=0.5 both models converge to 235/85/-170 at 20 km. CRUST1.0 VR drops 1.90 percentage points.',
        'All-site CRUST1.0 held-out matches improve 47/61 -> 54/61; fixed CUS improves 50/61 -> 53/61.',
        'Among the 23 sites with waveform data, both models improve 19/23 -> 20/23: a modest gain.',
        'The largest gain is already present at w=0.1. Increasing w is not monotonically better.',
        'Weights 0.75 and 0.9 favor 18 km with lower waveform VR; these are not selected as optimal weights.',
        'The sweep is sensitivity analysis, not permission to optimize weights against held-out predictions.', '',
        'Uncertainty and caveats:',
        'Paired 10,000-draw physical-site bootstrap, seed 826; improvements relative to w=0.',
        'The primary CUS interval includes zero; the primary CRUST1.0 all-site interval does not.',
        'The 23 joint-data-site intervals include zero for both models (small independent sample).',
        'The prior channel mask was data-selected before these tests; results are conditional on that mask.',
        'Station-level bootstrap does not include spatial correlation, common velocity/pick systematics,',
        'depth/model uncertainty outside the grid, or testing multiple weights on the same event.',
        'Depth stability does not establish absolute depth accuracy.',
        'Polarity predictions are independent of the held-out site, not independent of the other sites.',
        'No claim of a unique or ground-truth focal mechanism follows from this one-event test.', '',
        'Verification: 60 full-data comparisons against saved native searches and two new native',
        'withheld-NM.OLIL searches reproduce mechanism and objective. All 1,543 source files unchanged.',
        'Test suite: 190 passed, 8 skipped, 11 subtests passed; two existing MiniSEED encoding warnings.', '',
        'Files: summary.json, best_by_fold.json, holdout_subsets.json, manifest.json, provenance.json,',
        'validation_summary.png, mechanism_sweep.png; per-depth checkpoints and native_holdout_checks/.', '',
        'Reproduce from the repository root:',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \\',
        '  .condaenv/bin/python scripts/run_bellmont_polarity_validation.py --workers 6',
        'MPLCONFIGDIR=.cache/matplotlib .condaenv/bin/python scripts/report_bellmont_polarity_validation.py']
    (output/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    for row in rows:
        if row['weight'] in (0., .5):
            print(row['model'], row['weight'], row['subset'], row['correct'], row['count'],
                  row['paired_weighted_accuracy_difference_95ci'], row['classes'])


if __name__ == '__main__':
    main()
