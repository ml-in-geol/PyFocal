#!/usr/bin/env python3
"""Replot saved Bellmont best fits at 10 Hz without any inversion or realignment."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from pyfocal.services.appraisal import WaveformAppraiser
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.project import load_project
from run_bellmont_model_control import DEFAULT_OUTPUT, MASKS, MODELS, MODES, plot_fits, sha256, solver_for
from stage_illinois_candidates import write_json


DISPLAY_RATE_HZ = 10.


class DisplayOnlyEngine(InversionEngine):
    def _run_instaseis_grid_search(self, *args, **kwargs):
        raise RuntimeError('This plotting command must never run an inversion.')


def display_resample(values, delta_s, target_rate_hz=DISPLAY_RATE_HZ):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('A finite one-dimensional waveform with at least two samples is required.')
    if not math.isfinite(delta_s) or delta_s <= 0. or not math.isfinite(target_rate_hz) or target_rate_hz <= 0.:
        raise ValueError('Sampling intervals and rates must be finite and positive.')
    ratio = Fraction(target_rate_hz*delta_s).limit_denominator(10000)
    if not math.isclose(float(ratio), target_rate_hz*delta_s, rel_tol=1.e-6):
        raise ValueError('Sampling-rate ratio cannot be represented accurately.')
    # Linear padding avoids an artificial zero jump at the ends of the FIR resampler.
    resampled = resample_poly(values, ratio.numerator, ratio.denominator, padtype='line')
    count = (len(values)-1)*ratio.numerator//ratio.denominator+1
    return np.asarray(resampled[:count], dtype=float), np.arange(count)/target_rate_hz


def display_record(record, saved_metrics, engine):
    np.testing.assert_allclose(record.initial_shift_s, saved_metrics['shift_s'], atol=1.e-12)
    np.testing.assert_allclose(record.weight, saved_metrics['weight'], rtol=1.e-12)
    observed, times = display_resample(record.observed, record.delta_s)
    synthetic, synthetic_times = display_resample(record.synthetic, record.delta_s)
    np.testing.assert_array_equal(times, synthetic_times)
    samples = int(round(record.initial_shift_s*DISPLAY_RATE_HZ))
    if not math.isclose(samples/DISPLAY_RATE_HZ, record.initial_shift_s, abs_tol=1.e-9):
        raise ValueError('Saved shift is not exactly representable on the display grid.')
    synthetic = engine._shift_fixed_support(synthetic, samples, np)
    return dict(saved_metrics, observed=observed, synthetic=synthetic, time_s=times,
                display_sample_rate_hz=DISPLAY_RATE_HZ, source_sample_rate_hz=1./record.delta_s)


def build_fits(summary, engine):
    project = load_project(Path(summary['project']))
    appraiser = WaveformAppraiser(engine)
    config = json.loads((project.inversion_dir/'config.json').read_text())
    request = appraiser._request_from_config(config, project.event_root)
    dataset = appraiser.build(project.event_root, inversion_dir=project.inversion_dir, forward_solver=solver_for(request))
    saved = {(row['station'], row['phase']): row for row in json.loads((project.inversion_dir.parent/'channel_fits.json').read_text())}
    assert {(record.station, record.phase) for record in dataset.records} == saved.keys()
    fits, energy, residual = {}, 0., 0.
    for record in dataset.records:
        metrics = saved[record.station, record.phase]
        # Verify the saved fit on its original grid; this evaluates one fixed solution, not a search.
        design, original_observed, delta = engine._resample_grid_fit_data(
            record.synthetic[:, None], record.observed, record.delta_s, 2., np)
        original_synthetic = engine._shift_fixed_support(design[:, 0], int(round(record.initial_shift_s/delta)), np)
        signal = float(original_observed@original_observed)
        sse = float((original_observed-original_synthetic)@(original_observed-original_synthetic))
        norm = float(np.linalg.norm(original_observed)*np.linalg.norm(original_synthetic))
        cc = float(original_observed@original_synthetic/norm) if norm > 0. else 0.
        np.testing.assert_allclose(cc, metrics['correlation'], atol=1.e-9)
        np.testing.assert_allclose(1.-sse/signal, metrics['variance_reduction'], atol=1.e-9)
        energy += record.weight**2*signal
        residual += record.weight**2*sse
        fits[record.station, record.phase] = display_record(record, metrics, engine)
    np.testing.assert_allclose(1.-residual/energy, summary['best_solution']['variance_reduction'], atol=1.e-9)
    assert len(fits) == summary['channel_count']
    return fits


def protected_hashes(root, destination):
    return {str(path.relative_to(root)): sha256(path) for path in sorted(root.rglob('*'))
            if path.is_file() and not path.is_relative_to(destination)
            and path.suffix in {'.json', '.sac', '.png', '.txt'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    root = args.input.resolve()
    destination = root/'plots_10hz'
    before = protected_hashes(root, destination)
    summaries = json.loads((root/'summary.json').read_text())
    lookup = {(row['mask'], row['model'], row['mode']): row for row in summaries}
    engine = DisplayOnlyEngine()
    import matplotlib
    matplotlib.use('Agg')
    fits = {}
    for mask in MASKS:
        for model in MODELS:
            for mode in MODES:
                fits[mask, model, mode] = build_fits(lookup[mask, model, mode], engine)
                print(f'Rebuilt saved {mask}/{model}/{mode} at 10 Hz; no inversion or alignment search.', flush=True)
    for mask in MASKS:
        for mode in MODES:
            directory = destination/mask/mode
            directory.mkdir(parents=True, exist_ok=True)
            first, second = lookup[mask, 'cus_1d', mode], lookup[mask, 'crust1_paths', mode]
            title = (f'2012 Bellmont | {mask} | {mode} | 10 Hz display; saved 2 Hz inversion\n'
                     f"CUS {first['best_depth_km']} km / paths {second['best_depth_km']} km | "
                     f"saved VR {100*first['best_solution']['variance_reduction']:.2f}% / {100*second['best_solution']['variance_reduction']:.2f}%")
            plot_fits(directory, fits[mask, 'cus_1d', mode], fits[mask, 'crust1_paths', mode], title,
                      correlation_label='CC (2 Hz fit)')
    after = protected_hashes(root, destination)
    if before != after:
        raise RuntimeError('A protected input/result changed during plotting.')
    write_json(destination/'provenance.json', dict(display_rate_hz=DISPLAY_RATE_HZ, fit_rate_hz=2.,
        inversion_rerun=False, shifts_reoptimized=False, amplitudes_refitted=False,
        reported_metrics='Original saved 2 Hz fit statistics, independently reproduced from fixed saved solutions.',
        resampling='Polyphase FIR, linear endpoint padding, applied to pre-2-Hz appraisal arrays.',
        synthetic_information='Native PyFK GFs remain 4 Hz; interpolation does not add bandwidth.',
        native_observed_rates_hz=sorted({row['source_sample_rate_hz'] for group in fits.values() for row in group.values()}),
        sample_counts=sorted({len(row['observed']) for group in fits.values() for row in group.values()}),
        protected_hashes_unchanged=before, script_sha256=sha256(Path(__file__))))
    (destination/'README.txt').write_text(
        'Bellmont waveform overlays at 10 samples/s, rebuilt from pre-decimation waveform arrays.\n'
        'No inversion, amplitude fitting or time-shift optimization was run.\n'
        'CC and VR labels are the original saved 2 Hz inversion statistics, not recalculated 10 Hz metrics.\n'
        'The 4 Hz native PyFK Green functions have not gained bandwidth through display resampling.\n'
        'Original inputs, results, projects and 2 Hz figures were verified unchanged by SHA256.\n'
        'union/joint: main 39-channel waveform-plus-polarity comparison (5 pages).\n'
        'union/waveforms: main waveform-only comparison (5 pages).\n'
        'shared/joint and shared/waveforms: shared 19-channel controls (3 pages each).\n')
    print(f'Saved {len(list(destination.rglob("waveform_fits_*.png")))} plot pages: {destination}', flush=True)


if __name__ == '__main__':
    main()
