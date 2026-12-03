#!/usr/bin/env python3
"""Rebuild candidate best-fit figures from saved projects, without reinversion."""
import json
from pathlib import Path

import instaseis
import numpy as np
from pyfocal.services.appraisal import WaveformAppraiser
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.project import load_project
from stage_illinois_candidates import DEFAULT_OUTPUT
import run_illinois_candidate_comparison as shared
import run_bellmont_mtuq_comparison as benchmark


def refresh(directory):
    result = json.loads((directory/"comparison.json").read_text())
    engine = InversionEngine()
    solver = shared.CachedSolver(instaseis.open_db(str(benchmark.DATABASE)), benchmark.DATABASE)
    pairs = []
    request = None
    for name in ("pyfocal", "mtuq"):
        project = load_project(directory/f"best_{name}/project.pyfocal.json")
        dataset = WaveformAppraiser(engine).build(project.event_root, inversion_dir=project.inversion_dir, forward_solver=solver)
        request = dataset.request if request is None else request
        fits = []
        energy = residual = 0.
        for record in dataset.records:
            design, observed, delta = engine._resample_grid_fit_data(record.synthetic[:, None], record.observed,
                                                                    record.delta_s, 2., np)
            synthetic = engine._shift_fixed_support(design[:, 0], int(round(record.initial_shift_s/delta)), np)
            sse = float((observed-synthetic) @ (observed-synthetic))
            signal = float(observed @ observed)
            energy += record.weight**2*signal; residual += record.weight**2*sse
            correlation = float(observed @ synthetic/(np.linalg.norm(observed)*np.linalg.norm(synthetic)))
            fits.append(dict(station=record.station, phase=record.phase, component=record.phase[-1].upper(),
                distance_deg=record.distance_deg, distance_km=record.distance_deg*111194.92664455873/1000.,
                azimuth_deg=record.azimuth_deg, observed=observed, synthetic=synthetic, weight=record.weight,
                correlation=correlation, shift_s=record.initial_shift_s, variance_reduction=1.-sse/signal))
        np.testing.assert_allclose(1.-residual/energy, result[name]["variance_reduction"], atol=1.e-9)
        pairs.append(fits)
    mode = f"{result['mode']} | Py depth {result['pyfocal_depth_km']} / MTUQ depth {result['mtuq_depth_km']} km"
    shared.plot_mode(directory, request, result["pyfocal"], result["mtuq"], pairs[0], pairs[1], mode)
    print("Refreshed", directory, flush=True)


if __name__ == "__main__":
    for directory in sorted((DEFAULT_OUTPUT/"depth_search").glob("*/*")):
        if (directory/"comparison.json").exists():
            refresh(directory)
