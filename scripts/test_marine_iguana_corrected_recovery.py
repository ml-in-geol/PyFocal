#!/usr/bin/env python3
"""Known-source recovery through the corrected Marine IGUANA inversion.

This intentionally uses the same forward physics to generate and invert
noise-free signals. It tests waveform transport, UTC timing, component/MT
conventions, physical amplitude, weighting and lag bookkeeping. It does not
validate Earth structure, phase identity or the real earthquake mechanism.
The primary inversion artifacts are read only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from obspy import UTCDateTime, read

from marine_iguana_strict_forward import CorrectedEngine, make_solver
from run_marine_iguana_corrected import request_for, fitted_records
from run_marine_iguana_surface_inversion import write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARENT = ROOT / "downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s"
DEFAULT_STATIONS = ("G47", "G09", "G59", "G22")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy_cache(parent, output, stations, depth, options):
    cache = output / "greens_cache"
    cache.mkdir(parents=True, exist_ok=True)
    copied = []
    missing = []
    for station in stations:
        candidates = []
        for metadata in (parent / "greens_cache").glob(f"{station}_*.json"):
            record = json.loads(metadata.read_text())
            definition = record.get("definition", {})
            if (
                definition.get("receiver_id") == station
                and abs(definition.get("depth_bsl_km", -1) - depth) < 1e-9
                and definition.get("source_type") == "dc"
                and definition.get("options") == options
                and metadata.with_suffix(".npz").is_file()
            ):
                candidates.append(metadata)
        if len(candidates) != 1:
            missing.append(dict(station=station, matching_cache_count=len(candidates)))
            continue
        metadata = candidates[0]
        for suffix in (".npz", ".json", ".mseed"):
            source = metadata.with_suffix(suffix)
            if not source.exists():
                continue
            target = cache / source.name
            shutil.copy2(source, target)
            assert digest(source) == digest(target)
            copied.append(dict(source=str(source), copy=str(target), sha256=digest(target)))
    if missing:
        raise RuntimeError(f"Required primary-depth raw GF caches not ready: {missing}")
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stations", default=",".join(DEFAULT_STATIONS))
    args = parser.parse_args()
    parent = args.parent.resolve()
    output = (args.output or parent / "software_validation").resolve()
    if output == parent or parent in output.parents and output.relative_to(parent).parts[0] != "software_validation":
        raise ValueError("Outputs must be separate from primary inversion artifacts")
    output.mkdir(parents=True, exist_ok=True)
    stations = tuple(args.stations.split(","))
    selection = json.loads((parent / "selection.json").read_text())
    real_index = json.loads((parent / "prepared/window_index.json").read_text())
    active = {station: real_index[station] for station in stations}
    station_rows = [r for r in selection["stations"] if r["station"] in active]
    depth = selection["event"]["depth_km"]
    solver = make_solver(output, station_rows)
    copied = copy_cache(parent, output, stations, depth, solver.options)
    # A cache mismatch must fail rather than recompute expensive GFs.
    def prohibit_new_greens(*unused_args, **unused_kwargs):
        raise AssertionError("Software recovery test must reuse copied primary raw GFs")
    solver.pyfk.calculate_gf = prohibit_new_greens
    directory = output / "inversions/known_source"
    req = request_for(selection, directory, depth, 5., 5.)
    req.extra_options.update(
        selected_stations=",".join(stations),
        selected_windows=",".join(f"{s}:{p}" for s, e in active.items() for p in e if p != "meta"),
    )
    engine = CorrectedEngine(solver)
    origin = UTCDateTime(req.event.origin_time)
    started = time.monotonic()
    engine._prepare_forward_solver(solver, active, req, origin, "velocity", 0., 10.)
    assert len(solver.gf_audit) == len(stations)
    assert all(r["cache_hit"] for r in solver.gf_audit)
    truth_sdr = (20., 40., -60.)
    truth_moment = 1.e16
    truth_delay = 3.
    truth_unit = engine._double_couple_coefficients(*truth_sdr)
    truth_coeff = truth_unit * truth_moment
    synthetic_index = {}
    generated = []
    for station, entry in active.items():
        metadata = entry["meta"]
        gf = solver.get_greens_function(
            epicentral_distance_in_degree=metadata["distance_deg"],
            source_depth_in_m=depth * 1000.,
            origin_time=origin, kind="velocity", return_obspy_stream=True,
            receiver_id=station,
        )
        synthetic_entry = {"meta": metadata}
        for phase, filename in entry.items():
            if phase == "meta":
                continue
            template = read(filename)[0]
            at_source_time = template.copy()
            at_source_time.stats.starttime -= truth_delay
            design = engine._forward_design_matrix(
                solver, gf, phase, at_source_time, origin,
                metadata["azimuth_deg"], (.05, .1), "velocity", "pyfocal",
            )
            trace = template.copy()
            trace.data = np.asarray(design @ truth_coeff, dtype=np.float64)
            target = directory / "windows" / station / f"{phase}.sac"
            target.parent.mkdir(parents=True, exist_ok=True)
            trace.write(str(target), format="SAC")
            reread = read(str(target))[0]
            assert reread.stats.starttime == template.stats.starttime
            np.testing.assert_allclose(reread.data, trace.data, rtol=1e-7, atol=1e-17)
            synthetic_entry[phase] = str(target)
            generated.append(dict(
                station=station, phase=phase, template=str(filename),
                synthetic_file=str(target), synthetic_sha256=digest(target),
                template_sha256=digest(filename), start_utc=str(template.stats.starttime),
                end_utc=str(template.stats.endtime), samples=len(template),
                physical_peak_velocity_m_s=float(np.max(np.abs(trace.data))),
                delay_s=truth_delay,
            ))
        synthetic_index[station] = synthetic_entry
    write_json(directory / "window_index.json", synthetic_index)
    result = engine._run_instaseis_grid_search(
        req, directory, database=solver, window_index=synthetic_index,
    )
    write_json(directory / "grid_search.json", result)
    best = result["best_solution"]
    recovered_unit = engine._double_couple_coefficients(
        best["strike_deg"], best["dip_deg"], best["rake_deg"],
    )
    metric = np.array([1., 1., 1., 2., 2., 2.])
    signed_cosine = float(
        np.sum(metric * truth_unit * recovered_unit)
        / np.sqrt(np.sum(metric * truth_unit**2) * np.sum(metric * recovered_unit**2))
    )
    tensor_angle = float(np.degrees(np.arccos(np.clip(signed_cosine, -1., 1.))))
    moment_relative_error = abs(best["scalar_moment_nm"] / truth_moment - 1.)
    lags = result["surface_time_alignment"]["best_solution_shifts"]
    assert len(lags) == len(generated)
    assert all(abs(row["shift_s"] - truth_delay) < 1.e-10 for row in lags), lags
    assert not result["skipped_station_details"], result["skipped_station_details"]
    assert result["station_count"] == len(stations)
    assert result["waveform_count"] == len(generated)
    assert result["sample_count"] == sum(r["samples"] for r in generated)
    assert best["variance_reduction"] > 1. - 1.e-10, best
    assert signed_cosine > 1. - 1.e-12, (tensor_angle, best)
    assert moment_relative_error < 2.e-6, moment_relative_error
    # This reconstructs directly at t-lag instead of the search's halo slicing.
    fits = fitted_records(req, result, synthetic_index, solver)
    energy = sum(r["weighted_energy"] for r in fits)
    residual = sum(r["weighted_residual"] for r in fits)
    reconstructed_vr = 1. - residual / energy
    np.testing.assert_allclose(reconstructed_vr, best["variance_reduction"], atol=2.e-10)
    np.testing.assert_allclose(energy, len(stations), rtol=1.e-12, atol=1.e-12)
    assert all(r["correlation"] > 1. - 1.e-10 for r in fits)
    assert all(abs(r["rms_amplitude_ratio"] - 1.) < 2.e-6 for r in fits)
    summary = dict(
        status="passed",
        description="Noise-free known-source recovery through actual per-station strict spectral GFs, actual UTC windows, SAC export, weighting, and full-context lag search.",
        limitation="Inverse-crime software test using the same generation and inverse physics. This does not validate Earth structure, phase identity, noise robustness, confidence bounds or the real focal mechanism.",
        true_source=dict(strike_deg=truth_sdr[0], dip_deg=truth_sdr[1],
            rake_deg=truth_sdr[2], scalar_moment_nm=truth_moment,
            delay_s=truth_delay, depth_bsl_km=depth),
        recovered=best, station_count=len(stations), waveform_count=len(generated),
        stations=list(stations), source_windows=generated,
        checks=dict(
            signed_tensor_cosine=signed_cosine,
            signed_tensor_angle_deg=tensor_angle,
            moment_relative_error=moment_relative_error,
            all_lags_equal_true_delay=True,
            all_primary_greens_reused=True,
            reconstructed_weighted_variance_reduction=reconstructed_vr,
            absolute_reconstructed_vr_difference=abs(reconstructed_vr-best["variance_reduction"]),
            weighted_data_energy=energy,
            all_observed_synthetic_amplitude_ratios_close_to_one=True,
            all_actual_phase_windows_used=True,
            no_primary_artifacts_modified=True,
        ),
        lags=lags, per_window_fits=[
            {key: value for key, value in row.items() if not isinstance(value, np.ndarray)}
            for row in fits
        ],
        copied_greens=copied, solver_options=solver.options,
        input_selection_sha256=digest(parent / "selection.json"),
        script_sha256=digest(Path(__file__)),
        elapsed_s=time.monotonic()-started,
        command=f".condaenv/bin/python scripts/test_marine_iguana_corrected_recovery.py --parent {parent}",
    )
    write_json(output / "summary.json", summary)
    engine._write_config(req, directory)
    print(json.dumps({key: summary[key] for key in ("status", "true_source", "recovered", "checks", "elapsed_s")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
