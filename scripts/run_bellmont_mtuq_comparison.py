#!/usr/bin/env python3
"""Compare PyFocal and native MTUQ DC searches on identical Bellmont inputs.

Run with the isolated MTUQ environment; no MTUQ dependency is added to PyFocal.
The independent MTUQ AxiSEM recombination is checked against PyFocal before
searching. Scalar moment is profiled analytically, then MTUQ's native grid_search
and WaveformMisfit evaluate every profiled source, not a replacement misfit.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.inversion import InversionEngine


ROOT = Path(__file__).resolve().parents[1]
EVENT_ROOT = ROOT / "pyfocal_runs/events/20121120T232822_nm609594"
COMPONENTS = ("Z", "R", "T")
PHASES = ("Regional_z", "Regional_r", "Regional_t")
USE_ORDER = [2, 0, 1, 4, 5, 3]
MOMENT_REFERENCE = 1.0e14


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def make_request(output, database, step):
    from obspy import read

    event_dict = json.loads((EVENT_ROOT / "metadata/event.json").read_text())
    event_dict["origin_time"] = datetime.fromisoformat(event_dict["origin_time"])
    event = SeismicEvent(**event_dict)
    options = {
        "forward_solver": "instaseis",
        "instaseis_db_path": str(database),
        "inversion_output_dir": str(output),
        "waveform_units": "VEL",
        "windowing_mode": "regional_full_waveform",
        "regional_period_range_s": "2-10",
        "regional_rayleigh_reference_velocity_km_s": "3.3",
        "regional_love_reference_velocity_km_s": "3.6",
        "regional_pre_window_s": "15",
        "regional_post_window_s": "20",
        "regional_processing_style": "slu_cps",
        "regional_include_p": "false",
        "use_p": "false",
        "use_s": "false",
        "use_rayleigh": "true",
        "use_love": "true",
        "minimum_window_coverage_fraction": "0.99",
        "minimum_window_snr": "0",
        "minimum_inversion_distance_deg": "0",
        "maximum_inversion_distance_deg": "1",
        "trace_weight_mode": "station_balanced",
        "surface_time_alignment": "waveform_xcorr",
        "surface_max_time_shift_s": "10",
        "grid_fit_sample_rate_hz": "2",
        "grid_strike_step_deg": str(step),
        "grid_dip_step_deg": str(step),
        "grid_rake_step_deg": str(step),
        "grid_top_n": "100",
    }
    engine = InversionEngine()
    stations = set()
    for path in (EVENT_ROOT / "waveforms/processed").glob("*.sac"):
        trace = read(str(path), headonly=True)[0]
        if trace.stats.channel in {"BHZ", "HHZ"} and 0 <= trace.stats.sac.gcarc <= 1:
            stations.add(engine._station_key(trace))
    if not stations:
        raise RuntimeError("No local broadband stations found")
    options["selected_stations"] = ",".join(sorted(stations))
    return InversionRequest(event, EVENT_ROOT, "grid_search", extra_options=options)


def grid_points(engine, step):
    return np.asarray([
        (strike, dip, rake)
        for strike in engine._grid_values(0, 360, step, endpoint=False)
        for dip in engine._grid_values(0, 90, step, endpoint=True)
        for rake in engine._grid_values(-180, 180, step, endpoint=False)
    ])


def profile_moments(coefficients, projections, normals, energies, *, batch=2048):
    """Profile positive M0 with MTUQ's raw-CC, independent-component shifts.

    Arrays are (station, component, MT-element, lag), and
    (station, component, lag, MT-element, MT-element). Basis columns have
    already been scaled by MOMENT_REFERENCE for numerical conditioning.
    """
    moments = np.zeros(len(coefficients))
    sse = np.zeros(len(coefficients))
    for start in range(0, len(coefficients), batch):
        c = coefficients[start:start + batch]
        numerator = np.zeros(len(c))
        denominator = np.zeros(len(c))
        for station in range(len(projections)):
            for component in range(projections.shape[1]):
                p = c @ projections[station, component]
                lag = p.argmax(axis=1)
                numerator += p[np.arange(len(c)), lag]
                selected = normals[station, component, lag]
                denominator += np.einsum("bi,bij,bj->b", c, selected, c)
        amplitude = np.divide(numerator, denominator,
                              out=np.zeros(len(c)), where=denominator > 0)
        amplitude = np.maximum(amplitude, 0)
        moments[start:start + len(c)] = amplitude * MOMENT_REFERENCE
        sse[start:start + len(c)] = (
            energies.sum() - 2 * amplitude * numerator + amplitude**2 * denominator
        )
    return moments, sse


def kagan_angle(first, second, engine):
    def frame(sdr):
        tt, pp, rr, tp, rt, rp = engine._double_couple_coefficients(*sdr)
        _, vectors = np.linalg.eigh([[rr, rt, rp], [rt, tt, tp], [rp, tp, pp]])
        rotation = vectors[:, [2, 1, 0]]
        if np.linalg.det(rotation) < 0:
            rotation[:, 1] *= -1
        return rotation
    diagonal = np.diag(frame(first).T @ frame(second))
    signs = np.asarray([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)])
    return float(np.degrees(np.arccos(np.clip((signs @ diagonal - 1) / 2, -1, 1))).min())


def prepare_shared_inputs(req, py_dir, database, engine, result):
    import instaseis
    from obspy import Stream, Trace, UTCDateTime, read
    from mtuq import Dataset, GreensTensorList, Origin, Station
    from mtuq.greens_tensor.AxiSEM import GreensTensor

    index = json.loads((py_dir / "window_index.json").read_text())
    used = {(item["station"], item["window"])
            for item in result["grid_search"]["used_windows"]}
    db = instaseis.open_db(str(database))
    origin_time = UTCDateTime(req.event.origin_time)
    origin = Origin(time=origin_time, latitude=req.event.latitude,
                    longitude=req.event.longitude, depth_in_m=req.event.depth_km * 1000)
    data, tensors = Dataset(), GreensTensorList()
    records, manifest, errors = [], [], []
    for station_key, entry in sorted(index.items()):
        if not all((station_key, phase) in used for phase in PHASES):
            raise RuntimeError(f"Incomplete ZRT station: {station_key}; refusing unequal inputs")
        meta = entry["meta"]
        net, code, location = station_key.split(".")
        location = "" if location == "--" else location
        station = Station(id=f"{net}.{code}.{location}", network=net, station=code,
                          location=location, latitude=meta["station_latitude_deg"],
                          longitude=meta["station_longitude_deg"], delta=0.5,
                          starttime=origin_time, npts=71)
        gf = db.get_greens_function(
            epicentral_distance_in_degree=meta["distance_deg"],
            source_depth_in_m=req.event.depth_km * 1000, origin_time=origin_time,
            kind="velocity", return_obspy_stream=True)
        observations, py_designs, window_traces = [], [], []
        for phase in PHASES:
            tr = read(str(engine._window_path(py_dir, station_key, phase, entry[phase])))[0]
            design = engine._minson_design_matrix(
                gf, phase, tr, origin_time, meta["azimuth_deg"], (0.1, 0.5),
                processing_style="slu_cps")
            design, observed, delta = engine._resample_grid_fit_data(
                design, engine._trace_array(tr, np), tr.stats.delta, 2, np)
            if delta != 0.5 or len(observed) != 71:
                raise RuntimeError(f"Unexpected common grid: {station_key} {phase}")
            observations.append(observed)
            py_designs.append(design)
            window_traces.append(tr)
        weight = 1 / np.sqrt(sum(np.dot(obs, obs) for obs in observations))
        stream, processed_gf = Stream(), Stream()
        for channel in gf:
            component = COMPONENTS.index(channel.stats.channel[0])
            tr = window_traces[component]
            processed = tr.copy()
            times = float(tr.stats.starttime - origin_time) + tr.times()
            gf_times = float(channel.stats.starttime - origin_time) + channel.times()
            processed.data = np.interp(times, gf_times, channel.data, left=0, right=0)
            engine._apply_slu_cps_filter(processed, (0.1, 0.5))
            common_time = np.arange(71) * 0.5
            samples = np.interp(common_time, processed.times(), processed.data)
            # Zero padding reproduces PyFocal's fixed support, rather than
            # letting MTUQ import extra signal from outside the selected window.
            processed_gf.append(Trace(
                np.pad(samples * weight, (20, 20)),
                dict(network=net, station=code, location=location,
                     channel=channel.stats.channel, delta=0.5,
                     starttime=origin_time - 10,
                     npts_padding_left=20, npts_padding_right=20)))
        tensor = GreensTensor(processed_gf, station=station, origin=origin, tags=[])
        # Share the same SAC-derived, rounded azimuth rather than introduce a
        # small geodetic precision difference into the recombination test.
        tensor.azimuth = float(meta["azimuth_deg"])
        tensor.tags = ["type:greens", "type:velocity", "units:m/s", "model:cus1d"]
        tensor._set_components(list(COMPONENTS))
        for component, (phase, observed, design, tr) in enumerate(
                zip(PHASES, observations, py_designs, window_traces)):
            independent = tensor._array[component, :, 20:-20].T[:, [1, 2, 0, 5, 3, 4]]
            difference = np.linalg.norm(independent - design * weight)
            relative = float(difference / max(np.linalg.norm(design * weight), 1e-100))
            errors.append(relative)
            if relative > 1e-10:
                raise RuntimeError(f"Independent forward mismatch: {station_key} {phase}: {relative}")
            header = dict(network=net, station=code, location=location,
                          channel=COMPONENTS[component], delta=0.5, starttime=origin_time)
            trace = Trace(observed * weight, header)
            trace.weight = 1.0  # Arrays already contain the same station weight.
            stream.append(trace)
            record = dict(station=station_key, phase=phase, component=COMPONENTS[component],
                          distance_deg=meta["distance_deg"], distance_km=meta["distance_km"],
                          azimuth_deg=meta["azimuth_deg"], weight=weight,
                          delta_s=0.5, observed=observed, design=design,
                          window_start_utc=str(tr.stats.starttime),
                          window_start_rel_s=float(tr.stats.starttime - origin_time))
            records.append(record)
            manifest.append({key: value for key, value in record.items()
                             if key not in {"observed", "design"}} | {
                                 "npts": 71, "window_duration_s": 35,
                                 "data_sha256": hashlib.sha256(observed.tobytes()).hexdigest(),
                                 "objective_weight": weight**2})
        stream.station, stream.origin = station, origin
        data.append(stream)
        tensors.append(tensor)
        print(f"Shared inputs: {station_key}", flush=True)
    return data, tensors, origin, records, manifest, max(errors), db.info


def native_mtuq_search(data, tensors, origin, points, output, engine, *, polarity_misfit=None, polarity_weight=.5):
    from mtuq import MomentTensor, UnstructuredGrid, WaveformMisfit
    from mtuq.grid_search import grid_search
    from mtuq.misfit.waveform import level2
    from mtuq.util.math import to_mij

    # Guard against the upstream level2 synthetic-energy support bug. The
    # isolated checkout carries a saved two-line patch matching level0/level1.
    toy = np.arange(111, dtype=float)
    actual = level2._autocorr_2(toy[None, None, None, :], [20, 20])[0, 0, :, 0, 0]
    expected_support = np.asarray([np.dot(toy[i:i + 71], toy[i:i + 71]) for i in range(41)])
    np.testing.assert_allclose(actual, expected_support, rtol=0, atol=1e-9)
    coefficients = to_mij(np.full(len(points), np.sqrt(2)),
                          np.zeros(len(points)), np.zeros(len(points)),
                          points[:, 0], points[:, 2], np.cos(np.deg2rad(points[:, 1])))
    py_coefficients = engine._double_couple_coefficients(*points.T).T[:, USE_ORDER]
    np.testing.assert_allclose(coefficients, py_coefficients, rtol=0, atol=2e-15)
    array = level2._get_data(data, data.get_stations(), list(COMPONENTS))
    basis = level2._get_greens(tensors, data.get_stations(), list(COMPONENTS))
    basis *= MOMENT_REFERENCE
    energies = level2._autocorr_1(array)
    projections = level2._corr_1_2(array, basis, [20, 20])
    normals = level2._autocorr_2(basis, [20, 20])
    moments, expected = profile_moments(coefficients, projections, normals, energies)
    # Positive amplitude is necessary: the sign-reversed DC is already in the grid.
    positive_moments = np.isfinite(moments) & (moments > 0.)
    if not positive_moments.any():
        raise ValueError("No positive scalar-moment candidate can explain these waveform windows.")
    moments = np.maximum(moments, 1.0)
    sources = UnstructuredGrid(
        dims=("rho", "v", "w", "kappa", "sigma", "h"),
        coords=(moments * np.sqrt(2), np.zeros(len(points)), np.zeros(len(points)),
                points[:, 0], points[:, 2], np.cos(np.deg2rad(points[:, 1]))),
        callback=lambda *parameters: MomentTensor(to_mij(*parameters)))
    misfit = WaveformMisfit(norm="L2", time_shift_groups=list(COMPONENTS),
                            time_shift_min=-10, time_shift_max=10,
                            level=2, normalize=True, verbose=0)
    print(f"Running native MTUQ grid_search: {len(points):,} mechanisms", flush=True)
    start = time.monotonic()
    native = grid_search(data, tensors, misfit, origin, sources, msg_interval=10)
    # Current MTUQ returns a DataFrame with one origin column plus source coords.
    values = np.asarray(native[0]).reshape(-1)
    normalized = expected / energies.sum()
    error = float(np.max(np.abs(values - normalized)))
    np.testing.assert_allclose(values, normalized, rtol=1e-8, atol=1e-8)
    objective = values if polarity_misfit is None else (1.-polarity_weight)*values+polarity_weight*np.asarray(polarity_misfit)
    objective = np.where(positive_moments, objective, np.inf)
    best_index = int(objective.argmin())
    weights = level2._get_weights(data, data.get_stations(), list(COMPONENTS))
    sample_count = int(np.count_nonzero(weights)*array.shape[-1])
    best = engine._solution_payload(*points[best_index], float(moments[best_index]),
                                    float(values[best_index] * energies.sum()),
                                    float(energies.sum()), sample_count)
    if polarity_misfit is not None:
        best.update(joint_misfit=float(objective[best_index]), objective_reduction=float(1.-objective[best_index]),
                    polarity_misfit=float(polarity_misfit[best_index]), waveform_variance_reduction=best["variance_reduction"])
    np.savez_compressed(output / "mtuq_grid.npz", sdr_deg=points,
                        moment_nm=moments, normalized_misfit=values, objective=objective)
    # The readable reference implementation independently validates the optimum.
    readable = float(misfit(data, tensors, sources.get(best_index), level=0)[0, 0])
    np.testing.assert_allclose(readable, values[best_index], rtol=1e-8, atol=1e-8)
    return best, misfit, sources.get(best_index), {
        "candidates": len(points), "elapsed_seconds": time.monotonic() - start,
        "profile_vs_native_max_absolute_error": error,
        "level0_vs_level2_best_absolute_error": abs(readable - values[best_index]),
    }


def fit_records(records, sdr, moment, alignment, engine):
    coefficients = engine._double_couple_coefficients(*sdr)
    fits, sse, energy, unweighted_sse, unweighted_energy = [], 0., 0., 0., 0.
    for record in records:
        observed, design = record["observed"], record["design"]
        terms = engine._prepare_alignment_terms(design, observed, 0.5, 10, np)
        if alignment == "normalized":
            selected = int(engine._select_alignment_terms(coefficients[None, :], terms, np)[0][0])
        else:
            selected = int(np.argmax(terms["data_projections"] @ coefficients))
        lag = int(terms["lag_samples"][selected])
        synthetic = engine._shift_fixed_support(design @ coefficients * moment, lag, np)
        residual = float(np.dot(observed - synthetic, observed - synthetic))
        signal = float(np.dot(observed, observed))
        weight = record["weight"]**2
        sse += weight * residual
        energy += weight * signal
        unweighted_sse += residual
        unweighted_energy += signal
        denom = float(np.linalg.norm(observed) * np.linalg.norm(synthetic))
        fits.append(record | {"synthetic": synthetic, "shift_s": lag * 0.5,
                              "correlation": float(observed @ synthetic / denom) if denom else 0.,
                              "variance_reduction": 1 - residual / signal})
    return fits, dict(variance_reduction=1 - sse / energy, data_energy=energy,
                      sum_squared_residual=sse,
                      unweighted_variance_reduction=1 - unweighted_sse / unweighted_energy)


def make_plots(py_fits, mt_fits, py_best, mt_best, angle, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach

    summary, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, name, best, color in zip(axes, ("PyFocal", "MTUQ"),
                                    (py_best, mt_best), ("#0077bb", "#cc3311")):
        sdr = [best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
        ax.add_collection(beach(sdr, xy=(0, 0), width=1.7, facecolor=color, linewidth=1))
        ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal")
        ax.axis("off")
        ax.set_title(f"{name}: {sdr[0]:.0f}/{sdr[1]:.0f}/{sdr[2]:.0f}\n"
                     f"Mw {best['moment_magnitude']:.2f} | weighted VR {100*best['variance_reduction']:.1f}%")
    summary.suptitle(f"2012 Bellmont, IL | CUS 1-D | 2-10 s velocity\n"
                     f"40 stations <1\u00b0 | 18.6 km | \u00b110 s | Kagan angle {angle:.1f}\u00b0")
    summary.tight_layout()
    summary.savefig(output / "mechanism_comparison.png", dpi=170)
    plt.close(summary)
    stations = sorted({r["station"] for r in py_fits},
                       key=lambda s: next(r["distance_deg"] for r in py_fits if r["station"] == s))
    py_lookup = {(r["station"], r["phase"]): r for r in py_fits}
    mt_lookup = {(r["station"], r["phase"]): r for r in mt_fits}
    for page, offset in enumerate(range(0, len(stations), 10), start=1):
        subset = stations[offset:offset + 10]
        fig, axes = plt.subplots(len(subset), 3, figsize=(13, 1.1 * len(subset) + 1.5), squeeze=False)
        for row, station in enumerate(subset):
            for col, phase in enumerate(PHASES):
                py, mt = py_lookup[station, phase], mt_lookup[station, phase]
                scale = max(np.max(np.abs(py["observed"])), np.max(np.abs(py["synthetic"])),
                            np.max(np.abs(mt["synthetic"])), 1e-30)
                ax = axes[row, col]
                times = np.arange(71) * .5
                ax.plot(times, py["observed"] / scale, color="black", lw=.8, label="Observed")
                ax.plot(times, py["synthetic"] / scale, color="#0077bb", lw=.8, label="PyFocal")
                ax.plot(times, mt["synthetic"] / scale, color="#cc3311", lw=.9,
                        linestyle="--", label="MTUQ")
                ax.text(.99, .94, f"shifts {py['shift_s']:+.1f}/{mt['shift_s']:+.1f} s\n"
                        f"CC {py['correlation']:.2f}/{mt['correlation']:.2f}",
                        transform=ax.transAxes, va="top", ha="right", fontsize=7)
                ax.set(xlim=(0, 35), ylim=(-1.25, 1.25), yticks=[])
                ax.spines[["left", "top", "right"]].set_visible(False)
                if row == 0:
                    ax.set_title(("Rayleigh Z", "Rayleigh R", "Love T")[col])
                if col == 0:
                    ax.set_ylabel(f"{station}\n{py['distance_deg']:.2f}\u00b0 | {py['azimuth_deg']:.0f}\u00b0", fontsize=8)
                if row != len(subset) - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("Seconds from component window start")
        axes[0, 1].legend(loc="lower center", bbox_to_anchor=(.5, 1.45), ncol=3,
                          fontsize=8, frameon=False)
        fig.suptitle(f"Bellmont 2012 | 2-10 s velocity | CUS | depth 18.6 km | page {page}\n"
                     "One display amplitude scale per panel; observations are never time-shifted")
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(output / f"waveform_comparison_{page}.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True, help="Path to the CUS mean 1D 2 s Instaseis database")
    parser.add_argument("--step", type=float, default=5.)
    parser.add_argument("--output", type=Path, default=ROOT / "pyfocal_runs/validation/bellmont_mtuq_20260930")
    parser.add_argument("--reuse-pyfocal", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.step <= 90:
        parser.error("--step must be between 1 and 90 degrees")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    patch = subprocess.check_output([
        "git", "-C", str(ROOT / ".cache/mtuq-benchmark/mtuq"), "diff", "--",
        "mtuq/misfit/waveform/level2.py"], text=True)
    (output / "mtuq_level2_support_fix.patch").write_text(patch)
    py_dir = output / "pyfocal"
    engine = InversionEngine()
    req = make_request(py_dir, args.database.resolve(), args.step)
    start = time.monotonic()
    if args.reuse_pyfocal:
        saved = json.loads((py_dir / "config.json").read_text())
        mismatched = [key for key, value in req.extra_options.items()
                      if saved.get("extra_options", {}).get(key) != value]
        if mismatched:
            raise RuntimeError(f"Cannot reuse a different configuration: {mismatched}")
    if not args.reuse_pyfocal:
        result = engine.run(req)
        print(result.summary, flush=True)
        if result.status != "ok":
            raise RuntimeError(result.summary)
    py_result = json.loads((py_dir / "results.json").read_text())
    py_best = py_result["grid_search"]["best_solution"]
    data, tensors, origin, records, manifest, forward_error, db_info = prepare_shared_inputs(
        req, py_dir, args.database, engine, py_result)
    write_json(output / "shared_channels.json", manifest)
    points = grid_points(engine, args.step)
    mt_best, misfit, best_source, validation = native_mtuq_search(
        data, tensors, origin, points, output, engine)
    py_sdr = [py_best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
    mt_sdr = [mt_best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
    py_fits, py_score = fit_records(records, py_sdr, py_best["scalar_moment_nm"], "normalized", engine)
    mt_fits, mt_score = fit_records(records, mt_sdr, mt_best["scalar_moment_nm"], "raw", engine)
    np.testing.assert_allclose(py_score["variance_reduction"], py_best["variance_reduction"], atol=1e-9)
    np.testing.assert_allclose(mt_score["variance_reduction"], mt_best["variance_reduction"], atol=1e-9)
    angle = kagan_angle(py_sdr, mt_sdr, engine)
    cross_scores = {}
    for name, sdr, best in (("pyfocal", py_sdr, py_best), ("mtuq", mt_sdr, mt_best)):
        cross_scores[name] = {}
        for alignment in ("raw", "normalized"):
            _, score = fit_records(records, sdr, best["scalar_moment_nm"], alignment, engine)
            cross_scores[name][alignment] = score
    payload = {
        "event_id": req.event.event_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "station_count": len(data), "channel_count": len(records), "depth_km": req.event.depth_km,
        "database": str(args.database.resolve()), "database_period_s": float(db_info.period),
        "database_native_delta_s": float(db_info.dt), "units": "velocity (m/s)",
        "period_range_s": [2, 10], "frequency_range_hz": [.1, .5],
        "fit_sample_rate_hz": 2, "rayleigh_reference_velocity_km_s": 3.3,
        "love_reference_velocity_km_s": 3.6, "window_before_reference_s": 15,
        "window_after_reference_s": 20, "processing": "window, linear detrend, Hann taper 10%, causal HP then LP, 3 poles",
        "trace_weighting": "inverse sqrt(total ZRT station data energy); scale both data and GF; MTUQ weight=1",
        "alignment": {"pyfocal": "per-component normalized signed waveform CC",
                      "mtuq": "native per-component raw signed waveform CC",
                      "maximum_shift_s": 10, "padding": "zero outside unshifted component window in both codes",
                      "scalar_moment": "analytically profiled positive global M0 for each DC in both codes"},
        "pyfocal": py_best | py_score, "mtuq": mt_best | mt_score,
        "kagan_angle_deg": angle, "cross_objective_scores": cross_scores,
        "validation": validation | {"maximum_relative_forward_error": forward_error},
        "mtuq_commit": subprocess.check_output(["git", "-C", str(ROOT / ".cache/mtuq-benchmark/mtuq"), "rev-parse", "HEAD"], text=True).strip(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("mtuq", "pyfocal", "numpy", "scipy", "obspy", "instaseis", "numba")},
        "elapsed_seconds": time.monotonic() - start,
    }
    write_json(output / "comparison.json", payload)
    (output / "README.md").write_text(
        "# Bellmont 2012: matched PyFocal / MTUQ comparison\n\n"
        "Event: nm609594, 2012-11-20 23:28:22.610 UTC, 38.4548333 N, "
        "87.9018333 W; fixed catalog depth 18.6 km.\n\n"
        "Both inversions use the same 40 stations within 1 degree, 120 Z/R/T "
        "channels, CUS 1-D 2 s Instaseis database, 2-10 s velocity, 35 s "
        "windows, station-balanced weights, and +/-10 s synthetic-only shifts. "
        "Rayleigh Z/R windows are centered on distance/3.3 km/s; Love T uses "
        "distance/3.6 km/s. Windows begin 15 s before and end 20 s after this "
        "reference. At these short distances these are regional component "
        "windows, not guaranteed pure surface-wave isolation.\n\n"
        "Observations are the existing response-corrected displacement SAC "
        "files, differentiated to velocity before filtering. Both codes use "
        "the same saved velocity windows; native Instaseis velocity Greens "
        "functions are independently recombined by each code. Processing: "
        "cut, remove linear trend, 10% Hann taper, causal 3-pole highpass "
        "0.1 Hz then lowpass 0.5 Hz, common 2 Hz sampling. Each station's data "
        "and Green functions are multiplied by 1/sqrt(total ZRT data energy); "
        "this makes the total weighted data energy of each station 1.\n\n"
        "Alignment differs deliberately: PyFocal uses normalized signed CC; "
        "MTUQ uses its native raw signed CC, with independent Z/R/T shifts. "
        "Outside-window synthetic samples are zero in both workflows, "
        "rather than MTUQ's usual extended signal padding. M0 is analytically "
        "profiled for each DC to avoid magnitude-grid quantization; all "
        "profiled sources are evaluated by MTUQ's native grid_search and "
        "WaveformMisfit. This is a harmonized benchmark, not a default CAP "
        "configuration.\n\n"
        f"PyFocal: {py_sdr}, Mw {py_best['moment_magnitude']:.3f}, "
        f"weighted VR {100*py_score['variance_reduction']:.3f}%.\n\n"
        f"MTUQ: {mt_sdr}, Mw {mt_best['moment_magnitude']:.3f}, "
        f"weighted VR {100*mt_score['variance_reduction']:.3f}%.\n\n"
        f"Kagan angle: {angle:.6f} degrees.\n\n"
        "The two implementations agree, but weighted VR is modest and "
        "unweighted VR is essentially zero. This is not validation of the "
        "physical mechanism. The database's 2 s dominant period is also at "
        "the short-period edge of the chosen band. Test noise rejection, "
        "depth/model sensitivity, longer periods, and polarity constraints "
        "before treating this solution as robust.\n\n"
        "## Outputs\n\n"
        "- `pyfocal/project.pyfocal.json`: open in the PyFocal GUI.\n"
        "- `comparison.json`: settings, results, cross-objective scores, "
        "versions, commit, and numerical checks.\n"
        "- `shared_channels.json`: channels, window times, data hashes, weights.\n"
        "- `mtuq_grid.npz`: full native MTUQ grid results.\n"
        "- `*_channel_fits.json`: all shifts, correlations, per-channel VR.\n"
        "- `mechanism_comparison.png` and `waveform_comparison_1..4.png`.\n"
        "- `mtuq_level2_support_fix.patch`: isolated upstream correction.\n\n"
        "## MTUQ correction\n\n"
        "Upstream level2 `_autocorr_2` counted synthetic energy outside the "
        "data-length window when shift padding was present. The saved patch "
        "makes its window support identical to upstream level0 and level1. "
        "The patched native accelerated and readable misfits agree at the "
        "best source; random symmetric/asymmetric padding tests verify the "
        "normal matrices. The original upstream commit and exact patch are "
        "saved in the output directory.\n\n"
        "## Repeat\n\n"
        "From the PyFocal repository root:\n\n"
        "```bash\n"
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \\\n"
        "  .cache/mtuq-benchmark/env/bin/python scripts/run_bellmont_mtuq_comparison.py --database /path/to/cus_mean_1d_2s_database\n"
        "```\n\n"
        "Add `--reuse-pyfocal` only when the saved PyFocal configuration and "
        "data match the requested benchmark settings. Neither the external "
        "checkout/environment nor local runs are included in the PyFocal repo.\n",
        encoding="utf-8")
    for name, fits in (("pyfocal", py_fits), ("mtuq", mt_fits)):
        write_json(output / f"{name}_channel_fits.json", [
            {key: value for key, value in record.items()
             if key not in {"observed", "design", "synthetic"}} for record in fits])
    make_plots(py_fits, mt_fits, py_best, mt_best, angle, output)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
