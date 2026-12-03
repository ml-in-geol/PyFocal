#!/usr/bin/env python3
"""Matched PyFocal/native MTUQ waveform and polarity tests for nine IL events."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
from obspy import Stream, Trace, UTCDateTime, read

from pyfocal.models import InversionRequest
from pyfocal.services.forward import InstaseisForwardSolver
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.polarity import PolarityObservation, _candidate_arrays
from pyfocal.services.project import save_project_for_inversion
from pyfocal.utils.project_layout import read_event_metadata
import run_bellmont_mtuq_comparison as benchmark
from stage_illinois_candidates import DEFAULT_OUTPUT, EVENTS, write_json


PHASES = benchmark.PHASES
COMPONENTS = benchmark.COMPONENTS


class CachedSolver(InstaseisForwardSolver):
    def __init__(self, database, path):
        super().__init__(database, path)
        self.cache = {}

    def get_greens_function(self, **kwargs):
        key = (kwargs["epicentral_distance_in_degree"], kwargs["source_depth_in_m"],
               str(kwargs["origin_time"]), kwargs["kind"])
        if key not in self.cache:
            self.cache[key] = super().get_greens_function(**kwargs)
        return self.cache[key]


def request_for(root, output, database, step):
    return InversionRequest(event=read_event_metadata(root), event_root=root, method="grid_search", extra_options={
        "forward_solver": "instaseis", "instaseis_db_path": str(database), "inversion_output_dir": str(output),
        "waveform_units": "VEL", "windowing_mode": "regional_full_waveform", "regional_period_range_s": "2-10",
        "regional_rayleigh_reference_velocity_km_s": "3.3", "regional_love_reference_velocity_km_s": "3.6",
        "regional_pre_window_s": "15", "regional_post_window_s": "20", "regional_processing_style": "slu_cps",
        "regional_include_p": "false", "use_p": "false", "use_s": "false", "use_rayleigh": "true", "use_love": "true",
        "minimum_window_coverage_fraction": "0.99", "minimum_window_snr": "0", "noise_window_s": "60",
        "maximum_inversion_distance_deg": str(250./111.19492664455873), "minimum_inversion_distance_deg": "0",
        "trace_weight_mode": "station_balanced", "surface_time_alignment": "waveform_xcorr",
        "surface_max_time_shift_s": "10", "grid_fit_sample_rate_hz": "2", "grid_top_n": "100",
        "grid_strike_step_deg": str(step), "grid_dip_step_deg": str(step), "grid_rake_step_deg": str(step),
    })


def prepare_records(req, directory, solver, engine):
    index = json.loads((directory/"window_index.json").read_text())
    origin = UTCDateTime(req.event.origin_time)
    records = []
    for station, entry in sorted(index.items()):
        meta = entry["meta"]
        gf = solver.get_greens_function(epicentral_distance_in_degree=meta["distance_deg"],
            source_depth_in_m=req.event.depth_km*1000., origin_time=origin, kind="velocity", return_obspy_stream=True)
        for phase in PHASES:
            if phase not in entry:
                continue
            tr = read(str(entry[phase]))[0]
            design = engine._minson_design_matrix(gf, phase, tr, origin, meta["azimuth_deg"], (.1, .5),
                                                  processing_style="slu_cps")
            if design is None:
                continue
            design, observed, delta = engine._resample_grid_fit_data(
                design, engine._trace_array(tr, np), tr.stats.delta, 2., np)
            if len(observed) != 71 or not np.isfinite(observed).all() or not np.isfinite(design).all():
                continue
            component = phase[-1].upper()
            samples = {}
            for channel in gf:
                if channel.stats.channel[0] != component:
                    continue
                processed = tr.copy()
                target = float(tr.stats.starttime-origin)+tr.times()
                source = float(channel.stats.starttime-origin)+channel.times()
                processed.data = np.interp(target, source, channel.data, left=0., right=0.)
                engine._apply_slu_cps_filter(processed, (.1, .5))
                samples[channel.stats.channel] = np.interp(np.arange(71)*.5, processed.times(), processed.data)
            records.append(dict(station=station, phase=phase, component=component, distance_deg=meta["distance_deg"],
                distance_km=meta["distance_km"], azimuth_deg=meta["azimuth_deg"],
                latitude=meta["station_latitude_deg"], longitude=meta["station_longitude_deg"],
                observed=observed, design=design, gf_samples=samples, delta_s=.5, weight=1.,
                window_start_utc=str(tr.stats.starttime), window_start_rel_s=float(tr.stats.starttime-origin),
                window_snr=meta.get(phase, {}).get("snr")))
    return index, records


def native_inputs(req, records):
    from mtuq import Dataset, GreensTensorList, Origin, Station
    from mtuq.greens_tensor.AxiSEM import GreensTensor

    origin_time = UTCDateTime(req.event.origin_time)
    origin = Origin(time=origin_time, latitude=req.event.latitude, longitude=req.event.longitude,
                    depth_in_m=req.event.depth_km*1000.)
    data, tensors = Dataset(), GreensTensorList()
    weighted, manifest, errors = [], [], []
    channels = ("ZSS", "ZDS", "ZDD", "ZEP", "RSS", "RDS", "RDD", "REP", "TSS", "TDS")
    for key in sorted({record["station"] for record in records}):
        rows = {record["component"]: record for record in records if record["station"] == key}
        first = next(iter(rows.values()))
        weight = 1./np.sqrt(sum(float(row["observed"] @ row["observed"]) for row in rows.values()))
        net, sta, loc = key.split("."); loc = "" if loc == "--" else loc
        station = Station(id=f"{net}.{sta}.{loc}", network=net, station=sta, location=loc,
                          latitude=first["latitude"], longitude=first["longitude"], delta=.5,
                          starttime=origin_time, npts=71)
        gf = Stream()
        for channel in channels:
            row = rows.get(channel[0])
            samples = row["gf_samples"][channel]*weight if row else np.zeros(71)
            gf.append(Trace(np.pad(samples, (20, 20)), dict(channel=channel, delta=.5, starttime=origin_time-10,
                network=net, station=sta, location=loc, npts_padding_left=20, npts_padding_right=20)))
        tensor = GreensTensor(gf, station=station, origin=origin, tags=[])
        tensor.azimuth = first["azimuth_deg"]
        tensor.tags = ["type:greens", "type:velocity", "units:m/s", "model:cus1d"]
        tensor._set_components(list(COMPONENTS))
        stream = Stream()
        for column, component in enumerate(COMPONENTS):
            row = rows.get(component)
            values = row["observed"]*weight if row else np.zeros(71)
            trace = Trace(values, dict(network=net, station=sta, location=loc, channel=component,
                                      delta=.5, starttime=origin_time))
            trace.attrs = SimpleNamespace(weight=1. if row else 0.)
            stream.append(trace)
            if row is None:
                continue
            independent = tensor._array[column, :, 20:-20].T[:, [1, 2, 0, 5, 3, 4]]
            error = float(np.linalg.norm(independent-row["design"]*weight)/max(np.linalg.norm(row["design"]*weight), 1.e-100))
            if error > 1.e-10:
                raise RuntimeError(f"Independent MTUQ/PyFocal GF mismatch {key} {component}: {error}")
            errors.append(error)
            weighted.append(row | {"weight": weight})
            manifest.append({k: v for k, v in row.items() if k not in ("observed", "design", "gf_samples")} | {
                "weight": weight, "objective_weight": weight**2, "npts": 71,
                "data_sha256": hashlib.sha256(row["observed"].tobytes()).hexdigest()})
        stream.station, stream.origin = station, origin
        data.append(stream); tensors.append(tensor)
    return data, tensors, origin, weighted, manifest, max(errors, default=0.)


def polarity_grid(points, observations, event, taup_model, engine, *, return_weighted=False):
    from mtuq import MomentTensor, UnstructuredGrid
    from mtuq.misfit.polarity import PolarityMisfit
    from mtuq.util.math import to_mij

    amplitudes, coefficients = _candidate_arrays(points, observations, np)
    predicted = np.sign(amplitudes).astype(int)
    predicted[np.abs(amplitudes) <= 1.e-6] = 0
    observed = np.asarray([item.sign for item in observations])
    mismatch = np.sum(predicted != observed, axis=1)
    sources = UnstructuredGrid(dims=("rho", "v", "w", "kappa", "sigma", "h"),
        coords=(np.full(len(points), np.sqrt(2.)), np.zeros(len(points)), np.zeros(len(points)),
                points[:, 0], points[:, 2], np.cos(np.deg2rad(points[:, 1]))),
        callback=lambda *parameters: MomentTensor(to_mij(*parameters)))
    geometry = [SimpleNamespace(origin=SimpleNamespace(depth_in_m=event.depth_km*1000.),
                azimuth=item.azimuth_deg, distance_in_m=item.distance_deg*111194.92664455873) for item in observations]
    native = PolarityMisfit(method="taup", taup_model=str(taup_model))
    takeoff = np.asarray([native._taup.get_travel_times(event.depth_km, item.distance_deg,
                        phase_list=["p", "P"])[0].takeoff_angle for item in observations])
    np.testing.assert_allclose(takeoff, [item.takeoff_angle_deg for item in observations], atol=.01, rtol=0.)
    native_predicted = native.get_predicted(geometry, sources).astype(int)
    # Apply the same explicit nodal tolerance using MTUQ's independent USE formula.
    angle = np.deg2rad(takeoff); azimuth = np.deg2rad([item.azimuth_deg for item in observations])
    north, east, down = np.sin(angle)*np.cos(azimuth), np.sin(angle)*np.sin(azimuth), np.cos(angle)
    native_design = np.column_stack([down**2, north**2, east**2, 2*north*down, -2*east*down, -2*north*east])
    native_amplitudes = coefficients[:, benchmark.USE_ORDER] @ native_design.T
    native_predicted[np.abs(native_amplitudes) <= 1.e-6] = 0
    np.testing.assert_array_equal(native_predicted, predicted)
    native_mismatch = np.sum(native_predicted != observed, axis=1)
    np.testing.assert_array_equal(native_mismatch, mismatch)
    minimum = int(mismatch.min())
    details = dict(observation_count=len(observations), minimum_grid_mismatches=minimum,
        compatible_grid_count=int(np.sum(mismatch == minimum)), native_polarity_sign_agreement=True,
        taup_model=str(taup_model), policy="Minimize polarity mismatch count, then waveform SSE; no polarity term is reported as waveform VR.")
    if return_weighted:
        weights = np.asarray([abs(item.effective_score) for item in observations])
        costs = (0.5*(1.-native_predicted*observed)) @ weights/weights.sum()
        expected = (0.5*(1.-predicted*observed)) @ weights/weights.sum()
        np.testing.assert_allclose(costs, expected, rtol=0., atol=1.e-14)
        details.update(policy="Equal-weight normalized waveform SSE and confidence-weighted polarity mismatch",
                       confidence_weight="abs(polarity_score) * phase_probability", nodal_penalty=.5)
        return mismatch, details, costs
    return mismatch, details


def filtered_index(index, selected):
    result = {}
    for station, entry in index.items():
        phases = {phase: entry[phase] for phase in PHASES if (station, phase) in selected and phase in entry}
        if phases:
            result[station] = {"meta": entry["meta"], **phases}
    return result


def write_project(directory, req, result, index):
    local = {}
    for station, entry in index.items():
        local[station] = {"meta": entry["meta"]}
        for phase in PHASES:
            if phase not in entry:
                continue
            path = directory/"windows"/station/f"{phase}.sac"
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(entry[phase], path)
            local[station][phase] = str(path)
    write_json(directory/"window_index.json", local)
    InversionEngine()._write_config(req, directory)
    write_json(directory/"results.json", {"status": "ok", "summary": "Matched candidate benchmark", "grid_search": result})
    save_project_for_inversion(directory)


def public_fit(record):
    return {key: value for key, value in record.items()
            if key not in {"observed", "design", "synthetic", "gf_samples"}}


def plot_mode(output, req, py_best, mt_best, py_fits, mt_fits, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach

    figure, axes = plt.subplots(1, 2, figsize=(7., 3.7), layout="constrained")
    for ax, name, best, color in zip(axes, ("PyFocal", "MTUQ"), (py_best, mt_best), ("C0", "C3")):
        sdr = [best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
        ax.add_collection(beach(sdr, xy=(0, 0), width=150, facecolor=color, linewidth=.8))
        ax.set(xlim=(-100, 100), ylim=(-100, 100), aspect="equal"); ax.axis("off")
        ax.set_title(f"{name} | {sdr[0]:g}/{sdr[1]:g}/{sdr[2]:g}\nMw {best['moment_magnitude']:.2f}; VR {100*best['variance_reduction']:.1f}%")
    figure.suptitle(f"{req.event.event_id} | {mode.replace('_', ' ')} | 2-10 s velocity")
    figure.savefig(output/"mechanism_comparison.png", dpi=160); plt.close(figure)
    stations = sorted({record["station"] for record in py_fits},
                      key=lambda key: next(row["distance_deg"] for row in py_fits if row["station"] == key))
    py_map = {(row["station"], row["phase"]): row for row in py_fits}
    mt_map = {(row["station"], row["phase"]): row for row in mt_fits}
    for page, offset in enumerate(range(0, len(stations), 8), 1):
        subset = stations[offset:offset+8]
        figure, axes = plt.subplots(len(subset), 3, figsize=(13., 1.35*len(subset)+1.2), squeeze=False, sharex=True)
        for number, station in enumerate(subset):
            station_distance = next(row["distance_km"] for row in py_fits if row["station"] == station)
            for column, phase in enumerate(PHASES):
                ax = axes[number, column]
                if number == 0:
                    ax.set_title(("Rayleigh Z", "Rayleigh R", "Love T")[column])
                row = py_map.get((station, phase))
                if row is None:
                    ax.text(.5, .5, "Not retained", transform=ax.transAxes, ha="center", color=".5")
                    if column == 0:
                        ax.text(-.10, .5, f"{station}\n{station_distance:.0f} km", transform=ax.transAxes,
                                rotation=90, ha="center", va="center", fontsize=8)
                    ax.set_axis_off(); continue
                other = mt_map[(station, phase)]
                scale = max(np.max(np.abs(row["observed"])), np.max(np.abs(row["synthetic"])), np.max(np.abs(other["synthetic"])), 1.e-30)
                times = np.arange(len(row["observed"]))*.5
                ax.plot(times, row["observed"]/scale, color="black", lw=.6, label="Observed")
                ax.plot(times, row["synthetic"]/scale, color="C0", lw=.7, label="PyFocal")
                ax.plot(times, other["synthetic"]/scale, color="C3", lw=.7, ls="--", label="MTUQ")
                ax.text(.98, .91, f"CC {row['correlation']:.3f}/{other['correlation']:.3f}\n"
                        f"shift {row['shift_s']:+.1f}/{other['shift_s']:+.1f}s", transform=ax.transAxes, ha="right", fontsize=7)
                ax.set(xlim=(0, 35), ylim=(-1.15, 1.15)); ax.grid(alpha=.12)
                if column == 0:
                    ax.set_ylabel(f"{station}\n{row['distance_km']:.0f} km", fontsize=8)
                if number == len(subset)-1:
                    ax.set_xlabel("Time after component window start (s)")
        from matplotlib.lines import Line2D
        figure.legend(handles=[Line2D([], [], color="black", label="Observed"),
            Line2D([], [], color="C0", label="PyFocal"), Line2D([], [], color="C3", ls="--", label="MTUQ")],
            loc="upper center", bbox_to_anchor=(.5, .96), ncol=3, frameon=False, fontsize=8)
        depth_text = "" if "depth" in mode.lower() else f" | depth {req.event.depth_km:g} km"
        figure.suptitle(f"{req.event.event_id} | {mode.replace('_', ' ')}{depth_text} | page {page}")
        figure.tight_layout(rect=(0, 0, 1, .90))
        figure.savefig(output/f"waveform_fits_{page:02d}.png", dpi=160); plt.close(figure)


def run_mode(mode, req, index, all_records, solver, engine, points, output, polarity_info, mismatch):
    output.mkdir(parents=True, exist_ok=True)
    if (output/"comparison.json").exists():
        return json.loads((output/"comparison.json").read_text())
    selected = {(row["station"], row["phase"]) for row in all_records}
    iterations = []
    for iteration in range(15):
        if not selected:
            raise RuntimeError("No waveforms survive the strict CC > 0.5 criterion")
        active_index = filtered_index(index, selected)
        options = dict(req.extra_options, selected_stations=",".join(sorted(active_index)),
            selected_windows=",".join(f"{station}:{phase}" for station, phase in sorted(selected)))
        if mode == "waveforms_polarities":
            options.update(polarity_observations_path=str(req.event_root/"polarity/accepted_polarities.json"),
                           polarity_maximum_mismatches=str(polarity_info["minimum_grid_mismatches"]))
        active_req = replace(req, extra_options=options)
        result = engine._run_instaseis_grid_search(active_req, output, database=solver, window_index=active_index)
        used = {(row["station"], row["window"]) for row in result["used_windows"]}
        rows = [row for row in all_records if (row["station"], row["phase"]) in used]
        # PyFocal screening happens before the independent native MTUQ run.
        data, tensors, origin, records, manifest, forward_error = native_inputs(active_req, rows)
        best = result["best_solution"]
        sdr = [best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
        py_fits, py_score = benchmark.fit_records(records, sdr, best["scalar_moment_nm"], "normalized", engine)
        np.testing.assert_allclose(py_score["variance_reduction"], best["variance_reduction"], atol=1.e-9)
        retained = {(row["station"], row["phase"]) for row in py_fits if row["correlation"] > .5}
        if retained != selected:
            iterations.append(dict(iteration=iteration, stage="pyfocal", before=len(selected), retained=len(retained)))
            write_json(output/"selection_iterations.json", iterations)
            selected = retained
            print(f"{req.event.event_id} {mode}: PyFocal CC screen -> {len(selected)} channels", flush=True)
            continue
        native_points = points if mode == "waveforms" else points[mismatch == polarity_info["minimum_grid_mismatches"]]
        native_best, native_misfit, source, validation = benchmark.native_mtuq_search(
            data, tensors, origin, native_points, output, engine)
        native_sdr = [native_best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
        mt_fits, mt_score = benchmark.fit_records(records, native_sdr, native_best["scalar_moment_nm"], "raw", engine)
        np.testing.assert_allclose(mt_score["variance_reduction"], native_best["variance_reduction"], atol=1.e-9)
        retained = {(row["station"], row["phase"]) for row in mt_fits if row["correlation"] > .5}
        if retained != selected:
            iterations.append(dict(iteration=iteration, stage="mtuq_common_mask", before=len(selected), retained=len(retained)))
            write_json(output/"selection_iterations.json", iterations)
            selected = retained
            continue
        iterations.append(dict(iteration=iteration, stage="converged", retained=len(selected)))
        write_json(output/"selection_iterations.json", iterations)
        write_json(output/"shared_channels.json", manifest)
        write_json(output/"pyfocal_channel_fits.json", [public_fit(row) for row in py_fits])
        write_json(output/"mtuq_channel_fits.json", [public_fit(row) for row in mt_fits])
        best = best | py_score
        native_best = native_best | mt_score
        angle = benchmark.kagan_angle(sdr, native_sdr, engine)
        payload = dict(status="complete", event_id=req.event.event_id, mode=mode, source_depth_km=req.event.depth_km,
            station_count=len(data), channel_count=len(records), initial_channel_count=len(all_records),
            pyfocal=best, mtuq=native_best, kagan_angle_deg=angle, selection_iterations=iterations,
            minimum_pyfocal_correlation=min(row["correlation"] for row in py_fits),
            minimum_mtuq_correlation=min(row["correlation"] for row in mt_fits),
            maximum_relative_forward_error=forward_error, mtuq_validation=validation,
            polarity=polarity_info if mode == "waveforms_polarities" else None,
            selection_note="Both codes have identical retained channels and station weights. Each mode has its own converged mask.")
        if mode == "waveforms_polarities":
            observations = [PolarityObservation(**row) for row in json.loads((req.event_root/"polarity/accepted_polarities.json").read_text())]
            for name, mechanism in (("pyfocal", best), ("mtuq", native_best)):
                s = [mechanism[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
                amp, _ = _candidate_arrays([s], observations, np)
                predicted = np.sign(amp[0]).astype(int); predicted[np.abs(amp[0]) <= 1.e-6] = 0
                payload[name]["polarity_agreement_count"] = int(sum(predicted == [row.sign for row in observations]))
        py_directory = output/"pyfocal"
        py_directory.mkdir(exist_ok=True)
        write_project(py_directory, replace(active_req, extra_options=dict(options, inversion_output_dir=str(py_directory))), result, active_index)
        native_directory = output/"mtuq_project"; native_directory.mkdir(exist_ok=True)
        native_result = dict(result, best_solution=native_best, top_solutions=[native_best],
            implementation="native MTUQ grid_search and WaveformMisfit with independent AxiSEM recombination")
        native_result["surface_time_alignment"] = dict(result["surface_time_alignment"],
            mode="waveform_xcorr", best_solution_shifts=[dict(station=row["station"], window=row["phase"],
                shift_s=row["shift_s"], correlation=row["correlation"]) for row in mt_fits])
        native_result["polarity_constraints"] = None
        write_project(native_directory, replace(active_req, extra_options=dict(options, inversion_output_dir=str(native_directory))), native_result, active_index)
        plot_mode(output, req, best, native_best, py_fits, mt_fits, mode)
        write_json(output/"comparison.json", payload)
        return payload
    raise RuntimeError("CC selection did not converge in 15 monotone pruning passes")


def run_event(root, output, database, step, taup_model):
    import instaseis
    output.mkdir(parents=True, exist_ok=True)
    req = request_for(root, output, database, step)
    engine = InversionEngine()
    db = instaseis.open_db(str(database))
    solver = CachedSolver(db, database)
    preparation = output/"all_windows"; preparation.mkdir(exist_ok=True)
    if not (preparation/"window_index.json").exists():
        engine._write_config(req, preparation)
        message = engine._window_waveforms(req, preparation)
        print(req.event.event_id, message, flush=True)
        if not message.startswith("Windowing complete"):
            raise RuntimeError(message)
    index, records = prepare_records(req, preparation, solver, engine)
    points = benchmark.grid_points(engine, step)
    observations = [PolarityObservation(**row) for row in json.loads((root/"polarity/accepted_polarities.json").read_text())]
    info, mismatch = None, None
    if observations:
        mismatch, info = polarity_grid(points, observations, req.event, taup_model, engine)
        write_json(output/"polarity_grid_summary.json", info)
        np.savez_compressed(output/"polarity_grid.npz", sdr_deg=points, mismatches=mismatch)
    statuses = []
    for mode in ("waveforms", "waveforms_polarities"):
        try:
            if mode == "waveforms_polarities" and not observations:
                raise RuntimeError("No PhaseNet+ P polarities pass the requested threshold and onset QC")
            statuses.append(run_mode(mode, req, index, records, solver, engine, points, output/mode, info, mismatch))
        except Exception as exc:
            status = dict(status="insufficient_or_failed", event_id=req.event.event_id, mode=mode, error=str(exc))
            write_json(output/mode/"failure.json", status)
            statuses.append(status)
            print(f"{req.event.event_id} {mode}: {exc}", flush=True)
    write_json(output/"event_summary.json", statuses)
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--database", type=Path, default=benchmark.DATABASE)
    parser.add_argument("--step", type=float, default=5.)
    parser.add_argument("--events", default="")
    parser.add_argument("--wait-for-staging", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    selected = set(args.events.split(",")) if args.events else None
    requested = [(event, label) for event, label in EVENTS if selected is None or event in selected]
    done, summaries = set(), []
    while len(done) < len(requested):
        progress = False
        for event_id, label in requested:
            if event_id in done:
                continue
            roots = list((output/"data/events").glob(f"*_{event_id}"))
            if not roots or not (roots[0]/"polarity/picking_complete.json").exists():
                continue
            print(f"\nStarting comparisons: {label}", flush=True)
            try:
                entries = run_event(roots[0], output/"comparisons"/event_id, args.database.resolve(), args.step,
                                    output/"cus_mean_1d.npz")
            except Exception as exc:
                entries = [dict(event_id=event_id, label=label, status="failed", error=str(exc))]
                print(f"Comparison failed: {event_id}: {exc}", flush=True)
            summaries.extend(entries)
            write_json(output/"comparison_summary.json", summaries)
            done.add(event_id); progress = True
        if len(done) == len(requested):
            break
        if not args.wait_for_staging:
            break
        staging = json.loads((output/"staging_status.json").read_text()) if (output/"staging_status.json").exists() else []
        terminal = {row["event_id"] for row in staging if row["status"] == "failed"}
        for event_id in terminal-done:
            if event_id in {row[0] for row in requested}:
                summaries.append(dict(event_id=event_id, status="staging_failed")); done.add(event_id)
        if not progress:
            time.sleep(10.)
    write_json(output/"comparison_summary.json", summaries)


if __name__ == "__main__":
    main()
