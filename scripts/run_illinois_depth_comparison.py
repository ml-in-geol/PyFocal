#!/usr/bin/env python3
"""Depth-search all candidate events with matched PyFocal/MTUQ inputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import instaseis
import numpy as np
from obspy import UTCDateTime
from obspy.taup import TauPyModel

from pyfocal.services.inversion import InversionEngine
from pyfocal.services.polarity import PolarityObservation, _candidate_arrays
from pyfocal.services.project import save_project
from stage_illinois_candidates import DEFAULT_OUTPUT, EVENTS, write_json
import run_wabash_20141008_polarity as picking
import run_illinois_candidate_comparison as shared
import run_bellmont_mtuq_comparison as benchmark


DEPTHS = tuple(range(3, 31, 3))


def passing_keys(fits):
    return {(row["station"], row["phase"]) for row in fits if row["correlation"] > .5}


def score_key(result, mode):
    return result["joint_misfit"] if mode == "waveforms_polarities" else 1.-result["variance_reduction"]


def ray_observations(observations, event, depth, model):
    origin = UTCDateTime(event.origin_time)
    result = []
    for item in observations:
        arrival = picking._first_p_arrival(model, depth, item.distance_deg)
        predicted = origin+float(arrival.time)
        result.append(replace(item, takeoff_angle_deg=float(arrival.takeoff_angle),
            predicted_p_time_utc=str(predicted), pick_residual_s=float(UTCDateTime(item.pick_time_utc)-predicted)))
    return result


def seed_selection(req, index, records, solver, engine, output, old_output):
    destination = output/"catalog_seed.json"
    if destination.exists():
        return {tuple(row) for row in json.loads(destination.read_text())["selected_windows"]}
    old_fits = old_output/"waveforms/pyfocal_channel_fits.json"
    if old_fits.exists():
        fits = json.loads(old_fits.read_text())
        selected = passing_keys(fits)
        write_json(destination, dict(selected_windows=sorted(selected), source=str(old_fits),
            note="Catalog-depth PyFocal screening, before any polarity use or depth ranking."))
        return selected
    selected = {(row["station"], row["phase"]) for row in records}
    for iteration in range(15):
        if not selected:
            raise RuntimeError("No channels survive catalog-depth PyFocal CC screening")
        active = shared.filtered_index(index, selected)
        result = engine._run_instaseis_grid_search(req, output, database=solver, window_index=active)
        shifts = result["surface_time_alignment"]["best_solution_shifts"]
        retained = {(row["station"], row["window"]) for row in shifts
                    if row.get("correlation") is not None and row["correlation"] > .5}
        print(f"{req.event.event_id} catalog seed {iteration}: {len(selected)} -> {len(retained)} channels", flush=True)
        if retained == selected:
            write_json(destination, dict(selected_windows=sorted(selected), best_solution=result["best_solution"],
                source="PyFocal catalog-depth, waveform-only, strict CC > 0.5", initial_channel_count=len(records)))
            return selected
        selected = retained
    raise RuntimeError("Catalog-depth CC screening did not converge")


def depth_plots(output, req, curves, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2 if mode == "waveforms_polarities" else 1,
        figsize=(10., 4.) if mode == "waveforms_polarities" else (6., 4.), squeeze=False, layout="constrained")
    for name, color in (("pyfocal", "C0"), ("mtuq", "C3")):
        axes[0, 0].plot([row["depth_km"] for row in curves],
            [100.*row[name]["variance_reduction"] for row in curves], "o-", color=color, label=name)
        if mode == "waveforms_polarities":
            axes[0, 1].plot([row["depth_km"] for row in curves],
                [row[name]["joint_misfit"] for row in curves], "o-", color=color, label=name)
    axes[0, 0].set(xlabel="Source depth (km)", ylabel="Waveform VR (%)", title="Same retained data at every depth")
    if mode == "waveforms_polarities":
        axes[0, 1].set(xlabel="Source depth (km)", ylabel="Joint misfit (lower is better)", title="50% waveform + 50% polarity")
    for ax in axes.flat:
        ax.legend(); ax.grid(alpha=.2); ax.set_xticks(DEPTHS)
    figure.suptitle(f"{req.event.event_id} | {mode.replace('_', ' ')} | CUS 2 s database")
    figure.savefig(output/"depth_profile.png", dpi=170); plt.close(figure)


def run_mode(mode, req, index, records_by_depth, solver, engine, points, output, seed, ray_files, polarity_data):
    output.mkdir(parents=True, exist_ok=True)
    if (output/"comparison.json").exists():
        return json.loads((output/"comparison.json").read_text())
    selected = set(seed)
    history = []
    for iteration in range(15):
        if not selected:
            raise RuntimeError("No channels survive the strict CC > 0.5 requirement in both codes")
        active_index = shared.filtered_index(index, selected)
        curves = []
        current = output/f"selection_{iteration:02d}"
        current.mkdir(exist_ok=True)
        for depth in DEPTHS:
            directory = current/f"depth_{depth:02d}km"
            directory.mkdir(exist_ok=True)
            options = dict(req.extra_options,
                selected_stations=",".join(sorted(active_index)),
                selected_windows=",".join(f"{station}:{phase}" for station, phase in sorted(selected)))
            if mode == "waveforms_polarities":
                options.update(polarity_observations_path=str(ray_files[depth]),
                               polarity_objective_mode="weighted", polarity_objective_weight="0.5")
            active_req = replace(req, event=replace(req.event, depth_km=float(depth)), extra_options=options)
            checkpoint = directory/"comparison.json"
            if checkpoint.exists():
                curves.append(json.loads(checkpoint.read_text())); continue
            print(f"{req.event.event_id} {mode} selection {iteration} depth {depth} km: {len(selected)} channels", flush=True)
            py_result = engine._run_instaseis_grid_search(active_req, directory, database=solver, window_index=active_index)
            used = {(row["station"], row["window"]) for row in py_result["used_windows"]}
            if used != selected:
                raise RuntimeError(f"Depth {depth} lost selected channels; refusing unequal-depth data")
            records = [row for row in records_by_depth[depth] if (row["station"], row["phase"]) in selected]
            data, tensors, origin, weighted, manifest, forward_error = shared.native_inputs(active_req, records)
            costs = polarity_data[depth]["costs"] if mode == "waveforms_polarities" else None
            mt_best, _, _, validation = benchmark.native_mtuq_search(data, tensors, origin, points,
                directory, engine, polarity_misfit=costs, polarity_weight=.5)
            best = py_result["best_solution"]
            py_sdr = [best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
            mt_sdr = [mt_best[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
            py_fits, py_score = benchmark.fit_records(weighted, py_sdr, best["scalar_moment_nm"], "normalized", engine)
            mt_fits, mt_score = benchmark.fit_records(weighted, mt_sdr, mt_best["scalar_moment_nm"], "raw", engine)
            np.testing.assert_allclose(py_score["variance_reduction"], best["variance_reduction"], atol=1.e-9)
            np.testing.assert_allclose(mt_score["variance_reduction"], mt_best["variance_reduction"], atol=1.e-9)
            payload = dict(depth_km=depth, station_count=len(data), channel_count=len(weighted),
                pyfocal=best | py_score, mtuq=mt_best | mt_score,
                kagan_angle_deg=benchmark.kagan_angle(py_sdr, mt_sdr, engine),
                minimum_pyfocal_correlation=min(row["correlation"] for row in py_fits),
                minimum_mtuq_correlation=min(row["correlation"] for row in mt_fits),
                maximum_relative_forward_error=forward_error, native_validation=validation,
                selected_windows=sorted(selected))
            if costs is not None:
                for name, sdr in (("pyfocal", py_sdr), ("mtuq", mt_sdr)):
                    vector_index = int(np.flatnonzero(np.all(points == np.asarray(sdr), axis=1))[0])
                    cost = float(costs[vector_index])
                    expected = .5*(1.-payload[name]["variance_reduction"])+.5*cost
                    np.testing.assert_allclose(expected, payload[name]["joint_misfit"], atol=1.e-12)
                    payload[name]["polarity_mismatch_count"] = int(polarity_data[depth]["mismatches"][vector_index])
                    payload[name]["polarity_observation_count"] = polarity_data[depth]["info"]["observation_count"]
            write_json(directory/"pyfocal_result.json", py_result)
            write_json(directory/"pyfocal_channel_fits.json", [shared.public_fit(row) for row in py_fits])
            write_json(directory/"mtuq_channel_fits.json", [shared.public_fit(row) for row in mt_fits])
            write_json(directory/"shared_channels.json", manifest)
            write_json(checkpoint, payload)
            curves.append(payload)
        best_py = min(curves, key=lambda row: score_key(row["pyfocal"], mode))
        best_mt = min(curves, key=lambda row: score_key(row["mtuq"], mode))
        py_dir = current/f"depth_{best_py['depth_km']:02d}km"
        mt_dir = current/f"depth_{best_mt['depth_km']:02d}km"
        py_fits = json.loads((py_dir/"pyfocal_channel_fits.json").read_text())
        mt_fits = json.loads((mt_dir/"mtuq_channel_fits.json").read_text())
        retained = passing_keys(py_fits) & passing_keys(mt_fits)
        history.append(dict(iteration=iteration, before=len(selected), retained=len(retained),
                            pyfocal_best_depth_km=best_py["depth_km"], mtuq_best_depth_km=best_mt["depth_km"]))
        write_json(output/"selection_history.json", history)
        if retained != selected:
            print(f"{req.event.event_id} {mode}: common best-depth CC selection {len(selected)} -> {len(retained)}", flush=True)
            selected = retained; continue
        best_py_result = json.loads((py_dir/"pyfocal_result.json").read_text())
        best_mt_result = json.loads((mt_dir/"pyfocal_result.json").read_text())
        best_mt_result.update(best_solution=best_mt["mtuq"], top_solutions=[best_mt["mtuq"]],
            implementation="native MTUQ grid_search/WaveformMisfit plus independent MTUQ first-motion radiation")
        best_mt_result["surface_time_alignment"] = dict(best_mt_result["surface_time_alignment"],
            best_solution_shifts=[dict(station=row["station"], window=row["phase"],
                shift_s=row["shift_s"], correlation=row["correlation"]) for row in mt_fits])
        best_mt_result["polarity_constraints"] = None
        for name, best_row, result in (("pyfocal", best_py, best_py_result), ("mtuq", best_mt, best_mt_result)):
            depth = best_row["depth_km"]
            options = dict(req.extra_options, selected_stations=",".join(sorted(active_index)),
                selected_windows=",".join(f"{station}:{phase}" for station, phase in sorted(selected)))
            if mode == "waveforms_polarities":
                options.update(polarity_observations_path=str(ray_files[depth]), polarity_objective_mode="weighted",
                               polarity_objective_weight="0.5")
            directory = output/f"best_{name}"
            directory.mkdir(exist_ok=True)
            options["inversion_output_dir"] = str(directory)
            active_req = replace(req, event=replace(req.event, depth_km=float(depth)), extra_options=options)
            shared.write_project(directory, active_req, result, active_index)
        angle = benchmark.kagan_angle(
            [best_py["pyfocal"][key] for key in ("strike_deg", "dip_deg", "rake_deg")],
            [best_mt["mtuq"][key] for key in ("strike_deg", "dip_deg", "rake_deg")], engine)
        payload = dict(status="complete", event_id=req.event.event_id, mode=mode,
            depths_km=list(DEPTHS), catalog_depth_km=req.event.depth_km, station_count=best_py["station_count"],
            channel_count=len(selected), selected_windows=sorted(selected), selection_history=history,
            pyfocal=best_py["pyfocal"], mtuq=best_mt["mtuq"],
            pyfocal_depth_km=best_py["depth_km"], mtuq_depth_km=best_mt["depth_km"], kagan_angle_deg=angle,
            minimum_pyfocal_correlation=best_py["minimum_pyfocal_correlation"],
            minimum_mtuq_correlation=best_mt["minimum_mtuq_correlation"], depth_results=curves,
            polarity=polarity_data[DEPTHS[0]]["info"] if mode == "waveforms_polarities" else None,
            comparison_note="Identical channels/weights at all depths and in both codes within each mode; modes may retain different channels.")
        depth_plots(output, req, curves, mode)
        # The two best codes may prefer different depths; build each independently.
        plot_rows = []
        for name, best_row, fits in (("pyfocal", best_py, py_fits), ("mtuq", best_mt, mt_fits)):
            depth = best_row["depth_km"]
            rows = [row for row in records_by_depth[depth] if (row["station"], row["phase"]) in selected]
            active_req = replace(req, event=replace(req.event, depth_km=float(depth)))
            _, _, _, weighted, _, _ = shared.native_inputs(active_req, rows)
            sdr = [best_row[name][key] for key in ("strike_deg", "dip_deg", "rake_deg")]
            rebuilt, score = benchmark.fit_records(weighted, sdr, best_row[name]["scalar_moment_nm"],
                                                  "normalized" if name == "pyfocal" else "raw", engine)
            plot_rows.append(rebuilt)
        display_req = replace(req, event=replace(req.event, depth_km=float(best_py["depth_km"])))
        shared.plot_mode(output, display_req, payload["pyfocal"], payload["mtuq"], plot_rows[0], plot_rows[1],
                         f"{mode} | Py depth {best_py['depth_km']} / MTUQ depth {best_mt['depth_km']} km")
        write_json(output/"comparison.json", payload)
        return payload
    raise RuntimeError("Common CC mask did not converge after 15 depth-grid iterations")


def run_event(root, output, database, step, taup_path, original_comparison):
    output.mkdir(parents=True, exist_ok=True)
    req = shared.request_for(root, output, database, step)
    engine = InversionEngine(); solver = shared.CachedSolver(instaseis.open_db(str(database)), database)
    preparation = original_comparison/"all_windows"
    if not (preparation/"window_index.json").exists():
        preparation = output/"all_windows"; preparation.mkdir(exist_ok=True)
        engine._write_config(req, preparation)
        message = engine._window_waveforms(req, preparation)
        if not message.startswith("Windowing complete"):
            raise RuntimeError(message)
    if (output/"catalog_seed.json").exists():
        index = json.loads((preparation/"window_index.json").read_text())
        seed = {tuple(row) for row in json.loads((output/"catalog_seed.json").read_text())["selected_windows"]}
    else:
        index, all_records = shared.prepare_records(req, preparation, solver, engine)
        seed = seed_selection(req, index, all_records, solver, engine, output, original_comparison)
    points = benchmark.grid_points(engine, step)
    model = TauPyModel(str(taup_path))
    source = root/"polarity/accepted_polarities.json"
    observations = [PolarityObservation(**item) for item in json.loads(source.read_text())]
    records, ray_files, polarity = {}, {}, {}
    for depth in DEPTHS:
        directory = output/"depth_inputs"/f"depth_{depth:02d}km"
        directory.mkdir(parents=True, exist_ok=True)
        active_index = shared.filtered_index(index, seed)
        write_json(directory/"window_index.json", active_index)
        active_req = replace(req, event=replace(req.event, depth_km=float(depth)))
        _, records[depth] = shared.prepare_records(active_req, directory, solver, engine)
        if observations:
            rays = ray_observations(observations, req.event, depth, model)
            path = directory/"polarity_observations.json"; ray_files[depth] = path
            write_json(path, [asdict(item) for item in rays])
            mismatch, info, costs = shared.polarity_grid(points, rays, active_req.event, taup_path, engine, return_weighted=True)
            polarity[depth] = dict(mismatches=mismatch, info=info, costs=costs)
            write_json(directory/"polarity_summary.json", info)
            np.savez_compressed(directory/"polarity_grid.npz", sdr_deg=points, mismatch=mismatch, weighted_mismatch=costs)
        print(f"{req.event.event_id}: cached forward/polarity inputs at {depth} km", flush=True)
    statuses = []
    for mode in ("waveforms", "waveforms_polarities"):
        try:
            if mode == "waveforms_polarities" and not observations:
                raise RuntimeError("No PhaseNet+ polarities pass the requested threshold and onset QC")
            statuses.append(run_mode(mode, req, index, records, solver, engine, points, output/mode, seed, ray_files, polarity))
        except Exception as exc:
            status = dict(event_id=req.event.event_id, mode=mode, status="failed_or_insufficient", error=str(exc))
            write_json(output/mode/"failure.json", status); statuses.append(status)
            print(status, flush=True)
    write_json(output/"event_summary.json", statuses)
    return statuses


def event_worker(arguments):
    root, output, database, step, taup_path, original = arguments
    if (output/"event_summary.json").exists():
        return json.loads((output/"event_summary.json").read_text())
    return run_event(root, output, database, step, taup_path, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--database", type=Path, default=benchmark.DATABASE)
    parser.add_argument("--step", type=float, default=5.)
    parser.add_argument("--events", default="")
    parser.add_argument("--wait-for-staging", action="store_true")
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    search = output/"depth_search"; search.mkdir(exist_ok=True)
    manifest = dict(depths_km=list(DEPTHS), database=str(args.database.resolve()), period_range_s=[2, 10],
        units="velocity (m/s)", max_distance_km=250., components=["Rayleigh Z", "Rayleigh R", "Love T"],
        reference_velocities_km_s={"Rayleigh": 3.3, "Love": 3.6}, window_before_s=15., window_after_s=20.,
        max_synthetic_shift_s=10., cc_strictly_greater_than=.5, polarity_abs_score_strictly_greater_than=.5,
        phase_probability_min=.3, polarity_onset_snr_min=2., polarity_pick_residual_limit_s=5.,
        polarity_weight=.5, waveform_weight=.5, polarity_confidence_weight="abs(score)*phase_probability",
        weighting="Inverse sqrt(total retained station waveform energy), both observations and GF", grid_step_deg=args.step,
        source_nd_sha256=hashlib.sha256((output/"cus_mean_1d.nd").read_bytes()).hexdigest(),
        selection="Catalog-depth waveform-only PyFocal seed, then common best-depth CC pruning within each mode; fixed mask at all ten depths.")
    manifest_path = search/"run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Existing depth-search settings differ; use a different output directory.")
    write_json(manifest_path, manifest)
    selected = set(args.events.split(",")) if args.events else None
    requested = [(event, label) for event, label in EVENTS if selected is None or event in selected]
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        tasks = []
        for event_id, label in requested:
            roots = list((output/"data/events").glob(f"*_{event_id}"))
            if not roots or not (roots[0]/"polarity/picking_complete.json").exists():
                raise RuntimeError("Parallel mode requires completed input staging for every requested event.")
            tasks.append((roots[0], search/event_id, args.database.resolve(), args.step,
                          output/"cus_mean_1d.npz", output/"comparisons"/event_id))
        summaries = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(event_worker, task): task[1].name for task in tasks}
            for future in as_completed(futures):
                event_id = futures[future]
                try:
                    summaries.extend(future.result())
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    summaries.append(dict(event_id=event_id, status="failed", error=str(exc)))
                write_json(search/"summary.json", summaries)
        return
    done, summaries = set(), []
    while len(done) < len(requested):
        progress = False
        for event_id, label in requested:
            if event_id in done:
                continue
            destination = search/event_id
            if (destination/"event_summary.json").exists():
                summaries.extend(json.loads((destination/"event_summary.json").read_text())); done.add(event_id); continue
            roots = list((output/"data/events").glob(f"*_{event_id}"))
            if not roots or not (roots[0]/"polarity/picking_complete.json").exists():
                continue
            print(f"\nDepth search: {label}", flush=True)
            try:
                entries = run_event(roots[0], destination, args.database.resolve(), args.step, output/"cus_mean_1d.npz",
                                    output/"comparisons"/event_id)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                entries = [dict(event_id=event_id, label=label, status="failed", error=str(exc))]
            summaries.extend(entries); done.add(event_id); progress = True
            write_json(search/"summary.json", summaries)
        if len(done) == len(requested) or not args.wait_for_staging:
            break
        staging = json.loads((output/"staging_status.json").read_text()) if (output/"staging_status.json").exists() else []
        terminal = {row["event_id"] for row in staging if row["status"] == "failed"}
        for event_id in terminal-done:
            if event_id in {row[0] for row in requested}:
                summaries.append(dict(event_id=event_id, status="staging_failed")); done.add(event_id)
        if not progress:
            time.sleep(10.)
    write_json(search/"summary.json", summaries)


if __name__ == "__main__":
    main()
