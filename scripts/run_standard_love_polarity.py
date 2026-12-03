#!/usr/bin/env python3
"""Repeat saved Standard Love windows with independent EQNet P constraints.

Raw downloads and EQNet picks are kept under polarity/standard_love_joint.
This benchmark consumes their accepted_polarities.json and retains the
nearest high-confidence picks without selecting them by mechanism agreement.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import shutil

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.paths import default_runs_root
from pyfocal.services.appraisal import WaveformAppraiser
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.polarity import (
    PolarityObservation, constrain_waveform_candidates, predicted_first_motion,
)
from pyfocal.services.project import save_project_for_inversion


BASELINE = "standard_5deg_bh_love_only_pyfk_crust1_0p1667_0p50_vel_5p688km_xcorr10s_unweighted"


class DiagnosticEngine(InversionEngine):
    def _constrain_grid_polarities(self, req, candidates):
        self.waveform_candidates = candidates
        return super()._constrain_grid_polarities(req, candidates)


def _rank(item):
    return -item["variance_reduction"], item["sum_squared_residual"]


def _comparison(sdr, observations):
    predictions = [predicted_first_motion(*sdr, item.azimuth_deg, item.takeoff_angle_deg)
                   for item in observations]
    return {
        "sdr": list(sdr), "agreement_count": sum(a == b.sign for a, b in zip(predictions, observations)),
        "observation_count": len(observations),
        "predictions": [{"station": item.station, "observed_sign": item.sign,
                         "predicted_sign": prediction}
                        for item, prediction in zip(observations, predictions)],
    }


def plot_raw_picks(root, output_dir, observations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy import read, UTCDateTime

    source = root/"polarity/standard_love_joint/polarity_qc.json"
    if not source.exists():
        return
    metadata = {row["station"]: row for row in json.loads(source.read_text())}
    items = sorted(observations, key=lambda item: item.distance_deg)
    figure, axes = plt.subplots(1, len(items), figsize=(12., 2.9), squeeze=False, layout="constrained")
    for ax, item in zip(axes.flat, items):
        row = metadata[item.station]
        trace = next(tr for tr in read(row["input_file"]) if tr.stats.channel.endswith("Z")).copy()
        pick = UTCDateTime(item.pick_time_utc)
        noise = trace.slice(pick-1., pick-.2).data
        trace.trim(pick-1., pick+1.)
        data = np.asarray(trace.data, dtype=float)-float(np.mean(noise))
        data /= max(float(np.max(np.abs(data))), 1.e-30)
        ax.plot(trace.times()+float(trace.stats.starttime-pick), data, color="black", lw=.8)
        ax.axvline(0., color="C0", ls="--", lw=.8)
        ax.axhline(0., color="0.7", lw=.5)
        ax.set(xlim=(-1., 1.), ylim=(-1.1, 1.1), xlabel="Time relative to P pick (s)")
        ax.set_title(f"{item.station} | {item.distance_deg:.2f} deg | {'UP' if item.sign>0 else 'DOWN'}", fontsize=10)
        ax.grid(alpha=.15)
    figure.suptitle("Standard IL: independent P polarities | raw counts, no filtering or response removal", fontsize=11)
    figure.savefig(output_dir/"raw_polarity_picks.png", dpi=180, facecolor="white")
    plt.close(figure)


def plot_fits(event_root, output_dir, result, solver, engine, observations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy.imaging.beachball import beach

    dataset = WaveformAppraiser(engine).build(event_root, inversion_dir=output_dir, forward_solver=solver)
    best = result["best_solution"]
    rate = engine._grid_fit_sample_rate_hz(dataset.request)
    rows = []
    energy = residual = 0.
    for record in sorted(dataset.records, key=lambda item: item.distance_deg):
        syn, obs, delta = engine._resample_grid_fit_data(
            record.synthetic[:, None], record.observed, record.delta_s, rate, np)
        shifted = engine._shift_fixed_support(syn[:, 0], int(round(record.initial_shift_s / delta)), np)
        e = float(obs @ obs)
        sse = float((obs-shifted) @ (obs-shifted))
        energy += e; residual += sse
        rows.append((record, obs, shifted, delta, 1.-sse/e))
    vr = 1.-residual/energy
    if abs(vr-best["variance_reduction"]) > 1.e-8:
        raise RuntimeError(f"Plotted fixed-support VR {vr} differs from inversion VR {best['variance_reduction']}.")
    figure = plt.figure(figsize=(13.0, 11.0), layout="constrained")
    grid = figure.add_gridspec(5, 3, height_ratios=[1.7, 1., 1., 1., 1.])
    for column, (title, sdr, color) in enumerate([
        ("Original Love-only", (115., 55., 175.), "0.45"),
        ("Exact P-T flip", (115., 55., -5.), "C0"),
        ("Love + P polarities", tuple(best[key] for key in ("strike_deg", "dip_deg", "rake_deg")), "C3"),
    ]):
        ax = figure.add_subplot(grid[0, column])
        ax.add_collection(beach(sdr, xy=(0., 0.), width=150., facecolor=color, linewidth=.8))
        ax.set(xlim=(-100., 100.), ylim=(-105., 105.), aspect="equal")
        ax.axis("off")
        comparison = _comparison(sdr, observations)
        ax.set_title(f"{title}\nSDR {sdr[0]:.0f}/{sdr[1]:.0f}/{sdr[2]:.0f}", fontsize=11)
        ax.text(0., -90., f"P agreement {comparison['agreement_count']}/{len(observations)}", ha="center", fontsize=10)
    for index, (record, obs, syn, delta, trace_vr) in enumerate(rows):
        ax = figure.add_subplot(grid[1+index//3, index%3])
        scale = max(float(np.max(np.abs(obs))), float(np.max(np.abs(syn))), 1.e-30)
        time = np.arange(len(obs))*delta
        ax.plot(time, obs/scale, color="black", lw=.75, label="Observed velocity")
        ax.plot(time, syn/scale, color="C3", lw=.85, label="Best synthetic")
        ax.set(xlim=(0., 35.), ylim=(-1.1, 1.1))
        ax.set_title(f"{record.station} | {record.distance_deg:.2f} deg\n"
                     f"shift {record.initial_shift_s:+.1f} s; VR {trace_vr*100:.1f}%", fontsize=9)
        ax.grid(alpha=.2)
        if index >= len(rows)-3:
            ax.set_xlabel("Time after Love window start (s)")
        if index == 0:
            ax.legend(loc="upper left", fontsize=6)
    figure.suptitle(
        "Standard, Illinois | 2023-11-15 | Love velocity + independent P polarities\n"
        f"2-6 s; PyFK/CRUST1.0; depth {result['source_depth_km']:.3f} km; +/-10 s; "
        f"Mw {best['moment_magnitude']:.2f}; full-window VR {vr*100:.1f}%", fontsize=12)
    figure.savefig(output_dir/"waveform_fit_with_polarities.png", dpi=180, facecolor="white")
    plt.close(figure)
    (output_dir/"waveform_fit_metrics.json").write_text(json.dumps({
        "waveform_variance_reduction": vr,
        "sample_rate_hz": rate,
        "shift_edges": "Zero-filled synthetic, all observed samples retained.",
        "station_metrics": [{"station": row[0].station, "shift_s": row[0].initial_shift_s,
                             "variance_reduction": row[4]} for row in rows],
    }, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-root", type=Path, default=default_runs_root()/"events/20231115T104155_us6000lnhy")
    parser.add_argument("--output-name", default="standard_love_2_6s_velocity_polarity_constrained")
    parser.add_argument("--polarities", type=Path)
    parser.add_argument("--minimum-phase-probability", type=float, default=.6)
    parser.add_argument("--maximum-polarity-distance-deg", type=float, default=1.)
    args = parser.parse_args()
    root = args.event_root.expanduser().resolve()
    baseline = root/"inversion"/BASELINE
    source = args.polarities or root/"polarity/standard_love_joint/accepted_polarities.json"
    all_picks = [PolarityObservation(**item) for item in json.loads(source.read_text())]
    picks = [item for item in all_picks if item.phase_probability >= args.minimum_phase_probability
             and item.distance_deg is not None and item.distance_deg <= args.maximum_polarity_distance_deg]
    if not picks:
        raise RuntimeError("No independent P picks pass the conservative joint-inversion selection.")
    output = root/"inversion"/args.output_name
    if (output/"results.json").exists():
        raise RuntimeError(f"Refusing to overwrite existing inversion: {output}")
    output.mkdir(parents=True, exist_ok=True)
    picks_path = output/"accepted_polarities.json"
    picks_path.write_text(json.dumps([asdict(item) for item in picks], indent=2)+"\n")
    config = json.loads((baseline/"config.json").read_text())
    options = config["extra_options"]
    options.update({"polarity_observations_path": str(picks_path), "polarity_maximum_mismatches": "0",
                    "grid_reference_sdr": "115,55,175;115,55,-5"})
    event = dict(config["event"])
    event["origin_time"] = datetime.fromisoformat(event["origin_time"])
    request = InversionRequest(event=SeismicEvent(**event), event_root=root, method=config["method"],
                               velocity_model=config["velocity_model"], frequency_band=config["frequency_band"],
                               extra_options=options)
    index = json.loads((baseline/"window_index.json").read_text())
    for station, entry in index.items():
        for phase in InversionEngine._WINDOW_COMPONENTS:
            if phase not in entry:
                continue
            old = InversionEngine._window_path(baseline, station, phase, entry[phase])
            destination = output/"windows"/station/f"{phase}.sac"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, destination)
            entry[phase] = str(destination)
    (output/"window_index.json").write_text(json.dumps(index, indent=2)+"\n")
    engine = DiagnosticEngine()
    engine._write_config(request, output)
    solver = engine._open_forward_solver(request)
    print(f"Generating PyFK Greens and searching {len(index)} Love windows with {len(picks)} P polarities.", flush=True)
    result = engine._run_instaseis_grid_search(request, output, database=solver, window_index=index)
    result["benchmark"] = {
        "original_inversion_dir": str(baseline), "original_polarity_file": str(source),
        "polarity_selection": {"minimum_phase_probability": args.minimum_phase_probability,
                               "maximum_distance_deg": args.maximum_polarity_distance_deg},
        "windowing": "Unchanged copies of the saved Love-only velocity windows; no P waveform misfit.",
        "baseline_comparison": "The current audited engine also records its unconstrained best on the same grid.",
    }
    best_sdr = tuple(result["best_solution"][key] for key in ("strike_deg", "dip_deg", "rake_deg"))
    result["polarity_comparison"] = {
        "original_love_solution": _comparison((115., 55., 175.), picks),
        "exact_pt_flip": _comparison((115., 55., -5.), picks),
        "joint_solution": _comparison(best_sdr, picks),
    }
    (output/"results.json").write_text(json.dumps(result, indent=2)+"\n")
    sensitivity, details = constrain_waveform_candidates(engine.waveform_candidates, all_picks)
    details["caution"] = (
        "Diagnostic only: includes a lower-confidence distant EQNet pick not used in the preferred run. "
        "At CCM the raw trace has an earlier emergent rise before the picked negative pulse; "
        "that automated down polarity is not a visually confirmed first motion."
    )
    details["best_solution"] = min(sensitivity, key=_rank)
    details["original_love_solution"] = _comparison((115., 55., 175.), all_picks)
    details["exact_pt_flip"] = _comparison((115., 55., -5.), all_picks)
    (output/"four_pick_sensitivity.json").write_text(json.dumps(details, indent=2)+"\n")
    project = save_project_for_inversion(output, name="Standard IL: Love 2-6 s + P polarities")
    plot_fits(root, output, result, solver, engine, picks)
    plot_raw_picks(root, output, picks)
    print(json.dumps({"best_solution": result["best_solution"],
                      "unconstrained_best_solution": result["polarity_constraints"]["unconstrained_best_solution"],
                      "reference_solutions": result["reference_solutions"],
                      "four_pick_solution": details["best_solution"],
                      "project": str(project.path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
