#!/usr/bin/env python3
"""Validate and summarize the matched nine-event depth-test outputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import numpy as np

from stage_illinois_candidates import DEFAULT_OUTPUT, EVENTS, ROOT, write_json


def validate_result(result, directory):
    assert result["depths_km"] == list(range(3, 31, 3))
    assert len(result["depth_results"]) == 10
    assert result["minimum_pyfocal_correlation"] > .5
    assert result["minimum_mtuq_correlation"] > .5
    mask = {tuple(row) for row in result["selected_windows"]}
    for depth in result["depth_results"]:
        assert {tuple(row) for row in depth["selected_windows"]} == mask
        assert depth["maximum_relative_forward_error"] < 1.e-10
        assert depth["native_validation"]["profile_vs_native_max_absolute_error"] < 1.e-8
        assert depth["native_validation"]["level0_vs_level2_best_absolute_error"] < 1.e-8
    for name in ("pyfocal", "mtuq"):
        index = json.loads((directory/f"best_{name}/window_index.json").read_text())
        actual = {(station, phase) for station, entry in index.items() for phase in
                  ("Regional_z", "Regional_r", "Regional_t") if phase in entry}
        assert actual == mask
        assert all(Path(entry[phase]).exists() for entry in index.values()
                   for phase in ("Regional_z", "Regional_r", "Regional_t") if phase in entry)
        solution = result[name]
        assert np.isfinite(solution["moment_magnitude"])
        assert solution["sample_count"] == 71*len(mask)
        assert np.isclose(solution["normalized_rms"],
                          np.sqrt(solution["sum_squared_residual"]/solution["sample_count"]))
        if result["mode"] == "waveforms_polarities":
            expected = .5*(1.-solution["variance_reduction"])+.5*solution["polarity_misfit"]
            assert abs(expected-solution["joint_misfit"]) < 1.e-12


def short_solution(solution):
    return "/".join(f"{solution[key]:g}" for key in ("strike_deg", "dip_deg", "rake_deg"))


def make_figures(search, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach

    figure = plt.figure(figsize=(12., 16.), layout="constrained")
    grid = figure.add_gridspec(len(EVENTS)+1, 3, width_ratios=(1.05, 2., 2.), height_ratios=[.35]+[1.]*len(EVENTS))
    for column, title in enumerate(("Event / retained channels", "Waveforms only: PyFocal | MTUQ", "Waveforms + P: PyFocal | MTUQ")):
        ax = figure.add_subplot(grid[0, column]); ax.axis("off"); ax.text(.5, .5, title, ha="center", fontweight="bold", fontsize=10)
    for index, (event_id, label) in enumerate(EVENTS, 1):
        ax = figure.add_subplot(grid[index, 0]); ax.axis("off")
        count_text = []
        for mode, short in (("waveforms", "WF"), ("waveforms_polarities", "WF+P")):
            result = rows.get((event_id, mode))
            if result:
                count_text.append(f"{short}: {result['station_count']} stations / {result['channel_count']} channels")
        ax.text(0., .65, label+"\n"+event_id, fontsize=10, fontweight="bold")
        ax.text(0., .22, "\n".join(count_text), fontsize=8)
        if event_id == "us6000lnhy":
            ax.text(0., .05, "Amplitude-scale warning: DEC05", fontsize=7, color="C3")
        for column, mode in enumerate(("waveforms", "waveforms_polarities"), 1):
            result = rows.get((event_id, mode))
            if not result:
                ax = figure.add_subplot(grid[index, column]); ax.axis("off"); ax.text(.5, .5, "No completed result", ha="center")
                continue
            inner = grid[index, column].subgridspec(1, 2)
            for subcolumn, (name, color) in enumerate((("pyfocal", "C0"), ("mtuq", "C3"))):
                ax = figure.add_subplot(inner[0, subcolumn]); solution = result[name]
                sdr = [solution[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
                ax.add_collection(beach(sdr, xy=(0, 0), width=140, facecolor=color, linewidth=.6))
                ax.set(xlim=(-100, 100), ylim=(-120, 125), aspect="equal"); ax.axis("off")
                depth = result[f"{name}_depth_km"]
                ax.text(0., 105., short_solution(solution), ha="center", fontsize=8)
                detail = f"{depth:g} km | Mw {solution['moment_magnitude']:.2f}\nVR {100*solution['variance_reduction']:.1f}%"
                if mode == "waveforms_polarities":
                    detail += f" | P {solution['polarity_observation_count']-solution['polarity_mismatch_count']}/{solution['polarity_observation_count']}"
                ax.text(0., -92., detail, ha="center", va="top", fontsize=7.5)
    figure.suptitle("Illinois candidate earthquakes | common CUS 2 s database | 2-10 s velocity\n"
                    "Depths 3-30 km; strict shared CC > 0.5; joint ranking uses 50% waveform + 50% polarity misfit", fontsize=12)
    figure.savefig(search/"mechanism_overview.png", dpi=170, facecolor="white"); plt.close(figure)

    for mode in ("waveforms", "waveforms_polarities"):
        figure, axes = plt.subplots(3, 3, figsize=(13., 10.), layout="constrained")
        for ax, (event_id, label) in zip(axes.flat, EVENTS):
            result = rows.get((event_id, mode))
            ax.set_title(label, fontsize=10)
            if result is None:
                ax.text(.5, .5, "No result", transform=ax.transAxes); continue
            for name, color, linestyle in (("pyfocal", "C0", "-"), ("mtuq", "C3", "--")):
                depths = [row["depth_km"] for row in result["depth_results"]]
                values = [row[name]["joint_misfit"] if mode == "waveforms_polarities"
                          else 100*row[name]["variance_reduction"] for row in result["depth_results"]]
                ax.plot(depths, values, marker="o", linestyle=linestyle, color=color, ms=3, label=name)
            ax.grid(alpha=.2); ax.set_xlabel("Depth (km)")
            ax.set_ylabel("Joint misfit (lower is better)" if mode == "waveforms_polarities" else "Waveform VR (%)")
        axes[0, 0].legend(fontsize=8)
        figure.suptitle(f"{mode.replace('_', ' ').title()} | fixed data/weights at all depths within each event", fontsize=13)
        figure.savefig(search/f"{mode}_depth_overview.png", dpi=160); plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    root = args.output.expanduser().resolve(); search = root/"depth_search"
    rows, failures = {}, []
    for event_id, label in EVENTS:
        for mode in ("waveforms", "waveforms_polarities"):
            directory = search/event_id/mode
            if (directory/"comparison.json").exists():
                result = json.loads((directory/"comparison.json").read_text())
                validate_result(result, directory)
                rows[event_id, mode] = result
            elif (directory/"failure.json").exists():
                failures.append(json.loads((directory/"failure.json").read_text()))
    if args.require_complete and len(rows)+len(failures) != 18:
        raise RuntimeError(f"Only {len(rows)} completed modes and {len(failures)} recorded failures; 18 requested.")
    write_json(search/"summary.json", list(rows.values())+failures)
    sensitivity = {}
    sensitivity_root = root/"response_sensitivity/us6000lnhy_without_DEC05_waveforms"
    for mode in ("waveforms", "waveforms_polarities"):
        directory = sensitivity_root/mode
        if (directory/"comparison.json").exists():
            result = json.loads((directory/"comparison.json").read_text())
            validate_result(result, directory)
            sensitivity[mode] = result
    manifest = json.loads((search/"run_manifest.json").read_text())
    versions = {name: importlib.metadata.version(name) for name in ("mtuq", "pyfocal", "obspy", "numpy", "scipy", "instaseis")}
    checkout = ROOT/".cache/mtuq-benchmark/mtuq"
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    patch = subprocess.check_output(["git", "-C", str(checkout), "diff", "--", "mtuq/misfit/waveform/level2.py"], text=True)
    (search/"mtuq_level2_support_fix.patch").write_text(patch)
    checkpoint = ROOT/"pyfocal_runs/cache/eqnet/PhaseNet-Plus-v1-model_99.pth"
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    write_json(search/"provenance.json", dict(settings=manifest, versions=versions, mtuq_commit=commit,
               phase_net_plus_checkpoint=str(checkpoint), phase_net_plus_checkpoint_sha256=checkpoint_hash,
               completed_event_modes=len(rows), failed_event_modes=failures,
               standard_response_sensitivity=str(sensitivity_root) if sensitivity else None))
    lines = ["ILLINOIS CANDIDATE EARTHQUAKES: PYFOCAL / MTUQ DEPTH SEARCH", "",
        "CUS 1-D AxiSEM/Instaseis 2 s database; velocity, 2-10 s, <250 km; depths 3:3:30 km.",
        "Rayleigh Z/R: distance/3.3 km/s; Love T: distance/3.6 km/s; -15/+20 s windows; +/-10 s shifts.",
        "Identical data and station weights between codes, and fixed channels/weights across depths within each mode.",
        "Catalog-depth waveform-only CC screening initializes selection; best-depth common CC pruning follows.",
        "Every retained channel has signed normalized waveform CC >0.5 at both codes' optima.",
        "Joint objective: J=0.5*(1-waveform VR)+0.5*weighted P mismatch, with q=abs(score)*P(P).",
        "Wrong sign penalty=1; nodal penalty=0.5; waveform VR is never relabeled joint reduction.", ""]
    for event_id, label in EVENTS:
        lines.extend([label+" ["+event_id+"]", "-"*70])
        for mode in ("waveforms", "waveforms_polarities"):
            result = rows.get((event_id, mode))
            if result is None:
                lines.append(mode+": not completed; see failure/progress files."); continue
            lines.append(f"{mode}: {result['station_count']} station IDs, {result['channel_count']} retained channels")
            for name in ("pyfocal", "mtuq"):
                solution = result[name]
                line = (f"  {name:7s}: SDR {short_solution(solution):>14s}; depth {result[f'{name}_depth_km']:2g} km; "
                        f"Mw {solution['moment_magnitude']:.2f}; waveform VR {100*solution['variance_reduction']:.2f}%")
                if mode == "waveforms_polarities":
                    line += f"; joint J {solution['joint_misfit']:.4f}; P {solution['polarity_observation_count']-solution['polarity_mismatch_count']}/{solution['polarity_observation_count']}"
                lines.append(line)
            lines.append(f"  Kagan angle {result['kagan_angle_deg']:.3f} deg; min CC {result['minimum_pyfocal_correlation']:.3f}/{result['minimum_mtuq_correlation']:.3f}")
            for name in ("pyfocal", "mtuq"):
                if result[f"{name}_depth_km"] in (3, 30):
                    lines.append(f"  CAUTION: {name} optimum is at a depth-search boundary.")
            if result["station_count"] < 4:
                lines.append("  CAUTION: fewer than four retained station IDs; strong mechanism/depth ambiguity.")
            if result.get("polarity") and result["polarity"]["observation_count"] < 4:
                lines.append("  CAUTION: fewer than four accepted automatic P polarities.")
        if event_id == "usb000ksfx":
            lines.append("CAUTION: Lyons catalog depth is near 1 km, outside this search; possible anthropogenic/non-DC source.")
        if event_id == "us6000lnhy":
            lines.append("CAUTION: GS.DEC05 response-corrected amplitudes are thousands of times smaller than nearby sensors.")
            lines.append("This drives the requested all-station result toward Mw 1 and only ~3% VR despite good normalized CC.")
            lines.append("Do not interpret this mechanism as reliable. A separately labeled no-DEC05 waveform sensitivity is in ../response_sensitivity/.")
        if event_id == "nm606701":
            lines.append("CAUTION: some Z3 station IDs have nearly identical catalog coordinates; IDs are not independent azimuths.")
        lines.append("")
    if sensitivity:
        lines.extend(["STANDARD AMPLITUDE-SCALE SENSITIVITY (NOT A PRIMARY REQUESTED TEST)", "",
            "Only GS.DEC05.01 waveforms are excluded; all accepted raw P measurements stay unchanged.",
            "A response/data scale problem is suspected, not proven. No arbitrary amplitude rescaling was applied."])
        for mode, result in sensitivity.items():
            lines.append(f"{mode}: {result['station_count']} station IDs, {result['channel_count']} channels")
            for name in ("pyfocal", "mtuq"):
                solution = result[name]
                lines.append(f"  {name:7s}: SDR {short_solution(solution)}; {result[f'{name}_depth_km']:g} km; "
                             f"Mw {solution['moment_magnitude']:.2f}; waveform VR {100*solution['variance_reduction']:.2f}%")
            lines.append(f"  Kagan angle {result['kagan_angle_deg']:.3f} deg")
        lines.extend([f"Sensitivity fits/projects: {sensitivity_root}", ""])
    lines.extend(["INTERPRETATION", "",
        "These are in-sample, model-dependent tests, not independently validated or unique mechanisms.",
        "Data-dependent CC rejection raises fit scores. Modes can retain different channels, so compare VR with care.",
        "Station balancing prevents amplitude dominance but is not a substitute for noise/model uncertainty.",
        "The shortest requested period is at the database's 2 s dominant-period scale.",
        "At very short distances these timed regional component windows can also contain body waves.",
        "Only synthetic traces shift; full observed support is retained with zero-filled synthetic edges.",
        "PyFocal uses normalized correlation peaks; MTUQ retains native raw-correlation peak alignment.",
        "P picks are automatic; manual review and depth/model/selection sensitivity remain necessary.", "",
        "FILES", "",
        "<event>/<mode>/depth_profile.png: depth curves", "<event>/<mode>/waveform_fits_*.png: best-depth fits",
        "<event>/<mode>/best_pyfocal/project.pyfocal.json: PyFocal GUI project",
        "<event>/<mode>/best_mtuq/project.pyfocal.json: native MTUQ solution imported for GUI appraisal",
        "GUI reruns use PyFocal, not MTUQ; use the comparison script to repeat native MTUQ runs."])
    (search/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    make_figures(search, rows)
    print(f"Validated {len(rows)}/18 event modes; {len(failures)} recorded failures. Report: {search/'RESULTS.txt'}")


if __name__ == "__main__":
    main()
