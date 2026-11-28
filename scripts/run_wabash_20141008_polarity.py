#!/usr/bin/env python3
"""EQNet PhaseNet+ first-motion inversion for the 2014 Wabash event."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyfocal.paths import default_runs_root
from pyfocal.services.polarity import PolarityObservation, grid_search_polarities
from pyfocal.utils.project_layout import read_event_metadata


EVENT_ROOT = default_runs_root() / "events" / "20141008T113828_gamma20141008a"
EQNET_ROOT = (
    Path(os.environ["PYFOCAL_EQNET_ROOT"]).expanduser()
    if os.environ.get("PYFOCAL_EQNET_ROOT") else None
)
EQNET_PYTHON = Path(os.environ.get("PYFOCAL_EQNET_PYTHON") or sys.executable).expanduser()
CHECKPOINT_URL = (
    "https://github.com/AI4EPS/models/releases/download/"
    "PhaseNet-Plus-v1/model_99.pth"
)


def _location_text(location: str) -> str:
    return location if location else "--"


def _station_key(network: str, station: str, location: str) -> str:
    return f"{network}.{station}.{_location_text(location)}"


def _complete_family(stream, network: str, station: str, location: str, family: str):
    selected = stream.select(
        network=network,
        station=station,
        location=location,
        channel=f"{family}?",
    )
    by_component: dict[str, Any] = {}
    for trace in selected:
        component = str(trace.stats.channel)[-1].upper()
        if component not in {"E", "N", "Z", "1", "2", "3"}:
            continue
        previous = by_component.get(component)
        if previous is None or int(trace.stats.npts) > int(previous.stats.npts):
            by_component[component] = trace
    component_set = (
        ("E", "N", "Z")
        if all(component in by_component for component in ("E", "N", "Z"))
        else ("1", "2", "Z")
        if all(component in by_component for component in ("1", "2", "Z"))
        else ("1", "2", "3")
        if all(component in by_component for component in ("1", "2", "3"))
        else None
    )
    if component_set is None:
        return None
    return [by_component[component].copy() for component in component_set]


def stage_eqnet_inputs(
    event_root: Path,
    *,
    before_origin_s: float = 20.0,
    after_origin_s: float = 45.0,
) -> tuple[Path, list[dict[str, Any]]]:
    from obspy import Stream, UTCDateTime, read, read_inventory

    event = read_event_metadata(event_root)
    if event is None:
        raise RuntimeError(f"Missing event metadata under {event_root}.")
    origin = UTCDateTime(event.origin_time)
    raw_path = event_root / "waveforms" / "raw" / "waveforms.mseed"
    inventory_path = event_root / "waveforms" / "raw" / "stations.xml"
    stream = read(str(raw_path))
    inventory = read_inventory(str(inventory_path))

    output_dir = event_root / "polarity" / "eqnet" / "input"
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = sorted(
        {
            (
                str(trace.stats.network),
                str(trace.stats.station),
                str(trace.stats.location),
            )
            for trace in stream
            if str(trace.stats.channel)[:2] in {"BH", "HH"}
        }
    )
    manifest: list[dict[str, Any]] = []
    input_paths: list[Path] = []
    for network, station, location in groups:
        family = None
        traces = None
        for candidate in ("BH", "HH"):
            traces = _complete_family(
                stream,
                network,
                station,
                location,
                candidate,
            )
            if traces is not None:
                family = candidate
                break
        if traces is None or family is None:
            continue
        staged = Stream(traces=traces)
        staged.merge(method=1, fill_value="latest")
        staged.trim(
            origin - float(before_origin_s),
            origin + float(after_origin_s),
            pad=True,
            fill_value=0,
            nearest_sample=False,
        )
        vertical = next(
            (
                trace
                for trace in staged
                if str(trace.stats.channel)[-1].upper() in {"Z", "3"}
            ),
            None,
        )
        if vertical is None:
            continue
        orientation_corrected = False
        orientation_dip = None
        try:
            orientation = inventory.get_orientation(
                vertical.id,
                datetime=origin,
            )
            orientation_dip = float(orientation["dip"])
            if orientation_dip > 45.0:
                vertical.data = -vertical.data
                orientation_corrected = True
        except Exception:
            pass

        sensitivity_value = None
        response_sign_corrected = False
        try:
            sensitivity_value = float(inventory.get_response(vertical.id, origin).instrument_sensitivity.value)
            if math.isfinite(sensitivity_value) and sensitivity_value < 0.0:
                vertical.data = -vertical.data.astype("float64")
                response_sign_corrected = True
        except Exception:
            pass

        filename = (
            f"{network}.{station}.{_location_text(location)}.{family}.mseed"
        )
        path = output_dir / filename
        staged.write(str(path), format="MSEED")
        coordinates = inventory.get_coordinates(vertical.id, origin)
        eqnet_station_id = f"{network}.{station}.{location}.{family}"
        item = {
            "station": _station_key(network, station, location),
            "network": network,
            "station_code": station,
            "location": location,
            "channel_family": family,
            "vertical_channel": str(vertical.stats.channel),
            "eqnet_station_id": eqnet_station_id,
            "input_file": str(path.resolve()),
            "latitude": float(coordinates["latitude"]),
            "longitude": float(coordinates["longitude"]),
            "elevation_m": float(coordinates.get("elevation", 0.0)),
            "vertical_dip_deg": orientation_dip,
            "vertical_sign_flipped_to_positive_up": orientation_corrected,
            "vertical_response_sensitivity": sensitivity_value,
            "vertical_response_sign_flipped": response_sign_corrected,
        }
        manifest.append(item)
        input_paths.append(path.resolve())

    if not input_paths:
        raise RuntimeError("No complete BH/HH three-component stations were staged.")
    list_path = output_dir.parent / "input_files.txt"
    list_path.write_text(
        "\n".join(str(path) for path in input_paths) + "\n",
        encoding="utf-8",
    )
    (output_dir.parent / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return list_path, manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def ensure_checkpoint(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print(f"Downloading official PhaseNet+ checkpoint to {path}")
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            urllib.request.urlretrieve(CHECKPOINT_URL, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return _sha256(path)


def pick_checkpoint_sha256(picks_path: Path) -> str | None:
    """Return the checkpoint digest recorded when these picks were generated."""
    metadata = picks_path.with_suffix(".metadata.json")
    if metadata.is_file():
        return json.loads(metadata.read_text(encoding="utf-8")).get("checkpoint_sha256")
    return None


def run_eqnet(
    *,
    eqnet_python: Path,
    eqnet_root: Path | None,
    checkpoint: Path,
    data_list: Path,
    output: Path,
    highpass_hz: float,
    device: str,
    force: bool,
) -> None:
    if output.is_file() and not force:
        print(f"Using existing EQNet picks: {output}")
        return
    if not eqnet_python.is_file():
        raise RuntimeError(f"EQNet Python executable not found: {eqnet_python}")
    if not checkpoint.is_file():
        ensure_checkpoint(checkpoint)
    adapter = Path(__file__).with_name("eqnet_phaseplus_predict.py")
    runtime_dir = output.parent / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TMPDIR"] = str(runtime_dir)
    env["MPLCONFIGDIR"] = str(runtime_dir / "matplotlib")
    (runtime_dir / "matplotlib").mkdir(parents=True, exist_ok=True)
    command = [
        str(eqnet_python),
        str(adapter),
        "--checkpoint",
        str(checkpoint),
        "--data-list",
        str(data_list),
        "--output",
        str(output),
        "--device",
        device,
        "--highpass-hz",
        str(highpass_hz),
        "--min-phase-probability",
        "0.1",
    ]
    if eqnet_root is not None:
        command.extend(["--eqnet-root", str(eqnet_root.expanduser().resolve())])
    subprocess.run(command, check=True, env=env)


def _first_p_arrival(model, depth_km: float, distance_deg: float):
    phases = ("P", "p", "Pn", "Pg")
    arrivals = model.get_travel_times(
        source_depth_in_km=float(depth_km),
        distance_in_degree=max(1.0e-4, float(distance_deg)),
        phase_list=list(phases),
    )
    if not arrivals:
        arrivals = model.get_travel_times(
            source_depth_in_km=float(depth_km),
            distance_in_degree=max(1.0e-4, float(distance_deg)),
        )
    p_arrivals = [
        arrival
        for arrival in arrivals
        if str(arrival.name).upper().startswith("P")
        or str(arrival.name).lower() == "p"
    ]
    if not p_arrivals:
        raise RuntimeError("TauP returned no P arrival for this source-receiver geometry.")
    return min(p_arrivals, key=lambda arrival: float(arrival.time))


def _trace_snr(path: Path, pick_time, highpass_hz: float = 1.0) -> float | None:
    import numpy as np
    from obspy import read

    stream = read(str(path))
    vertical = next(
        (
            trace
            for trace in stream
            if str(trace.stats.channel)[-1].upper() in {"Z", "3"}
        ),
        None,
    )
    if vertical is None:
        return None
    work = vertical.copy()
    try:
        work.detrend("demean")
        work.taper(max_percentage=0.05, type="hann")
        if highpass_hz > 0.0:
            work.filter(
                "highpass",
                freq=float(highpass_hz),
                corners=2,
                zerophase=True,
            )
    except Exception:
        return None
    noise = work.slice(pick_time - 3.0, pick_time - 0.4)
    signal = work.slice(pick_time, pick_time + 1.5)
    if len(noise.data) < 4 or len(signal.data) < 4:
        return None
    noise_rms = float(np.sqrt(np.mean(np.asarray(noise.data, dtype=float) ** 2)))
    signal_rms = float(np.sqrt(np.mean(np.asarray(signal.data, dtype=float) ** 2)))
    if not math.isfinite(noise_rms) or noise_rms <= 0.0:
        return None
    snr = signal_rms / noise_rms
    return snr if math.isfinite(snr) else None


def select_polarities(
    event_root: Path,
    manifest: list[dict[str, Any]],
    picks_path: Path,
    *,
    taup_model_name: str,
    maximum_pick_residual_s: float,
    minimum_phase_probability: float,
    minimum_polarity_confidence: float,
    minimum_snr: float,
) -> tuple[list[PolarityObservation], list[dict[str, Any]]]:
    from obspy import UTCDateTime
    from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
    from obspy.taup import TauPyModel

    event = read_event_metadata(event_root)
    if event is None:
        raise RuntimeError(f"Missing event metadata under {event_root}.")
    origin = UTCDateTime(event.origin_time)
    model = TauPyModel(model=taup_model_name)
    with picks_path.open(newline="", encoding="utf-8") as handle:
        picks = list(csv.DictReader(handle))
    p_by_station: dict[str, list[dict[str, str]]] = {}
    for pick in picks:
        if str(pick.get("phase_type", "")).upper() != "P":
            continue
        p_by_station.setdefault(str(pick.get("station_id", "")), []).append(pick)

    accepted: list[PolarityObservation] = []
    qc_rows: list[dict[str, Any]] = []
    for station in manifest:
        distance_m, azimuth_deg, _ = gps2dist_azimuth(
            event.latitude,
            event.longitude,
            float(station["latitude"]),
            float(station["longitude"]),
        )
        distance_km = float(distance_m) / 1000.0
        distance_deg = float(kilometers2degrees(distance_km))
        row: dict[str, Any] = {
            **station,
            "distance_km": distance_km,
            "distance_deg": distance_deg,
            "azimuth_deg": float(azimuth_deg),
            "accepted": False,
            "rejection_reason": "no EQNet P pick",
        }
        try:
            arrival = _first_p_arrival(model, event.depth_km, distance_deg)
        except (RuntimeError, ValueError) as exc:
            row["rejection_reason"] = str(exc)
            qc_rows.append(row)
            continue
        predicted = origin + float(arrival.time)
        candidates = []
        for pick in p_by_station.get(str(station["eqnet_station_id"]), []):
            try:
                pick_time = UTCDateTime(str(pick["phase_time"]))
                residual = float(pick_time - predicted)
                phase_probability = float(pick["phase_score"])
                polarity_score = float(pick["phase_polarity"])
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in (residual, phase_probability, polarity_score)):
                continue
            if not 0.0 <= phase_probability <= 1.0 or not -1.0 <= polarity_score <= 1.0:
                continue
            candidates.append(
                (
                    abs(residual),
                    -phase_probability,
                    pick_time,
                    residual,
                    phase_probability,
                    polarity_score,
                )
            )
        row.update({
            "taup_phase": str(arrival.name),
            "taup_travel_time_s": float(arrival.time),
            "takeoff_angle_deg": float(arrival.takeoff_angle),
            "predicted_p_time_utc": str(predicted),
        })
        if not candidates:
            qc_rows.append(row)
            continue
        eligible = [
            candidate for candidate in candidates
            if candidate[0] <= maximum_pick_residual_s
            and candidate[4] >= minimum_phase_probability
            and abs(candidate[5]) >= minimum_polarity_confidence
            and candidate[5] != 0.0
        ]
        (
            _,
            _,
            pick_time,
            residual,
            phase_probability,
            polarity_score,
        ) = min(eligible or candidates)
        snr = _trace_snr(Path(station["input_file"]), pick_time)
        row.update(
            {
                "pick_time_utc": str(pick_time),
                "pick_residual_s": residual,
                "phase_probability": phase_probability,
                "polarity_score": polarity_score,
                "polarity": "?" if polarity_score == 0.0 else ("U" if polarity_score > 0.0 else "D"),
                "polarity_confidence": abs(polarity_score),
                "snr": snr,
            }
        )
        reasons = []
        if abs(residual) > maximum_pick_residual_s:
            reasons.append("pick outside TauP residual tolerance")
        if phase_probability < minimum_phase_probability:
            reasons.append("low P probability")
        if polarity_score == 0.0 or abs(polarity_score) < minimum_polarity_confidence:
            reasons.append("low polarity confidence")
        if snr is None or not math.isfinite(snr) or snr < minimum_snr:
            reasons.append("low onset SNR")
        if reasons:
            row["rejection_reason"] = "; ".join(reasons)
            qc_rows.append(row)
            continue
        row["accepted"] = True
        row["rejection_reason"] = ""
        observation = PolarityObservation(
            station=str(station["station"]),
            azimuth_deg=float(azimuth_deg),
            takeoff_angle_deg=float(arrival.takeoff_angle),
            polarity_score=float(polarity_score),
            phase_probability=float(phase_probability),
            pick_time_utc=str(pick_time),
            predicted_p_time_utc=str(predicted),
            pick_residual_s=float(residual),
            distance_km=distance_km,
            distance_deg=distance_deg,
            snr=snr,
            channel=str(station["vertical_channel"]),
        )
        accepted.append(observation)
        qc_rows.append(row)
    return accepted, qc_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_pick_qc(qc_rows: list[dict[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy import UTCDateTime, read

    rows = [row for row in qc_rows if row.get("pick_time_utc")]
    rows.sort(key=lambda row: (float(row["distance_km"]), str(row["station"])))
    columns = 3
    panel_rows = max(1, math.ceil(len(rows) / columns))
    figure, axes = plt.subplots(
        panel_rows,
        columns,
        figsize=(15.0, max(3.0, 2.05 * panel_rows)),
        sharex=True,
        squeeze=False,
    )
    for axis, row in zip(axes.flat, rows):
        pick_time = UTCDateTime(str(row["pick_time_utc"]))
        stream = read(str(row["input_file"]))
        trace = next(
            trace
            for trace in stream
            if str(trace.stats.channel)[-1].upper() in {"Z", "3"}
        ).copy()
        trace.detrend("demean")
        trace.taper(max_percentage=0.05, type="hann")
        nyquist = 0.5 * float(trace.stats.sampling_rate)
        trace.filter(
            "bandpass",
            freqmin=0.8,
            freqmax=min(15.0, 0.8 * nyquist),
            corners=2,
            zerophase=True,
        )
        trace.trim(pick_time - 1.5, pick_time + 2.5)
        data = np.asarray(trace.data, dtype=float)
        scale = float(np.max(np.abs(data))) if len(data) else 0.0
        if scale > 0.0:
            data = data / scale
        time_s = trace.times() + float(trace.stats.starttime - pick_time)
        axis.plot(time_s, data, color="black", linewidth=0.65)
        axis.axvline(0.0, color="C0", linewidth=0.8)
        axis.axvline(
            -float(row["pick_residual_s"]),
            color="0.55",
            linestyle="--",
            linewidth=0.7,
        )
        polarity = str(row["polarity"])
        status_color = "#19733b" if row["accepted"] else "#b12626"
        axis.set_title(
            f"{row['station']}  {float(row['distance_km']):.1f} km  "
            f"{polarity} ({abs(float(row['polarity_score'])):.2f})",
            fontsize=8.5,
            color=status_color,
        )
        snr_text = f"{float(row['snr']):.1f}" if row.get("snr") is not None else "n/a"
        axis.text(
            0.98,
            0.93,
            f"P={float(row['phase_probability']):.2f}  "
            f"SNR={snr_text}\n"
            f"dt={float(row['pick_residual_s']):+.2f} s",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=7,
        )
        axis.set_ylim(-1.1, 1.1)
        axis.set_xlim(-1.5, 2.5)
        axis.grid(alpha=0.15)
    for axis in axes.flat[len(rows) :]:
        axis.axis("off")
    figure.supxlabel("Time relative to EQNet P pick (s); dashed = TauP")
    figure.supylabel("Normalized vertical amplitude (0.8-15 Hz)")
    figure.suptitle(
        "EQNet PhaseNet+ P-pick and first-motion QC\n"
        "green title = accepted; red title = rejected",
        fontsize=13,
    )
    figure.tight_layout(rect=(0.025, 0.025, 1.0, 0.965))
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_solution(result: dict[str, Any], output: Path, event_label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy.imaging.beachball import beach

    best = result["best_solution"]
    auxiliary = best.get("auxiliary_plane")
    auxiliary_text = (
        ""
        if not isinstance(auxiliary, dict)
        else "\nAuxiliary "
        f"{auxiliary['strike_deg']:.0f}/{auxiliary['dip_deg']:.0f}/"
        f"{auxiliary['rake_deg']:.0f}"
    )
    predictions = result["best_predictions"]
    figure = plt.figure(figsize=(12.0, 5.8))
    grid = figure.add_gridspec(1, 3, width_ratios=(1.0, 1.15, 1.2))
    beach_axis = figure.add_subplot(grid[0, 0])
    mechanism = (
        best["strike_deg"],
        best["dip_deg"],
        best["rake_deg"],
    )
    ball = beach(
        mechanism,
        xy=(0.0, 0.0),
        width=180.0,
        facecolor="C0",
        edgecolor="black",
        linewidth=1.0,
    )
    beach_axis.add_collection(ball)
    beach_axis.set(xlim=(-100, 100), ylim=(-100, 100), aspect="equal")
    beach_axis.axis("off")
    beach_axis.set_title(
        "Best polarity-only DC\n"
        f"SDR {best['strike_deg']:.0f}/{best['dip_deg']:.0f}/{best['rake_deg']:.0f}"
        f"{auxiliary_text}",
        fontsize=12,
    )

    polar_axis = figure.add_subplot(grid[0, 1], projection="polar")
    maximum_distance = max(float(item["distance_km"]) for item in predictions)
    for item in predictions:
        observed_sign = int(item["observed_sign"])
        matched = bool(item["matched"])
        marker = "^" if observed_sign > 0 else "v"
        face = "#d62728" if observed_sign > 0 else "#1f77b4"
        polar_axis.scatter(
            math.radians(float(item["azimuth_deg"])),
            float(item["distance_km"]),
            marker=marker,
            s=55,
            facecolor=face,
            edgecolor="black" if matched else "#ffbf00",
            linewidth=0.7 if matched else 2.0,
            zorder=3,
        )
    polar_axis.set_theta_zero_location("N")
    polar_axis.set_theta_direction(-1)
    polar_axis.set_ylim(0.0, maximum_distance * 1.08)
    polar_axis.set_title(
        "Station azimuth coverage\nred/up = U; blue/down = D",
        fontsize=11,
    )

    text_axis = figure.add_subplot(grid[0, 2])
    text_axis.axis("off")
    mismatches = [item for item in predictions if not item["matched"]]
    text_axis.text(
        0.0,
        0.98,
        f"{event_label}\n\n"
        f"Accepted polarities: {best['observation_count']}\n"
        f"Agreement: {best['agreement_count']}/{best['observation_count']} "
        f"({100.0 * best['agreement_fraction']:.1f}%)\n"
        f"Confidence-weighted agreement: "
        f"{100.0 * best['weighted_agreement_fraction']:.1f}%\n"
        f"NLL: {best['negative_log_likelihood']:.2f}\n"
        f"Solutions within delta-NLL 2: "
        f"{result['acceptable_solution_count_delta_nll_2']}\n\n"
        "Mismatched stations:\n"
        + (", ".join(item["station"] for item in mismatches) or "none")
        + "\n\nYellow outlines mark mismatches. Automated picks require visual review.",
        ha="left",
        va="top",
        fontsize=10.5,
        linespacing=1.35,
        transform=text_axis.transAxes,
    )
    figure.suptitle("PyFocal first-motion focal mechanism", fontsize=14)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    figure.savefig(output, dpi=190)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-root", type=Path, default=EVENT_ROOT)
    parser.add_argument(
        "--eqnet-root", type=Path, default=EQNET_ROOT,
        help="Optional EQNet source checkout. Defaults to PYFOCAL_EQNET_ROOT or the installed eqnet package.",
    )
    parser.add_argument(
        "--eqnet-python", type=Path, default=EQNET_PYTHON,
        help="Python interpreter with EQNet dependencies. Defaults to PYFOCAL_EQNET_PYTHON or the current interpreter.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--eqnet-highpass-hz", type=float, default=0.0)
    parser.add_argument("--taup-model", default="ak135")
    parser.add_argument("--maximum-pick-residual-s", type=float, default=4.0)
    parser.add_argument("--minimum-phase-probability", type=float, default=0.3)
    parser.add_argument("--minimum-polarity-confidence", type=float, default=0.5)
    parser.add_argument("--minimum-snr", type=float, default=2.0)
    parser.add_argument("--force-eqnet", action="store_true")
    args = parser.parse_args()

    event_root = args.event_root.expanduser().resolve()
    event = read_event_metadata(event_root)
    if event is None:
        raise RuntimeError(f"Missing event metadata under {event_root}.")
    filter_tag = (
        "raw"
        if args.eqnet_highpass_hz <= 0.0
        else "hp" + f"{args.eqnet_highpass_hz:.2f}".replace(".", "p")
    )
    model_tag = Path(args.taup_model).stem.replace(" ", "_")
    depth_tag = f"{event.depth_km:g}".replace(".", "p")
    output_name = f"eqnet_polarity_{model_tag}_{depth_tag}km"
    if filter_tag != "raw":
        output_name += f"_{filter_tag}"
    output_dir = event_root / "inversion" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    data_list, manifest = stage_eqnet_inputs(event_root)
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else event_root.parents[1]
        / "cache"
        / "eqnet"
        / "PhaseNet-Plus-v1-model_99.pth"
    )
    picks_filename = (
        "all_picks.csv"
        if filter_tag == "raw"
        else f"all_picks_{filter_tag}.csv"
    )
    picks_path = event_root / "polarity" / "eqnet" / picks_filename
    run_eqnet(
        eqnet_python=args.eqnet_python.expanduser().absolute(),
        eqnet_root=args.eqnet_root,
        checkpoint=checkpoint,
        data_list=data_list,
        output=picks_path,
        highpass_hz=args.eqnet_highpass_hz,
        device=args.device,
        force=args.force_eqnet,
    )
    observations, qc_rows = select_polarities(
        event_root,
        manifest,
        picks_path,
        taup_model_name=args.taup_model,
        maximum_pick_residual_s=args.maximum_pick_residual_s,
        minimum_phase_probability=args.minimum_phase_probability,
        minimum_polarity_confidence=args.minimum_polarity_confidence,
        minimum_snr=args.minimum_snr,
    )
    _write_csv(output_dir / "eqnet_polarity_qc.csv", qc_rows)
    (output_dir / "accepted_polarities.json").write_text(
        json.dumps([asdict(item) for item in observations], indent=2) + "\n",
        encoding="utf-8",
    )
    plot_pick_qc(qc_rows, output_dir / "eqnet_polarity_pick_qc.png")
    plot_pick_qc(
        [row for row in qc_rows if row.get("accepted")],
        output_dir / "eqnet_polarity_pick_qc_accepted.png",
    )
    result = grid_search_polarities(
        observations,
        strike_step_deg=5.0,
        dip_step_deg=5.0,
        rake_step_deg=5.0,
        refine_step_deg=1.0,
        refine_half_width_deg=5.0,
        refine_seed_count=30,
        top_n=100,
    )
    from obspy.imaging.beachball import aux_plane

    best = result["best_solution"]
    auxiliary_strike, auxiliary_dip, auxiliary_rake = aux_plane(
        best["strike_deg"],
        best["dip_deg"],
        best["rake_deg"],
    )
    best["auxiliary_plane"] = {
        "strike_deg": float(auxiliary_strike),
        "dip_deg": float(auxiliary_dip),
        "rake_deg": float(auxiliary_rake),
    }
    result.update(
        {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "event": {
                "event_id": event.event_id,
                "origin_time": event.origin_time.isoformat(),
                "latitude": event.latitude,
                "longitude": event.longitude,
                "depth_km": event.depth_km,
                "place": event.place,
            },
            "pick_source": {
                "model": "EQNet PhaseNet+ v1",
                "repository": "https://github.com/AI4EPS/EQNet",
                "checkpoint_url": CHECKPOINT_URL,
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": pick_checkpoint_sha256(picks_path),
                "input_highpass_hz": args.eqnet_highpass_hz,
                "preferred_channel_order": ["BH", "HH"],
            },
            "quality_control": {
                "taup_model": args.taup_model,
                "maximum_pick_residual_s": args.maximum_pick_residual_s,
                "minimum_phase_probability": args.minimum_phase_probability,
                "minimum_polarity_confidence": args.minimum_polarity_confidence,
                "minimum_snr": args.minimum_snr,
                "staged_station_count": len(manifest),
                "accepted_station_count": len(observations),
            },
        }
    )
    result_path = output_dir / "results.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot_solution(
        result,
        output_dir / "polarity_focal_mechanism.png",
        f"{event.origin_time.isoformat()}  depth {event.depth_km:.1f} km",
    )

    best = result["best_solution"]
    print(f"Accepted polarities: {len(observations)}/{len(manifest)}")
    print(
        "Best SDR: "
        f"{best['strike_deg']:.0f}/{best['dip_deg']:.0f}/{best['rake_deg']:.0f}"
    )
    print(
        "Agreement: "
        f"{best['agreement_count']}/{best['observation_count']} "
        f"({100.0 * best['weighted_agreement_fraction']:.1f}% weighted)"
    )
    print(f"Results: {result_path}")


if __name__ == "__main__":
    main()
