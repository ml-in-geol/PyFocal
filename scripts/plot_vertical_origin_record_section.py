#!/usr/bin/env python3
"""Plot origin-referenced observed and synthetic vertical record sections."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


def _display_station(station: str) -> str:
    return station.replace(".--", ".")


def make_plot(
    inversion_dir: Path,
    output: Path,
    *,
    duration_s: float = 600.0,
    overlay: bool = False,
    apply_p_shifts: bool = False,
    amplitude_scale: float = 1.0,
) -> Path:
    import instaseis
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy import read
    from obspy.taup import TauPyModel

    from pyfocal.models import InversionRequest, SeismicEvent
    from pyfocal.services import InversionEngine
    from pyfocal.utils.waveform_units import (
        convert_trace_units,
        read_waveform_unit_from_event_root,
        waveform_unit_to_kind,
    )

    config = json.loads((inversion_dir / "config.json").read_text(encoding="utf-8"))
    result = json.loads((inversion_dir / "results.json").read_text(encoding="utf-8"))
    window_index = json.loads(
        (inversion_dir / "window_index.json").read_text(encoding="utf-8")
    )
    best = result["best_solution"]
    p_shifts = {
        str(item["station"]): float(item["shift_s"])
        for item in result.get("p_time_alignment", {}).get(
            "best_solution_shifts", []
        )
        if isinstance(item, dict) and item.get("window") == "Pz"
    }
    event_data = config["event"]
    event_root = Path(config["event_root"])
    event = SeismicEvent(
        event_id=event_data["event_id"],
        origin_time=datetime.fromisoformat(event_data["origin_time"]),
        latitude=float(event_data["latitude"]),
        longitude=float(event_data["longitude"]),
        depth_km=float(event_data["depth_km"]),
        magnitude=float(event_data["magnitude"]),
        place=event_data["place"],
    )
    request = InversionRequest(
        event=event,
        event_root=event_root,
        method=config["method"],
        velocity_model=config["velocity_model"],
        frequency_band=config.get("frequency_band", ""),
        extra_options=config["extra_options"],
    )
    engine = InversionEngine()
    origin = engine._event_origin_utc(request)
    options = request.extra_options
    target_units = str(options.get("waveform_units", "VEL")).upper()
    source_units = read_waveform_unit_from_event_root(event_root) or target_units
    band_hz = engine._period_range_to_band(
        options.get("p_period_range_s", "4-12"),
        (4.0, 12.0),
    )
    selected_stations = [
        item.strip()
        for item in str(options.get("selected_stations", "")).split(",")
        if item.strip()
    ]

    processed_dir = event_root / "waveforms" / "processed"
    stream = read(str(processed_dir / "*.sac"))
    by_station: dict[str, list[object]] = {}
    for trace in stream:
        station = engine._station_key(trace)
        if selected_stations and station not in selected_stations:
            continue
        by_station.setdefault(station, []).append(trace)

    database_path = Path(options["instaseis_db_path"]).expanduser()
    database = instaseis.open_db(str(database_path))
    kind = waveform_unit_to_kind(target_units)
    mt_vector = np.asarray(
        [best[key] for key in ("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp")],
        dtype=float,
    )
    taup = TauPyModel(model=request.velocity_model or "ak135")
    records: list[dict[str, object]] = []
    skipped: list[str] = []

    for station in selected_stations:
        traces = by_station.get(station)
        entry = window_index.get(station)
        if not traces or not isinstance(entry, dict):
            skipped.append(f"{station}: no processed data or inversion metadata")
            continue
        vertical = engine._station_components(traces).get("Z")
        if vertical is None:
            skipped.append(f"{station}: no vertical component")
            continue
        try:
            distance_deg = float(entry["meta"]["distance_deg"])
            azimuth_deg = float(entry["meta"]["azimuth_deg"])
        except (KeyError, TypeError, ValueError):
            skipped.append(f"{station}: invalid distance or azimuth")
            continue

        observed_full = convert_trace_units(vertical, source_units, target_units)
        try:
            observed_full.taper(max_percentage=0.05, type="hann")
            observed_full.filter(
                "bandpass",
                freqmin=band_hz[0],
                freqmax=band_hz[1],
                corners=2,
                zerophase=True,
            )
        except Exception as exc:
            skipped.append(f"{station}: observed filter failed ({exc})")
            continue
        observed = observed_full.copy()
        observed.trim(
            starttime=origin,
            endtime=origin + duration_s,
            pad=False,
        )
        if observed.stats.npts < 4:
            skipped.append(f"{station}: no data between origin and +{duration_s:g} s")
            continue

        try:
            greens = database.get_greens_function(
                epicentral_distance_in_degree=distance_deg,
                source_depth_in_m=float(event.depth_km) * 1000.0,
                origin_time=origin,
                kind=kind,
                return_obspy_stream=True,
            )
        except Exception as exc:
            skipped.append(f"{station}: Green's functions unavailable ({exc})")
            continue
        design = engine._minson_design_matrix(
            greens,
            "Pz",
            observed,
            origin,
            azimuth_deg,
            band_hz,
        )
        if design is None:
            skipped.append(f"{station}: vertical design matrix unavailable")
            continue

        observed_data = engine._trace_array(observed, np)
        synthetic_data = np.asarray(design @ mt_vector, dtype=float)
        time_s = float(observed.stats.starttime - origin) + observed.times()
        shift_s = p_shifts.get(station, 0.0) if apply_p_shifts else 0.0
        if shift_s:
            synthetic_data = np.interp(
                time_s - shift_s,
                time_s,
                synthetic_data,
                left=np.nan,
                right=np.nan,
            )
        finite_synthetic = synthetic_data[np.isfinite(synthetic_data)]
        pair_scale = max(
            float(np.max(np.abs(observed_data))),
            (
                float(np.max(np.abs(finite_synthetic)))
                if len(finite_synthetic)
                else 0.0
            ),
            1.0e-30,
        )
        observed_peak = float(np.max(np.abs(observed_data)))
        synthetic_peak = (
            float(np.max(np.abs(finite_synthetic)))
            if len(finite_synthetic)
            else 0.0
        )
        p_time = engine._first_arrival(
            taup,
            float(event.depth_km),
            distance_deg,
            ["P", "p", "Pn", "Pg"],
        )
        s_time = engine._first_arrival(
            taup,
            float(event.depth_km),
            distance_deg,
            ["S", "s", "Sn", "Sg"],
        )
        records.append(
            {
                "station": station,
                "distance_deg": distance_deg,
                "time_s": time_s,
                "observed": observed_data,
                "synthetic": synthetic_data,
                "scale": pair_scale,
                "shift_s": shift_s,
                "synthetic_to_observed_peak": (
                    synthetic_peak / observed_peak if observed_peak > 0.0 else None
                ),
                "p_time_s": p_time,
                "s_time_s": s_time,
            }
        )

    if not records:
        raise RuntimeError(
            "No vertical observed/synthetic pairs were available. "
            + (skipped[0] if skipped else "")
        )
    records.sort(key=lambda item: (float(item["distance_deg"]), str(item["station"])))

    if overlay:
        figure, axis = plt.subplots(
            1,
            1,
            figsize=(10.0, 18.0),
            layout="constrained",
        )
        axes = [axis]
    else:
        figure, panel_axes = plt.subplots(
            1,
            2,
            figsize=(14.0, 18.0),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        axes = list(panel_axes)

    amplitude = 0.42 * amplitude_scale
    for index, record in enumerate(records):
        time_s = record["time_s"]
        scale = float(record["scale"])
        axes[0].plot(
            time_s,
            index + amplitude * record["observed"] / scale,
            color="black",
            linewidth=0.55,
            label="Observed" if overlay and index == 0 else None,
        )
        synthetic_axis = axes[0] if overlay else axes[1]
        synthetic_axis.plot(
                time_s,
                index + amplitude * record["synthetic"] / scale,
                color="C3",
                linewidth=0.65,
                label="Best synthetic" if overlay and index == 0 else None,
            )

    p_times = [record["p_time_s"] for record in records]
    s_times = [record["s_time_s"] for record in records]
    indices = np.arange(len(records), dtype=float)
    for axis in axes:
        valid_p = np.asarray([value is not None for value in p_times])
        valid_s = np.asarray([value is not None for value in s_times])
        axis.plot(
            np.asarray([value if value is not None else np.nan for value in p_times])[valid_p],
            indices[valid_p],
            color="C0",
            linestyle="--",
            linewidth=1.0,
            label="TauP P",
        )
        axis.plot(
            np.asarray([value if value is not None else np.nan for value in s_times])[valid_s],
            indices[valid_s],
            color="C1",
            linestyle="--",
            linewidth=1.0,
            label="TauP S",
        )
        axis.set_xlim(0.0, duration_s)
        axis.set_ylim(-0.8, len(records) - 0.2)
        axis.set_xlabel("Time after origin (s)")
        axis.grid(axis="x", color="0.88", linewidth=0.7)
        axis.legend(loc="upper right", fontsize=8)

    labels = [
        f"{_display_station(str(record['station']))}  {float(record['distance_deg']):.2f} deg"
        for record in records
    ]
    axes[0].set_yticks(indices)
    axes[0].set_yticklabels(labels, fontsize=7)
    axes[0].set_ylabel("Station and epicentral distance")
    if overlay:
        axes[0].set_title(
            f"Observed vertical ({target_units}, black) and best synthetic (red)\n"
            f"SDR {best['strike_deg']:.0f}/{best['dip_deg']:.0f}/{best['rake_deg']:.0f}, "
            f"Mw {best['moment_magnitude']:.2f}; vertical exaggeration {amplitude_scale:g}x",
            fontsize=12,
        )
    else:
        axes[0].set_title(f"Observed vertical ({target_units})", fontsize=12)
        axes[1].set_title(
            "Best-mechanism synthetic vertical\n"
            f"SDR {best['strike_deg']:.0f}/{best['dip_deg']:.0f}/{best['rake_deg']:.0f}, "
            f"Mw {best['moment_magnitude']:.2f}",
            fontsize=12,
        )
    figure.suptitle(
        "Mineral, Virginia: origin-referenced vertical record section\n"
        f"{options.get('p_period_range_s', '4-12')} s, "
        f"{'station-specific P-shifted' if apply_p_shifts else 'unshifted'} synthetics, "
        f"CUS database at {event.depth_km:.1f} km depth",
        fontsize=14,
        fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)

    metadata = {
        "inversion_dir": str(inversion_dir),
        "database_path": str(database_path),
        "duration_s": duration_s,
        "origin_time": event.origin_time.isoformat(),
        "waveform_units": target_units,
        "filter_band_hz": list(band_hz),
        "period_range_s": options.get("p_period_range_s", "4-12"),
        "synthetic_alignment": (
            "Saved best-solution station-specific PZ shift"
            if apply_p_shifts
            else "none"
        ),
        "overlay": overlay,
        "amplitude_scale": amplitude_scale,
        "amplitude_scaling": (
            "Each station's observed and synthetic traces share one maximum-absolute "
            f"scale across the complete 600 s interval, followed by {amplitude_scale:g}x "
            "display exaggeration."
        ),
        "best_solution": best,
        "records": [
            {
                "station": record["station"],
                "distance_deg": record["distance_deg"],
                "synthetic_shift_s": record["shift_s"],
                "synthetic_to_observed_peak": record[
                    "synthetic_to_observed_peak"
                ],
                "p_time_s": record["p_time_s"],
                "s_time_s": record["s_time_s"],
            }
            for record in records
        ],
        "skipped": skipped,
    }
    output.with_name(f"{output.stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inversion_dir",
        type=Path,
        help="Directory containing config.json, results.json, and window_index.json.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Overlay observed and synthetic traces in one record section.",
    )
    parser.add_argument(
        "--apply-p-shifts",
        action="store_true",
        help="Apply each station's saved optimal PZ shift to the synthetic only.",
    )
    parser.add_argument(
        "--amplitude-scale",
        type=float,
        default=1.0,
        help="Display-only vertical exaggeration after shared trace-pair normalization.",
    )
    args = parser.parse_args()
    inversion_dir = args.inversion_dir.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output
        else inversion_dir / "vertical_origin_record_section_600s.png"
    )
    if args.duration_s <= 0.0:
        parser.error("--duration-s must be positive.")
    if args.amplitude_scale <= 0.0:
        parser.error("--amplitude-scale must be positive.")
    print(
        make_plot(
            inversion_dir,
            output,
            duration_s=args.duration_s,
            overlay=args.overlay,
            apply_p_shifts=args.apply_p_shifts,
            amplitude_scale=args.amplitude_scale,
        )
    )


if __name__ == "__main__":
    main()
