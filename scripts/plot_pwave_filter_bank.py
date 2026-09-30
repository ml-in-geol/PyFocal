#!/usr/bin/env python3
"""Plot response-corrected vertical P waves in a frequency filter bank."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime, read, read_inventory
from obspy.geodetics import gps2dist_azimuth
from obspy.taup import TauPyModel


EARTH_RADIUS_M = 6_371_000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_root", type=Path)
    parser.add_argument(
        "--stations",
        required=True,
        help="Comma-separated NET.STA.LOC station identifiers.",
    )
    parser.add_argument(
        "--bands-hz",
        default="0.5-1,1-2,2-4,4-8",
        help="Comma-separated low-high frequency pairs.",
    )
    parser.add_argument("--taup-model", default="ak135")
    parser.add_argument("--pre-p-s", type=float, default=4.0)
    parser.add_argument("--post-p-s", type=float, default=12.0)
    parser.add_argument(
        "--raw-counts",
        action="store_true",
        help=(
            "Plot one column of native waveform counts without response "
            "removal, detrending, tapering, filtering, or normalization."
        ),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def parse_bands(value: str) -> list[tuple[float, float]]:
    bands: list[tuple[float, float]] = []
    for item in value.split(","):
        try:
            low, high = (float(part) for part in item.split("-", 1))
        except ValueError as exc:
            raise ValueError(f"Invalid frequency band {item!r}.") from exc
        if not 0.0 < low < high:
            raise ValueError(f"Invalid frequency band {item!r}.")
        bands.append((low, high))
    if not bands:
        raise ValueError("At least one frequency band is required.")
    return bands


def select_vertical(stream, station_key: str):
    network, station, location = station_key.split(".", maxsplit=2)
    location = "" if location == "--" else location
    for channel in ("HHZ", "BHZ", "LHZ"):
        selected = stream.select(
            network=network,
            station=station,
            location=location,
            channel=channel,
        )
        if selected:
            work = selected.copy()
            work.merge(method=1, fill_value="interpolate")
            return work[0]
    raise RuntimeError(f"No vertical broadband trace found for {station_key}.")


def first_p_arrival_s(
    model: TauPyModel,
    depth_km: float,
    distance_deg: float,
) -> float:
    arrivals = model.get_travel_times(
        source_depth_in_km=depth_km,
        distance_in_degree=distance_deg,
        phase_list=["P", "p", "Pn", "Pg"],
    )
    if not arrivals:
        raise RuntimeError(
            f"No TauP P arrival at {distance_deg:.3f} degrees."
        )
    return float(min(arrival.time for arrival in arrivals))


def response_correct_velocity(trace, inventory):
    corrected = trace.copy()
    corrected.detrend("demean")
    corrected.detrend("linear")
    nyquist = 0.5 * float(corrected.stats.sampling_rate)
    f3 = min(15.0, 0.75 * nyquist)
    f4 = min(20.0, 0.90 * nyquist)
    if f4 <= f3:
        raise RuntimeError(
            f"Sampling rate is too low for response correction: "
            f"{corrected.stats.sampling_rate:g} Hz."
        )
    corrected.remove_response(
        inventory=inventory,
        output="VEL",
        pre_filt=(0.02, 0.05, f3, f4),
        water_level=60,
        zero_mean=True,
        taper=True,
    )
    return corrected


def main() -> None:
    args = parse_args()
    event_root = args.event_root.expanduser().resolve()
    raw_directory = event_root / "waveforms" / "raw"
    event = json.loads(
        (event_root / "metadata" / "event.json").read_text(encoding="utf-8")
    )
    stream = read(str(raw_directory / "waveforms.mseed"))
    inventory = read_inventory(str(raw_directory / "stations.xml"))
    stations = [
        value.strip() for value in args.stations.split(",") if value.strip()
    ]
    bands = parse_bands(args.bands_hz)
    origin = UTCDateTime(event["origin_time"])
    depth_km = float(event["depth_km"])
    event_latitude = float(event["latitude"])
    event_longitude = float(event["longitude"])
    taup = TauPyModel(model=args.taup_model)

    records: list[dict[str, object]] = []
    for station_key in stations:
        trace = select_vertical(stream, station_key)
        coordinates = inventory.get_coordinates(
            trace.id,
            datetime=trace.stats.starttime,
        )
        distance_m, azimuth, _back_azimuth = gps2dist_azimuth(
            event_latitude,
            event_longitude,
            float(coordinates["latitude"]),
            float(coordinates["longitude"]),
        )
        distance_deg = distance_m / (
            EARTH_RADIUS_M * math.pi / 180.0
        )
        p_time_s = first_p_arrival_s(taup, depth_km, distance_deg)
        records.append(
            {
                "station": station_key,
                "trace": (
                    trace.copy()
                    if args.raw_counts
                    else response_correct_velocity(trace, inventory)
                ),
                "distance_deg": distance_deg,
                "distance_km": distance_m / 1000.0,
                "azimuth_deg": azimuth,
                "p_time_s": p_time_s,
            }
        )
    records.sort(key=lambda item: float(item["distance_deg"]))
    plot_bands: list[tuple[float, float] | None] = (
        [None] if args.raw_counts else bands
    )

    figure, axes = plt.subplots(
        len(records),
        len(plot_bands),
        figsize=(
            10.0 if args.raw_counts else 4.0 * len(plot_bands),
            2.35 * len(records),
        ),
        sharex=True,
        sharey=not args.raw_counts,
        constrained_layout=True,
        squeeze=False,
    )
    for row, record in enumerate(records):
        trace = record["trace"]
        p_time_s = float(record["p_time_s"])
        window_start = origin + p_time_s - args.pre_p_s
        window_end = origin + p_time_s + args.post_p_s
        for column, band in enumerate(plot_bands):
            axis = axes[row, column]
            plotted = trace.copy()
            if band is not None:
                frequency_min, frequency_max = band
                plotted.taper(max_percentage=0.05, type="hann")
                plotted.filter(
                    "bandpass",
                    freqmin=frequency_min,
                    freqmax=frequency_max,
                    corners=4,
                    zerophase=True,
                )
            plotted.trim(
                starttime=window_start,
                endtime=window_end,
                pad=False,
            )
            data = np.asarray(plotted.data, dtype=float)
            time_s = (
                np.arange(data.size, dtype=float) * plotted.stats.delta
                + float(plotted.stats.starttime - (origin + p_time_s))
            )
            peak = float(np.max(np.abs(data))) if data.size else 0.0
            display = (
                data
                if args.raw_counts
                else data / peak if peak > 0.0 else data
            )
            axis.plot(time_s, display, color="black", linewidth=0.8)
            axis.axhline(0.0, color="0.75", linewidth=0.6)
            axis.axvline(
                0.0,
                color="C0",
                linestyle="--",
                linewidth=0.9,
            )
            axis.set_xlim(-args.pre_p_s, args.post_p_s)
            if not args.raw_counts:
                axis.set_ylim(-1.08, 1.08)
            axis.grid(axis="x", color="0.9", linewidth=0.6)
            axis.text(
                0.98,
                0.92,
                (
                    f"peak {peak:.0f} counts"
                    if args.raw_counts
                    else f"peak {peak * 1.0e6:.2f} um/s"
                ),
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
            if row == 0:
                axis.set_title(
                    (
                        f"Raw {trace.stats.channel} counts"
                        if args.raw_counts
                        else f"{frequency_min:g}-{frequency_max:g} Hz"
                    ),
                    fontweight="bold",
                )
            if column == 0:
                axis.set_ylabel(
                    f"{record['station']}\n"
                    f"{float(record['distance_deg']):.3f} deg, "
                    f"az {float(record['azimuth_deg']):.0f} deg\n"
                    + (
                        "native counts"
                        if args.raw_counts
                        else "normalized velocity"
                    ),
                )
            if row == len(records) - 1:
                axis.set_xlabel("Time relative to AK135 P (s)")

    if args.raw_counts:
        figure.suptitle(
            f"{event['place']} ({event['event_id']}) raw vertical P waves\n"
            "Native miniSEED counts\n"
            "No response removal, detrending, tapering, filtering, or "
            "normalization",
            fontsize=13,
            fontweight="bold",
        )
    else:
        figure.suptitle(
            f"{event['place']} ({event['event_id']}) vertical P-wave "
            "filter bank\n"
            "Response corrected to velocity; positive ground motion is "
            "upward; each panel normalized independently",
            fontsize=15,
            fontweight="bold",
        )
    output = (
        args.output.expanduser().resolve()
        if args.output
        else event_root
        / "diagnostics"
        / (
            "p_wave_raw_counts.png"
            if args.raw_counts
            else "p_wave_filter_bank.png"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
