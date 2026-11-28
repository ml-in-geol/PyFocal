#!/usr/bin/env python3
"""Run the 2015 Geff, Illinois surface-wave benchmark with CRUST1 path models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from pyfocal.gui.defaults import discover_gui_path_defaults
from pyfocal.models import DownloadRequest, InversionRequest, SeismicEvent
from pyfocal.services import InversionEngine, WaveformDownloader
from pyfocal.services.project import save_project_for_inversion
from pyfocal.utils import AppLogger


EVENT = SeismicEvent(
    event_id="nm60008708",
    origin_time=datetime(2015, 5, 30, 0, 41, 14, 690000, tzinfo=timezone.utc),
    latitude=38.462,
    longitude=-88.3561667,
    depth_km=25.85,
    magnitude=3.4,
    place="4 km ENE of Geff, Illinois",
)
SLU_REFERENCE_SDR = (155.0, 60.0, 5.0)
SLU_CENTROID_DEPTH_KM = 22.0
SLU_STATIONS = (
    "N4.P43A.--",
    "N4.P46A.--",
    "N4.Q44B.--",
    "N4.S44A.--",
    "NM.BLO.--",
    "NM.FFIL.00",
    "NM.SIUC.00",
    "NM.USIN.--",
)
SLU_WINDOWS = (
    "NM.FFIL.00:Regional_z",
    "NM.USIN.--:Regional_z",
    "N4.S44A.--:Regional_z",
    "NM.FFIL.00:Regional_r",
    "N4.Q44B.--:Regional_r",
    "NM.USIN.--:Regional_r",
    "N4.S44A.--:Regional_r",
    *(f"{station}:Regional_t" for station in SLU_STATIONS),
)


def parse_args() -> argparse.Namespace:
    defaults = discover_gui_path_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=defaults.runs_root,
    )
    parser.add_argument(
        "--pyfk-model",
        type=Path,
        default=defaults.pyfk_model,
        required=defaults.pyfk_model is None,
        help="PyFK continuation model (default: PYFOCAL_PYFK_MODEL or the bundled CUS profile).",
    )
    parser.add_argument(
        "--crust1-data",
        type=Path,
        default=defaults.crust1_directory,
        required=defaults.crust1_directory is None,
        help="Directory containing the four CRUST1.0 grids (default: PYFOCAL_CRUST1_DATA or a discovered grid).",
    )
    parser.add_argument(
        "--output-name",
        default="geff_slu_8station_pyfk_crust1_0p10_0p50_vel_22km",
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--grid-step-deg", type=float, default=5.0)
    parser.add_argument("--minimum-period-s", type=float, default=2.0)
    parser.add_argument("--maximum-period-s", type=float, default=10.0)
    parser.add_argument(
        "--components",
        choices=("zrt", "zr", "zt", "rt", "z", "r", "t"),
        default="zrt",
        help="Components used by the single-FFIL station-selection mode.",
    )
    parser.add_argument(
        "--rayleigh-reference-velocity-km-s",
        type=float,
        default=3.3,
    )
    parser.add_argument(
        "--love-reference-velocity-km-s",
        type=float,
        default=3.3,
        help="SLU used DIST/3.3 for all three components.",
    )
    parser.add_argument("--pre-window-s", type=float, default=15.0)
    parser.add_argument("--post-window-s", type=float, default=20.0)
    parser.add_argument(
        "--alignment",
        choices=("none", "waveform_xcorr"),
        default="none",
    )
    parser.add_argument("--max-shift-s", type=float, default=10.0)
    parser.add_argument("--fit-rate-hz", type=float, default=2.0)
    parser.add_argument("--pyfk-dt-s", type=float, default=0.25)
    parser.add_argument("--pyfk-npt", type=int, default=2048)
    parser.add_argument("--minimum-snr", type=float, default=0.0)
    parser.add_argument(
        "--trace-weight-mode",
        choices=(
            "none",
            "station_balanced",
            "component_balanced",
            "noise",
            "distance",
        ),
        default="distance",
    )
    parser.add_argument(
        "--station-selection",
        choices=("slu", "all-complete", "single-ffil"),
        default="slu",
    )
    parser.add_argument(
        "--single-station",
        help=(
            "Override station selection with one NET.STA.LOC code. "
            "The --components selection is applied to this station."
        ),
    )
    parser.add_argument(
        "--path-cache-dir",
        type=Path,
        help="Optional shared CRUST1 path-model cache directory.",
    )
    parser.add_argument(
        "--source-depth-km",
        type=float,
        default=SLU_CENTROID_DEPTH_KM,
        help="Fixed inversion depth; defaults to the reviewed SLU centroid depth.",
    )
    return parser.parse_args()


def complete_rtz_stations(processed_directory: Path) -> list[str]:
    from obspy import read

    components: dict[str, set[str]] = {}
    for filename in processed_directory.glob("*.sac"):
        trace = read(str(filename), headonly=True)[0]
        channel = str(trace.stats.channel).upper()
        if not channel.startswith("BH"):
            continue
        location = str(trace.stats.location) or "--"
        station = f"{trace.stats.network}.{trace.stats.station}.{location}"
        components.setdefault(station, set()).add(channel[-1])
    return sorted(
        station
        for station, available in components.items()
        if {"Z", "R", "T"} <= available
    )


def download_data(output_root: Path) -> Path:
    logger = AppLogger()
    logger.subscribe(print)
    request = DownloadRequest(
        event=EVENT,
        provider="IRIS",
        network="*",
        station="*",
        location="*",
        channel="BH*",
        before_origin_s=120,
        after_origin_s=900,
        min_epicentral_distance_deg=0.0,
        max_epicentral_distance_deg=5.0,
        output_root=output_root,
    )
    event_root, message = WaveformDownloader(logger).download(request)
    print(message)
    return event_root


def main() -> None:
    args = parse_args()
    if not 0.0 < args.minimum_period_s < args.maximum_period_s:
        raise ValueError(
            "Periods must satisfy 0 < minimum period < maximum period."
        )
    if args.pre_window_s < 0.0 or args.post_window_s <= 0.0:
        raise ValueError("Window durations must satisfy pre >= 0 and post > 0.")
    output_root = args.output_root.expanduser().resolve()
    event_root = output_root / "events" / EVENT.event_key
    processed_directory = event_root / "waveforms" / "processed"
    if not args.skip_download and not list(processed_directory.glob("*.sac")):
        event_root = download_data(output_root)
    if not processed_directory.exists():
        raise RuntimeError(
            f"No processed waveforms at {processed_directory}; run without --skip-download."
        )

    complete_stations = set(complete_rtz_stations(processed_directory))
    if args.single_station:
        stations = [args.single_station]
    elif args.station_selection == "slu":
        stations = list(SLU_STATIONS)
    elif args.station_selection == "single-ffil":
        stations = ["NM.FFIL.00"]
    else:
        stations = sorted(complete_stations)
    missing_stations = sorted(set(stations) - complete_stations)
    if missing_stations:
        raise RuntimeError(
            "Missing complete BHZ/BHR/BHT data for: "
            + ", ".join(missing_stations)
        )
    if not stations:
        raise RuntimeError("No complete processed Z/R/T stations were found.")

    inversion_event = SeismicEvent(
        event_id=EVENT.event_id,
        origin_time=EVENT.origin_time,
        latitude=EVENT.latitude,
        longitude=EVENT.longitude,
        depth_km=args.source_depth_km,
        magnitude=EVENT.magnitude,
        place=EVENT.place,
    )
    output_directory = event_root / "inversion" / args.output_name
    path_cache = (
        args.path_cache_dir.expanduser().resolve()
        if args.path_cache_dir
        else output_directory / "path_models"
    )
    period_range = f"{args.minimum_period_s:g}-{args.maximum_period_s:g}"
    minimum_frequency_hz = 1.0 / args.maximum_period_s
    maximum_frequency_hz = 1.0 / args.minimum_period_s
    component_windows = {
        "z": "Regional_z",
        "r": "Regional_r",
        "t": "Regional_t",
    }
    single_station = (
        args.single_station
        or (
            "NM.FFIL.00"
            if args.station_selection == "single-ffil"
            else None
        )
    )
    selected_windows = (
        list(SLU_WINDOWS)
        if args.station_selection == "slu" and single_station is None
        else [
            f"{single_station}:{component_windows[component]}"
            for component in args.components
        ]
        if single_station is not None
        else []
    )
    request = InversionRequest(
        event=inversion_event,
        event_root=event_root,
        method="grid_search",
        velocity_model="ak135",
        frequency_band=(
            f"SLU {minimum_frequency_hz:g}-{maximum_frequency_hz:g} Hz"
        ),
        extra_options={
            "forward_solver": "pyfk",
            "pyfk_model_path": str(args.pyfk_model.expanduser().resolve()),
            "pyfk_model_mode": "crust1_path_average",
            "crust1_data_path": str(args.crust1_data.expanduser().resolve()),
            "pyfk_path_cache_dir": str(path_cache),
            "pyfk_path_sample_step_km": "50",
            "pyfk_path_mantle_splice_depth_km": "60",
            "pyfk_dt_s": str(args.pyfk_dt_s),
            "pyfk_npt": str(args.pyfk_npt),
            "pyfk_samples_before_first_arrival": "100",
            "pyfk_nd_max_depth_km": "800",
            "pyfk_flattening": "true",
            "waveform_units": "VEL",
            "selected_stations": ",".join(stations),
            "selected_windows": ",".join(selected_windows),
            "windowing_mode": "regional_full_waveform",
            "regional_period_range_s": period_range,
            "regional_rayleigh_reference_velocity_km_s": str(
                args.rayleigh_reference_velocity_km_s
            ),
            "regional_love_reference_velocity_km_s": str(
                args.love_reference_velocity_km_s
            ),
            "regional_pre_window_s": str(args.pre_window_s),
            "regional_post_window_s": str(args.post_window_s),
            "regional_processing_style": "slu_cps",
            "regional_include_p": "false",
            "phase_travel_times": "taup",
            "use_p": "false",
            "use_s": "false",
            "use_rayleigh": str(
                single_station is None
                or bool({"z", "r"} & set(args.components))
            ).lower(),
            "use_love": str(
                single_station is None
                or "t" in args.components
            ).lower(),
            "minimum_window_coverage_fraction": "0.90",
            "minimum_window_snr": str(args.minimum_snr),
            "noise_window_s": "60",
            "minimum_inversion_distance_deg": "0",
            "maximum_inversion_distance_deg": "5",
            "trace_weight_mode": args.trace_weight_mode,
            "trace_distance_reference_km": "100",
            "surface_time_alignment": args.alignment,
            "trace_weight_mode": args.trace_weight_mode,
            "surface_max_time_shift_s": str(args.max_shift_s),
            "grid_fit_sample_rate_hz": str(args.fit_rate_hz),
            "grid_strike_step_deg": str(args.grid_step_deg),
            "grid_dip_step_deg": str(args.grid_step_deg),
            "grid_rake_step_deg": str(args.grid_step_deg),
            "grid_top_n": "100",
            "grid_reference_sdr": ",".join(str(value) for value in SLU_REFERENCE_SDR),
            "surface_window_description": (
                "SLU Z/R/T DIST/"
                f"{args.rayleigh_reference_velocity_km_s:g} "
                f"-{args.pre_window_s:g}/+{args.post_window_s:g} s "
                "regional windows"
            ),
        },
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    engine = InversionEngine()
    engine._write_config(request, output_directory)
    windowing = engine._window_waveforms(request, output_directory)
    if not windowing.startswith("Windowing complete"):
        raise RuntimeError(windowing)
    result = engine._run_instaseis_grid_search(request, output_directory)
    payload = {
        "benchmark": {
            "event": "30 May 2015 Geff, Illinois",
            "usgs_event_id": EVENT.event_id,
            "usgs_hypocentral_depth_km": EVENT.depth_km,
            "fixed_source_depth_km": args.source_depth_km,
            "station_selection": (
                "Published SLU BHZ/BHR/BHT station-locations"
                if args.station_selection == "slu" and single_station is None
                else f"{single_station} BHZ/BHR/BHT single station"
                if single_station is not None
                else "Complete broadband Z/R/T stations within 5 degrees"
            ),
            "minimum_component_snr": args.minimum_snr,
            "selected_station_count": len(stations),
            "selected_stations": stations,
            "components": list(args.components),
            "selected_windows": selected_windows or None,
            "waveform_units": "VEL",
            "frequency_band_hz": [
                minimum_frequency_hz,
                maximum_frequency_hz,
            ],
            "period_range_s": [
                args.minimum_period_s,
                args.maximum_period_s,
            ],
            "window": (
                f"Rayleigh DIST/{args.rayleigh_reference_velocity_km_s:g}; "
                f"Love DIST/{args.love_reference_velocity_km_s:g}; "
                f"-{args.pre_window_s:g}/+{args.post_window_s:g} s"
            ),
            "processing": (
                "convert DISP to VEL, detrend, 10% taper, "
                "causal 3-pole high-pass and low-pass"
            ),
            "surface_time_alignment": args.alignment,
            "reference": "Saint Louis University regional moment tensor",
            "reference_centroid_depth_km": SLU_CENTROID_DEPTH_KM,
            "reference_sdr_deg": list(SLU_REFERENCE_SDR),
            "windowing": windowing,
        },
        **result,
    }
    result_path = output_directory / "results.json"
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    project = save_project_for_inversion(
        output_directory,
        name=(
            "2015 Geff IL "
            f"{'single ' + single_station if single_station else 'SLU'} "
            f"{args.components.upper()} "
            "PyFK CRUST1 "
            f"{args.minimum_period_s:g}-{args.maximum_period_s:g} s"
        ),
    )
    print(json.dumps(payload["best_solution"], indent=2))
    print(
        f"stations={payload['station_count']} "
        f"waveforms={payload['waveform_count']}"
    )
    print(result_path)
    print(project.path)


if __name__ == "__main__":
    main()
