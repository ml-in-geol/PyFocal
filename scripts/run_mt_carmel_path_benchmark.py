#!/usr/bin/env python3
"""Run the 2008 Mt. Carmel surface-wave benchmark with CRUST1 path models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from pyfocal.gui.defaults import discover_gui_path_defaults
from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.project import save_project_for_inversion


SLU_REFERENCE_SDR = (295.0, 76.0, 14.0)


def parse_args() -> argparse.Namespace:
    defaults = discover_gui_path_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event-root",
        type=Path,
        default=defaults.runs_root / "events" / "20080418T093659_nm606657",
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
        default="mt_carmel_pyfk_crust1_paths_slu_0p03_0p07",
    )
    parser.add_argument("--minimum-period-s", type=float, default=14.2857142857)
    parser.add_argument("--maximum-period-s", type=float, default=33.3333333333)
    parser.add_argument("--maximum-distance-deg", type=float, default=5.0)
    parser.add_argument("--pre-window-s", type=float, default=20.0)
    parser.add_argument("--post-window-s", type=float, default=30.0)
    parser.add_argument("--pyfk-dt-s", type=float, default=0.5)
    parser.add_argument("--pyfk-npt", type=int, default=2048)
    parser.add_argument("--grid-step-deg", type=float, default=5.0)
    parser.add_argument("--max-shift-s", type=float, default=20.0)
    parser.add_argument("--fit-rate-hz", type=float, default=1.0)
    args = parser.parse_args()
    if args.minimum_period_s <= 0.0:
        parser.error("--minimum-period-s must be positive.")
    if args.maximum_period_s <= args.minimum_period_s:
        parser.error("--maximum-period-s must exceed --minimum-period-s.")
    if not 0.0 < args.maximum_distance_deg <= 180.0:
        parser.error("--maximum-distance-deg must be in the range (0, 180].")
    if args.pre_window_s < 0.0 or args.post_window_s <= 0.0:
        parser.error("Window padding must have nonnegative pre-time and positive post-time.")
    if args.pyfk_dt_s <= 0.0:
        parser.error("--pyfk-dt-s must be positive.")
    if args.pyfk_npt < 4 or args.pyfk_npt & (args.pyfk_npt - 1):
        parser.error("--pyfk-npt must be a power of two and at least 4.")
    maximum_frequency_hz = 1.0 / args.minimum_period_s
    if 0.5 / args.pyfk_dt_s <= maximum_frequency_hz:
        parser.error("PyFK Nyquist frequency must exceed the requested maximum frequency.")
    if args.fit_rate_hz <= 2.0 * maximum_frequency_hz:
        parser.error("--fit-rate-hz must exceed twice the requested maximum frequency.")
    return args


def complete_rtz_stations(processed_directory: Path) -> list[str]:
    from obspy import read

    components: dict[str, set[str]] = {}
    for filename in processed_directory.glob("*.sac"):
        trace = read(str(filename), headonly=True)[0]
        location = str(trace.stats.location) or "--"
        station = f"{trace.stats.network}.{trace.stats.station}.{location}"
        components.setdefault(station, set()).add(str(trace.stats.channel)[-1])
    return sorted(
        station
        for station, available in components.items()
        if {"Z", "R", "T"} <= available
    )


def main() -> None:
    args = parse_args()
    event_root = args.event_root.expanduser().resolve()
    event_data = json.loads(
        (event_root / "metadata" / "event.json").read_text(encoding="utf-8")
    )
    event = SeismicEvent(
        event_id=str(event_data["event_id"]),
        origin_time=datetime.fromisoformat(str(event_data["origin_time"])),
        latitude=float(event_data["latitude"]),
        longitude=float(event_data["longitude"]),
        depth_km=float(event_data["depth_km"]),
        magnitude=float(event_data["magnitude"]),
        place=str(event_data["place"]),
    )
    stations = complete_rtz_stations(event_root / "waveforms" / "processed")
    if not stations:
        raise RuntimeError("No complete processed Z/R/T stations were found.")

    output_directory = event_root / "inversion" / args.output_name
    path_cache = output_directory / "path_models"
    period_range = f"{args.minimum_period_s:.12g}-{args.maximum_period_s:.12g}"
    minimum_frequency_hz = 1.0 / args.maximum_period_s
    maximum_frequency_hz = 1.0 / args.minimum_period_s
    frequency_label = (
        f"{minimum_frequency_hz:.6g}-{maximum_frequency_hz:.6g} Hz "
        f"({args.minimum_period_s:.6g}-{args.maximum_period_s:.6g} s)"
    )
    request = InversionRequest(
        event=event,
        event_root=event_root,
        method="grid_search",
        velocity_model="ak135",
        frequency_band=frequency_label,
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
            "windowing_mode": "regional_full_waveform",
            "regional_period_range_s": period_range,
            "regional_rayleigh_reference_velocity_km_s": "3.3",
            "regional_love_reference_velocity_km_s": "3.6",
            "regional_pre_window_s": str(args.pre_window_s),
            "regional_post_window_s": str(args.post_window_s),
            "regional_processing_style": "slu_cps",
            "regional_include_p": "false",
            "phase_travel_times": "taup",
            "use_p": "false",
            "use_s": "false",
            "use_rayleigh": "true",
            "use_love": "true",
            "minimum_window_coverage_fraction": "0.90",
            "minimum_window_snr": "0",
            "noise_window_s": "60",
            "minimum_inversion_distance_deg": "0",
            "maximum_inversion_distance_deg": str(args.maximum_distance_deg),
            "trace_weight_mode": "distance",
            "trace_distance_reference_km": "100",
            "surface_time_alignment": "waveform_xcorr",
            "surface_max_time_shift_s": str(args.max_shift_s),
            "grid_fit_sample_rate_hz": str(args.fit_rate_hz),
            "grid_strike_step_deg": str(args.grid_step_deg),
            "grid_dip_step_deg": str(args.grid_step_deg),
            "grid_rake_step_deg": str(args.grid_step_deg),
            "grid_top_n": "100",
            "grid_reference_sdr": ",".join(str(value) for value in SLU_REFERENCE_SDR),
            "surface_window_description": (
                f"Rayleigh DIST/3.3 and Love DIST/3.6 "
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
            "event": "18 April 2008 Mt. Carmel, Illinois",
            "station_selection": (
                "Complete broadband Z/R/T stations within "
                f"{args.maximum_distance_deg:g} degrees"
            ),
            "selected_station_count": len(stations),
            "selected_stations": stations,
            "frequency_band_hz": [minimum_frequency_hz, maximum_frequency_hz],
            "period_range_s": [args.minimum_period_s, args.maximum_period_s],
            "window": (
                f"DIST/3.3 -{args.pre_window_s:g}/+{args.post_window_s:g} s"
            ),
            "processing": (
                "detrend, 10% taper, causal 3-pole high-pass and low-pass"
            ),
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
            f"Mt. Carmel {args.minimum_period_s:g}-"
            f"{args.maximum_period_s:g} s PyFK CRUST1"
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
