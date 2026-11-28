#!/usr/bin/env python3
"""Run the Mineral, Virginia SLU-station benchmark with a CUS forward model."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from pyfocal.gui.defaults import discover_gui_path_defaults
from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.inversion import InversionEngine
from pyfocal.services.project import save_project_for_inversion


SLU_STATIONS = (
    "IU.HRV.00",
    "IU.SSPA.00",
    "IU.WCI.00",
    "IU.WVT.00",
    "LD.ACCN.--",
    "LD.FRNY.--",
    "LD.WVNY.--",
    "NM.BLO.--",
    "NM.OLIL.--",
    "NM.USIN.--",
    "NM.UTMT.01",
    "PE.PSUB.--",
    "TA.Q44A.--",
    "TA.R44A.--",
    "TA.S44A.--",
    "TA.S45A.--",
    "TA.SFIN.--",
    "TA.TIGA.--",
    "TA.Y47A.--",
    "US.AAM.00",
    "US.ACSO.00",
    "US.BINY.00",
    "US.BLA.00",
    "US.CNNC.00",
    "US.ERPA.00",
    "US.GLMI.00",
    "US.GOGA.00",
    "US.LBNH.00",
    "US.LONY.00",
    "US.LRAL.00",
    "US.MCWV.00",
    "US.TZTN.00",
)


def parse_args() -> argparse.Namespace:
    defaults = discover_gui_path_defaults()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--event-root",
        type=Path,
        default=defaults.runs_root / "events" / "20110823T175104_se609212",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=defaults.instaseis_database,
        help="CUS Instaseis database directory (default: PYFOCAL_INSTASEIS_DB or a discovered database).",
    )
    parser.add_argument(
        "--forward-solver",
        choices=("instaseis", "pyfk"),
        default="instaseis",
    )
    parser.add_argument(
        "--pyfk-model",
        type=Path,
        default=defaults.pyfk_model,
        help="PyFK continuation model (default: PYFOCAL_PYFK_MODEL or the bundled CUS profile).",
    )
    parser.add_argument(
        "--pyfk-model-mode",
        choices=("fixed", "crust1_path_average"),
        default="fixed",
    )
    parser.add_argument(
        "--crust1-data",
        type=Path,
        default=defaults.crust1_directory,
        help="Directory containing the four CRUST1.0 grids (default: PYFOCAL_CRUST1_DATA or a discovered grid).",
    )
    parser.add_argument(
        "--pyfk-path-cache",
        type=Path,
        default=defaults.path_model_cache,
    )
    parser.add_argument("--pyfk-path-sample-step-km", type=float, default=50.0)
    parser.add_argument("--pyfk-path-mantle-splice-km", type=float, default=60.0)
    parser.add_argument("--pyfk-dt-s", type=float, default=0.5)
    parser.add_argument("--pyfk-npt", type=int, default=2048)
    parser.add_argument("--pyfk-samples-before-arrival", type=int, default=100)
    parser.add_argument("--pyfk-nd-max-depth-km", type=float, default=800.0)
    parser.add_argument(
        "--no-pyfk-flattening",
        action="store_true",
        help="Disable PyFK Earth flattening (enabled by default).",
    )
    parser.add_argument("--depth-km", type=float, default=7.0)
    parser.add_argument("--grid-step-deg", type=float, default=5.0)
    parser.add_argument("--max-shift-s", type=float, default=20.0)
    parser.add_argument(
        "--rayleigh-reference-velocity-km-s",
        type=float,
        default=3.3,
    )
    parser.add_argument(
        "--love-reference-velocity-km-s",
        type=float,
        default=3.6,
    )
    parser.add_argument("--fit-rate-hz", type=float, default=1.0)
    parser.add_argument(
        "--station-selection",
        choices=("slu", "all-complete"),
        default="slu",
        help=(
            "Use the published SLU station list or every complete broadband "
            "Z/R/T station-location in the processed event data."
        ),
    )
    parser.add_argument(
        "--maximum-distance-deg",
        type=float,
        default=10.0,
        help="Maximum epicentral distance for inversion windows.",
    )
    phase_mode = parser.add_mutually_exclusive_group()
    phase_mode.add_argument(
        "--include-p",
        action="store_true",
        help="Add TauP Pz/Pr windows to the regional Z/R/T data vector.",
    )
    phase_mode.add_argument(
        "--p-only",
        action="store_true",
        help="Invert only TauP Pz/Pr windows, excluding regional Z/R/T.",
    )
    parser.add_argument("--p-period-range-s", default="4-12")
    parser.add_argument("--p-window-s", type=float, default=30.0)
    parser.add_argument("--p-max-shift-s", type=float, default=10.0)
    parser.add_argument(
        "--output-name",
        help="Output subdirectory name; a reproducible default is selected automatically.",
    )
    args = parser.parse_args()
    if args.forward_solver == "instaseis" and args.database is None:
        parser.error("supply --database or set PYFOCAL_INSTASEIS_DB for Instaseis")
    if args.forward_solver == "pyfk":
        if args.pyfk_model is None:
            parser.error("supply --pyfk-model or set PYFOCAL_PYFK_MODEL for PyFK")
        if args.pyfk_model_mode == "crust1_path_average" and args.crust1_data is None:
            parser.error("supply --crust1-data or set PYFOCAL_CRUST1_DATA for path averaging")
    return args


def complete_broadband_rtz_stations(
    processed_directory: Path,
    maximum_distance_deg: float,
) -> list[str]:
    from obspy import read

    components: dict[str, set[str]] = {}
    distances: dict[str, float] = {}
    for filename in processed_directory.glob("*.sac"):
        trace = read(str(filename), headonly=True)[0]
        channel = str(trace.stats.channel)
        if not channel.startswith(("BH", "HH", "LH")):
            continue
        location = str(trace.stats.location) or "--"
        station = (
            f"{trace.stats.network}.{trace.stats.station}.{location}"
        )
        components.setdefault(station, set()).add(channel[-1].upper())
        try:
            distances[station] = float(trace.stats.sac.gcarc)
        except (AttributeError, TypeError, ValueError):
            continue
    return sorted(
        station
        for station, available in components.items()
        if {"Z", "R", "T"} <= available
        and station in distances
        and 0.0 <= distances[station] <= maximum_distance_deg
    )


def main() -> None:
    args = parse_args()
    if not 0.0 < args.maximum_distance_deg <= 180.0:
        raise ValueError("--maximum-distance-deg must be in (0, 180].")
    if args.rayleigh_reference_velocity_km_s <= 0.0:
        raise ValueError(
            "--rayleigh-reference-velocity-km-s must be positive."
        )
    if args.love_reference_velocity_km_s <= 0.0:
        raise ValueError(
            "--love-reference-velocity-km-s must be positive."
        )
    include_p_windows = args.include_p or args.p_only
    selected_stations = (
        complete_broadband_rtz_stations(
            args.event_root / "waveforms" / "processed",
            args.maximum_distance_deg,
        )
        if args.station_selection == "all-complete"
        else list(SLU_STATIONS)
    )
    if not selected_stations:
        raise RuntimeError(
            "No complete broadband Z/R/T stations matched the selection."
        )
    event = SeismicEvent(
        event_id="se609212-slu-benchmark",
        origin_time=datetime.fromisoformat("2011-08-23T17:51:05+00:00"),
        latitude=37.910,
        longitude=-77.936,
        depth_km=args.depth_km,
        magnitude=5.8,
        place="Mineral, Virginia",
    )
    request = InversionRequest(
        event=event,
        event_root=args.event_root,
        method="grid_search",
        velocity_model="ak135",
        frequency_band=(
            f"P {args.p_period_range_s} s"
            if args.p_only
            else
            f"SLU 0.03-0.07 Hz plus P {args.p_period_range_s} s"
            if args.include_p
            else "SLU 0.03-0.07 Hz"
        ),
        extra_options={
            "forward_solver": args.forward_solver,
            "instaseis_db_path": str(args.database or ""),
            "pyfk_model_path": str(args.pyfk_model or ""),
            "pyfk_model_mode": args.pyfk_model_mode,
            "crust1_data_path": str(args.crust1_data or ""),
            "pyfk_path_cache_dir": str(args.pyfk_path_cache),
            "pyfk_path_sample_step_km": str(args.pyfk_path_sample_step_km),
            "pyfk_path_mantle_splice_depth_km": str(
                args.pyfk_path_mantle_splice_km
            ),
            "pyfk_dt_s": str(args.pyfk_dt_s),
            "pyfk_npt": str(args.pyfk_npt),
            "pyfk_samples_before_first_arrival": str(
                args.pyfk_samples_before_arrival
            ),
            "pyfk_nd_max_depth_km": str(args.pyfk_nd_max_depth_km),
            "pyfk_flattening": str(not args.no_pyfk_flattening),
            "waveform_units": "VEL",
            "selected_stations": ",".join(selected_stations),
            "windowing_mode": (
                "phase_windows" if args.p_only else "regional_full_waveform"
            ),
            "regional_period_range_s": "14.2857142857-33.3333333333",
            "regional_rayleigh_reference_velocity_km_s": str(
                args.rayleigh_reference_velocity_km_s
            ),
            "regional_love_reference_velocity_km_s": str(
                args.love_reference_velocity_km_s
            ),
            "regional_pre_window_s": "40",
            "regional_post_window_s": "50",
            "regional_processing_style": "slu_cps",
            "regional_include_p": str(args.include_p),
            "phase_travel_times": "taup",
            "use_p": str(include_p_windows),
            "use_s": "false",
            "use_rayleigh": str(not args.p_only),
            "use_love": str(not args.p_only),
            "p_window_s": str(args.p_window_s),
            "p_period_range_s": args.p_period_range_s,
            "body_wave_position_fraction": "0.25",
            "p_time_alignment": "shared_waveform_xcorr",
            "p_max_time_shift_s": str(args.p_max_shift_s),
            "minimum_window_coverage_fraction": "0.90",
            "minimum_window_snr": "0",
            "minimum_inversion_distance_deg": "0",
            "maximum_inversion_distance_deg": str(
                args.maximum_distance_deg
            ),
            "trace_weight_mode": "distance",
            "trace_distance_reference_km": "100",
            "surface_time_alignment": (
                "none" if args.p_only else "waveform_xcorr"
            ),
            "surface_max_time_shift_s": str(args.max_shift_s),
            "grid_fit_sample_rate_hz": str(args.fit_rate_hz),
            "grid_strike_step_deg": str(args.grid_step_deg),
            "grid_dip_step_deg": str(args.grid_step_deg),
            "grid_rake_step_deg": str(args.grid_step_deg),
            "grid_top_n": "100",
            "grid_reference_sdr": "155,55,25",
            "surface_window_description": (
                f"{args.p_window_s:g} s TauP PZ/PR windows"
                if args.p_only
                else
                f"Rayleigh DIST/{args.rayleigh_reference_velocity_km_s:g} "
                f"and Love DIST/{args.love_reference_velocity_km_s:g} "
                f"-40/+50 s "
                f"regional windows plus "
                f"{args.p_window_s:g} s TauP P windows"
                if args.include_p
                else (
                    f"Rayleigh DIST/"
                    f"{args.rayleigh_reference_velocity_km_s:g} and "
                    f"Love DIST/{args.love_reference_velocity_km_s:g} "
                    "-40/+50 s regional windows"
                )
            ),
        },
    )

    base_output_name = (
        "slu_32station_cus_7km_p_only_4_12s"
        if args.p_only
        else "slu_32station_cus_7km_0p03_0p07_plus_p_4_12s"
        if args.include_p
        else "slu_32station_cus_7km_0p03_0p07"
    )
    output_name = args.output_name or (
        (
            f"{base_output_name}_pyfk_crust1_paths"
            if args.pyfk_model_mode == "crust1_path_average"
            else f"{base_output_name}_pyfk"
        )
        if args.forward_solver == "pyfk"
        else base_output_name
    )
    output_dir = args.event_root / "inversion" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = InversionEngine()
    engine._write_config(request, output_dir)
    windowing = engine._window_waveforms(request, output_dir)
    if not windowing.startswith("Windowing complete"):
        raise RuntimeError(windowing)
    result = engine._run_instaseis_grid_search(request, output_dir)
    payload = {
        "benchmark": {
            "source": "SLU 2011 Mineral regional moment-tensor page",
            "forward_solver": args.forward_solver,
            "station_selection": args.station_selection,
            "selected_station_count": len(selected_stations),
            "selected_stations": selected_stations,
            "maximum_distance_deg": args.maximum_distance_deg,
            "forward_model": (
                {
                    "continuation_model": str(args.pyfk_model),
                    "model_mode": args.pyfk_model_mode,
                    "crust1_data": (
                        str(args.crust1_data)
                        if args.pyfk_model_mode == "crust1_path_average"
                        else None
                    ),
                }
                if args.forward_solver == "pyfk"
                else str(args.database)
            ),
            "slu_station_count": len(SLU_STATIONS),
            "p_only": args.p_only,
            "included_p_windows": include_p_windows,
            "p_period_range_s": (
                args.p_period_range_s if include_p_windows else None
            ),
            "p_window_s": args.p_window_s if include_p_windows else None,
            "slu_preferred_solution": {
                "depth_km": 7.0,
                "strike_deg": 155.0,
                "dip_deg": 55.0,
                "rake_deg": 25.0,
                "moment_magnitude": 5.54,
                "reported_fit": 0.7036,
            },
            "windowing": windowing,
        },
        **result,
    }
    result_path = output_dir / "results.json"
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    project = save_project_for_inversion(
        output_dir,
        name=(
            "Mineral VA all broadband <=10 deg SLU surface waves"
            if args.station_selection == "all-complete"
            and args.maximum_distance_deg == 10.0
            else f"Mineral VA {output_name}"
        ),
    )
    print(json.dumps(payload["best_solution"], indent=2))
    print(f"stations={payload['station_count']} waveforms={payload['waveform_count']}")
    print(result_path)
    print(project.path)


if __name__ == "__main__":
    main()
