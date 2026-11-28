#!/usr/bin/env python3
"""Run the 2023 Standard, Illinois regional PyFK/CRUST1 inversion."""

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
    event_id="us6000lnhy",
    origin_time=datetime(
        2023,
        11,
        15,
        10,
        41,
        55,
        916000,
        tzinfo=timezone.utc,
    ),
    latitude=41.2402,
    longitude=-89.1858,
    depth_km=5.688,
    magnitude=3.6,
    place="1 km SSW of Standard, Illinois",
)
USGS_EVENT_URL = (
    "https://earthquake.usgs.gov/earthquakes/eventpage/us6000lnhy/executive"
)
CATALOG_MAGNITUDE_TYPE = "mb_lg"
DEFAULT_OUTPUT_NAME = (
    "standard_5deg_bh_pyfk_crust1_0p10_0p50_vel_"
    "5p688km_xcorr10s_unweighted"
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
        default=DEFAULT_OUTPUT_NAME,
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--channel-family",
        choices=("BH", "HH", "LH", "broadband"),
        default="BH",
        help=(
            "Single channel family, or 'broadband' to use complete HH/BH "
            "stations with BH preferred when both are available."
        ),
    )
    parser.add_argument("--maximum-distance-deg", type=float, default=5.0)
    parser.add_argument("--source-depth-km", type=float, default=EVENT.depth_km)
    parser.add_argument("--grid-step-deg", type=float, default=5.0)
    parser.add_argument("--minimum-period-s", type=float, default=2.0)
    parser.add_argument("--maximum-period-s", type=float, default=10.0)
    parser.add_argument(
        "--components",
        choices=("zrt", "love-only"),
        default="zrt",
        help="Invert all regional Z/R/T windows or transverse Love windows only.",
    )
    parser.add_argument(
        "--exclude-stations",
        default="",
        help="Comma-separated NET.STA.LOC station identifiers to omit.",
    )
    parser.add_argument(
        "--trace-weight-mode",
        choices=(
            "none",
            "station_balanced",
            "component_balanced",
            "noise",
            "distance",
        ),
        default="none",
    )
    parser.add_argument("--reference-velocity-km-s", type=float, default=3.3)
    parser.add_argument("--pre-window-s", type=float, default=15.0)
    parser.add_argument("--post-window-s", type=float, default=20.0)
    parser.add_argument("--max-shift-s", type=float, default=10.0)
    parser.add_argument("--fit-rate-hz", type=float, default=2.0)
    parser.add_argument(
        "--waveform-units",
        choices=("DISP", "VEL", "ACC"),
        default="VEL",
        help="Physical waveform quantity used by the inversion and synthetics.",
    )
    parser.add_argument(
        "--misfit-mode",
        choices=("waveform", "amplitude_spectrum", "hybrid"),
        default="waveform",
        help="Grid-search objective; hybrid combines normalized waveform and spectrum residuals.",
    )
    parser.add_argument(
        "--spectral-weight",
        type=float,
        default=0.5,
        help="Amplitude-spectrum share of a hybrid objective, in [0, 1].",
    )
    parser.add_argument(
        "--spectral-taper-fraction",
        type=float,
        default=0.05,
        help="Taper fraction applied to copied windows before their FFT.",
    )
    parser.add_argument(
        "--spectral-frequency-weighting",
        choices=("log", "linear"),
        default="log",
        help="Frequency-bin weighting for amplitude spectra.",
    )
    parser.add_argument("--pyfk-dt-s", type=float, default=0.25)
    parser.add_argument("--pyfk-npt", type=int, default=2048)
    parser.add_argument(
        "--path-cache-dir",
        type=Path,
        help="Optional shared CRUST1 path-model cache directory.",
    )
    return parser.parse_args()


def complete_broadband_rtz_stations(
    processed_directory: Path,
    maximum_distance_deg: float,
    channel_family: str,
) -> list[str]:
    from obspy import read

    families = (
        ("BH", "HH")
        if channel_family == "broadband"
        else (channel_family,)
    )
    components: dict[tuple[str, str], set[str]] = {}
    distances: dict[tuple[str, str], float] = {}
    for filename in processed_directory.glob("*.sac"):
        trace = read(str(filename), headonly=True)[0]
        channel = str(trace.stats.channel).upper()
        family = channel[:2]
        if family not in families:
            continue
        location = str(trace.stats.location) or "--"
        station = f"{trace.stats.network}.{trace.stats.station}.{location}"
        key = (station, family)
        components.setdefault(key, set()).add(channel[-1])
        try:
            distances[key] = float(trace.stats.sac.gcarc)
        except (AttributeError, TypeError, ValueError):
            continue
    complete = sorted(
        key
        for key, available in components.items()
        if {"Z", "R", "T"} <= available
        and key in distances
        and 0.0 <= distances[key] < maximum_distance_deg
    )
    # Multiple location codes at one physical site are usually colocated
    # sensors. Keep one complete preferred family/location so that site does
    # not receive duplicate inversion weight.
    location_priority = {"00": 0, "--": 1, "10": 2}
    family_priority = {
        family: index for index, family in enumerate(families)
    }
    by_site: dict[str, list[tuple[str, str]]] = {}
    for station, family in complete:
        network, code, _location = station.split(".", maxsplit=2)
        by_site.setdefault(f"{network}.{code}", []).append(
            (station, family)
        )
    return sorted(
        min(
            candidates,
            key=lambda item: (
                location_priority.get(item[0].rsplit(".", 1)[-1], 3),
                family_priority[item[1]],
                item[0],
            ),
        )[0]
        for candidates in by_site.values()
    )


def download_data(
    output_root: Path,
    maximum_distance_deg: float,
    channel_family: str,
) -> Path:
    logger = AppLogger()
    logger.subscribe(print)
    request = DownloadRequest(
        event=EVENT,
        provider="IRIS",
        network="*",
        station="*",
        location="*",
        channel=(
            "BH*,HH*"
            if channel_family == "broadband"
            else f"{channel_family}*"
        ),
        before_origin_s=120,
        after_origin_s=300,
        min_epicentral_distance_deg=0.0,
        max_epicentral_distance_deg=maximum_distance_deg,
        output_root=output_root,
    )
    event_root, message = WaveformDownloader(logger).download(request)
    print(message)
    return event_root


def main() -> None:
    args = parse_args()
    if not 0.0 < args.maximum_distance_deg <= 180.0:
        raise ValueError("--maximum-distance-deg must be in (0, 180].")
    if not 0.0 < args.minimum_period_s < args.maximum_period_s:
        raise ValueError(
            "Periods must satisfy 0 < minimum period < maximum period."
        )
    if not 0.0 <= args.spectral_weight <= 1.0:
        raise ValueError("--spectral-weight must be in [0, 1].")
    if not 0.0 <= args.spectral_taper_fraction <= 0.5:
        raise ValueError("--spectral-taper-fraction must be in [0, 0.5].")

    output_root = args.output_root.expanduser().resolve()
    event_root = output_root / "events" / EVENT.event_key
    processed_directory = event_root / "waveforms" / "processed"
    existing_families = (
        ("BH", "HH")
        if args.channel_family == "broadband"
        else (args.channel_family,)
    )
    existing_family = [
        path
        for family in existing_families
        for path in processed_directory.glob(f"*.{family}?.sac")
    ]
    if (
        not args.skip_download
        and (args.force_download or not existing_family)
    ):
        event_root = download_data(
            output_root,
            args.maximum_distance_deg,
            args.channel_family,
        )
        processed_directory = event_root / "waveforms" / "processed"
    if not processed_directory.exists():
        raise RuntimeError(
            f"No processed waveforms at {processed_directory}; "
            "run without --skip-download."
        )

    stations = complete_broadband_rtz_stations(
        processed_directory,
        args.maximum_distance_deg,
        args.channel_family,
    )
    excluded_stations = {
        value.strip()
        for value in args.exclude_stations.split(",")
        if value.strip()
    }
    stations = [
        station for station in stations if station not in excluded_stations
    ]
    if not stations:
        raise RuntimeError(
            "No complete broadband Z/R/T station-locations were found "
            f"for channel selection {args.channel_family!r}."
        )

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
    minimum_frequency_hz = 1.0 / args.maximum_period_s
    maximum_frequency_hz = 1.0 / args.minimum_period_s
    period_range = f"{args.minimum_period_s:g}-{args.maximum_period_s:g}"
    selected_windows = (
        ",".join(f"{station}:Regional_t" for station in stations)
        if args.components == "love-only"
        else ""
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
            "waveform_units": args.waveform_units,
            "selected_stations": ",".join(stations),
            "selected_windows": selected_windows,
            "windowing_mode": "regional_full_waveform",
            "regional_period_range_s": period_range,
            "regional_rayleigh_reference_velocity_km_s": str(
                args.reference_velocity_km_s
            ),
            "regional_love_reference_velocity_km_s": str(
                args.reference_velocity_km_s
            ),
            "regional_pre_window_s": str(args.pre_window_s),
            "regional_post_window_s": str(args.post_window_s),
            "regional_processing_style": "slu_cps",
            "regional_include_p": "false",
            "phase_travel_times": "taup",
            "use_p": "false",
            "use_s": "false",
            "use_rayleigh": str(args.components == "zrt").lower(),
            "use_love": "true",
            "minimum_window_coverage_fraction": "0.90",
            "minimum_window_snr": "0",
            "noise_window_s": "60",
            "minimum_inversion_distance_deg": "0",
            "maximum_inversion_distance_deg": str(
                args.maximum_distance_deg
            ),
            "trace_weight_mode": args.trace_weight_mode,
            "surface_time_alignment": "waveform_xcorr",
            "surface_max_time_shift_s": str(args.max_shift_s),
            "grid_fit_sample_rate_hz": str(args.fit_rate_hz),
            "grid_strike_step_deg": str(args.grid_step_deg),
            "grid_dip_step_deg": str(args.grid_step_deg),
            "grid_rake_step_deg": str(args.grid_step_deg),
            "grid_top_n": "100",
            "grid_misfit_mode": args.misfit_mode,
            "spectral_weight": str(args.spectral_weight),
            "spectral_taper_fraction": str(args.spectral_taper_fraction),
            "spectral_frequency_weighting": args.spectral_frequency_weighting,
            "surface_window_description": (
                f"Z/R/T DIST/{args.reference_velocity_km_s:g} "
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
            "event": EVENT.place,
            "usgs_event_id": EVENT.event_id,
            "usgs_event_url": USGS_EVENT_URL,
            "catalog_origin_time": EVENT.origin_time.isoformat(),
            "catalog_latitude_deg": EVENT.latitude,
            "catalog_longitude_deg": EVENT.longitude,
            "catalog_depth_km": EVENT.depth_km,
            "catalog_magnitude": EVENT.magnitude,
            "catalog_magnitude_type": CATALOG_MAGNITUDE_TYPE,
            "fixed_source_depth_km": args.source_depth_km,
            "station_selection": (
                "One complete preferred broadband Z/R/T channel family and "
                "location per physical station "
                f"inside {args.maximum_distance_deg:g} degrees"
            ),
            "channel_family": args.channel_family,
            "selected_station_count": len(stations),
            "selected_stations": stations,
            "components": (
                ["Regional_t"]
                if args.components == "love-only"
                else ["Regional_z", "Regional_r", "Regional_t"]
            ),
            "waveform_units": args.waveform_units,
            "frequency_band_hz": [
                minimum_frequency_hz,
                maximum_frequency_hz,
            ],
            "period_range_s": [
                args.minimum_period_s,
                args.maximum_period_s,
            ],
            "window": (
                f"DIST/{args.reference_velocity_km_s:g} "
                f"-{args.pre_window_s:g}/+{args.post_window_s:g} s"
            ),
            "processing": (
                {
                    "DISP": "use processed displacement, ",
                    "VEL": "convert DISP to VEL, ",
                    "ACC": "convert DISP to ACC, ",
                }[args.waveform_units]
                + "detrend, 10% taper, causal 3-pole high-pass and low-pass"
            ),
            "surface_time_alignment": "waveform_xcorr",
            "maximum_shift_s": args.max_shift_s,
            "trace_weight_mode": args.trace_weight_mode,
            "misfit_objective": args.misfit_mode,
            "spectral_weight": args.spectral_weight,
            "spectral_taper_fraction": args.spectral_taper_fraction,
            "spectral_frequency_weighting": args.spectral_frequency_weighting,
            "excluded_stations": sorted(excluded_stations),
            "reference_mechanism": None,
            "windowing": windowing,
        },
        **result,
    }
    result_path = output_directory / "results.json"
    result_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    project = save_project_for_inversion(
        output_directory,
        name=(
            f"{EVENT.event_id} {EVENT.place} regional PyFK CRUST1 "
            f"{args.minimum_period_s:g}-{args.maximum_period_s:g} s "
            f"{args.misfit_mode}"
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
