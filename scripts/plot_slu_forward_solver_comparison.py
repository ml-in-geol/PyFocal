#!/usr/bin/env python3
"""Compare Instaseis and PyFK CUS synthetics for the SLU catalog mechanism."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from pyfocal.gui.defaults import discover_gui_path_defaults

# Avoid a stale Numba cache in locally moved Instaseis installations.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

SLU_STRIKE_DEG = 155.0
SLU_DIP_DEG = 55.0
SLU_RAKE_DEG = 25.0
SLU_DEPTH_KM = 7.0
SLU_MW = 5.54
SLU_ORIGIN_TIME = "2011-08-23T17:51:05+00:00"


def parse_args() -> argparse.Namespace:
    defaults = discover_gui_path_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event-root", type=Path,
        default=defaults.runs_root / "events" / "20110823T175104_se609212",
    )
    parser.add_argument(
        "--instaseis-db", type=Path,
        default=defaults.instaseis_database,
        required=defaults.instaseis_database is None,
        help="CUS Instaseis database directory (default: PYFOCAL_INSTASEIS_DB or a discovered database).",
    )
    parser.add_argument(
        "--pyfk-model", type=Path,
        default=defaults.pyfk_model,
        required=defaults.pyfk_model is None,
        help="PyFK continuation model (default: PYFOCAL_PYFK_MODEL or the bundled CUS profile).",
    )
    parser.add_argument("--period-min-s", type=float, default=10.0)
    parser.add_argument("--period-max-s", type=float, default=30.0)
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument("--sample-interval-s", type=float, default=0.5)
    parser.add_argument("--pyfk-npt", type=int, default=2048)
    parser.add_argument("--pyfk-samples-before-arrival", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        help="PNG output path. A JSON file is written beside it.",
    )
    return parser.parse_args()


def _correlation(first, second, np) -> float | None:
    valid = np.isfinite(first) & np.isfinite(second)
    if int(valid.sum()) < 4:
        return None
    x = np.asarray(first[valid], dtype=float)
    y = np.asarray(second[valid], dtype=float)
    x -= float(np.mean(x))
    y -= float(np.mean(y))
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denominator <= 0.0:
        return None
    return float(np.dot(x, y) / denominator)


def _rms(data, np) -> float:
    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.sqrt(np.mean(finite * finite))) if len(finite) else 0.0


def _solver_options(args: argparse.Namespace, backend: str) -> dict[str, str]:
    return {
        "forward_solver": backend,
        "instaseis_db_path": str(args.instaseis_db.expanduser().resolve()),
        "pyfk_model_path": str(args.pyfk_model.expanduser().resolve()),
        "pyfk_dt_s": str(args.sample_interval_s),
        "pyfk_npt": str(args.pyfk_npt),
        "pyfk_samples_before_first_arrival": str(
            args.pyfk_samples_before_arrival
        ),
        "pyfk_nd_max_depth_km": "800",
        "pyfk_flattening": "true",
    }


def make_plot(args: argparse.Namespace) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy import Trace, UTCDateTime

    from pyfocal.services import InversionEngine
    from pyfocal.services.forward import open_forward_solver

    if args.period_min_s <= 0.0 or args.period_max_s <= args.period_min_s:
        raise ValueError("Period range must satisfy 0 < minimum < maximum.")
    if args.duration_s <= 0.0 or args.sample_interval_s <= 0.0:
        raise ValueError("Duration and sample interval must be positive.")

    event_root = args.event_root.expanduser().resolve()
    geometry_path = (
        event_root
        / "inversion"
        / "slu_32station_cus_7km_0p03_0p07"
        / "window_index.json"
    )
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    stations = sorted(
        (
            {
                "station": station,
                "distance_deg": float(entry["meta"]["distance_deg"]),
                "azimuth_deg": float(entry["meta"]["azimuth_deg"]),
            }
            for station, entry in geometry.items()
        ),
        key=lambda item: (item["distance_deg"], item["station"]),
    )
    distances = [item["distance_deg"] for item in stations]
    origin = UTCDateTime(SLU_ORIGIN_TIME)
    kind = "displacement"
    band_hz = (1.0 / args.period_max_s, 1.0 / args.period_min_s)

    instaseis_solver = open_forward_solver(
        _solver_options(args, "instaseis")
    )
    pyfk_solver = open_forward_solver(_solver_options(args, "pyfk"))
    for solver in (instaseis_solver, pyfk_solver):
        solver.prepare(distances, SLU_DEPTH_KM, origin, kind)

    engine = InversionEngine()
    scalar_moment = 10.0 ** (1.5 * SLU_MW + 9.1)
    moment = (
        engine._double_couple_coefficients(
            SLU_STRIKE_DEG,
            SLU_DIP_DEG,
            SLU_RAKE_DEG,
        )
        * scalar_moment
    )
    sample_count = int(round(args.duration_s / args.sample_interval_s)) + 1
    template = Trace(data=np.zeros(sample_count, dtype=np.float64))
    template.stats.starttime = origin
    template.stats.delta = args.sample_interval_s
    template.stats.channel = "BHZ"
    time_s = template.times()

    records: list[dict[str, object]] = []
    for index, station in enumerate(stations, start=1):
        print(
            f"[{index:02d}/{len(stations):02d}] {station['station']} "
            f"{station['distance_deg']:.2f} deg",
            flush=True,
        )
        synthetics: dict[str, object] = {}
        for solver in (instaseis_solver, pyfk_solver):
            greens = solver.get_greens_function(
                epicentral_distance_in_degree=station["distance_deg"],
                source_depth_in_m=SLU_DEPTH_KM * 1000.0,
                origin_time=origin,
                kind=kind,
                return_obspy_stream=True,
            )
            design = engine._forward_design_matrix(
                solver,
                greens,
                "Regional_z",
                template,
                origin,
                station["azimuth_deg"],
                band_hz,
                kind,
                processing_style="pyfocal",
            )
            if design is None:
                raise RuntimeError(
                    f"{solver.name} failed for {station['station']}."
                )
            synthetics[solver.name] = np.asarray(design @ moment, dtype=float)

        instaseis_velocity_greens = (
            instaseis_solver.get_greens_function(
                epicentral_distance_in_degree=station["distance_deg"],
                source_depth_in_m=SLU_DEPTH_KM * 1000.0,
                origin_time=origin,
                kind="velocity",
                return_obspy_stream=True,
            )
        )
        instaseis_velocity_design = engine._forward_design_matrix(
            instaseis_solver,
            instaseis_velocity_greens,
            "Regional_z",
            template,
            origin,
            station["azimuth_deg"],
            band_hz,
            "velocity",
            processing_style="pyfocal",
        )
        if instaseis_velocity_design is None:
            raise RuntimeError(
                f"Instaseis velocity failed for {station['station']}."
            )
        instaseis_velocity = np.asarray(
            instaseis_velocity_design @ moment,
            dtype=float,
        )
        pyfk_native_greens = pyfk_solver.get_greens_function(
            epicentral_distance_in_degree=station["distance_deg"],
            source_depth_in_m=SLU_DEPTH_KM * 1000.0,
            origin_time=origin,
            kind="velocity",
            return_obspy_stream=True,
        )
        pyfk_native_design = engine._forward_design_matrix(
            pyfk_solver,
            pyfk_native_greens,
            "Regional_z",
            template,
            origin,
            station["azimuth_deg"],
            band_hz,
            "velocity",
            processing_style="pyfocal",
        )
        if pyfk_native_design is None:
            raise RuntimeError(
                f"Native PyFK series failed for {station['station']}."
            )
        pyfk_native = np.asarray(
            pyfk_native_design @ moment,
            dtype=float,
        )
        instaseis_data = synthetics["instaseis"]
        pyfk_data = synthetics["pyfk"]
        pyfk_derivative = np.gradient(
            pyfk_native,
            args.sample_interval_s,
        )
        instaseis_rms = _rms(instaseis_data, np)
        pyfk_rms = _rms(pyfk_data, np)
        records.append(
            {
                **station,
                "instaseis": instaseis_data,
                "instaseis_velocity": instaseis_velocity,
                "pyfk": pyfk_data,
                "pyfk_native_impulse_response": pyfk_native,
                "pyfk_derivative": pyfk_derivative,
                "zero_lag_correlation": _correlation(
                    instaseis_data, pyfk_data, np
                ),
                "native_zero_lag_correlation": _correlation(
                    instaseis_data, pyfk_native, np
                ),
                "derivative_zero_lag_correlation": _correlation(
                    instaseis_data, pyfk_derivative, np
                ),
                "instaseis_velocity_to_native_pyfk_correlation": (
                    _correlation(
                        instaseis_velocity,
                        pyfk_native,
                        np,
                    )
                ),
                "instaseis_rms_m": instaseis_rms,
                "pyfk_rms_m": pyfk_rms,
                "pyfk_to_instaseis_rms_ratio": (
                    pyfk_rms / instaseis_rms
                    if instaseis_rms > 0.0
                    else None
                ),
            }
        )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(20.0, 16.0),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    colors = {"instaseis": "#1769aa", "pyfk": "#e07022"}
    row_scale = 0.42
    for row, record in enumerate(records):
        instaseis_data = np.asarray(record["instaseis"])
        pyfk_data = np.asarray(record["pyfk"])
        shared_peak = max(
            float(np.max(np.abs(instaseis_data))),
            float(np.max(np.abs(pyfk_data))),
        )
        instaseis_peak = float(np.max(np.abs(instaseis_data)))
        pyfk_peak = float(np.max(np.abs(pyfk_data)))
        shared_peak = shared_peak if shared_peak > 0.0 else 1.0
        instaseis_peak = instaseis_peak if instaseis_peak > 0.0 else 1.0
        pyfk_peak = pyfk_peak if pyfk_peak > 0.0 else 1.0

        axes[0].plot(
            time_s,
            row + row_scale * instaseis_data / shared_peak,
            color=colors["instaseis"],
            linewidth=0.75,
        )
        axes[0].plot(
            time_s,
            row + row_scale * pyfk_data / shared_peak,
            color=colors["pyfk"],
            linewidth=0.75,
        )
        axes[1].plot(
            time_s,
            row + row_scale * instaseis_data / instaseis_peak,
            color=colors["instaseis"],
            linewidth=0.75,
        )
        axes[1].plot(
            time_s,
            row + row_scale * pyfk_data / pyfk_peak,
            color=colors["pyfk"],
            linewidth=0.75,
        )
        for axis in axes:
            axis.axhline(row, color="0.88", linewidth=0.45, zorder=0)

    row_positions = np.arange(len(records))
    row_labels = [
        f"{record['station']}  {record['distance_deg']:.2f}\N{DEGREE SIGN}"
        for record in records
    ]
    velocity_guide = np.asarray(distances) * (math.pi / 180.0) * 6371.0 / 3.3
    for axis in axes:
        axis.plot(
            velocity_guide,
            row_positions,
            color="0.25",
            linestyle="--",
            linewidth=1.0,
            alpha=0.65,
            label="3.3 km/s",
        )
        axis.set_xlim(0.0, args.duration_s)
        axis.set_ylim(-0.7, len(records) - 0.3)
        axis.set_xlabel("Time after origin (s)")
        axis.grid(axis="x", color="0.9", linewidth=0.6)
    axes[0].set_yticks(row_positions, labels=row_labels, fontsize=8)
    axes[0].set_ylabel("Station (ordered by epicentral distance)")
    axes[0].set_title(
        "Shared station-pair normalization\n"
        "Relative solver amplitudes retained"
    )
    axes[1].set_title(
        "Independent solver normalization\n"
        "Phase and waveform shape emphasized"
    )

    correlations = [
        float(record["zero_lag_correlation"])
        for record in records
        if record["zero_lag_correlation"] is not None
    ]
    ratios = [
        float(record["pyfk_to_instaseis_rms_ratio"])
        for record in records
        if record["pyfk_to_instaseis_rms_ratio"] is not None
        and float(record["pyfk_to_instaseis_rms_ratio"]) > 0.0
    ]
    median_correlation = float(np.median(correlations))
    median_ratio = float(np.median(ratios))
    handles = [
        plt.Line2D(
            [0], [0], color=colors["instaseis"], linewidth=1.5,
            label="Instaseis CUS"
        ),
        plt.Line2D(
            [0], [0], color=colors["pyfk"], linewidth=1.5,
            label="PyFK CUS"
        ),
        plt.Line2D(
            [0], [0], color="0.25", linestyle="--", linewidth=1.0,
            label="3.3 km/s guide"
        ),
    ]
    axes[1].legend(
        handles=handles,
        loc="lower right",
        ncol=1,
        frameon=True,
        framealpha=0.9,
    )
    fig.suptitle(
        "Mineral, Virginia: pure CUS forward-solver benchmark, vertical displacement\n"
        f"SLU catalog DC {SLU_STRIKE_DEG:.0f}/{SLU_DIP_DEG:.0f}/"
        f"{SLU_RAKE_DEG:.0f}, Mw {SLU_MW:.2f}, depth {SLU_DEPTH_KM:.0f} km; "
        f"{args.period_min_s:g}\N{EN DASH}{args.period_max_s:g} s; "
        "no time shifts\n"
        f"Median zero-lag correlation = {median_correlation:.2f}; "
        f"median PyFK/Instaseis RMS ratio = {median_ratio:.2g}",
        fontsize=15,
    )

    output = (
        args.output.expanduser().resolve()
        if args.output
        else event_root
        / "forward_benchmarks"
        / "slu_catalog_cus_instaseis_vs_pyfk_Z_10_30s.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    derivative_correlations = [
        float(record["derivative_zero_lag_correlation"])
        for record in records
        if record["derivative_zero_lag_correlation"] is not None
    ]
    median_derivative_correlation = float(
        np.median(derivative_correlations)
    )
    native_correlations = [
        float(record["native_zero_lag_correlation"])
        for record in records
        if record["native_zero_lag_correlation"] is not None
    ]
    median_native_correlation = float(np.median(native_correlations))
    velocity_control_correlations = [
        float(
            record[
                "instaseis_velocity_to_native_pyfk_correlation"
            ]
        )
        for record in records
        if record[
            "instaseis_velocity_to_native_pyfk_correlation"
        ]
        is not None
    ]
    median_velocity_control_correlation = float(
        np.median(velocity_control_correlations)
    )
    derivative_output = output.with_name(
        f"{output.stem}_pyfk_derivative_test.png"
    )
    derivative_fig, derivative_axes = plt.subplots(
        1,
        3,
        figsize=(28.0, 16.0),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for row, record in enumerate(records):
        instaseis_data = np.asarray(record["instaseis"])
        pyfk_data = np.asarray(record["pyfk"])
        pyfk_native = np.asarray(
            record["pyfk_native_impulse_response"]
        )
        pyfk_derivative = np.asarray(record["pyfk_derivative"])
        instaseis_peak = max(float(np.max(np.abs(instaseis_data))), 1.0e-30)
        pyfk_peak = max(float(np.max(np.abs(pyfk_data))), 1.0e-30)
        native_peak = max(
            float(np.max(np.abs(pyfk_native))),
            1.0e-30,
        )
        derivative_peak = max(
            float(np.max(np.abs(pyfk_derivative))),
            1.0e-30,
        )
        for axis, comparison, comparison_peak, comparison_color in (
            (
                derivative_axes[0],
                pyfk_native,
                native_peak,
                colors["pyfk"],
            ),
            (
                derivative_axes[1],
                pyfk_derivative,
                derivative_peak,
                "#2b8c59",
            ),
        ):
            axis.plot(
                time_s,
                row + row_scale * instaseis_data / instaseis_peak,
                color=colors["instaseis"],
                linewidth=0.75,
            )
            axis.plot(
                time_s,
                row + row_scale * comparison / comparison_peak,
                color=comparison_color,
                linewidth=0.75,
            )
            axis.axhline(
                row,
                color="0.88",
                linewidth=0.45,
                zorder=0,
            )
        derivative_axes[2].plot(
            time_s,
            row + row_scale * instaseis_data / instaseis_peak,
            color=colors["instaseis"],
            linewidth=0.75,
        )
        derivative_axes[2].plot(
            time_s,
            row + row_scale * pyfk_data / pyfk_peak,
            color=colors["pyfk"],
            linewidth=0.75,
        )
        derivative_axes[2].axhline(
            row,
            color="0.88",
            linewidth=0.45,
            zorder=0,
        )
    for axis in derivative_axes:
        axis.plot(
            velocity_guide,
            row_positions,
            color="0.25",
            linestyle="--",
            linewidth=1.0,
            alpha=0.65,
        )
        axis.set_xlim(0.0, args.duration_s)
        axis.set_ylim(-0.7, len(records) - 0.3)
        axis.set_xlabel("Time after origin (s)")
        axis.grid(axis="x", color="0.9", linewidth=0.6)
    derivative_axes[0].set_yticks(
        row_positions,
        labels=row_labels,
        fontsize=8,
    )
    derivative_axes[0].set_ylabel(
        "Station (ordered by epicentral distance)"
    )
    derivative_axes[0].set_title(
        "Instaseis displacement vs native PyFK impulse response\n"
        f"Median zero-lag correlation = {median_native_correlation:.2f}"
    )
    derivative_axes[1].set_title(
        "Instaseis displacement vs d(native PyFK)/dt\n"
        f"Median zero-lag correlation = "
        f"{median_derivative_correlation:.2f}"
    )
    derivative_axes[2].set_title(
        "Instaseis displacement vs corrected PyFK displacement\n"
        f"Median zero-lag correlation = {median_correlation:.2f}"
    )
    derivative_axes[1].legend(
        handles=[
            handles[0],
            plt.Line2D(
                [0],
                [0],
                color="#2b8c59",
                linewidth=1.5,
                label="PyFK time derivative",
            ),
            handles[2],
        ],
        loc="lower right",
        frameon=True,
        framealpha=0.9,
    )
    derivative_axes[2].legend(
        handles=[
            handles[0],
            handles[1],
            handles[2],
        ],
        loc="lower right",
        frameon=True,
        framealpha=0.9,
    )
    derivative_fig.suptitle(
        "Derivative-convention test: Mineral, Virginia CUS vertical synthetics\n"
        f"SLU catalog DC {SLU_STRIKE_DEG:.0f}/{SLU_DIP_DEG:.0f}/"
        f"{SLU_RAKE_DEG:.0f}, Mw {SLU_MW:.2f}, depth {SLU_DEPTH_KM:.0f} km; "
        f"{args.period_min_s:g}\N{EN DASH}{args.period_max_s:g} s; "
        "independent normalization; no time shifts",
        fontsize=15,
    )
    derivative_fig.savefig(derivative_output, dpi=180)
    plt.close(derivative_fig)

    metadata = {
        "description": (
            "Pure forward comparison with no observations, inversion, or "
            "correlation-based time shifts."
        ),
        "source": {
            "label": "SLU preferred catalog mechanism",
            "origin_time": SLU_ORIGIN_TIME,
            "strike_deg": SLU_STRIKE_DEG,
            "dip_deg": SLU_DIP_DEG,
            "rake_deg": SLU_RAKE_DEG,
            "depth_km": SLU_DEPTH_KM,
            "moment_magnitude": SLU_MW,
            "scalar_moment_nm": scalar_moment,
        },
        "processing": {
            "units": "displacement_m",
            "period_range_s": [args.period_min_s, args.period_max_s],
            "filter": {
                "type": "bandpass",
                "frequency_hz": list(band_hz),
                "corners": 2,
                "zerophase": True,
                "whole_trace_taper_fraction": 0.05,
            },
            "time_range_after_origin_s": [0.0, args.duration_s],
            "sample_interval_s": args.sample_interval_s,
            "time_shift_s": 0.0,
        },
        "models": {
            "instaseis": str(args.instaseis_db.expanduser().resolve()),
            "pyfk": str(args.pyfk_model.expanduser().resolve()),
            "pyfk_npt": args.pyfk_npt,
            "pyfk_flattening": True,
        },
        "summary": {
            "station_count": len(records),
            "median_zero_lag_correlation": median_correlation,
            "median_derivative_zero_lag_correlation": (
                median_derivative_correlation
            ),
            "median_native_zero_lag_correlation": (
                median_native_correlation
            ),
            "median_instaseis_velocity_to_native_pyfk_correlation": (
                median_velocity_control_correlation
            ),
            "median_pyfk_to_instaseis_rms_ratio": median_ratio,
        },
        "stations": [
            {
                key: value
                for key, value in record.items()
                if key not in {
                    "instaseis",
                    "instaseis_velocity",
                    "pyfk",
                    "pyfk_native_impulse_response",
                    "pyfk_derivative",
                }
            }
            for record in records
        ],
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output}")
    print(f"Wrote {derivative_output}")
    print(f"Wrote {output.with_suffix('.json')}")
    return output


def main() -> None:
    make_plot(parse_args())


if __name__ == "__main__":
    main()
