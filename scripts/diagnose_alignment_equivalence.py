#!/usr/bin/env python3
"""Compare grid-search mechanisms under two fixed surface-wave alignments.

This diagnostic is intentionally separate from the inversion UI.  It holds
depth, data windows, Green's functions, and scalar-moment fitting fixed while
comparing (1) isotropic Rayleigh-envelope station shifts and (2) shifts fitted
once to the USGS W-phase waveform at every trace.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


WPHASE_SDR = (178.0, 57.0, 71.0)
WPHASE_MW = 5.8


def _waveform_shift(synthetic, observed, max_shift_samples: int, np) -> tuple[int, float | None]:
    """Signed normalized correlation lag using non-wrapping overlap."""
    best_lag = 0
    best_correlation = -np.inf
    for lag in range(-max_shift_samples, max_shift_samples + 1):
        if lag > 0:
            source, data = synthetic[:-lag], observed[lag:]
        elif lag < 0:
            source, data = synthetic[-lag:], observed[:lag]
        else:
            source, data = synthetic, observed
        if len(data) < 4:
            continue
        denominator = float(np.linalg.norm(source) * np.linalg.norm(data))
        if denominator <= 0.0:
            continue
        correlation = float(np.dot(source, data) / denominator)
        if math.isfinite(correlation) and correlation > best_correlation:
            best_lag, best_correlation = lag, correlation
    return best_lag, (best_correlation if math.isfinite(best_correlation) else None)


def _score_coefficient(coefficient, normal, projection, energy: float, np, *, positive_only: bool = False):
    denominator = float(coefficient @ normal @ coefficient)
    if denominator <= 0.0 or not math.isfinite(denominator):
        return None
    scalar_moment = float(coefficient @ projection / denominator)
    if positive_only:
        scalar_moment = max(0.0, scalar_moment)
    sse = max(0.0, energy - scalar_moment * scalar_moment * denominator)
    return scalar_moment, sse, 1.0 - sse / energy


def _grid_scores(engine, normal, projection, energy: float, np):
    """Score the production 10/5/10 double-couple lattice."""
    rows: list[dict[str, float]] = []
    for strike in engine._grid_values(0.0, 360.0, 10.0, endpoint=False):
        for dip in engine._grid_values(0.0, 90.0, 5.0, endpoint=True):
            for rake in engine._grid_values(-180.0, 180.0, 10.0, endpoint=False):
                coefficient = engine._double_couple_coefficients(strike, dip, rake)
                scored = _score_coefficient(coefficient, normal, projection, energy, np)
                if scored is None:
                    continue
                scalar_moment, sse, vr = scored
                output_rake = rake
                if scalar_moment < 0.0:
                    scalar_moment = -scalar_moment
                    output_rake = engine._wrap_rake(rake + 180.0)
                rows.append(
                    {
                        "strike_deg": strike,
                        "dip_deg": dip,
                        "rake_deg": output_rake,
                        "input_rake_deg": rake,
                        "scalar_moment_nm": scalar_moment,
                        "sum_squared_residual": sse,
                        "variance_reduction": vr,
                    }
                )
    rows.sort(key=lambda item: item["sum_squared_residual"])
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def _summarize_shifts(shifts: list[dict[str, object]], limit_s: float, np) -> dict[str, object]:
    values = np.asarray([float(item["shift_s"]) for item in shifts], dtype=float)
    return {
        "count": int(len(values)),
        "minimum_s": float(values.min()) if len(values) else None,
        "median_s": float(np.median(values)) if len(values) else None,
        "maximum_s": float(values.max()) if len(values) else None,
        "at_absolute_limit": int(sum(abs(value) >= limit_s - 1.0e-9 for value in values)),
    }


def run(event_root: Path, inversion_dir: Path, output: Path, minimum_distance_deg: float = 0.0) -> dict[str, object]:
    import numpy as np
    import instaseis
    from obspy import read
    from scipy.signal import hilbert

    from pyfocal.models import InversionRequest, SeismicEvent
    from pyfocal.services import InversionEngine
    from pyfocal.utils import waveform_unit_to_kind

    config = json.loads((inversion_dir / "config.json").read_text(encoding="utf-8"))
    index = json.loads((inversion_dir / "window_index.json").read_text(encoding="utf-8"))
    event_data = config["event"]
    event = SeismicEvent(
        event_id=event_data["event_id"],
        origin_time=__import__("datetime").datetime.fromisoformat(event_data["origin_time"]),
        latitude=float(event_data["latitude"]),
        longitude=float(event_data["longitude"]),
        depth_km=11.0,
        magnitude=float(event_data["magnitude"]),
        place=event_data["place"],
    )
    options = dict(config["extra_options"])
    options.update(
        {
            "rayleigh_period_range_s": "20-60",
            "love_period_range_s": "20-60",
            "surface_max_time_shift_s": "30",
        }
    )
    request = InversionRequest(event, event_root, "grid_search", config["velocity_model"], config["frequency_band"], options)
    engine = InversionEngine()
    origin = engine._event_origin_utc(request)
    database = instaseis.open_db(options["instaseis_db_path"])
    kind = waveform_unit_to_kind(options.get("waveform_units", "DISP"))
    fit_rate = engine._grid_fit_sample_rate_hz(request)
    wphase_coefficient = engine._double_couple_coefficients(*WPHASE_SDR)

    station_records: dict[str, list[dict[str, object]]] = {}
    for station, entry in sorted(index.items()):
        meta = entry.get("meta", {})
        try:
            distance_deg = float(meta["distance_deg"])
            azimuth_deg = float(meta["azimuth_deg"])
        except (KeyError, TypeError, ValueError):
            continue
        if distance_deg < minimum_distance_deg:
            continue
        greens = database.get_greens_function(
            epicentral_distance_in_degree=distance_deg,
            source_depth_in_m=11_000.0,
            origin_time=origin,
            kind=kind,
            return_obspy_stream=True,
        )
        records: list[dict[str, object]] = []
        for phase in ("Rayleigh_z", "Love_t"):
            filename = entry.get(phase)
            if not filename:
                continue
            trace = read(str(filename))[0]
            design = engine._minson_design_matrix(
                greens, phase, trace, origin, azimuth_deg, engine._band_for_window(request, phase)
            )
            if design is None:
                continue
            observed = engine._trace_array(trace, np)
            valid = np.isfinite(observed) & np.all(np.isfinite(design), axis=1) & np.any(np.abs(design) > 0.0, axis=1)
            if int(valid.sum()) < 4:
                continue
            design, observed, delta_s = engine._resample_grid_fit_data(
                design[valid], observed[valid], float(trace.stats.delta), fit_rate, np
            )
            if len(observed) >= 4:
                records.append({"phase": phase, "design": design, "observed": observed, "delta_s": delta_s})
        if records:
            station_records[station] = records

    def accumulate(mode: str):
        normal = np.zeros((6, 6), dtype=float)
        projection = np.zeros(6, dtype=float)
        energy = 0.0
        count = 0
        shifts: list[dict[str, object]] = []
        for station, records in station_records.items():
            shared_shift_s = 0.0
            shared_correlation: float | None = None
            if mode == "isotropic_envelope":
                rayleigh = next((record for record in records if record["phase"] == "Rayleigh_z"), None)
                if rayleigh is not None:
                    shared_shift_s, shared_correlation = engine._select_envelope_shift(
                        rayleigh["design"] @ engine._isotropic_coefficients(np),
                        rayleigh["observed"],
                        rayleigh["delta_s"],
                        30.0,
                        hilbert,
                        np,
                    )
            for record in records:
                if mode == "isotropic_envelope":
                    shift_s, correlation = shared_shift_s, shared_correlation
                else:
                    max_lag = int(round(50.0 / record["delta_s"]))
                    lag, correlation = _waveform_shift(
                        record["design"] @ wphase_coefficient,
                        record["observed"],
                        max_lag,
                        np,
                    )
                    shift_s = lag * record["delta_s"]
                lag = int(round(shift_s / record["delta_s"]))
                design, observed = engine._lagged_overlap(record["design"], record["observed"], lag)
                if len(observed) < 4:
                    continue
                normal += design.T @ design
                projection += design.T @ observed
                energy += float(np.dot(observed, observed))
                count += len(observed)
                shifts.append({"station": station, "phase": record["phase"], "shift_s": shift_s, "correlation": correlation})
        exact = _score_coefficient(wphase_coefficient, normal, projection, energy, np, positive_only=True)
        nearest = engine._double_couple_coefficients(180.0, 55.0, 70.0)
        nearest_score = _score_coefficient(nearest, normal, projection, energy, np, positive_only=True)
        grid = _grid_scores(engine, normal, projection, energy, np)
        nearest_row = next(
            row
            for row in grid
            if (row["strike_deg"], row["dip_deg"], row["input_rake_deg"]) == (180.0, 55.0, 70.0)
        )
        return {
            "mode": mode,
            "trace_count": len(shifts),
            "sample_count": count,
            "shift_summary": _summarize_shifts(shifts, 30.0 if mode == "isotropic_envelope" else 50.0, np),
            "shift_details": shifts,
            "exact_wphase_sdr": {
                "sdr": list(WPHASE_SDR),
                "fitted_scalar_moment_nm": exact[0],
                "variance_reduction": exact[2],
                "sum_squared_residual": exact[1],
            },
            "nearest_lattice_wphase": {
                "sdr": [180.0, 55.0, 70.0],
                "fitted_scalar_moment_nm": nearest_score[0],
                "variance_reduction": nearest_score[2],
                "sum_squared_residual": nearest_score[1],
                "rank": nearest_row["rank"],
            },
            "best_lattice_solution": grid[0],
        }

    result = {
        "event_id": event.event_id,
        "source_depth_km": 11.0,
        "period_range_s": "20-60",
        "minimum_distance_deg": minimum_distance_deg,
        "grid": {"strike_step_deg": 10.0, "dip_step_deg": 5.0, "rake_step_deg": 10.0},
        "isotropic_shared_station_shift": accumulate("isotropic_envelope"),
        "wphase_fixed_per_trace_shift": accumulate("wphase_waveform"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_root", type=Path)
    parser.add_argument("--inversion-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-distance-deg", type=float, default=0.0)
    args = parser.parse_args()
    result = run(
        args.event_root.expanduser().resolve(),
        args.inversion_dir.expanduser().resolve(),
        args.output.expanduser().resolve(),
        args.min_distance_deg,
    )
    for name in ("isotropic_shared_station_shift", "wphase_fixed_per_trace_shift"):
        row = result[name]
        exact = row["exact_wphase_sdr"]
        nearest = row["nearest_lattice_wphase"]
        best = row["best_lattice_solution"]
        print(f"{name}: exact W-phase VR={100 * exact['variance_reduction']:.2f}%, nearest rank={nearest['rank']}, nearest VR={100 * nearest['variance_reduction']:.2f}%")
        print(f"  grid best={best['strike_deg']:.0f}/{best['dip_deg']:.0f}/{best['rake_deg']:.0f}, VR={100 * best['variance_reduction']:.2f}%")


if __name__ == "__main__":
    main()
