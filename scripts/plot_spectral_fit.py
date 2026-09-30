#!/usr/bin/env python3
"""Plot station-by-station amplitude-spectrum fits for a saved inversion."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


PHASE_ORDER = (
    "Pz",
    "Pr",
    "Sz",
    "Sr",
    "St",
    "Rayleigh_z",
    "Love_t",
    "Regional_z",
    "Regional_r",
    "Regional_t",
)
PHASE_LABELS = {
    "Pz": "P Z",
    "Pr": "P R",
    "Sz": "S Z",
    "Sr": "S R",
    "St": "S T",
    "Rayleigh_z": "Rayleigh Z",
    "Love_t": "Love T",
    "Regional_z": "Regional Z",
    "Regional_r": "Regional R",
    "Regional_t": "Regional T",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "event_root",
        type=Path,
        help="PyFocal event directory containing inversion artifacts.",
    )
    parser.add_argument(
        "--inversion-dir",
        type=Path,
        help="Directory containing config.json, results.json, and window_index.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output PNG path; defaults to INVERSION_DIR/spectral_fit_best.png.",
    )
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object at {path}.")
    return payload


def _result_details(results: dict[str, Any]) -> dict[str, Any]:
    direct = results.get("direct_least_squares")
    if isinstance(direct, dict) and isinstance(direct.get("solution"), dict):
        return direct
    grid = results.get("grid_search")
    if isinstance(grid, dict) and isinstance(grid.get("best_solution"), dict):
        return grid
    if isinstance(results.get("best_solution"), dict):
        return results
    raise ValueError("No completed inversion solution was found in results.json.")


def _solution(details: dict[str, Any]) -> dict[str, Any]:
    value = details.get("solution", details.get("best_solution"))
    if not isinstance(value, dict):
        raise ValueError("The inversion result has no solution payload.")
    return value


def _cosine_taper(sample_count: int, fraction: float, np):
    taper = np.ones(sample_count, dtype=float)
    edge = min(int(round(fraction * sample_count)), sample_count // 2)
    if edge > 0:
        phase = np.linspace(0.0, math.pi, edge, endpoint=False)
        values = 0.5 * (1.0 - np.cos(phase))
        taper[:edge] = values
        taper[-edge:] = values[::-1]
    return taper


def _spectra(
    observed,
    synthetic,
    delta_s: float,
    band_hz: tuple[float, float],
    taper_fraction: float,
    frequency_weighting: str,
    np,
) -> dict[str, Any] | None:
    sample_count = min(len(observed), len(synthetic))
    if sample_count < 8 or delta_s <= 0.0:
        return None
    observed = np.asarray(observed[:sample_count], dtype=float)
    synthetic = np.asarray(synthetic[:sample_count], dtype=float)
    if not np.isfinite(observed).all() or not np.isfinite(synthetic).all():
        return None
    observed -= float(np.mean(observed))
    synthetic -= float(np.mean(synthetic))
    taper = _cosine_taper(sample_count, taper_fraction, np)
    frequencies = np.fft.rfftfreq(sample_count, d=delta_s)
    observed_amplitude = np.abs(np.fft.rfft(observed * taper))
    synthetic_amplitude = np.abs(np.fft.rfft(synthetic * taper))
    low, high = band_hz
    mask = (
        (frequencies >= low)
        & (frequencies <= high)
        & (frequencies > 0.0)
    )
    if int(np.count_nonzero(mask)) < 2:
        return None
    frequencies = frequencies[mask]
    observed_amplitude = observed_amplitude[mask]
    synthetic_amplitude = synthetic_amplitude[mask]
    if frequency_weighting == "log":
        frequency_weights = 1.0 / frequencies
        frequency_weights /= float(np.mean(frequency_weights))
    else:
        frequency_weights = np.ones_like(frequencies)
    root_weight = np.sqrt(frequency_weights)
    weighted_observed = observed_amplitude * root_weight
    weighted_synthetic = synthetic_amplitude * root_weight
    energy = float(weighted_observed @ weighted_observed)
    residual = weighted_observed - weighted_synthetic
    residual_energy = float(residual @ residual)
    return {
        "frequency_hz": frequencies,
        "observed_amplitude": observed_amplitude,
        "synthetic_amplitude": synthetic_amplitude,
        "weighted_data_energy": energy,
        "weighted_residual_energy": residual_energy,
        "sample_count": int(len(frequencies)),
    }


def make_plot(
    event_root: Path,
    inversion_dir: Path,
    output: Path,
) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    from pyfocal.services import InversionEngine
    from pyfocal.services.appraisal import WaveformAppraiser

    event_root = event_root.expanduser().resolve()
    inversion_dir = inversion_dir.expanduser().resolve()
    config = _read_json(inversion_dir / "config.json")
    results = _read_json(inversion_dir / "results.json")
    details = _result_details(results)
    best = _solution(details)
    options = config.get("extra_options", {})
    if not isinstance(options, dict):
        options = {}
    objective = details.get("misfit_objective", {})
    if not isinstance(objective, dict):
        objective = {}
    taper_value = objective.get("spectral_taper_fraction")
    if taper_value is None:
        taper_value = options.get("spectral_taper_fraction", 0.05)
    taper_fraction = float(taper_value)
    weighting_value = objective.get("spectral_frequency_weighting")
    if weighting_value is None:
        weighting_value = options.get("spectral_frequency_weighting", "log")
    frequency_weighting = str(weighting_value).lower()
    fit_rate_hz = float(options.get("grid_fit_sample_rate_hz", 2.0))

    engine = InversionEngine()
    dataset = WaveformAppraiser(engine).build(
        event_root,
        inversion_dir=inversion_dir,
    )
    phase_order = [phase for phase in PHASE_ORDER if phase in dataset.phases]
    stations = sorted(
        {record.station for record in dataset.records},
        key=lambda station: min(
            record.distance_deg
            for record in dataset.records
            if record.station == station
        ),
    )
    records = {(record.station, record.phase): record for record in dataset.records}
    plotted: dict[tuple[str, str], dict[str, Any]] = {}
    total_energy = 0.0
    total_residual = 0.0
    total_samples = 0
    for key, record in records.items():
        band_hz = engine._band_for_window(dataset.request, record.phase)
        weighted_observed = np.asarray(record.observed, dtype=float) * record.weight
        weighted_synthetic = np.asarray(record.synthetic, dtype=float) * record.weight
        resampled_synthetic, resampled_observed, delta_s = (
            engine._resample_grid_fit_data(
                weighted_synthetic[:, None],
                weighted_observed,
                record.delta_s,
                fit_rate_hz,
                np,
            )
        )
        item = _spectra(
            resampled_observed,
            resampled_synthetic[:, 0],
            delta_s,
            band_hz,
            taper_fraction,
            frequency_weighting,
            np,
        )
        if item is None:
            continue
        plotted[key] = item
        total_energy += item["weighted_data_energy"]
        total_residual += item["weighted_residual_energy"]
        total_samples += item["sample_count"]

    if not plotted or total_energy <= 0.0:
        raise RuntimeError("No finite in-band amplitude spectra could be plotted.")
    aggregate_vr = 1.0 - total_residual / total_energy
    figure, axes = plt.subplots(
        len(stations),
        len(phase_order),
        figsize=(4.4 * len(phase_order), 2.05 * len(stations) + 1.7),
        squeeze=False,
        sharex=True,
        layout="constrained",
    )
    for row, station in enumerate(stations):
        station_records = [
            record for record in dataset.records if record.station == station
        ]
        distance_deg = min(record.distance_deg for record in station_records)
        for column, phase in enumerate(phase_order):
            axis = axes[row, column]
            item = plotted.get((station, phase))
            if item is None:
                axis.axis("off")
                continue
            observed = item["observed_amplitude"]
            synthetic = item["synthetic_amplitude"]
            scale = max(float(np.max(observed)), 1.0e-30)
            axis.plot(
                item["frequency_hz"],
                observed / scale,
                color="black",
                linewidth=1.0,
                label="Observed",
            )
            axis.plot(
                item["frequency_hz"],
                synthetic / scale,
                color="C3",
                linewidth=1.15,
                label="Best synthetic",
            )
            record_vr = 1.0 - (
                item["weighted_residual_energy"]
                / item["weighted_data_energy"]
            )
            axis.text(
                0.98,
                0.92,
                f"VR {record_vr * 100.0:.0f}%",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
            axis.grid(color="0.9", linewidth=0.6)
            axis.set_ylim(bottom=0.0)
            if row == 0:
                axis.set_title(PHASE_LABELS.get(phase, phase), fontsize=11)
            if column == 0:
                axis.set_ylabel(
                    f"{station}\n{distance_deg:.3f} deg\nnormalized amplitude",
                    fontsize=8,
                )
            else:
                axis.set_yticklabels([])
            if row == len(stations) - 1:
                axis.set_xlabel("Frequency (Hz)")
    axes[0, -1].legend(loc="upper left", fontsize=8, frameon=True)
    event = config.get("event", {})
    event_label = str(event.get("place", event.get("event_id", "PyFocal event")))
    solution_label = dataset.solution_label
    saved_spectral_vr = best.get("spectral_variance_reduction")
    saved_text = (
        f"; saved objective spectral VR {float(saved_spectral_vr) * 100.0:.1f}%"
        if saved_spectral_vr is not None
        else ""
    )
    figure.suptitle(
        f"{event_label}\n{solution_label}; {dataset.waveform_units}; "
        f"spectral VR {aggregate_vr * 100.0:.1f}%{saved_text}\n"
        f"Mean removed, {taper_fraction * 100.0:g}% taper, "
        f"{frequency_weighting}-frequency objective weighting; "
        "curves show unweighted Fourier amplitudes normalized by observed peak",
        fontsize=12,
        fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)

    metadata = {
        "event_id": event.get("event_id"),
        "solution_label": solution_label,
        "waveform_units": dataset.waveform_units,
        "station_count": len(stations),
        "spectrum_count": len(plotted),
        "fit_sample_rate_hz": fit_rate_hz,
        "spectral_taper_fraction": taper_fraction,
        "spectral_frequency_weighting": frequency_weighting,
        "calculated_weighted_spectral_variance_reduction": aggregate_vr,
        "saved_objective_spectral_variance_reduction": saved_spectral_vr,
        "frequency_sample_count": total_samples,
        "display": (
            "Ordinary Fourier amplitudes divided by each observed spectrum's "
            "peak; synthetic-to-observed amplitude ratios are retained."
        ),
    }
    output.with_name(f"{output.stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    args = _parse_args()
    event_root = args.event_root.expanduser().resolve()
    inversion_dir = (
        args.inversion_dir.expanduser().resolve()
        if args.inversion_dir is not None
        else event_root / "inversion"
    )
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else inversion_dir / "spectral_fit_best.png"
    )
    print(make_plot(event_root, inversion_dir, output))


if __name__ == "__main__":
    main()
