"""Static diagnostics for the exploratory ocean-bottom noise workflow.

Inputs are response-corrected vertical velocities (m/s). Filtering is performed
on the complete supplied event interval before plotting a shorter display window.
These figures compare corrections, rather than proving earthquake signal recovery.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

PERIOD_BANDS = ((5.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0))
COLORS = {
    "baseline": "#64748b", "tilt": "#0284c7", "compliance": "#ca8a04",
    "combined": "#15803d", "pressure_extended": "#db2777",
    "combined_extended": "#9333ea",
}
LABELS = {
    "baseline": "Uncorrected Z", "tilt": "Horizontal correction",
    "compliance": "Pressure correction (depth cutoff)",
    "combined": "Combined (depth cutoff)",
    "pressure_extended": "Pressure (extended; experimental)",
    "combined_extended": "Combined (extended; experimental)",
}


def _bandpass(time_s: np.ndarray, data: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Use a common zero-phase display filter; never fill missing samples."""
    time_s = np.asarray(time_s, dtype=float)
    data = np.asarray(data, dtype=float)
    if time_s.ndim != 1 or data.shape != time_s.shape or time_s.size < 32:
        raise ValueError("Plot waveforms require matching one-dimensional time/data arrays.")
    if not np.isfinite(data).all() or not np.isfinite(time_s).all():
        raise ValueError("Plotting does not interpolate gaps or nonfinite samples.")
    dt = float(np.median(np.diff(time_s)))
    if dt <= 0 or not np.allclose(np.diff(time_s), dt, rtol=1e-5, atol=1e-7):
        raise ValueError("Plotting requires evenly spaced increasing times.")
    low, high = 1.0 / band[1], 1.0 / band[0]
    if high >= 0.5 / dt:
        raise ValueError(f"{band} s display band reaches the waveform Nyquist frequency.")
    sos = butter(4, (low, high), btype="bandpass", fs=1.0 / dt, output="sos")
    return sosfiltfilt(sos, data)


def _display_mask(time_s: np.ndarray) -> np.ndarray:
    return (time_s >= -120.0) & (time_s <= 600.0)


def _metric_band(item: dict[str, Any]) -> tuple[float, float]:
    return float(item["period_min_s"]), float(item["period_max_s"])


def _save(fig: Any, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return str(destination.resolve())


def _model_diagnostics(output: Path, station: str, models: dict[str, Any]) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for model_index, (name, model) in enumerate(models.items()):
        f = np.asarray(model.frequencies)
        coherence = np.asarray(model.coherence)
        active_by_reference = np.asarray(model.active, dtype=bool)
        active = np.any(active_by_reference, axis=0) if active_by_reference.ndim == 2 else active_by_reference
        keep = (f > 0) & (f >= 1.0 / 120.0) & (f <= 0.3)
        color = COLORS.get(name)
        axes[0, 0].semilogx(f[keep], coherence[keep], color=color,
                            alpha=0.5, label=LABELS.get(name, name))
        axes[0, 0].semilogx(f[keep & active], coherence[keep & active],
                            color=color, lw=2)
        psd = np.asarray(model.vertical_psd)
        if model_index == 0:
            axes[0, 1].loglog(f[keep], psd[keep] * 1e18, color=COLORS["baseline"])
        transfer = np.asarray(model.transfer)
        for index, reference in enumerate(model.reference_names):
            reference_active = active_by_reference[index] if active_by_reference.ndim == 2 else active
            valid = keep & reference_active & (np.abs(transfer[index]) > 0)
            style = ("-", "--", ":")[index % 3]
            axes[1, 0].loglog(f[valid], np.abs(transfer[index, valid]),
                              color=color, ls=style, alpha=0.8,
                              label=f"{name}: {reference}")
            axes[1, 1].semilogx(f[valid], np.angle(transfer[index, valid], deg=True),
                                color=color, ls=style, alpha=0.8)
    axes[0, 0].set(title="Training multiple coherence (thick: active correction)",
                    ylabel="Magnitude-squared coherence", ylim=(0, 1.02))
    axes[0, 1].set(title="Uncorrected training vertical PSD",
                    ylabel="PSD [(nm/s)²/Hz]")
    axes[1, 0].set(title="Transfer amplitudes (reference-dependent units)",
                    xlabel="Frequency [Hz]", ylabel="|Z / reference|")
    axes[1, 1].set(title="Transfer phases", xlabel="Frequency [Hz]",
                    ylabel="Phase [degrees]", ylim=(-185, 185))
    axes[0, 0].legend(fontsize=7, loc="best")
    axes[1, 0].legend(fontsize=6, loc="best", ncol=2)
    for ax in axes.flat:
        ax.grid(alpha=0.2, which="both")
        ax.set_xlim(1.0 / 120.0, 0.3)
    fig.suptitle(f"{station} · noise transfer estimates\n"
                 "Training diagnostics; use held-out noise to assess generalization", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, output / f"{station}_transfer_diagnostics.png")


def plot_station_diagnostics(
    output: Path, station: str, time_s: np.ndarray,
    variants: dict[str, np.ndarray], band_metrics: list[dict[str, Any]],
    models: dict[str, Any] | None = None,
) -> list[str]:
    """Plot event comparisons in physical units, holdout gains, and model spectra."""
    output = Path(output)
    time_s = np.asarray(time_s, dtype=float)
    show = _display_mask(time_s)
    if not np.any(show):
        raise ValueError("No waveform samples occur in the display window (-120,+600 s).")
    display_names = [n for n in ("baseline", "combined", "pressure_extended", "combined_extended")
                     if n in variants]
    fig, axes = plt.subplots(5, 1, figsize=(13, 12),
                             gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.2]})
    for ax, band in zip(axes[:4], PERIOD_BANDS):
        for name in display_names:
            values = _bandpass(time_s, variants[name], band)
            ax.plot(time_s[show], values[show] * 1e9, lw=0.8,
                    color=COLORS[name], alpha=0.85, label=LABELS[name])
        ax.axvline(0, color="black", lw=0.7, ls="--")
        ax.set_ylabel(f"{band[0]:g}–{band[1]:g} s\n[nm/s]")
        ax.set_xlim(time_s[show][0], time_s[show][-1])
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8, ncol=2, loc="upper right")
    axes[3].set_xlabel("Time since earthquake origin [s]; no time shifts")
    metric_names = [name for name in COLORS if name != "baseline"
                    and any(m.get("variant") == name for m in band_metrics)]
    x = np.arange(len(PERIOD_BANDS), dtype=float)
    width = 0.8 / max(len(metric_names), 1)
    for index, name in enumerate(metric_names):
        values = []
        for band in PERIOD_BANDS:
            matching = [m for m in band_metrics if m.get("variant") == name
                        and _metric_band(m) == band]
            values.append(float(matching[0].get("holdout_reduction_db", np.nan))
                          if matching else np.nan)
        axes[4].bar(x + (index - (len(metric_names) - 1) / 2) * width, values,
                    width=width, color=COLORS[name], label=LABELS[name])
    axes[4].axhline(0, color="black", lw=0.7)
    axes[4].set_xticks(x, [f"{b[0]:g}–{b[1]:g} s" for b in PERIOD_BANDS])
    axes[4].set_ylabel("Held-out noise reduction [dB]\npositive = quieter")
    axes[4].grid(alpha=0.2, axis="y")
    if metric_names:
        axes[4].legend(fontsize=7, ncol=2, loc="best")
    axes[4].set_title("Independent noise interval; event amplitude change is not signal recovery", fontsize=10)
    fig.suptitle(f"{station} · long-period correction experiment\n"
                 "Response-corrected vertical velocity; identical filters and amplitude axes", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = [_save(fig, output / f"{station}_event_and_holdout.png")]
    if models:
        paths.append(_model_diagnostics(output, station, models))
    return paths


def plot_network_sections(output: Path, records: list[dict[str, Any]]) -> list[str]:
    """Compare event sections with one amplitude multiplier per station/band.

    The multiplier is shared by every variant at that station. Thus apparent
    attenuation remains visible; amplitudes across stations are normalized.
    Distance is used directly for the ordinate and stations are never time shifted.
    """
    if not records:
        return []
    output = Path(output)
    records = sorted(records, key=lambda item: float(item["distance_km"]))
    distances = np.asarray([float(item["distance_km"]) for item in records])
    unique = np.unique(distances)
    steps = np.diff(unique)
    step = float(np.median(steps[steps > 0])) if np.any(steps > 0) else 10.0
    scale_height = max(step * 0.30, 0.5)
    names = [name for name in ("baseline", "combined", "pressure_extended", "combined_extended")
             if any(name in item["variants"] for item in records)]
    paths = []
    for band in PERIOD_BANDS:
        fig, axes_array = plt.subplots(1, len(names), figsize=(6 * len(names), 10),
                                       sharex=True, sharey=True, squeeze=False)
        axes = axes_array[0]
        for item in records:
            time_s = np.asarray(item["time_s"], dtype=float)
            show = _display_mask(time_s)
            if not np.any(show):
                continue
            values = {name: _bandpass(time_s, item["variants"][name], band)
                      for name in names if name in item["variants"]}
            amplitude = max([float(np.percentile(np.abs(v[show]), 99.5))
                             for v in values.values()] + [1e-30])
            distance = float(item["distance_km"])
            for ax, name in zip(axes, names):
                if name not in values:
                    continue
                ax.plot(time_s[show], distance + scale_height * values[name][show] / amplitude,
                        color=COLORS[name], lw=0.6)
                ax.text(1.005, distance, str(item["station"]), fontsize=6,
                        va="center", transform=ax.get_yaxis_transform(), clip_on=False)
        for ax, name in zip(axes, names):
            ax.axvline(0, color="black", ls="--", lw=0.7)
            ax.set_title(LABELS[name], fontsize=11)
            ax.set_xlabel("Time since origin [s]")
            ax.grid(alpha=0.18)
            ax.set_xlim(-120, 600)
            ax.set_ylim(float(distances.min()) - step,
                        float(distances.max()) + step)
        axes[0].set_ylabel("Epicentral distance [km]")
        fig.suptitle(f"Marine IGUANA · {band[0]:g}–{band[1]:g} s vertical section\n"
                     "No time shifts · same per-station amplitude multiplier in every panel",
                     fontsize=13)
        fig.text(0.5, 0.015,
                 "Station amplitudes are normalized; compare correction effects within each row. "
                 "Lower noise alone does not establish earthquake recovery.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.035, 1, 0.94), w_pad=3)
        paths.append(_save(fig, output / f"network_section_{band[0]:g}-{band[1]:g}s.png"))
    return paths
