#!/usr/bin/env python3
"""Plot Rayleigh timing shifts from a controlled alignment diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _phase_shifts(result: dict, mode: str, phase: str) -> list[float]:
    rows = result[mode].get("shift_details", [])
    return [float(row["shift_s"]) for row in rows if row.get("phase") == phase]


def make_plot(input_path: Path, output: Path) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    result = json.loads(input_path.read_text(encoding="utf-8"))
    modes = (
        ("isotropic_shared_station_shift", "Isotropic Rayleigh-envelope\nshared station shift", 30.0, "C3"),
        ("wphase_fixed_per_trace_shift", "W-phase waveform\nper-trace shift", 50.0, "C2"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True, layout="constrained")
    bins = np.arange(-52.5, 57.5, 5.0)
    for axis, (mode, label, limit, color) in zip(axes, modes):
        shifts = _phase_shifts(result, mode, "Rayleigh_z")
        axis.hist(shifts, bins=bins, color=color, edgecolor="white", linewidth=0.7)
        axis.axvline(0.0, color="0.25", linewidth=0.8)
        axis.axvline(-limit, color=color, linestyle="--", linewidth=1.0)
        axis.axvline(limit, color=color, linestyle="--", linewidth=1.0)
        axis.set(title=label, xlabel="Positive shift delays synthetic (s)")
        axis.text(
            0.03,
            0.95,
            f"N={len(shifts)}\nmedian={np.median(shifts):+.1f} s\nat cap={sum(abs(value) >= limit - 1e-9 for value in shifts)}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
        )
        axis.grid(axis="y", color="0.88", linewidth=0.8)
    axes[0].set_ylabel("Rayleigh trace count")
    figure.suptitle(
        f"Rayleigh shift comparison, depth {result['source_depth_km']:.0f} km, "
        f"{result['period_range_s']} s, distance >= {result['minimum_distance_deg']:.1f} deg",
        fontsize=12,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON output from diagnose_alignment_equivalence.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(make_plot(args.input.expanduser().resolve(), args.output.expanduser().resolve()))


if __name__ == "__main__":
    main()
