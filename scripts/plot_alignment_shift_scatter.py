#!/usr/bin/env python3
"""Compare matched Rayleigh station shifts from a controlled diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _station_shifts(result: dict, mode: str) -> dict[str, float]:
    return {
        str(row["station"]): float(row["shift_s"])
        for row in result[mode].get("shift_details", [])
        if row.get("phase") == "Rayleigh_z"
    }


def make_plot(input_path: Path, output: Path) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    result = json.loads(input_path.read_text(encoding="utf-8"))
    isotropic = _station_shifts(result, "isotropic_shared_station_shift")
    wphase = _station_shifts(result, "wphase_fixed_per_trace_shift")
    stations = sorted(set(isotropic) & set(wphase))
    x = np.asarray([isotropic[station] for station in stations], dtype=float)
    y = np.asarray([wphase[station] for station in stations], dtype=float)
    difference = y - x
    correlation = float(np.corrcoef(x, y)[0, 1]) if len(stations) > 1 else float("nan")

    figure, axis = plt.subplots(figsize=(6.5, 6.0), layout="constrained")
    capped = np.isclose(np.abs(x), 30.0)
    axis.scatter(x[~capped], y[~capped], s=34, color="C3", edgecolor="white", linewidth=0.5, label="Interior envelope shift")
    axis.scatter(x[capped], y[capped], s=40, color="C1", marker="s", edgecolor="white", linewidth=0.5, label="Envelope shift at cap")
    axis.plot((-55, 55), (-55, 55), color="0.3", linestyle="--", linewidth=1.0, label="One-to-one")
    axis.axvline(30.0, color="C3", linestyle=":", linewidth=1.2)
    axis.axvline(-30.0, color="C3", linestyle=":", linewidth=1.2)
    axis.axhline(50.0, color="C2", linestyle=":", linewidth=1.2)
    axis.axhline(-50.0, color="C2", linestyle=":", linewidth=1.2)
    axis.set(
        xlim=(-55, 55),
        ylim=(-55, 55),
        aspect="equal",
        xlabel="Isotropic Rayleigh-envelope shift (s)",
        ylabel="W-phase waveform shift (s)",
        title="Matched Rayleigh station shifts",
    )
    axis.text(
        0.03,
        0.97,
        f"N={len(stations)}\nr={correlation:.2f}\nW-phase minus envelope:\nmedian={np.median(difference):+.1f} s",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )
    axis.grid(color="0.9", linewidth=0.8)
    axis.legend(loc="lower right", fontsize=8)
    figure.suptitle(
        f"Depth {result['source_depth_km']:.0f} km, {result['period_range_s']} s, "
        f"distance >= {result['minimum_distance_deg']:.1f} deg",
        fontsize=11,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(make_plot(args.input.expanduser().resolve(), args.output.expanduser().resolve()))


if __name__ == "__main__":
    main()
