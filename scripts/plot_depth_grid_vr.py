#!/usr/bin/env python3
"""Plot variance reduction versus source depth from a PyFocal grid-depth run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_plot(event_root: Path, output: Path) -> Path:
    import matplotlib.pyplot as plt

    results = json.loads((event_root / "inversion" / "results.json").read_text(encoding="utf-8"))
    depth_grid = results.get("grid_search_depth", {})
    rows = depth_grid.get("depth_results", []) if isinstance(depth_grid, dict) else []
    if not rows:
        raise ValueError("No grid_search_depth.depth_results found in inversion/results.json.")

    depths = [float(row["depth_km"]) for row in rows]
    vr = [float(row["variance_reduction"]) * 100.0 for row in rows]
    # The inversion selects the minimum-SSE mechanism.  Its VR need not be the
    # largest plotted value because candidate-specific time shifts can retain
    # different overlap lengths.  Highlight the actual selected depth.
    selected_depth = float(depth_grid.get("best_depth_km", rows[0]["depth_km"]))
    best = min(range(len(rows)), key=lambda index: abs(depths[index] - selected_depth))

    figure, axis = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
    axis.plot(depths, vr, color="C0", linewidth=1.6, marker="o", markersize=5)
    axis.scatter(
        [depths[best]],
        [vr[best]],
        color="C3",
        s=55,
        zorder=3,
        label=f"Minimum SSE: {depths[best]:.0f} km",
    )
    axis.annotate(
        f"{vr[best]:.1f}%",
        (depths[best], vr[best]),
        xytext=(6, 7),
        textcoords="offset points",
        fontsize=9,
    )
    axis.set(
        xlabel="Instaseis source depth (km)",
        ylabel="Variance reduction (%)",
        title="PyFocal double-couple grid search: depth trade-off",
    )
    axis.grid(True, color="0.88", linewidth=0.8)
    axis.legend(loc="best")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.event_root.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else root / "inversion" / "depth_grid_variance_reduction.png"
    print(make_plot(root, output))


if __name__ == "__main__":
    main()
