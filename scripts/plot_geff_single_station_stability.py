#!/usr/bin/env python3
"""Plot component-jackknife mechanisms for the Geff single-station test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pyfocal.services import InversionEngine


SLU_SDR = (155.0, 60.0, 5.0)
RUN_NAMES = {
    "ZRT": "geff_single_ffil_pyfk_crust1_0p10_0p50_vel_22km_xcorr10s_unweighted",
    "ZR": "geff_single_ffil_zr_pyfk_crust1_0p10_0p50_vel_22km_xcorr10s_unweighted",
    "ZT": "geff_single_ffil_zt_pyfk_crust1_0p10_0p50_vel_22km_xcorr10s_unweighted",
    "RT": "geff_single_ffil_rt_pyfk_crust1_0p10_0p50_vel_22km_xcorr10s_unweighted",
    "Z": "geff_single_ffil_z_pyfk_crust1_0p10_0p50_vel_22km_xcorr10s_unweighted",
    "R": "geff_single_ffil_r_pyfk_crust1_0p10_0p50_vel_22km_xcorr10s_unweighted",
    "T": "geff_single_ffil_t_pyfk_crust1_0p10_0p50_vel_22km_xcorr10s_unweighted",
}


def _mechanism_frame(sdr: tuple[float, float, float]) -> np.ndarray:
    coefficients = InversionEngine()._double_couple_coefficients(*sdr)
    m_tt, m_pp, m_rr, m_tp, m_rt, m_rp = coefficients
    tensor = np.array(
        [
            [m_tt, m_tp, m_rt],
            [m_tp, m_pp, m_rp],
            [m_rt, m_rp, m_rr],
        ],
        dtype=float,
    )
    _values, vectors = np.linalg.eigh(tensor)
    frame = vectors[:, [2, 1, 0]]
    if np.linalg.det(frame) < 0.0:
        frame[:, 1] *= -1.0
    return frame


def _kagan_angle(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> float:
    first_frame = _mechanism_frame(first)
    second_frame = _mechanism_frame(second)
    equivalent_signs = (
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    )
    angles = []
    for signs in equivalent_signs:
        rotation = first_frame.T @ second_frame @ np.diag(signs)
        cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
        angles.append(float(np.degrees(np.arccos(cosine))))
    return min(angles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inversion_root",
        type=Path,
        help="Geff inversion directory containing the component runs.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach

    results: dict[str, dict[str, object]] = {}
    for label, run_name in RUN_NAMES.items():
        result_path = args.inversion_root / run_name / "results.json"
        results[label] = json.loads(result_path.read_text(encoding="utf-8"))[
            "best_solution"
        ]

    full = results["ZRT"]
    full_sdr = tuple(
        float(full[key]) for key in ("strike_deg", "dip_deg", "rake_deg")
    )
    panels = [("SLU", None), *results.items()]
    figure, axes = plt.subplots(2, 4, figsize=(13.5, 7.2), layout="constrained")
    for axis, (label, result) in zip(axes.flat, panels, strict=True):
        if label == "SLU":
            sdr = SLU_SDR
            detail = (
                f"SDR {sdr[0]:.0f}/{sdr[1]:.0f}/{sdr[2]:.0f}\n"
                f"Kagan to ZRT: {_kagan_angle(full_sdr, sdr):.1f}°"
            )
            color = "C0"
        else:
            sdr = tuple(
                float(result[key])
                for key in ("strike_deg", "dip_deg", "rake_deg")
            )
            detail = (
                f"SDR {sdr[0]:.0f}/{sdr[1]:.0f}/{sdr[2]:.0f}\n"
                f"Mw {float(result['moment_magnitude']):.2f}; "
                f"VR {100.0 * float(result['variance_reduction']):.1f}%\n"
                f"Kagan to ZRT: {_kagan_angle(full_sdr, sdr):.1f}°"
            )
            color = "C3" if label == "ZRT" else "0.45"
        ball = beach(
            sdr,
            xy=(0.0, 0.0),
            width=175.0,
            facecolor=color,
            edgecolor="black",
            linewidth=0.8,
        )
        axis.add_collection(ball)
        axis.set(
            xlim=(-105.0, 105.0),
            ylim=(-145.0, 105.0),
            aspect="equal",
            title=label,
        )
        axis.text(0.0, -112.0, detail, ha="center", va="top", fontsize=9)
        axis.axis("off")

    figure.suptitle(
        "2015 Geff, Illinois: NM.FFIL.00 component stability\n"
        "2–10 s velocity; 22 km depth; PyFK + CRUST1 path model",
        fontsize=14,
        fontweight="bold",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220, facecolor="white")
    plt.close(figure)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
