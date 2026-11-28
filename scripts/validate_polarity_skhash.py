#!/usr/bin/env python3
"""Compare PyFocal polarities and solution families with SKHASH 1.1.5.

Run in a separate environment with SKHASH and PyFocal installed. Output files
belong under pyfocal_runs/ and are deliberately excluded from version control.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, fields
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from pyfocal.services.polarity import (
    PolarityObservation,
    double_couple_coefficients_rtp,
    grid_search_polarities,
    p_radiation_amplitude,
)


def observations_from_file(path: Path) -> list[PolarityObservation]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data["best_predictions"]
    allowed = {field.name for field in fields(PolarityObservation)}
    observations = [
        PolarityObservation(**{key: value for key, value in row.items() if key in allowed})
        for row in rows
    ]
    return [item for item in observations if item.effective_score != 0.0]


def saved_solution_from_file(path: Path) -> dict | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidate_path = path
    if not isinstance(payload, dict):
        candidate_path = path.parent / "results.json"
        if not candidate_path.is_file():
            return None
        payload = json.loads(candidate_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "best_solution" not in payload:
        return None
    keys = ("strike_deg", "dip_deg", "rake_deg")
    solution = payload["best_solution"]
    if not all(key in solution for key in keys):
        return None
    return {"path": str(candidate_path.resolve()),
            "sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
            "sdr": tuple(float(solution[key]) for key in keys)}


def unique_case_label(base: str, used: set[str]) -> str:
    label = base or "input"
    suffix = 2
    while label in used:
        label = f"{base or 'input'}_{suffix}"
        suffix += 1
    used.add(label)
    return label


def tensor(sdr) -> np.ndarray:
    a, b, c, d, e, f = double_couple_coefficients_rtp(*sdr)
    return np.asarray(((a, d, e), (d, b, f), (e, f, c)))


def mechanism_frame(sdr) -> np.ndarray:
    _values, vectors = np.linalg.eigh(tensor(sdr))
    frame = vectors[:, [2, 1, 0]]
    if np.linalg.det(frame) < 0.0:
        frame[:, 1] *= -1.0
    return frame


def kagan_angles(reference, mechanisms) -> np.ndarray:
    frames = np.asarray([mechanism_frame(sdr) for sdr in mechanisms])
    relative = np.einsum("ij,njk->nik", mechanism_frame(reference).T, frames)
    diagonals = np.diagonal(relative, axis1=1, axis2=2)
    equivalent_signs = np.asarray(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))
    traces = diagonals @ equivalent_signs.T
    return np.degrees(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0))).min(axis=1)


def score_mechanisms(mechanisms, observations) -> dict[str, np.ndarray]:
    from pyfocal.services.polarity import _candidate_arrays, _score_candidates

    amplitudes, _coefficients = _candidate_arrays(mechanisms, observations, np)
    scores = _score_candidates(amplitudes, observations, np, 1.0e-6)
    weights = np.asarray([abs(item.effective_score) for item in observations])
    observed = np.asarray([item.sign for item in observations])
    mismatch = scores[4] != observed[np.newaxis, :]
    return {
        "nll": scores[0],
        "matches": scores[2],
        "weighted_mismatch": (mismatch * weights).sum(axis=1),
        "predictions": scores[4],
    }


def verify_radiation(fun, *, seed=1729, mechanisms=100, rays=1000) -> dict:
    """Check the independent SKHASH normal/slip and misfit implementations."""
    rng = np.random.default_rng(seed)
    azimuths = rng.uniform(0.0, 360.0, rays)
    taup_takeoffs = rng.uniform(0.0, 180.0, rays)
    skhash_takeoffs = 180.0 - taup_takeoffs
    xyz = np.vstack(fun.cartesian_transform(skhash_takeoffs, azimuths, 1.0))
    maximum_error = 0.0
    disagreements = 0
    misfit_disagreements = 0
    for _ in range(mechanisms):
        sdr = (rng.uniform(0.0, 360.0), rng.uniform(0.0, 90.0), rng.uniform(-180.0, 180.0))
        normal, slip = fun.vector_from_sdr(*np.deg2rad(sdr))
        independent = 2.0 * (normal @ xyz) * (slip @ xyz)
        actual = np.asarray([
            p_radiation_amplitude(*sdr, azimuth, takeoff)
            for azimuth, takeoff in zip(azimuths, taup_takeoffs)
        ])
        maximum_error = max(maximum_error, float(np.max(np.abs(independent - actual))))
        disagreements += int(np.count_nonzero(np.sign(independent) != np.sign(actual)))
        skhash_agreement = fun.calculate_misfit(
            azimuths, skhash_takeoffs, np.ones(rays), np.full(rays, np.nan), *sdr
        )[3]
        misfit_disagreements += int(np.count_nonzero(skhash_agreement != (actual >= 0.0)))
    return {
        "seed": seed,
        "mechanism_count": mechanisms,
        "ray_count_per_mechanism": rays,
        "comparison_count": mechanisms * rays,
        "sign_disagreement_count": disagreements,
        "skhash_misfit_sign_disagreement_count": misfit_disagreements,
        "maximum_radiation_amplitude_difference": maximum_error,
        "passed": disagreements == 0 and misfit_disagreements == 0 and maximum_error < 1.0e-12,
    }


def run_skhash(observations, directory: Path, *, grid_step: float, badfrac=0.0, badmin=0.0) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    input_path = directory / "polarities.csv"
    with input_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "event_id", "network", "station", "location", "channel", "p_polarity",
            "azimuth", "takeoff", "azimuth_uncertainty", "takeoff_uncertainty", "sr_dist_km",
        ))
        writer.writeheader()
        for item in observations:
            station_parts = item.station.split(".")
            writer.writerow({
                "event_id": "benchmark",
                "network": station_parts[0] if len(station_parts) > 1 else "XX",
                "station": station_parts[1] if len(station_parts) > 1 else item.station,
                "location": station_parts[2] if len(station_parts) > 2 else "--",
                "channel": item.channel or "HHZ",
                "p_polarity": item.effective_score,
                "azimuth": item.azimuth_deg,
                "takeoff": item.takeoff_angle_deg,
                "azimuth_uncertainty": 0.0,
                "takeoff_uncertainty": 0.0,
                "sr_dist_km": item.distance_km if item.distance_km is not None else 10.0,
            })
    preferred_path = directory / "preferred.csv"
    acceptable_path = directory / "acceptable.csv"
    maximum_distance = max(200, 2 * math.ceil(max(item.distance_km or 10.0 for item in observations) / 2.0))
    control = {
        "input_format": "skhash",
        "fpfile": str(input_path.resolve()),
        "outfile1": str(preferred_path.resolve()),
        "outfile2": str(acceptable_path.resolve()),
        "outfile_pol_info": str((directory / "polarity_info.csv").resolve()),
        "flip_takeoff": True,
        "nmc": 1,
        "dang": grid_step,
        "npolmin": 4,
        "min_polarity_weight": 0.0,
        "badfrac": badfrac,
        "badmin": badmin,
        "maxout": 1000000,
        "max_agap": 360.0,
        "max_pgap": 90.0,
        "delmax": maximum_distance,
        "look_del": f"0 {maximum_distance} 2",
        "nx0": maximum_distance // 2 + 1,
        "use_fortran": False,
        "num_cpus": 1,
        "output_angle_precision": 8,
        "output_vector_precision": 10,
    }
    control_path = directory / "control.txt"
    control_path.write_text(
        "# Deterministic comparison: supplied geometry, no Monte Carlo perturbation.\n"
        + "".join(f"${key}\n{value}\n" for key, value in control.items()),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, "-m", "SKHASH.SKHASH", str(control_path.resolve())],
        capture_output=True, text=True, check=False,
    )
    (directory / "run.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"SKHASH failed; see {directory / 'run.log'}:\n{completed.stderr}")
    with preferred_path.open(newline="", encoding="utf-8") as handle:
        preferred = list(csv.DictReader(handle))
    with acceptable_path.open(newline="", encoding="utf-8") as handle:
        acceptable = list(csv.DictReader(handle))
    if not acceptable:
        raise RuntimeError(f"SKHASH returned no acceptable mechanisms; see {directory / 'run.log'}.")
    return {"preferred": preferred, "acceptable": acceptable, "control": control}


def compare_case(label, observations, directory, *, grid_step=5.0, source_path=None) -> dict:
    from SKHASH.functions import fun

    directory.mkdir(parents=True, exist_ok=True)
    result = grid_search_polarities(
        observations, strike_step_deg=grid_step, dip_step_deg=grid_step,
        rake_step_deg=grid_step, refine_seed_count=30, top_n=100,
    )
    (directory / "pyfocal_results.json").write_text(json.dumps(result, indent=2) + "\n")
    skhash = run_skhash(observations, directory / "skhash", grid_step=grid_step)
    tolerant = run_skhash(
        observations, directory / "skhash_default_error_allowance",
        grid_step=grid_step, badfrac=0.1, badmin=2.0,
    )
    best = result["best_solution"]
    pyfocal_sdr = tuple(best[key] for key in ("strike_deg", "dip_deg", "rake_deg"))
    mechanisms = [tuple(float(row[key]) for key in ("strike", "dip", "rake")) for row in skhash["acceptable"]]
    scores = score_mechanisms(mechanisms, observations)
    angles = kagan_angles(pyfocal_sdr, mechanisms)
    best_nll_index = int(np.argmin(scores["nll"]))
    closest_index = int(np.argmin(angles))
    azi = np.asarray([item.azimuth_deg for item in observations])
    to = 180.0 - np.asarray([item.takeoff_angle_deg for item in observations])
    weights = np.asarray([item.effective_score for item in observations])
    skhash_agreement = fun.calculate_misfit(azi, to, weights, np.full(len(weights), np.nan), *pyfocal_sdr)[3]
    own_agreement = np.asarray([item["matched"] for item in result["best_predictions"]])
    expected_pattern = np.asarray([item["predicted_sign"] for item in result["best_predictions"]])
    pattern_matches = np.all(scores["predictions"] == expected_pattern[np.newaxis, :], axis=1)
    tolerant_mechanisms = [
        tuple(float(row[key]) for key in ("strike", "dip", "rake"))
        for row in tolerant["acceptable"]
    ]
    tolerant_scores = score_mechanisms(tolerant_mechanisms, observations)
    tolerant_patterns = np.all(tolerant_scores["predictions"] == expected_pattern[np.newaxis, :], axis=1)
    (directory / "observations.json").write_text(json.dumps([asdict(item) for item in observations], indent=2) + "\n")
    comparison = {
        "label": label,
        "source_path": str(source_path.resolve()) if source_path is not None else None,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest() if source_path is not None else None,
        "observation_count": len(observations),
        "pyfocal_best_sdr": pyfocal_sdr,
        "pyfocal_match_count": best["agreement_count"],
        "pyfocal_best_nll": best["negative_log_likelihood"],
        "pyfocal_coarse_candidate_count": result["coarse_candidate_count"],
        "pyfocal_acceptable_count_delta_nll_2": result["acceptable_solution_count_delta_nll_2"],
        "skhash_preferred": skhash["preferred"],
        "skhash_default_error_allowance_preferred": tolerant["preferred"],
        "skhash_default_error_allowance_acceptable_count": len(tolerant_mechanisms),
        "skhash_default_error_allowance_same_pattern_count": int(tolerant_patterns.sum()),
        "skhash_acceptable_count": len(mechanisms),
        "skhash_maximum_match_count": int(scores["matches"].max()),
        "skhash_minimum_weighted_mismatch": float(scores["weighted_mismatch"].min()),
        "skhash_best_pyfocal_nll": float(scores["nll"][best_nll_index]),
        "skhash_best_nll_sdr": mechanisms[best_nll_index],
        "skhash_best_nll_match_count": int(scores["matches"][best_nll_index]),
        "minimum_kagan_angle_to_acceptable_skhash_deg": float(angles[closest_index]),
        "closest_acceptable_skhash_sdr": mechanisms[closest_index],
        "same_polarity_pattern_skhash_count": int(pattern_matches.sum()),
        "pyfocal_prediction_vs_skhash_misfit_disagreements": int(np.count_nonzero(skhash_agreement != own_agreement)),
        "same_best_nll": bool(np.isclose(scores["nll"][best_nll_index], best["negative_log_likelihood"], atol=1.0e-10, rtol=0.0)),
        "skhash_takeoff_conversion": "180 - TauP takeoff (flip_takeoff=True)",
        "passed": bool(np.any(pattern_matches) and np.any(tolerant_patterns) and np.all(skhash_agreement == own_agreement)
                       and np.isclose(scores["nll"][best_nll_index], best["negative_log_likelihood"], atol=1.0e-10, rtol=0.0)),
    }
    saved_solution = saved_solution_from_file(source_path) if source_path is not None else None
    if saved_solution is not None:
        saved_scores = score_mechanisms([saved_solution["sdr"]], observations)
        saved_pattern = saved_scores["predictions"][0]
        saved_passed = bool(
            np.any(np.all(scores["predictions"] == saved_pattern, axis=1))
            and np.isclose(saved_scores["nll"][0], scores["nll"][best_nll_index], atol=1.0e-10, rtol=0.0)
        )
        comparison["previously_saved_solution"] = {
            **saved_solution,
            "match_count": int(saved_scores["matches"][0]),
            "negative_log_likelihood": float(saved_scores["nll"][0]),
            "minimum_kagan_angle_to_acceptable_skhash_deg": float(kagan_angles(saved_solution["sdr"], mechanisms).min()),
            "passed": saved_passed,
        }
        comparison["passed"] = comparison["passed"] and saved_passed
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    return comparison


def synthetic_observations(sdr, *, noise=False) -> list[PolarityObservation]:
    items = []
    for takeoff in (65.0, 105.0, 140.0):
        for azimuth in np.arange(0.0, 360.0, 30.0):
            amplitude = p_radiation_amplitude(*sdr, azimuth, takeoff)
            if abs(amplitude) < 0.08:
                continue
            items.append(PolarityObservation(
                station=f"XX.S{len(items):03d}", azimuth_deg=float(azimuth),
                takeoff_angle_deg=takeoff,
                polarity_score=float(np.sign(amplitude)) * 0.95,
                phase_probability=0.99,
            ))
    if noise:
        item = items[0]
        # A conflicting pick on the same ray makes one mismatch unavoidable.
        # Both solvers should prefer the original, higher-confidence first motion.
        items.append(PolarityObservation(
            station="XX.CONFLICT", azimuth_deg=item.azimuth_deg,
            takeoff_angle_deg=item.takeoff_angle_deg,
            polarity_score=-item.sign * 0.15, phase_probability=0.8,
        ))
    return items


def plot_comparison(cases, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach

    rows = len(cases)
    figure, axes = plt.subplots(rows, 3, figsize=(11.0, 3.1 * rows), squeeze=False)
    for row, case in enumerate(cases):
        for axis, key, title in zip(axes[row, :2],
                                   ("pyfocal_best_sdr", "skhash_best_nll_sdr"),
                                   ("PyFocal representative", "SKHASH member with best PyFocal NLL")):
            sdr = case[key]
            axis.add_collection(beach(sdr, width=180.0, facecolor="C0", edgecolor="black", linewidth=0.8))
            axis.set(xlim=(-105, 105), ylim=(-105, 105), aspect="equal")
            axis.axis("off")
            axis.set_title(f"{case['label']}\n{title}\nSDR {sdr[0]:.1f}/{sdr[1]:.1f}/{sdr[2]:.1f}", fontsize=10)
        axis = axes[row, 2]
        axis.axis("off")
        axis.text(0.0, 0.9,
                  f"Picks: {case['observation_count']}\n"
                  f"Matches: PyFocal {case['pyfocal_match_count']}, SKHASH {case['skhash_best_nll_match_count']}\n"
                  f"Best NLL: {case['pyfocal_best_nll']:.4f} / {case['skhash_best_pyfocal_nll']:.4f}\n"
                  f"SKHASH acceptable mechanisms: {case['skhash_acceptable_count']}\n"
                  f"Same predicted sign pattern: {case['same_polarity_pattern_skhash_count']}\n"
                  f"Nearest SKHASH member: {case['minimum_kagan_angle_to_acceptable_skhash_deg']:.2f} deg\n"
                  "Different representative beachballs can fit identical polarities.",
                  va="top", fontsize=10, linespacing=1.5)
    figure.suptitle("PyFocal / SKHASH deterministic polarity validation", fontsize=14)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="accepted_polarities.json or results.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--grid-step", type=float, default=5.0)
    parser.add_argument("--skip-synthetic", action="store_true")
    args = parser.parse_args()
    if args.skip_synthetic and not args.inputs:
        parser.error("Provide at least one input unless synthetic controls are enabled.")
    from SKHASH.functions import fun

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    radiation = verify_radiation(fun)
    print(f"Radiation checks: {radiation['comparison_count']}; disagreements {radiation['sign_disagreement_count']}", flush=True)
    cases = []
    used_labels: set[str] = set()
    for path in args.inputs:
        label = unique_case_label(path.parent.name, used_labels)
        case = compare_case(label, observations_from_file(path), output / label,
                            grid_step=args.grid_step, source_path=path)
        cases.append(case)
        print(f"{label}: {case['pyfocal_match_count']}/{case['observation_count']}; passed={case['passed']}", flush=True)
    if not args.skip_synthetic:
        for label, sdr, noise in (
            ("synthetic_normal", (35.0, 55.0, -80.0), False),
            ("synthetic_strike_slip", (295.0, 75.0, 15.0), False),
            ("synthetic_reverse_noisy", (30.0, 45.0, 85.0), True),
        ):
            label = unique_case_label(label, used_labels)
            case = compare_case(label, synthetic_observations(sdr, noise=noise),
                                output / label, grid_step=args.grid_step)
            case["true_sdr"] = sdr
            cases.append(case)
            print(f"{label}: passed={case['passed']}", flush=True)
    summary = {
        "skhash_version": version("SKHASH"), "numpy_version": np.__version__,
        "radiation": radiation, "cases": cases,
        "passed": radiation["passed"] and all(case["passed"] for case in cases),
        "method_note": "SKHASH minimizes weighted polarity errors and reports clusters; PyFocal minimizes confidence-weighted sign NLL. We compare signs, best NLL across accepted SKHASH members, and solution-family overlap, not just the averaged mechanism.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_comparison(cases, output / "comparison.png")
    print(f"Summary: {output / 'summary.json'}", flush=True)
    if not summary["passed"]:
        raise SystemExit("One or more independent checks disagree; inspect summary.json.")


if __name__ == "__main__":
    main()
