from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable


class PolarityInversionError(RuntimeError):
    """Raised when first-motion observations cannot constrain a search."""


@dataclass(frozen=True, slots=True)
class PolarityObservation:
    """One P first-motion observation and its source-to-station geometry.

    ``polarity_score`` follows the PhaseNet+ convention: positive is upward
    first motion and negative is downward, with magnitude in [0, 1].  The
    phase probability is used to temper low-confidence polarity scores.
    TauP takeoff angles are measured from the downward vertical.
    """

    station: str
    azimuth_deg: float
    takeoff_angle_deg: float
    polarity_score: float
    phase_probability: float = 1.0
    pick_time_utc: str | None = None
    predicted_p_time_utc: str | None = None
    pick_residual_s: float | None = None
    distance_km: float | None = None
    distance_deg: float | None = None
    snr: float | None = None
    channel: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.station, str) or not self.station.strip():
            raise PolarityInversionError("A polarity observation needs a station identifier.")
        for name in (
            "azimuth_deg", "takeoff_angle_deg", "polarity_score", "phase_probability"
        ):
            try:
                value = float(getattr(self, name))
            except (TypeError, ValueError) as exc:
                raise PolarityInversionError(f"{name} must be numeric for {self.station}.") from exc
            if not math.isfinite(value):
                raise PolarityInversionError(f"{name} must be finite for {self.station}.")
            object.__setattr__(self, name, value)
        if not 0.0 <= self.takeoff_angle_deg <= 180.0:
            raise PolarityInversionError("Takeoff angles must lie in [0, 180] degrees.")
        if not -1.0 <= self.polarity_score <= 1.0:
            raise PolarityInversionError("Polarity scores must lie in [-1, 1].")
        if not 0.0 <= self.phase_probability <= 1.0:
            raise PolarityInversionError("Phase probabilities must lie in [0, 1].")

    @property
    def sign(self) -> int:
        return 0 if self.polarity_score == 0.0 else (1 if self.polarity_score > 0.0 else -1)

    @property
    def confidence(self) -> float:
        return min(1.0, max(0.0, abs(float(self.polarity_score))))

    @property
    def effective_score(self) -> float:
        phase_probability = min(
            1.0,
            max(0.0, float(self.phase_probability)),
        )
        return float(self.polarity_score) * phase_probability


def double_couple_coefficients_rtp(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
):
    """Return unit [Mtt, Mpp, Mrr, Mtp, Mrt, Mrp] coefficients.

    The convention matches Instaseis and PyFocal's waveform grid search.
    """
    import numpy as np

    strike = np.deg2rad(np.asarray(strike_deg, dtype=float))
    dip = np.deg2rad(np.asarray(dip_deg, dtype=float))
    rake = np.deg2rad(np.asarray(rake_deg, dtype=float))
    mtt = (
        -np.sin(dip) * np.cos(rake) * np.sin(2.0 * strike)
        - np.sin(2.0 * dip) * np.sin(strike) ** 2 * np.sin(rake)
    )
    mpp = (
        np.sin(dip) * np.cos(rake) * np.sin(2.0 * strike)
        - np.sin(2.0 * dip) * np.cos(strike) ** 2 * np.sin(rake)
    )
    mrr = np.sin(2.0 * dip) * np.sin(rake)
    mrp = (
        -np.cos(strike) * np.sin(rake) * np.cos(2.0 * dip)
        + np.cos(dip) * np.cos(rake) * np.sin(strike)
    )
    mrt = (
        -np.sin(rake) * np.sin(strike) * np.cos(2.0 * dip)
        - np.cos(dip) * np.cos(rake) * np.cos(strike)
    )
    mtp = (
        -np.sin(dip) * np.cos(rake) * np.cos(2.0 * strike)
        - 0.5
        * np.sin(2.0 * dip)
        * np.sin(2.0 * strike)
        * np.sin(rake)
    )
    return np.asarray((mtt, mpp, mrr, mtp, mrt, mrp), dtype=float)


def ray_vector_rtp(azimuth_deg: float, takeoff_angle_deg: float):
    """Return the source-to-receiver unit ray in (theta, phi, r).

    TauP measures takeoff from the downward vertical.  In the spherical basis,
    theta points south, phi east, and r upward.
    """
    import numpy as np

    azimuth = np.deg2rad(float(azimuth_deg))
    takeoff = np.deg2rad(float(takeoff_angle_deg))
    horizontal = np.sin(takeoff)
    return np.asarray(
        (
            -horizontal * np.cos(azimuth),
            horizontal * np.sin(azimuth),
            -np.cos(takeoff),
        ),
        dtype=float,
    )


def p_radiation_amplitude(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
    azimuth_deg: float,
    takeoff_angle_deg: float,
) -> float:
    """Evaluate the signed far-field P radiation coefficient."""
    import numpy as np

    mtt, mpp, mrr, mtp, mrt, mrp = double_couple_coefficients_rtp(
        strike_deg,
        dip_deg,
        rake_deg,
    )
    moment = np.asarray(
        (
            (mtt, mtp, mrt),
            (mtp, mpp, mrp),
            (mrt, mrp, mrr),
        ),
        dtype=float,
    )
    ray = ray_vector_rtp(azimuth_deg, takeoff_angle_deg)
    return float(ray @ moment @ ray)


def predicted_first_motion(
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
    azimuth_deg: float,
    takeoff_angle_deg: float,
    *,
    nodal_tolerance: float = 1.0e-8,
) -> int:
    amplitude = p_radiation_amplitude(
        strike_deg,
        dip_deg,
        rake_deg,
        azimuth_deg,
        takeoff_angle_deg,
    )
    if abs(amplitude) <= max(0.0, float(nodal_tolerance)):
        return 0
    return 1 if amplitude > 0.0 else -1


def _grid_values(start: float, stop: float, step: float, *, endpoint: bool):
    if not math.isfinite(step) or step <= 0.0:
        raise PolarityInversionError("Grid steps must be finite and positive.")
    values: list[float] = []
    current = float(start)
    limit = float(stop) + (1.0e-8 if endpoint else -1.0e-8)
    while current <= limit:
        values.append(round(current, 8))
        current += float(step)
    if endpoint and values and values[-1] < float(stop) - 1.0e-8:
        values.append(float(stop))
    return values


def _candidate_arrays(points, observations, np):
    coordinates = np.asarray(points, dtype=float).reshape(-1, 3)
    coefficients = double_couple_coefficients_rtp(*coordinates.T).T
    rays = np.asarray(
        [
            ray_vector_rtp(item.azimuth_deg, item.takeoff_angle_deg)
            for item in observations
        ],
        dtype=float,
    )
    theta, phi, radial = rays.T
    design = np.column_stack(
        (
            theta * theta,
            phi * phi,
            radial * radial,
            2.0 * theta * phi,
            2.0 * theta * radial,
            2.0 * phi * radial,
        )
    )
    return coefficients @ design.T, coefficients


def _score_candidates(amplitudes, observations, np, nodal_tolerance):
    effective_scores = np.asarray(
        [item.effective_score for item in observations],
        dtype=float,
    )
    observed_signs = np.asarray([item.sign for item in observations], dtype=int)
    predicted_signs = np.sign(amplitudes).astype(int)
    nodal = np.abs(amplitudes) <= float(nodal_tolerance)
    predicted_signs[nodal] = 0

    likelihood = 0.5 * (
        1.0 + predicted_signs * effective_scores[np.newaxis, :]
    )
    likelihood[nodal] = 0.5
    likelihood = np.clip(likelihood, 1.0e-6, 1.0 - 1.0e-6)
    negative_log_likelihood = -np.log(likelihood).sum(axis=1)

    weights = np.asarray(
        [
            item.confidence
            * min(1.0, max(0.0, float(item.phase_probability)))
            for item in observations
        ],
        dtype=float,
    )
    matched = predicted_signs == observed_signs[np.newaxis, :]
    weighted_total = float(weights.sum())
    weighted_agreement = (
        (matched * weights[np.newaxis, :]).sum(axis=1) / weighted_total
        if weighted_total > 0.0
        else matched.mean(axis=1)
    )
    agreement_count = matched.sum(axis=1)
    nodal_count = nodal.sum(axis=1)
    return (
        negative_log_likelihood,
        weighted_agreement,
        agreement_count,
        nodal_count,
        predicted_signs,
    )


def constrain_waveform_candidates(
    candidates: list[dict[str, Any]],
    observations: Iterable[PolarityObservation],
    *,
    maximum_mismatches: int = 0,
    nodal_tolerance: float = 1.0e-6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep waveform DC candidates consistent with independent first motions.

    This is a feasibility constraint, not an extra contribution to waveform
    VR. Nodal predictions count as disagreements; uninformative picks do not.
    Even one trusted pick can distinguish a DC from its sign-reversed tensor,
    although that does not uniquely constrain the mechanism.
    """
    import numpy as np

    supplied = list(observations)
    items = [item for item in supplied if item.effective_score != 0.0]
    if not items:
        raise PolarityInversionError("No informative polarity constraints were supplied.")
    if len({item.station for item in items}) != len(items):
        raise PolarityInversionError("Use only one polarity observation per station.")
    if (
        isinstance(maximum_mismatches, bool)
        or not isinstance(maximum_mismatches, int)
        or not 0 <= maximum_mismatches < len(items)
    ):
        raise PolarityInversionError("Maximum mismatches must be an integer smaller than the pick count.")
    if not math.isfinite(nodal_tolerance) or not 0.0 <= nodal_tolerance < 1.0:
        raise PolarityInversionError("Nodal tolerance must lie in [0, 1).")
    if not candidates:
        raise PolarityInversionError("No waveform candidates were supplied.")
    points = [(item["strike_deg"], item["dip_deg"], item["rake_deg"]) for item in candidates]
    amplitudes, _ = _candidate_arrays(points, items, np)
    nll, agreement, counts, nodal_counts, signs = _score_candidates(
        amplitudes, items, np, nodal_tolerance
    )
    retained = []
    for index, candidate in enumerate(candidates):
        if len(items) - int(counts[index]) > maximum_mismatches:
            continue
        retained.append({
            **candidate,
            "polarity": {
                "agreement_count": int(counts[index]),
                "observation_count": len(items),
                "weighted_agreement_fraction": float(agreement[index]),
                "negative_log_likelihood": float(nll[index]),
                "nodal_count": int(nodal_counts[index]),
            },
        })
    if not retained:
        raise PolarityInversionError("No waveform-grid mechanism satisfies the supplied polarity constraints.")
    rank_key = lambda item: (
        -item.get("objective_reduction", item["variance_reduction"]),
        item["sum_squared_residual"],
    )
    best = min(retained, key=rank_key)
    best_index = points.index((best["strike_deg"], best["dip_deg"], best["rake_deg"]))
    predictions = [{
        **asdict(item),
        "observed_sign": item.sign,
        "predicted_sign": int(signs[best_index, index]),
        "predicted_amplitude": float(amplitudes[best_index, index]),
        "matched": bool(signs[best_index, index] == item.sign),
    } for index, item in enumerate(items)]
    return retained, {
        "mode": "hard_first_motion_constraint",
        "maximum_mismatches": maximum_mismatches,
        "nodal_tolerance": float(nodal_tolerance),
        "observation_count": len(items),
        "ignored_uninformative_observation_count": len(supplied) - len(items),
        "unconstrained_candidate_count": len(candidates),
        "consistent_candidate_count": len(retained),
        "unconstrained_best_solution": min(candidates, key=rank_key),
        "best_predictions": predictions,
        "metric": "Waveform VR is unchanged; polarities restrict the feasible mechanisms.",
    }


def weight_waveform_polarity_candidates(
    candidates: list[dict[str, Any]],
    observations: Iterable[PolarityObservation],
    *,
    polarity_weight: float = 0.5,
    nodal_tolerance: float = 1.0e-6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine normalized waveform SSE with confidence-weighted P mismatch.

    Confidence is abs(polarity score) times P-phase probability. A nodal
    prediction gets half the penalty of a wrong sign. Waveform VR is retained
    separately, and polarity does not affect positive scalar-moment profiling.
    """
    import numpy as np

    items = [item for item in observations if item.effective_score != 0.0]
    if not candidates or not items:
        raise PolarityInversionError("Waveform candidates and informative P polarities are required.")
    if len({item.station for item in items}) != len(items):
        raise PolarityInversionError("Use only one polarity observation per station.")
    if not math.isfinite(polarity_weight) or not 0.0 <= polarity_weight <= 1.0:
        raise PolarityInversionError("Polarity objective weight must lie in [0, 1].")
    if not math.isfinite(nodal_tolerance) or not 0.0 <= nodal_tolerance < 1.0:
        raise PolarityInversionError("Nodal tolerance must lie in [0, 1).")
    points = [(item["strike_deg"], item["dip_deg"], item["rake_deg"]) for item in candidates]
    amplitudes, _ = _candidate_arrays(points, items, np)
    nll, agreement, counts, nodal_counts, signs = _score_candidates(amplitudes, items, np, nodal_tolerance)
    observed = np.asarray([item.sign for item in items])
    weights = np.asarray([abs(item.effective_score) for item in items])
    mismatch = (0.5*(1.0-signs*observed)) @ weights / weights.sum()
    scored = []
    for index, item in enumerate(candidates):
        waveform_vr = float(item.get("waveform_variance_reduction", item["variance_reduction"]))
        objective = (1.0-polarity_weight)*(1.0-waveform_vr)+polarity_weight*float(mismatch[index])
        scored.append({**item, "waveform_variance_reduction": waveform_vr,
            "joint_misfit": float(objective), "objective_reduction": 1.0-float(objective),
            "polarity_misfit": float(mismatch[index]),
            "polarity": {"agreement_count": int(counts[index]), "observation_count": len(items),
                "weighted_agreement_fraction": float(agreement[index]), "negative_log_likelihood": float(nll[index]),
                "nodal_count": int(nodal_counts[index])}})
    best_index = min(range(len(scored)), key=lambda index: (-scored[index]["objective_reduction"],
                                                            scored[index]["sum_squared_residual"]))
    return scored, {"mode": "weighted_waveform_polarity", "polarity_weight": polarity_weight,
        "waveform_weight": 1.0-polarity_weight, "observation_count": len(items),
        "confidence_weight": "abs(polarity_score) * phase_probability", "nodal_mismatch_penalty": 0.5,
        "metric": "J=(1-w)*(SSE/data_energy)+w*confidence_weighted_polarity_mismatch; waveform VR remains separate.",
        "best_predictions": [{**asdict(item), "observed_sign": item.sign,
            "predicted_sign": int(signs[best_index, index]), "predicted_amplitude": float(amplitudes[best_index, index]),
            "matched": bool(signs[best_index, index] == item.sign)} for index, item in enumerate(items)]}


def _solution_payload(
    point,
    coefficient,
    index: int,
    scores,
    observation_count: int,
) -> dict[str, Any]:
    nll, weighted_agreement, agreement_count, nodal_count = scores
    return {
        "strike_deg": float(point[0]),
        "dip_deg": float(point[1]),
        "rake_deg": float(point[2]),
        "negative_log_likelihood": float(nll[index]),
        "agreement_count": int(agreement_count[index]),
        "observation_count": int(observation_count),
        "agreement_fraction": float(agreement_count[index] / observation_count),
        "weighted_agreement_fraction": float(weighted_agreement[index]),
        "nodal_count": int(nodal_count[index]),
        "m_tt": float(coefficient[0]),
        "m_pp": float(coefficient[1]),
        "m_rr": float(coefficient[2]),
        "m_tp": float(coefficient[3]),
        "m_rt": float(coefficient[4]),
        "m_rp": float(coefficient[5]),
    }


def grid_search_polarities(
    observations: Iterable[PolarityObservation],
    *,
    strike_step_deg: float = 5.0,
    dip_step_deg: float = 5.0,
    rake_step_deg: float = 5.0,
    refine_step_deg: float | None = 1.0,
    refine_half_width_deg: float = 5.0,
    refine_seed_count: int = 20,
    top_n: int = 100,
    nodal_tolerance: float = 1.0e-6,
) -> dict[str, Any]:
    """Find the maximum-likelihood double couple from signed P polarities.

    PhaseNet+ confidence is retained probabilistically.  A score of zero is
    uninformative, while scores approaching +/-1 increasingly penalize a
    candidate that predicts the opposite first motion.
    """
    import numpy as np

    supplied = list(observations)
    items = [item for item in supplied if item.effective_score != 0.0]
    if len(items) < 4:
        raise PolarityInversionError(
            "At least four informative first-motion observations are required."
        )
    for step in (strike_step_deg, dip_step_deg, rake_step_deg):
        if not math.isfinite(step) or step <= 0.0:
            raise PolarityInversionError("Grid steps must be finite and positive.")
    if refine_step_deg is not None and (
        not math.isfinite(refine_step_deg) or refine_step_deg <= 0.0
    ):
        raise PolarityInversionError("Refinement steps must be finite and positive.")
    if not math.isfinite(refine_half_width_deg) or refine_half_width_deg < 0.0:
        raise PolarityInversionError("Refinement half width must be finite and nonnegative.")
    if not math.isfinite(nodal_tolerance) or not 0.0 <= nodal_tolerance < 1.0:
        raise PolarityInversionError("Nodal tolerance must lie in [0, 1).")
    if refine_seed_count < 1 or top_n < 1:
        raise PolarityInversionError("Seed and result counts must be positive.")
    stations = [item.station for item in items]
    if len(set(stations)) != len(stations):
        raise PolarityInversionError("Use only one polarity observation per station.")

    points = [
        (strike, dip, rake)
        for strike in _grid_values(0.0, 360.0, strike_step_deg, endpoint=False)
        for dip in _grid_values(
            min(5.0, dip_step_deg),
            90.0,
            dip_step_deg,
            endpoint=True,
        )
        for rake in _grid_values(-180.0, 180.0, rake_step_deg, endpoint=False)
    ]
    amplitudes, coefficients = _candidate_arrays(points, items, np)
    scored = _score_candidates(amplitudes, items, np, nodal_tolerance)
    order = np.lexsort(
        (
            scored[3],
            -scored[2],
            -scored[1],
            scored[0],
        )
    )
    coarse_candidate_count = len(points)
    refined_candidate_count = 0

    if refine_step_deg is not None and 0.0 < refine_step_deg < max(
        strike_step_deg,
        dip_step_deg,
        rake_step_deg,
    ):
        refined: set[tuple[float, float, float]] = set()
        half_width = float(refine_half_width_deg)
        offsets = _grid_values(
            -half_width,
            half_width,
            float(refine_step_deg),
            endpoint=True,
        )
        # Tied polarity fits can occupy disconnected regions. Spread seeds over
        # the best likelihood plateau rather than refining only its first corner.
        tied = order[np.isclose(scored[0][order], scored[0][order[0]], atol=1.0e-10, rtol=0.0)]
        seed_count = min(int(refine_seed_count), len(tied))
        seed_indices = tied[np.linspace(0, len(tied) - 1, seed_count, dtype=int)]
        for seed_index in seed_indices:
            strike, dip, rake = points[int(seed_index)]
            for strike_offset in offsets:
                for dip_offset in offsets:
                    refined_dip = dip + dip_offset
                    if not 0.0 < refined_dip <= 90.0:
                        continue
                    for rake_offset in offsets:
                        refined.add(
                            (
                                round((strike + strike_offset) % 360.0, 8),
                                round(refined_dip, 8),
                                round(
                                    (rake + rake_offset + 180.0) % 360.0
                                    - 180.0,
                                    8,
                                ),
                            )
                        )
        refined_points = sorted(refined.difference(points))
        refined_amplitudes, refined_coefficients = _candidate_arrays(
            refined_points,
            items,
            np,
        )
        refined_scored = _score_candidates(
            refined_amplitudes,
            items,
            np,
            nodal_tolerance,
        )
        # Keep the complete global search for rankings and nonuniqueness counts.
        refined_candidate_count = len(refined_points)
        points.extend(refined_points)
        amplitudes = np.concatenate((amplitudes, refined_amplitudes), axis=0)
        coefficients = np.concatenate((coefficients, refined_coefficients), axis=0)
        scored = tuple(
            np.concatenate((coarse, fine), axis=0)
            for coarse, fine in zip(scored, refined_scored)
        )
        order = np.lexsort((scored[3], -scored[2], -scored[1], scored[0]))

    keep = order[: max(1, min(int(top_n), len(order)))]
    top_solutions = [
        _solution_payload(
            points[int(index)],
            coefficients[int(index)],
            int(index),
            scored[:4],
            len(items),
        )
        for index in keep
    ]
    best_index = int(order[0])
    best_predictions = []
    for observation_index, item in enumerate(items):
        amplitude = float(amplitudes[best_index, observation_index])
        predicted_sign = int(scored[4][best_index, observation_index])
        best_predictions.append(
            {
                **asdict(item),
                "observed_sign": int(item.sign),
                "predicted_sign": predicted_sign,
                "predicted_amplitude": amplitude,
                "matched": bool(predicted_sign == item.sign),
            }
        )

    best_nll = float(scored[0][best_index])
    acceptable_indices = np.flatnonzero(scored[0] <= best_nll + 2.0)
    return {
        "schema_version": 2,
        "method": "phase_probability_weighted_p_first_motion_grid",
        "best_solution": top_solutions[0],
        "top_solutions": top_solutions,
        "best_predictions": best_predictions,
        "observation_count": len(items),
        "ignored_uninformative_observation_count": len(supplied) - len(items),
        "evaluated_candidate_count": int(len(points)),
        "coarse_candidate_count": coarse_candidate_count,
        "refined_candidate_count": refined_candidate_count,
        "acceptable_solution_count_delta_nll_2": int(len(acceptable_indices)),
        "acceptable_solution_count_is_grid_dependent": True,
        "search": {
            "strike_step_deg": float(strike_step_deg),
            "dip_step_deg": float(dip_step_deg),
            "rake_step_deg": float(rake_step_deg),
            "refine_step_deg": (
                None if refine_step_deg is None else float(refine_step_deg)
            ),
            "refine_half_width_deg": float(refine_half_width_deg),
            "nodal_tolerance": float(nodal_tolerance),
        },
    }
