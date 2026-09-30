from __future__ import annotations

from dataclasses import asdict, dataclass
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

    @property
    def sign(self) -> int:
        return 1 if self.polarity_score >= 0.0 else -1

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

    strike = np.deg2rad(float(strike_deg))
    dip = np.deg2rad(float(dip_deg))
    rake = np.deg2rad(float(rake_deg))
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
    coefficients = np.asarray(
        [double_couple_coefficients_rtp(*point) for point in points],
        dtype=float,
    )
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

    items = list(observations)
    if len(items) < 4:
        raise PolarityInversionError(
            "At least four accepted first-motion observations are required."
        )
    if strike_step_deg <= 0.0 or dip_step_deg <= 0.0 or rake_step_deg <= 0.0:
        raise PolarityInversionError("Grid steps must be positive.")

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

    if refine_step_deg is not None and 0.0 < refine_step_deg < max(
        strike_step_deg,
        dip_step_deg,
        rake_step_deg,
    ):
        refined: set[tuple[float, float, float]] = set()
        half_width = max(float(refine_step_deg), float(refine_half_width_deg))
        offsets = _grid_values(
            -half_width,
            half_width,
            float(refine_step_deg),
            endpoint=True,
        )
        for seed_index in order[: max(1, int(refine_seed_count))]:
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
        refined_points = sorted(refined)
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
        refined_order = np.lexsort(
            (
                refined_scored[3],
                -refined_scored[2],
                -refined_scored[1],
                refined_scored[0],
            )
        )
        points = refined_points
        amplitudes = refined_amplitudes
        coefficients = refined_coefficients
        scored = refined_scored
        order = refined_order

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
        "schema_version": 1,
        "method": "phase_probability_weighted_p_first_motion_grid",
        "best_solution": top_solutions[0],
        "top_solutions": top_solutions,
        "best_predictions": best_predictions,
        "observation_count": len(items),
        "evaluated_candidate_count": int(len(points)),
        "acceptable_solution_count_delta_nll_2": int(len(acceptable_indices)),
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
