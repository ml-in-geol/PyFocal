from __future__ import annotations

import unittest

import numpy as np

from pyfocal.services.polarity import (
    PolarityObservation,
    grid_search_polarities,
    p_radiation_amplitude,
    predicted_first_motion,
    ray_vector_rtp,
)


class PolarityInversionTests(unittest.TestCase):
    def test_taupy_ray_vector_uses_downward_vertical_takeoff(self) -> None:
        np.testing.assert_allclose(ray_vector_rtp(0.0, 180.0), (0.0, 0.0, 1.0), atol=1.0e-12)
        np.testing.assert_allclose(ray_vector_rtp(90.0, 90.0), (0.0, 1.0, 0.0), atol=1.0e-12)

    def test_vertical_strike_slip_has_expected_quadrants(self) -> None:
        # North-striking right-lateral DC: NE/SW and NW/SE have opposite signs.
        self.assertEqual(predicted_first_motion(0.0, 90.0, 0.0, 45.0, 90.0), 1)
        self.assertEqual(predicted_first_motion(0.0, 90.0, 0.0, 135.0, 90.0), -1)
        self.assertEqual(predicted_first_motion(0.0, 90.0, 0.0, 225.0, 90.0), 1)
        self.assertEqual(predicted_first_motion(0.0, 90.0, 0.0, 315.0, 90.0), -1)

    def test_grid_finds_a_zero_mismatch_solution(self) -> None:
        target = (35.0, 55.0, -80.0)
        geometry = [
            (azimuth, takeoff)
            for takeoff in (110.0, 130.0, 150.0)
            for azimuth in range(0, 360, 30)
        ]
        observations = []
        for index, (azimuth, takeoff) in enumerate(geometry):
            amplitude = p_radiation_amplitude(*target, azimuth, takeoff)
            if abs(amplitude) < 0.05:
                continue
            observations.append(
                PolarityObservation(
                    station=f"XX.S{index:02d}",
                    azimuth_deg=azimuth,
                    takeoff_angle_deg=takeoff,
                    polarity_score=0.95 if amplitude > 0.0 else -0.95,
                    phase_probability=0.99,
                )
            )

        result = grid_search_polarities(
            observations,
            strike_step_deg=5.0,
            dip_step_deg=5.0,
            rake_step_deg=5.0,
            refine_step_deg=None,
            top_n=20,
        )

        self.assertEqual(
            result["best_solution"]["agreement_count"],
            len(observations),
        )
        self.assertTrue(all(item["matched"] for item in result["best_predictions"]))

    def test_low_phase_probability_tempers_polarity_likelihood(self) -> None:
        certain = PolarityObservation(
            station="XX.A",
            azimuth_deg=0.0,
            takeoff_angle_deg=120.0,
            polarity_score=0.9,
            phase_probability=1.0,
        )
        uncertain = PolarityObservation(
            station="XX.B",
            azimuth_deg=0.0,
            takeoff_angle_deg=120.0,
            polarity_score=0.9,
            phase_probability=0.2,
        )
        self.assertGreater(certain.effective_score, uncertain.effective_score)


if __name__ == "__main__":
    unittest.main()
