from __future__ import annotations

import unittest

import numpy as np

from pyfocal.services.polarity import (
    PolarityInversionError,
    PolarityObservation,
    grid_search_polarities,
    p_radiation_amplitude,
    predicted_first_motion,
    ray_vector_rtp,
)


class PolarityInversionTests(unittest.TestCase):
    @staticmethod
    def _observations():
        return [
            PolarityObservation(
                station=f"XX.S{index}", azimuth_deg=float(azimuth),
                takeoff_angle_deg=120.0,
                polarity_score=0.8 * predicted_first_motion(35.0, 55.0, -80.0, azimuth, 120.0),
            )
            for index, azimuth in enumerate((20.0, 100.0, 200.0, 280.0))
        ]

    def test_refinement_retains_global_search_and_disconnected_solutions(self) -> None:
        options = dict(strike_step_deg=30.0, dip_step_deg=30.0, rake_step_deg=30.0)
        coarse = grid_search_polarities(self._observations(), refine_step_deg=None, **options)
        refined = grid_search_polarities(
            self._observations(), refine_step_deg=1.0,
            refine_half_width_deg=1.0, refine_seed_count=1, **options,
        )
        self.assertEqual(refined["coarse_candidate_count"], coarse["evaluated_candidate_count"])
        self.assertEqual(
            refined["evaluated_candidate_count"],
            refined["coarse_candidate_count"] + refined["refined_candidate_count"],
        )
        self.assertGreaterEqual(
            refined["acceptable_solution_count_delta_nll_2"],
            coarse["acceptable_solution_count_delta_nll_2"],
        )
        self.assertLessEqual(
            refined["best_solution"]["negative_log_likelihood"],
            coarse["best_solution"]["negative_log_likelihood"],
        )

    def test_invalid_inputs_fail_without_hanging_or_fabricating_polarities(self) -> None:
        for keyword, value in (
            ("polarity_score", 1.1), ("polarity_score", np.nan),
            ("takeoff_angle_deg", 181.0), ("azimuth_deg", np.inf),
            ("phase_probability", -0.1),
        ):
            values = dict(station="XX.A", azimuth_deg=0.0, takeoff_angle_deg=120.0, polarity_score=0.8)
            values[keyword] = value
            with self.subTest(keyword=keyword, value=value), self.assertRaises(PolarityInversionError):
                PolarityObservation(**values)
        for keyword, value in (
            ("strike_step_deg", np.nan), ("dip_step_deg", 0.0),
            ("rake_step_deg", np.inf), ("refine_step_deg", -1.0),
            ("refine_half_width_deg", np.nan), ("nodal_tolerance", -0.1),
        ):
            with self.subTest(keyword=keyword, value=value), self.assertRaises(PolarityInversionError):
                grid_search_polarities(self._observations(), **{keyword: value})

    def test_zero_refinement_width_does_not_add_candidates(self) -> None:
        result = grid_search_polarities(
            self._observations(), strike_step_deg=30.0, dip_step_deg=30.0,
            rake_step_deg=30.0, refine_half_width_deg=0.0,
        )
        self.assertEqual(result["refined_candidate_count"], 0)

    def test_uninformative_picks_are_ignored_and_duplicate_stations_rejected(self) -> None:
        uninformative = PolarityObservation(
            station="XX.ZERO", azimuth_deg=0.0, takeoff_angle_deg=120.0, polarity_score=0.0,
        )
        self.assertEqual(uninformative.sign, 0)
        observations = self._observations()
        result = grid_search_polarities(
            [*observations, uninformative], refine_step_deg=None,
            strike_step_deg=30.0, dip_step_deg=30.0, rake_step_deg=30.0,
        )
        self.assertEqual(result["observation_count"], 4)
        self.assertEqual(result["ignored_uninformative_observation_count"], 1)
        with self.assertRaises(PolarityInversionError):
            grid_search_polarities([*observations, observations[0]])
        with self.assertRaises(PolarityInversionError):
            grid_search_polarities([*observations[:3], uninformative])

    def test_radiation_matches_independent_fault_normal_slip_tensor(self) -> None:
        rng = np.random.default_rng(1729)
        for _ in range(100):
            strike, dip, rake = rng.uniform(0, 360), rng.uniform(0, 90), rng.uniform(-180, 180)
            azimuth, takeoff = rng.uniform(0, 360), rng.uniform(0, 180)
            s, d, r = np.deg2rad((strike, dip, rake))
            # Aki-Richards normal/slip vectors in north/east/down coordinates.
            normal = np.array((-np.sin(d)*np.sin(s), np.sin(d)*np.cos(s), -np.cos(d)))
            slip = np.array((np.cos(r)*np.cos(s)+np.cos(d)*np.sin(r)*np.sin(s),
                             np.cos(r)*np.sin(s)-np.cos(d)*np.sin(r)*np.cos(s),
                             -np.sin(r)*np.sin(d)))
            a, t = np.deg2rad((azimuth, takeoff))
            ray = np.array((np.sin(t)*np.cos(a), np.sin(t)*np.sin(a), np.cos(t)))
            expected = 2.0 * (normal @ ray) * (slip @ ray)
            self.assertAlmostEqual(
                p_radiation_amplitude(strike, dip, rake, azimuth, takeoff), expected, places=12,
            )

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
