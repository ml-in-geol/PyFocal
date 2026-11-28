"""Deterministic recovery and signal-leakage tests for the fixed OBS filters."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyfocal.services.obs_noise import (
    NoiseModel, compliance_cutoff_hz, fit_noise_model, validate_noise_model,
)


class OBSNoiseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(817)
        self.n = 32768
        self.fs = 1.0
        self.options = dict(
            sample_rate=self.fs, segment_seconds=512,
            frequency_bounds=(0.015, 0.35), min_coherence=0.3,
            regularization=0.01, min_windows=8,
            exploratory_pressure=True, pressure_max_frequency=0.35,
            tilt_max_frequency=0.35,  # Broad artificial predictors; explicit synthetic stress test.
        )

    def noise(self, n: int | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        n = self.n if n is None else n
        h1 = self.rng.normal(size=n)
        h2 = 0.7 * h1 + self.rng.normal(size=n)
        p = 0.5 * h1 + self.rng.normal(size=n)
        # Shared H/P terms expose double-subtraction mistakes and unit scaling.
        refs = {"H1": h1, "H2": 1000 * h2, "P": 0.001 * p}
        z = 1.5 * h1 - 0.4 * h2 + 2.0 * p + 0.1 * self.rng.normal(size=n)
        return z, refs

    def fit(self) -> NoiseModel:
        z, refs = self.noise()
        return fit_noise_model(z, refs, **self.options)

    def test_heldout_noise_reduction_with_correlated_scaled_references(self) -> None:
        model = self.fit()
        z, refs = self.noise()  # Independent samples, never fitted.
        validation = validate_noise_model(model, z, refs)
        for band in validation["bands"][:3]:
            self.assertGreater(band["reduction_db"], 16)
        self.assertFalse(validation["event_signal_preservation_verified"])
        self.assertEqual(model.settings["training_windows"], 127)

    def test_independent_vertical_event_preserved_exactly_by_fixed_model(self) -> None:
        model = self.fit()
        z, refs = self.noise(8192)
        time = np.arange(len(z))
        event = 5 * np.sin(2 * np.pi * 0.06 * time) * np.exp(-((time - 4096) / 300) ** 2)
        original_z = z.copy()
        original_refs = {name: value.copy() for name, value in refs.items()}
        quiet_result = model.apply(z, refs)
        event_result = model.apply(z + event, refs)
        np.testing.assert_allclose(event_result.corrected - quiet_result.corrected, event, atol=1e-12)
        # Fitting/application must leave original arrays untouched.
        np.testing.assert_array_equal(z, original_z)
        for name in refs:
            np.testing.assert_array_equal(refs[name], original_refs[name])

    def test_shared_earthquake_in_references_can_be_suppressed(self) -> None:
        model = self.fit()
        z, refs = self.noise(8192)
        time = np.arange(len(z))
        source = 3 * np.sin(2 * np.pi * 0.07 * time) * np.exp(-((time - 4096) / 250) ** 2)
        # Earthquake enters all references in the same proportions as learned noise.
        source_refs = {"H1": source, "H2": 1000 * 0.7 * source, "P": 0.001 * 0.5 * source}
        vertical_event = (1.5 - 0.4 * 0.7 + 2 * 0.5) * source
        contaminated = {name: refs[name] + source_refs[name] for name in refs}
        base = model.apply(z, refs).corrected
        recovered = model.apply(z + vertical_event, contaminated).corrected - base
        self.assertLess(np.linalg.norm(recovered) / np.linalg.norm(vertical_event), 0.08)
        self.assertFalse(model.diagnostics()["event_signal_preservation_verified"])

    def test_pressure_cutoff_and_explicit_exploratory_guard(self) -> None:
        z, refs = self.noise()
        options = {**self.options, "mode": "pressure", "water_depth_m": 3200,
                   "exploratory_pressure": False, "pressure_max_frequency": None}
        model = fit_noise_model(z, refs, **options)
        ceiling = compliance_cutoff_hz(3200)
        np.testing.assert_array_equal(model.transfer[:, model.frequencies > ceiling], 0)
        self.assertFalse(model.settings["exploratory_pressure"])
        with self.assertRaisesRegex(ValueError, "exploratory_pressure"):
            fit_noise_model(z, refs, **{**options, "pressure_max_frequency": 0.2})
        with self.assertRaisesRegex(ValueError, "water_depth_m"):
            fit_noise_model(z, refs, **{**options, "water_depth_m": None})

    def test_horizontal_ceiling_and_isolated_training_transient_rejection(self) -> None:
        z, refs = self.noise()
        z[16384:16424] += 100000
        refs["P"][16384:16424] += 100
        options = {**self.options, "tilt_max_frequency": 0.1}
        model = fit_noise_model(z, refs, **options)
        self.assertGreater(model.settings["rejected_windows"], 0)
        self.assertGreaterEqual(model.settings["training_windows"], 8)
        horizontal_rows = [i for i, name in enumerate(model.reference_names) if name != "P"]
        np.testing.assert_array_equal(model.transfer[horizontal_rows][:, model.frequencies > 0.1], 0)
        self.assertFalse(model.settings["exploratory_horizontal"])

    def test_save_load_exact_and_no_circular_wrap_at_ends(self) -> None:
        model = self.fit()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.npz"
            model.save(path)
            loaded = NoiseModel.load(path)
        np.testing.assert_array_equal(loaded.transfer, model.transfer)
        z = np.zeros(4096)
        refs = {name: np.zeros_like(z) for name in model.reference_names}
        refs["H1"][-1] = 1
        result = loaded.apply(z, refs)
        # Constant mean removal cancels in full-support interior; no wrapped pulse.
        self.assertLess(np.max(np.abs(result.predicted_noise[512:1536])), 1e-14)
        self.assertEqual(result.edge_samples, 256)
        self.assertEqual(result.valid_slice, slice(256, -256))

    def test_delay_sign_and_convolution_alignment(self) -> None:
        h = self.rng.normal(size=self.n)
        z = np.roll(h, 7) + self.rng.normal(scale=0.02, size=self.n)
        model = fit_noise_model(z, {"H1": h}, **{**self.options, "mode": "tilt"})
        impulse = np.zeros(4096)
        impulse[2048] = 1.0
        result = model.apply(np.zeros_like(impulse), {"H1": impulse})
        self.assertEqual(np.argmax(np.abs(result.predicted_noise)), 2055)

    def test_reject_invalid_data_and_insufficient_quiet_windows(self) -> None:
        z, refs = self.noise(1024)
        with self.assertRaisesRegex(ValueError, "quiet windows"):
            fit_noise_model(z, refs, **self.options)
        z = self.rng.normal(size=self.n)
        z[12] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_noise_model(z, self.noise()[1], **self.options)
        masked = np.ma.array(np.zeros(self.n), mask=False)
        masked.mask[100] = True
        with self.assertRaisesRegex(ValueError, "gaps"):
            fit_noise_model(masked, self.noise()[1], **self.options)


if __name__ == "__main__":
    unittest.main()
