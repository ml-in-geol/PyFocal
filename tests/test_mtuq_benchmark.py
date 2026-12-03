"""Numerical controls for the optional, isolated MTUQ benchmark."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


path = Path(__file__).resolve().parents[1] / "scripts/run_bellmont_mtuq_comparison.py"
spec = importlib.util.spec_from_file_location("mtuq_benchmark", path)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_profile_positive_global_moment_after_raw_correlation():
    projections = np.zeros((1, 3, 6, 3))
    projections[0, :, 0, :] = [1, 3, 2]
    normals = np.zeros((1, 3, 3, 6, 6))
    normals[0, :, :, 0, 0] = 4
    coefficients = np.zeros((2, 6))
    coefficients[:, 0] = [1, -1]
    moments, residual = benchmark.profile_moments(
        coefficients, projections, normals, np.full((1, 3), 10.))
    np.testing.assert_allclose(moments, [0.75 * benchmark.MOMENT_REFERENCE, 0])
    np.testing.assert_allclose(residual, [30 - 27 / 4, 30])


def test_kagan_same_mechanism_and_polarity_flip():
    engine = benchmark.InversionEngine()
    assert benchmark.kagan_angle((25, 80, -170), (25, 80, -170), engine) < 1e-5
    assert abs(benchmark.kagan_angle((25, 80, -170), (25, 80, 10), engine) - 90) < 1e-5


def test_mtuq_source_coordinates_match_pyfocal():
    pytest.importorskip("mtuq")
    from mtuq.util.math import to_mij
    engine = benchmark.InversionEngine()
    rng = np.random.default_rng(82)
    for strike, dip, rake in zip(rng.uniform(0, 360, 30), rng.uniform(0, 90, 30),
                                 rng.uniform(-180, 180, 30)):
        actual = to_mij(np.sqrt(2), 0., 0., strike, rake, np.cos(np.deg2rad(dip)))
        expected = engine._double_couple_coefficients(strike, dip, rake)[benchmark.USE_ORDER]
        np.testing.assert_allclose(actual, expected, atol=1e-14)


@pytest.mark.parametrize("padding", ([20, 20], [3, 7], [0, 8], [0, 0]))
def test_mtuq_accelerated_energy_has_exact_window_support(padding):
    pytest.importorskip("mtuq")
    from mtuq.misfit.waveform import level2
    total = sum(padding)
    rng = np.random.default_rng(45)
    basis = rng.normal(size=(2, 3, 6, 71 + total))
    matrices = level2._autocorr_2(basis, padding)
    for lag_index in range(total + 1):
        window = basis[..., lag_index:lag_index + 71]
        expected = np.einsum("scit,scjt->scij", window, window)
        np.testing.assert_allclose(matrices[:, :, lag_index], expected, atol=1e-12)
