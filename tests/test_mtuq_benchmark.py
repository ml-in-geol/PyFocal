"""Optional independent check of the PyFocal moment tensor convention."""

import numpy as np
import pytest

from pyfocal.services.inversion import InversionEngine


def test_mtuq_source_coordinates_match_pyfocal():
    pytest.importorskip("mtuq")
    from mtuq.util.math import to_mij
    engine = InversionEngine()
    rng = np.random.default_rng(82)
    for strike, dip, rake in zip(rng.uniform(0, 360, 30), rng.uniform(0, 90, 30),
                                 rng.uniform(-180, 180, 30)):
        actual = to_mij(np.sqrt(2), 0., 0., strike, rake, np.cos(np.deg2rad(dip)))
        expected = engine._double_couple_coefficients(strike, dip, rake)[[2, 0, 1, 4, 5, 3]]
        np.testing.assert_allclose(actual, expected, atol=1e-14)
