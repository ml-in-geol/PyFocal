"""Display-only resampling must preserve saved inversion parameters."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import plot_bellmont_fits_10hz
    return plot_bellmont_fits_10hz


def test_native_40_hz_to_10_hz_preserves_duration_and_input(monkeypatch):
    display = module(monkeypatch)
    values = np.ones(1401)
    original = values.copy()
    resampled, times = display.display_resample(values, .025)
    assert len(resampled) == 351
    np.testing.assert_allclose(np.diff(times), .1)
    assert times[-1] == 35.
    np.testing.assert_allclose(resampled, 1., atol=1.e-12)
    np.testing.assert_array_equal(values, original)


def test_native_synthetic_4_hz_upsampling_has_no_extra_duration(monkeypatch):
    display = module(monkeypatch)
    values = np.sin(2*np.pi*.2*np.arange(141)/4.)
    resampled, times = display.display_resample(values, .25)
    assert len(resampled) == 351
    assert times[-1] == 35.


def test_only_synthetic_is_shifted_and_metrics_are_not_refitted(monkeypatch):
    display = module(monkeypatch)
    data = np.ones(1401)
    record = SimpleNamespace(observed=data.copy(), synthetic=data.copy(), delta_s=.025, weight=3., initial_shift_s=.5)
    saved = dict(shift_s=.5, weight=3., correlation=.73, variance_reduction=.31)
    row = display.display_record(record, saved, display.DisplayOnlyEngine())
    np.testing.assert_allclose(row['observed'], 1.)
    np.testing.assert_array_equal(row['synthetic'][:5], 0.)
    np.testing.assert_allclose(row['synthetic'][5:], 1.)
    assert row['correlation'] == .73
    assert row['variance_reduction'] == .31
    np.testing.assert_array_equal(record.synthetic, data)


def test_display_engine_cannot_run_grid_search(monkeypatch):
    display = module(monkeypatch)
    with pytest.raises(RuntimeError, match='never run an inversion'):
        display.DisplayOnlyEngine()._run_instaseis_grid_search(None, None)
