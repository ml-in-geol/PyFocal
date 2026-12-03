"""Controls for the equal-data PyFK model comparison."""
from pathlib import Path
import json

import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_bellmont_model_control
    return run_bellmont_model_control


def test_masks_are_symmetric_and_keep_one_sided_channels(monkeypatch):
    control = module(monkeypatch)
    first = [('A', 'Regional_z'), ('B', 'Regional_t')]
    second = [('C', 'Regional_r'), ('B', 'Regional_t')]
    assert control.common_masks(first, second) == control.common_masks(second, first)
    masks = control.common_masks(first, second)
    assert masks == dict(union=[list(key) for key in sorted(set(first+second))], shared=[['B', 'Regional_t']])
    assert masks == json.loads(json.dumps(masks))


def test_fixed_model_prepare_never_batches_receivers(monkeypatch):
    control = module(monkeypatch)
    calls = []
    monkeypatch.setattr(control.CachedPyFK, 'prepare', lambda self, distances, *args, **kw: calls.append(distances))
    solver = control.SingleReceiverSolver.__new__(control.SingleReceiverSolver)
    solver.path_model_provider = None
    solver.prepare([1., 2., 1.], 6., None, 'velocity')
    assert calls == [[1.], [2.]]


def test_comparison_refuses_missing_channels_and_unequal_weights(monkeypatch):
    control = module(monkeypatch)
    with pytest.raises(RuntimeError, match='unequal-data'):
        control.assert_matched(dict(used_windows=[]), {}, {('A', 'Regional_z'): 1.})
    with pytest.raises(AssertionError):
        control.assert_matched(dict(used_windows=[dict(station='A', window='Regional_z', weight=2.)]),
                               {}, {('A', 'Regional_z'): 1.})


def test_no_cc_threshold_is_enforced_in_matched_control(monkeypatch):
    control = module(monkeypatch)
    result = dict(used_windows=[dict(station='A', window='Regional_z', weight=1.)],
                  synthetic_kind='velocity', forward_solver='pyfk', waveform_count=1, station_count=1,
                  surface_time_alignment=dict(effective_max_shift_s=10., fit_sample_rate_hz=2.,
                      best_solution_shifts=[dict(correlation=-.2)]))
    control.assert_matched(result, {'A': {}}, {('A', 'Regional_z'): 1.})


def test_path_cache_publishes_only_complete_files(tmp_path, monkeypatch):
    from pyfocal.services.path_models import _atomic_write_text
    destination = tmp_path/'model.nd'
    destination.write_text('old complete file')
    original = Path.replace

    def replace(source, target):
        assert target.read_text() == 'old complete file'
        assert source.read_text() == 'new complete file'
        return original(source, target)

    monkeypatch.setattr(Path, 'replace', replace)
    _atomic_write_text(destination, 'new complete file', encoding='ascii')
    assert destination.read_text() == 'new complete file'
    assert list(tmp_path.iterdir()) == [destination]


def test_component_vr_uses_fixed_station_weights_and_does_not_drop_low_cc(monkeypatch):
    import numpy as np
    control = module(monkeypatch)
    fits = {('A', 'Regional_t'): dict(weight=.5, observed=np.asarray([2.]), synthetic=np.asarray([1.]), correlation=.8, shift_s=2.),
            ('B', 'Regional_t'): dict(weight=1., observed=np.asarray([1.]), synthetic=np.asarray([0.]), correlation=0., shift_s=4.)}
    metrics = control.component_diagnostics(fits)
    assert metrics['T']['count'] == 2
    assert metrics['T']['variance_reduction'] == pytest.approx(.375)
    assert metrics['T']['cc_ge_half_count'] == 1
    assert metrics['T']['median_absolute_shift_s'] == 3.
    assert 'Z' not in metrics
