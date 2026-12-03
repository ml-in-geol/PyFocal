"""Controls for optional matched candidate/depth benchmarks."""
from dataclasses import replace
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

from pyfocal.services.polarity import (
    PolarityInversionError, PolarityObservation, predicted_first_motion,
    weight_waveform_polarity_candidates,
)


def candidates():
    return [dict(strike_deg=35., dip_deg=55., rake_deg=-80., variance_reduction=.2, sum_squared_residual=8.),
            dict(strike_deg=35., dip_deg=55., rake_deg=100., variance_reduction=.3, sum_squared_residual=7.)]


def pick():
    return PolarityObservation("XX.A", 20., 120., .9*predicted_first_motion(35., 55., -80., 20., 120.), .8)


def test_weighted_objective_does_not_relabel_waveform_vr():
    scored, details = weight_waveform_polarity_candidates(candidates(), [pick()])
    assert scored[0]["variance_reduction"] == .2
    assert scored[0]["waveform_variance_reduction"] == .2
    assert scored[0]["joint_misfit"] == pytest.approx(.4)
    assert scored[1]["joint_misfit"] == pytest.approx(.85)
    assert details["best_predictions"][0]["matched"]


def test_polarity_confidence_and_phase_probability_weight_independent_stations():
    first = pick()
    second = replace(first, station="XX.B", polarity_score=-first.polarity_score, phase_probability=.4)
    scored, _ = weight_waveform_polarity_candidates(candidates(), [first, second])
    assert scored[0]["polarity_misfit"] == pytest.approx(1./3.)
    assert scored[1]["polarity_misfit"] == pytest.approx(2./3.)


def test_zero_polarity_weight_reduces_to_original_waveform_objective():
    scored, _ = weight_waveform_polarity_candidates(candidates(), [pick()], polarity_weight=0.)
    assert [item["objective_reduction"] for item in scored] == pytest.approx([.2, .3])


@pytest.mark.parametrize("weight", [-1., 1.1, np.nan, np.inf])
def test_invalid_joint_weights_fail(weight):
    with pytest.raises(PolarityInversionError, match="weight"):
        weight_waveform_polarity_candidates(candidates(), [pick()], polarity_weight=weight)


def test_nodal_polarity_has_half_mismatch_penalty():
    candidate = dict(strike_deg=0., dip_deg=90., rake_deg=0., variance_reduction=.2, sum_squared_residual=8.)
    scored, _ = weight_waveform_polarity_candidates([candidate], [PolarityObservation("XX.NODE", 0., 90., .9)])
    assert scored[0]["polarity_misfit"] == .5


def load_depth_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("run_illinois_depth_comparison")


def test_exact_cc_threshold_is_excluded(monkeypatch):
    module = load_depth_module(monkeypatch)
    rows = [dict(station="A", phase="Z", correlation=.5), dict(station="B", phase="R", correlation=.50001),
            dict(station="C", phase="T", correlation=np.nan)]
    assert module.passing_keys(rows) == {("B", "R")}
    assert module.DEPTHS == (3, 6, 9, 12, 15, 18, 21, 24, 27, 30)


def test_partial_channels_are_not_penalized_as_missing_synthetics(monkeypatch):
    pytest.importorskip("mtuq")
    module = load_depth_module(monkeypatch)
    from datetime import datetime, timezone
    from pyfocal.models import InversionRequest, SeismicEvent
    from mtuq.misfit.waveform import level2
    event = SeismicEvent("test", datetime(2024, 1, 1, tzinfo=timezone.utc), 0., 0., 10., 3., "Test")
    req = InversionRequest(event, Path("."), "grid_search")
    row = dict(station="XX.TEST.00", phase="Regional_z", component="Z", latitude=1., longitude=0.,
               distance_deg=1., distance_km=111., azimuth_deg=0., observed=np.ones(71), design=np.zeros((71, 6)),
               gf_samples={name: np.zeros(71) for name in ("ZSS", "ZDS", "ZDD", "ZEP")})
    data, tensors, _, weighted, manifest, error = module.shared.native_inputs(req, [row])
    weights = level2._get_weights(data, data.get_stations(), list(module.shared.COMPONENTS))
    np.testing.assert_array_equal(weights, [[1., 0., 0.]])
    assert len(weighted) == len(manifest) == 1
    assert error == 0.
    assert float(data[0][0].data @ data[0][0].data) == pytest.approx(1.)


def test_depth_rays_are_recomputed_without_changing_observed_polarities(monkeypatch):
    module = load_depth_module(monkeypatch)
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from pyfocal.models import SeismicEvent
    event = SeismicEvent("test", datetime(2024, 1, 1, tzinfo=timezone.utc), 0., 0., 10., 3., "Test")
    observation = replace(pick(), pick_time_utc="2024-01-01T00:00:12Z", distance_deg=1.)

    class Model:
        def get_travel_times(self, source_depth_in_km, **kwargs):
            return [SimpleNamespace(name="P", time=10.+source_depth_in_km, takeoff_angle=100.+source_depth_in_km)]

    result = module.ray_observations([observation], event, 6., Model())[0]
    assert result.takeoff_angle_deg == 106.
    assert result.pick_residual_s == -4.
    assert result.polarity_score == observation.polarity_score
    assert observation.takeoff_angle_deg == 120.


def test_native_mtuq_joint_selection_preserves_waveform_vr(monkeypatch, tmp_path):
    pytest.importorskip("mtuq")
    module = load_depth_module(monkeypatch)
    from datetime import datetime, timezone
    from pyfocal.models import InversionRequest, SeismicEvent
    from pyfocal.services.inversion import InversionEngine
    event = SeismicEvent("test", datetime(2024, 1, 1, tzinfo=timezone.utc), 0., 0., 10., 3., "Test")
    req = InversionRequest(event, tmp_path, "grid_search")
    wave = np.sin(np.arange(71)*np.pi/4.)
    design = np.zeros((71, 6)); design[:, 4] = -wave
    row = dict(station="XX.TEST.00", phase="Regional_z", component="Z", latitude=1., longitude=0.,
               distance_deg=1., distance_km=111., azimuth_deg=0., observed=wave, design=design,
               gf_samples={"ZSS": np.zeros(71), "ZDS": wave, "ZDD": np.zeros(71), "ZEP": np.zeros(71)})
    data, tensors, origin, _, _, _ = module.shared.native_inputs(req, [row])
    points = np.asarray([(35., 55., -80.), (35., 55., 100.)])
    best, _, _, _ = module.benchmark.native_mtuq_search(data, tensors, origin, points, tmp_path,
        InversionEngine(), polarity_misfit=np.asarray([1., 0.]), polarity_weight=.9)
    assert best["rake_deg"] == 100.
    assert best["sample_count"] == 71
    assert best["normalized_rms"] == pytest.approx(np.sqrt(best["sum_squared_residual"]/71.))
    assert best["variance_reduction"] > 0.
    assert best["joint_misfit"] == pytest.approx(.1*(1.-best["variance_reduction"]))
