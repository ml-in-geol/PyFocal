"""Controls for the combined waveform and polarity objective."""
from dataclasses import replace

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
