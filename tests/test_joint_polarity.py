from datetime import datetime, timezone
import json

import pytest

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.inversion import GridSearchError, InversionEngine
from pyfocal.services.polarity import (
    PolarityInversionError, PolarityObservation, constrain_waveform_candidates,
    predicted_first_motion,
)


def _candidates():
    return [
        dict(strike_deg=35., dip_deg=55., rake_deg=-80., variance_reduction=.2, sum_squared_residual=8.),
        dict(strike_deg=35., dip_deg=55., rake_deg=100., variance_reduction=.3, sum_squared_residual=7.),
    ]


def _pick():
    return PolarityObservation(
        station="XX.A", azimuth_deg=20., takeoff_angle_deg=120.,
        polarity_score=.9 * predicted_first_motion(35., 55., -80., 20., 120.),
    )


def test_one_trusted_polarity_rejects_pt_flip_without_changing_waveform_vr():
    candidates = _candidates()
    retained, details = constrain_waveform_candidates(candidates, [_pick()])
    assert len(retained) == 1
    assert retained[0]["rake_deg"] == -80.
    assert retained[0]["variance_reduction"] == .2
    assert details["unconstrained_best_solution"]["rake_deg"] == 100.
    assert details["best_predictions"][0]["matched"]
    assert "polarity" not in candidates[0]


def test_duplicate_or_uninformative_picks_are_not_silently_used():
    pick = _pick()
    with pytest.raises(PolarityInversionError, match="one polarity"):
        constrain_waveform_candidates(_candidates(), [pick, pick])
    with pytest.raises(PolarityInversionError, match="informative"):
        constrain_waveform_candidates(_candidates(), [PolarityObservation("XX.ZERO", 0., 90., 0.)])


@pytest.mark.parametrize("allowed", [-1, 1, .5, True])
def test_mismatch_allowance_cannot_disable_every_constraint(allowed):
    with pytest.raises(PolarityInversionError, match="Maximum mismatches"):
        constrain_waveform_candidates(_candidates(), [_pick()], maximum_mismatches=allowed)


def test_nodal_predictions_do_not_pass_as_matches():
    candidate = dict(strike_deg=0., dip_deg=90., rake_deg=0., variance_reduction=.2, sum_squared_residual=8.)
    pick = PolarityObservation("XX.NODE", 0., 90., .9)
    with pytest.raises(PolarityInversionError, match="No waveform-grid"):
        constrain_waveform_candidates([candidate], [pick])


def test_engine_reads_relative_constraints_and_preserves_disabled_search(tmp_path):
    event = SeismicEvent("test", datetime(2024, 1, 1, tzinfo=timezone.utc), 0., 0., 10., 3., "Test")
    req = InversionRequest(event=event, event_root=tmp_path, method="grid_search")
    engine = InversionEngine()
    candidates = _candidates()
    assert engine._constrain_grid_polarities(req, candidates) == (candidates, None)
    from dataclasses import asdict
    (tmp_path / "picks.json").write_text(json.dumps([asdict(_pick())]))
    req.extra_options["polarity_observations_path"] = "picks.json"
    retained, details = engine._constrain_grid_polarities(req, candidates)
    assert retained[0]["rake_deg"] == -80.
    assert details["observations_path"] == str(tmp_path / "picks.json")
    req.extra_options["grid_search_depth"] = "true"
    with pytest.raises(GridSearchError, match="depth-specific"):
        engine._constrain_grid_polarities(req, candidates)


def test_full_waveform_grid_applies_constraints_and_retains_evaluated_count(tmp_path):
    from dataclasses import asdict
    from unittest.mock import patch
    import numpy as np
    from obspy import Trace, UTCDateTime
    from pyfocal.services.polarity import double_couple_coefficients_rtp

    design = np.random.default_rng(1729).normal(size=(40, 6))
    true_sdr = (35., 55., -80.)
    trace = Trace(data=design @ double_couple_coefficients_rtp(*true_sdr))
    event = SeismicEvent("test", datetime(2024, 1, 1, tzinfo=timezone.utc), 0., 0., 10., 3., "Test")
    trace.stats.starttime = UTCDateTime(event.origin_time)
    path = tmp_path / "Regional_t.sac"
    trace.write(str(path), format="SAC")
    req = InversionRequest(event=event, event_root=tmp_path, method="grid_search", extra_options={
        "surface_time_alignment": "none", "grid_strike_step_deg": "30",
        "grid_dip_step_deg": "30", "grid_rake_step_deg": "30",
        "grid_reference_sdr": "35,55,-80;35,55,100", "polarity_observations_path": "picks.json",
    })
    (tmp_path / "picks.json").write_text(json.dumps([asdict(_pick())]))

    class Solver:
        name = "test"
        path = tmp_path

        def prepare(self, *args, **kwargs):
            pass

        def get_greens_function(self, **kwargs):
            return object()

        def design_matrix(self, *args, **kwargs):
            return design

    index = {"XX.TEST.00": {"meta": {"distance_deg": 1., "azimuth_deg": 20.}, "Regional_t": str(path)}}
    engine = InversionEngine()
    with patch.object(engine, "_open_forward_solver", return_value=Solver()):
        result = engine._run_instaseis_grid_search(req, tmp_path, window_index=index)
    assert result["evaluated_candidates"] == 578
    assert result["polarity_constraints"]["consistent_candidate_count"] < 578
    assert result["best_solution"]["variance_reduction"] > .999999
    assert all(item["polarity"]["agreement_count"] == 1 for item in result["top_solutions"])
