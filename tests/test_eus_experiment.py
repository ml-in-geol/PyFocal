"""EUS comparison objectives and data selection remain explicitly separated."""
from pathlib import Path

import pytest


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_illinois_eus_dgr
    return run_illinois_eus_dgr


def test_depth_selection_uses_the_requested_objective(experiment):
    rows = [dict(depth_km=2, result=dict(best_solution=dict(variance_reduction=.8, joint_misfit=.6))),
            dict(depth_km=4, result=dict(best_solution=dict(variance_reduction=.6, joint_misfit=.3)))]
    assert experiment.best_depth(rows, 'waveforms')['depth_km'] == 2
    assert experiment.best_depth(rows, 'joint')['depth_km'] == 4
    assert experiment.best_depth(rows, 'joint_fixed_rays')['depth_km'] == 4


def test_requested_scope_and_depths_are_preserved(experiment):
    assert len(experiment.EVENTS) == 9
    assert experiment.DEPTHS == tuple(range(2, 31, 2))
    assert experiment.OUTPUT.parent.name == 'validation'
    assert experiment.OUTPUT.is_relative_to(experiment.ROOT/'pyfocal_runs/validation')
