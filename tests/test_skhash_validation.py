from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from obspy.imaging.beachball import aux_plane

from pyfocal.services.polarity import PolarityObservation


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_polarity_skhash.py"
_SPEC = importlib.util.spec_from_file_location("skhash_validation", _SCRIPT)
validation = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(validation)


def test_validator_omits_uninformative_observations_before_both_solvers(tmp_path: Path) -> None:
    path = tmp_path / "observations.json"
    rows = [asdict(PolarityObservation(
        station=f"XX.S{index}", azimuth_deg=20.0, takeoff_angle_deg=120.0,
        polarity_score=score, phase_probability=probability,
    )) for index, (score, probability) in enumerate(((0.8, 0.9), (0.0, 1.0), (-0.8, 0.0)))]
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert [item.station for item in validation.observations_from_file(path)] == ["XX.S0"]


def test_repeated_labels_cannot_overwrite_previous_comparisons() -> None:
    used = set()
    labels = [validation.unique_case_label(base, used) for base in ("results", "results", "results_2", "", "")]
    assert len(set(labels)) == 5
    assert labels == ["results", "results_2", "results_2_2", "input", "input_2"]


def test_kagan_angle_respects_auxiliary_plane_and_p_t_flip() -> None:
    reference = (35.0, 55.0, -80.0)
    auxiliary = aux_plane(*reference)
    flipped = (reference[0], reference[1], reference[2] + 180.0)
    angles = validation.kagan_angles(reference, [reference, auxiliary, flipped])
    assert angles[0] == pytest.approx(0.0, abs=2.0e-6)
    assert angles[1] == pytest.approx(0.0, abs=2.0e-6)
    assert angles[2] == pytest.approx(90.0, abs=2.0e-6)
