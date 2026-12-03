"""Do not leak held-out stations or alter the native grid objective."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def validation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_bellmont_polarity_validation
    return run_bellmont_polarity_validation


def test_group_all_locations_and_colocated_networks(validation):
    index = {'XX.A.00': dict(meta=dict(station_latitude_deg=38., station_longitude_deg=-88.)),
             'XX.A.10': dict(meta=dict(station_latitude_deg=38., station_longitude_deg=-88.))}
    qc = [dict(station='YY.B.--', latitude=38.0001, longitude=-88.),
          dict(station='YY.C.--', latitude=39., longitude=-88.)]
    groups = validation.physical_groups(index, qc)
    assert len(groups) == 2
    assert set(groups[0]['members']) == {'XX.A.00', 'XX.A.10', 'YY.B.--'}
    assert groups[1]['waveform_stations'] == []


def test_scalar_terms_equal_native_candidate_alignment(validation):
    engine = validation.InversionEngine()
    rng = np.random.default_rng(84)
    c = engine._double_couple_coefficients(*validation.grid(engine)[::2000].T).T
    design, observed = rng.normal(size=(71, 6)), rng.normal(size=71)
    n, d, energy = validation.channel_terms(engine, c, design, observed, .5)
    terms = engine._prepare_alignment_terms(design, observed, .5, 10., np)
    record = dict(station='X', window='Regional_z', terms=terms)
    moments, sse, energies, _ = engine._score_surface_aligned_grid(c, np.zeros((6, 6)),
        np.zeros(6), 0., 0, [record], np)
    actual_m, actual_sse, _ = validation.profile(n, d, energy)
    np.testing.assert_allclose(actual_m, moments, rtol=1.e-12)
    np.testing.assert_allclose(actual_sse, sse, rtol=1.e-12)
    np.testing.assert_allclose(energies, energy)


def test_weights_do_not_change_moment_or_waveform_only_ranking(validation):
    n, d = np.array([2., 1., -8.]), np.array([2., 1., 10.])
    for p in [np.array([1., 0., 0.]), np.array([0., 1., 1.])]:
        best, moment, vr, _ = validation.winner(n, d, 5., p, 0.)
        assert best == 0
        assert moment == 1.
        assert vr == pytest.approx(.4)
    best, moment, _, _ = validation.winner(n, d, 5., np.array([1., 0., 0.]), .9)
    assert best == 1
    assert moment == 1.


def test_station_subtraction_equals_recomputation(validation):
    rng = np.random.default_rng(24)
    c = rng.normal(size=(20, 6))
    engine = validation.InversionEngine()
    records = [validation.channel_terms(engine, c, rng.normal(size=(71, 6)), rng.normal(size=71), .5)
               for _ in range(3)]
    totals = [sum(row[i] for row in records) for i in range(3)]
    for i in range(3):
        np.testing.assert_allclose(totals[i]-records[0][i], sum(row[i] for row in records[1:]), rtol=1.e-12)


def test_balanced_accuracy_exposes_majority_sign_guess(validation):
    import report_bellmont_polarity_validation as report
    predictions = [dict(station=f'X{i}', observed=sign, predicted=1, confidence=1.)
                   for i, sign in enumerate([1, 1, 1, -1])]
    rows = [dict(fold=str(i), sdr=[0., 45., 90.], predictions=[p]) for i, p in enumerate(predictions)]
    result = report.metrics(rows, rows, dict(sdr=[0., 45., 90.]))
    assert result['weighted_accuracy'] == .75
    assert result['balanced_accuracy'] == .5
    assert result['majority_sign_accuracy'] == .75
    assert result['paired_weighted_accuracy_difference_95ci'] == [0., 0.]
