"""Grouped holdout partitions may not depend on first-motion signs."""
from pathlib import Path

import pytest


@pytest.fixture
def validation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_standard_polarity_validation
    return run_standard_polarity_validation


def test_grouped_folds_are_partitions_and_keep_nearby_sites_together(validation):
    index = {name: dict(meta=dict(station_latitude_deg=lat, station_longitude_deg=-89., azimuth_deg=az))
             for name, lat, az in [('X.A.00', 40., 170.), ('X.A.10', 40., 170.),
                                   ('X.B.00', 40.05, 175.), ('X.C.00', 42., 5.)]}
    qc = [dict(station=name, latitude=lat, longitude=-89., azimuth_deg=az, polarity_score=score)
          for name, lat, az, score in [('X.A.00', 40., 170., .8), ('X.B.00', 40.05, 175., -.8),
                                        ('X.C.00', 42., 5., .8)]]
    folds = validation.grouping_schemes(index, qc)
    spatial = next(g for g in folds if g['scheme'] == 'spatial20' and 'X.A.00' in g['members'])
    assert set(spatial['members']) == {'X.A.00', 'X.A.10', 'X.B.00'}
    assert set(spatial['polarity_stations']) == {'X.A.00', 'X.B.00'}
    assert 'X.C.00' not in spatial['members']
    assert next(g for g in folds if g['scheme'] == 'sector90' and 'X.A.00' in g['members'])['id'] == 'sector90:1'
    reverse = [dict(row, polarity_score=-row['polarity_score']) for row in qc]
    assert validation.grouping_schemes(index, reverse) == folds


def test_azimuth_wrap_does_not_split_north_sector(validation):
    index = {name: dict(meta=dict(station_latitude_deg=lat, station_longitude_deg=-89., azimuth_deg=az))
             for name, lat, az in [('X.NW.00', 41., 350.), ('X.NE.00', 43., 20.)]}
    folds = validation.grouping_schemes(index, [])
    sector = next(g for g in folds if g['scheme'] == 'sector90')
    assert sector['id'] == 'sector90:3'
    assert len(sector['members']) == 2


def test_render_only_cannot_start_a_new_inversion(validation, tmp_path, monkeypatch):
    import json
    import sys
    for name in ('summary.json', 'control_summary.json'):
        (tmp_path/name).write_text('[]')
    (tmp_path/'provenance.json').write_text(json.dumps(dict(script_sha256='original-run')))
    calls = []
    monkeypatch.setattr(validation, 'plot_results', lambda *args: calls.append(args[0]))

    def forbidden(*args, **kwargs):
        raise AssertionError('Rendering may not stage or invert data.')

    monkeypatch.setattr(validation, 'prepare', forbidden)
    monkeypatch.setattr(validation, 'run_depth', forbidden)
    monkeypatch.setattr(sys, 'argv', ['script', '--output', str(tmp_path), '--render-only'])
    validation.main()
    assert calls == [tmp_path]
    provenance = json.loads((tmp_path/'render_provenance.json').read_text())
    assert provenance['numeric_files_verified_unchanged'] == 2
    assert provenance['inversion_rerun'] is False
    assert provenance['saved_inversion_script_sha256'] == 'original-run'
