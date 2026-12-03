from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from obspy import Stream, Trace, UTCDateTime
import pytest

from pyfocal.services.polarity_inputs import canonical_polarity_stream, vertical_polarity_sign


@pytest.mark.parametrize('dip,gain,expected', [(-90., 2., 1), (90., 2., -1), (-90., -2., -1), (90., -2., 1)])
def test_positive_up_sign(dip, gain, expected):
    assert vertical_polarity_sign(dip, gain) == expected


@pytest.mark.parametrize('dip,gain', [(0., 1.), (80., 1.), (np.nan, 1.), (-90., 0.), (-90., np.nan)])
def test_ambiguous_sign_rejected(dip, gain):
    with pytest.raises(ValueError):
        vertical_polarity_sign(dip, gain)


def test_numbered_axes_are_rotated_and_vertical_becomes_z_without_mutating_raw():
    inventory = Mock()
    axes = {'BH1': (0., 0., 2.), 'BH2': (90., 0., 3.), 'BH3': (0., 90., -4.)}
    inventory.get_orientation.side_effect = lambda seed, time: dict(zip(('azimuth', 'dip'), axes[seed[-3:]][:2]))
    inventory.get_response.side_effect = lambda seed, time: SimpleNamespace(instrument_sensitivity=
        SimpleNamespace(value=axes[seed[-3:]][2], input_units='M/S'))
    values = {'BH1': 2., 'BH2': 6., 'BH3': 12.}
    stream = Stream([Trace(np.full(100, value), dict(network='XX', station='TEST', channel=ch, delta=.01,
                    starttime=UTCDateTime(2024, 1, 1))) for ch, value in values.items()])
    result, metadata = canonical_polarity_stream(stream, inventory, UTCDateTime(2024, 1, 1), 'XX.TEST..BH3')
    np.testing.assert_allclose(result.select(channel='BHZ')[0].data, 12.)
    np.testing.assert_allclose(result.select(channel='BHN')[0].data, 4.)
    np.testing.assert_allclose(result.select(channel='BHE')[0].data, 8.)
    assert metadata['staging_mode'] == 'metadata_rotated_ZNE_gain_equalized'
    assert stream[2].stats.channel == 'BH3'
    np.testing.assert_allclose(stream[2].data, 12.)


def test_vertical_only_downward_counts_are_reversed_and_renamed():
    inventory = Mock()
    inventory.get_orientation.return_value = dict(azimuth=0., dip=90.)
    inventory.get_response.return_value = SimpleNamespace(instrument_sensitivity=SimpleNamespace(value=2., input_units='M/S'))
    trace = Trace(np.arange(100.), dict(network='XX', station='TEST', channel='SHZ', delta=.01))
    result, metadata = canonical_polarity_stream(Stream([trace]), inventory, trace.stats.starttime, trace.id)
    np.testing.assert_array_equal(result[0].data, -trace.data)
    assert metadata['staging_mode'] == 'vertical_only'


def test_transitive_colocation_conflicts_cannot_be_counted_as_separate_sites(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from stage_illinois_path_polarities import deduplicate
    rows = [dict(station='X.A.00', latitude=0., longitude=0., polarity_score=.99, phase_probability=.9, accepted=True),
            dict(station='X.B.00', latitude=0., longitude=.0015, polarity_score=-.9, phase_probability=.9, accepted=True),
            dict(station='X.C.00', latitude=0., longitude=.00075, polarity_score=.8, phase_probability=.9, accepted=True)]
    assert deduplicate(rows) == []
    assert all(not row['accepted'] for row in rows)
