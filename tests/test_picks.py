from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from obspy import Trace, UTCDateTime

from pyfocal.models import SeismicEvent
from pyfocal.services.picks import (
    PPickStore,
    load_preferred_p_picks,
    suggest_p_pick_sta_lta,
)


class PPickTests(unittest.TestCase):
    def setUp(self) -> None:
        self.event = SeismicEvent(
            event_id="pick-test",
            origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=5.0,
            place="synthetic",
        )

    def test_manual_pick_persists_as_preferred_source(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            store = PPickStore(root, self.event)
            store.set_suggestions(
                "XX.TEST.00",
                taup_time_s=40.0,
                automatic=None,
            )
            store.set_manual("XX.TEST.00", 44.25)

            reloaded = PPickStore(root, self.event)
            self.assertEqual(
                reloaded.preferred("XX.TEST.00"),
                (44.25, "manual"),
            )
            preferred = load_preferred_p_picks(root)

        self.assertEqual(preferred["XX.TEST.00"]["source"], "manual")
        self.assertAlmostEqual(
            preferred["XX.TEST.00"]["time_relative_origin_s"],
            44.25,
        )
        self.assertIn("+00:00", preferred["XX.TEST.00"]["time_utc"])

    def test_sta_lta_suggests_impulsive_onset_near_taup(self) -> None:
        rng = np.random.default_rng(7)
        delta = 0.02
        data = rng.normal(0.0, 0.01, 5000)
        onset_s = 40.0
        onset_index = int(round(onset_s / delta))
        pulse = np.hanning(101) * 4.0
        data[onset_index : onset_index + len(pulse)] += pulse
        trace = Trace(data=data.astype(np.float64))
        trace.stats.delta = delta
        trace.stats.starttime = UTCDateTime(self.event.origin_time)

        pick = suggest_p_pick_sta_lta(
            trace,
            UTCDateTime(self.event.origin_time),
            predicted_time_s=41.0,
            search_before_s=10.0,
            search_after_s=10.0,
        )

        self.assertIsNotNone(pick)
        assert pick is not None
        self.assertLess(abs(pick.time_relative_origin_s - onset_s), 2.0)


if __name__ == "__main__":
    unittest.main()
