from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from pyfocal.models import DownloadRequest, SeismicEvent
from pyfocal.services.download import WaveformDownloader
from pyfocal.utils import ensure_event_layout


class _EmptyInventory:
    def __iter__(self):
        return iter(())


class _EmptyClient:
    def __init__(self, *_: object, **__: object) -> None:
        self.inventory = _EmptyInventory()

    def get_stations(self, **_: object) -> _EmptyInventory:
        return self.inventory


class DownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.event = SeismicEvent(
            event_id="download-test",
            origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            latitude=1.0,
            longitude=2.0,
            depth_km=3.0,
            magnitude=4.0,
            place="test",
        )

    def test_empty_download_preserves_existing_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_root = Path(temporary)
            event_root = ensure_event_layout(output_root, self.event)
            raw = event_root / "waveforms" / "raw" / "waveforms.mseed"
            raw.write_text("old raw", encoding="utf-8")
            processed = event_root / "waveforms" / "processed" / "XX.TEST.00.BHZ.sac"
            processed.write_text("old sac", encoding="utf-8")
            request = DownloadRequest(
                event=self.event,
                provider="IRIS",
                output_root=output_root,
            )

            with patch("obspy.clients.fdsn.Client", _EmptyClient):
                returned_root, message = WaveformDownloader().download(request)

            self.assertEqual(returned_root, event_root.resolve())
            self.assertIn("left unchanged", message)
            self.assertEqual(raw.read_text(encoding="utf-8"), "old raw")
            self.assertEqual(processed.read_text(encoding="utf-8"), "old sac")

    def test_successful_replacement_archives_only_old_sac_products(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            waveforms = Path(temporary) / "waveforms"
            directory = waveforms / "processed"
            directory.mkdir(parents=True)
            (directory / "old.sac").write_text("old", encoding="utf-8")
            (directory / "upper.SAC").write_text("old", encoding="utf-8")
            keep = directory / "notes.txt"
            keep.write_text("keep", encoding="utf-8")
            staging = waveforms / ".download-staging-test"
            (staging / "raw").mkdir(parents=True)
            (staging / "processed").mkdir()
            (staging / "processed" / "new.sac").write_text("new", encoding="utf-8")

            archive = WaveformDownloader._promote_download(staging, waveforms)

            self.assertIsNotNone(archive)
            self.assertEqual((archive / "processed" / "old.sac").read_text(), "old")
            self.assertEqual((archive / "processed" / "upper.SAC").read_text(), "old")
            self.assertFalse((directory / "old.sac").exists())
            self.assertFalse((directory / "upper.SAC").exists())
            self.assertEqual((directory / "new.sac").read_text(), "new")
            self.assertEqual(keep.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
