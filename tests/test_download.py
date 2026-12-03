from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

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

    def test_progress_reports_pending_station_and_processing_stages(self) -> None:
        from obspy import Stream, read, read_inventory
        from obspy.core.inventory import Station

        stream = read()
        stats = stream[0].stats
        inventory = read_inventory().select(
            network=stats.network, station=stats.station, time=stats.starttime
        )
        inventory[0].stations[:0] = [
            Station(code=code, latitude=0, longitude=0, elevation=0)
            for code in ("FAILED", "EMPTY")
        ]
        messages: list[str] = []
        pending: list[tuple[str, str]] = []

        def query_stations(**kwargs):
            pending.append(("stations", messages[-1]))
            return inventory

        def get_waveforms(station, **kwargs):
            pending.append((station, messages[-1]))
            if station == "FAILED":
                raise RuntimeError("station offline")
            return Stream() if station == "EMPTY" else stream

        client = Mock(get_stations=query_stations, get_waveforms=get_waveforms)

        def connect(provider):
            pending.append((provider, messages[-1]))
            return client

        with tempfile.TemporaryDirectory() as temporary:
            req = DownloadRequest(event=self.event, provider="test", output_root=Path(temporary))
            with patch("obspy.clients.fdsn.Client", side_effect=connect):
                root, summary = WaveformDownloader().download(req, on_progress=messages.append)

            self.assertIn("Downloaded 1 station waveform groups", summary)
            self.assertTrue(list((root / "waveforms" / "processed").glob("*.sac")))

        self.assertEqual([name for name, _ in pending], ["test", "stations", "FAILED", "EMPTY", stats.station])
        self.assertIn("Connecting", pending[0][1])
        self.assertIn("instrument responses", pending[1][1])
        for index, (station, message) in enumerate(pending[2:], start=1):
            self.assertIn(f"{stats.network}.{station}", message)
            self.assertIn(f"{index}/3", message)
        stages = ["Writing raw", "Checking waveform", "Checking and correcting", "Rotating components", "Writing SAC", "Moving"]
        stage_indices = [next(i for i, message in enumerate(messages) if message.startswith(stage)) for stage in stages]
        self.assertEqual(stage_indices, sorted(stage_indices))
        self.assertGreater(stage_indices[0], messages.index(pending[-1][1]))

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
