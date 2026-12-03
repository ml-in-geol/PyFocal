from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from pyfocal.models import InversionRequest, InversionResult, SeismicEvent
from pyfocal.services.inversion import InversionEngine


class InversionPersistenceTests(unittest.TestCase):
    def _request(self, event_root: Path, inversion_dir: Path) -> InversionRequest:
        return InversionRequest(
            event=SeismicEvent(
                event_id="persistence-test",
                origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                latitude=0.0,
                longitude=0.0,
                depth_km=5.0,
                magnitude=3.0,
                place="Synthetic",
            ),
            event_root=event_root,
            method="grid_search",
            extra_options={"inversion_output_dir": str(inversion_dir)},
        )

    @staticmethod
    def _prior_inversion(inversion_dir: Path) -> None:
        (inversion_dir / "windows").mkdir(parents=True)
        (inversion_dir / "windows" / "previous-window.sac").write_text(
            "previous window",
            encoding="utf-8",
        )
        (inversion_dir / "results.json").write_text(
            json.dumps({"status": "ok", "marker": "previous"}),
            encoding="utf-8",
        )
        (inversion_dir / "window_index.json").write_text(
            json.dumps({"marker": "previous"}),
            encoding="utf-8",
        )
        (inversion_dir / "user-note.txt").write_text(
            "keep this",
            encoding="utf-8",
        )

    def test_unavailable_options_are_rejected_before_any_files_change(self) -> None:
        engine = InversionEngine()
        self.assertNotIn("bayesian_mcmc", engine.SUPPORTED_METHODS)
        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir)
            output = event_root / "new-inversion"
            req = self._request(event_root, output)
            req.method = "bayesian_mcmc"
            self.assertEqual(engine.run(req).status, "not_implemented")
            self.assertEqual(list(event_root.iterdir()), [])

            req.method = "grid_search"
            req.extra_options["phase_travel_times"] = "user provided"
            for mode in ("phase_windows", "regional_full_waveform"):
                with self.subTest(mode=mode):
                    req.extra_options.update(windowing_mode=mode, regional_include_p="true")
                    self.assertIn("Select TauP", engine.run(req).summary)
                    self.assertIn("Select TauP", engine.window_waveforms(req))
                    self.assertEqual(list(event_root.iterdir()), [])

    def test_failed_rerun_preserves_existing_artifacts(self) -> None:
        engine = InversionEngine()
        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir) / "event"
            inversion_dir = event_root / "inversion"
            self._prior_inversion(inversion_dir)

            result = engine.run(self._request(event_root, inversion_dir))

            self.assertEqual(result.status, "error")
            self.assertIn("Existing inversion artifacts were preserved", result.summary)
            self.assertEqual(
                json.loads((inversion_dir / "results.json").read_text(encoding="utf-8"))["marker"],
                "previous",
            )
            self.assertTrue((inversion_dir / "windows" / "previous-window.sac").is_file())
            self.assertEqual((inversion_dir / "user-note.txt").read_text(encoding="utf-8"), "keep this")
            failed_runs = list((inversion_dir / ".pyfocal-failed-runs").iterdir())
            self.assertEqual(len(failed_runs), 1)
            self.assertTrue((failed_runs[0] / "results.json").is_file())

    def test_failed_window_refresh_preserves_existing_windows(self) -> None:
        engine = InversionEngine()
        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir) / "event"
            inversion_dir = event_root / "inversion"
            self._prior_inversion(inversion_dir)

            summary = engine.window_waveforms(self._request(event_root, inversion_dir))

            self.assertIn("Existing windows were preserved", summary)
            self.assertTrue((inversion_dir / "windows" / "previous-window.sac").is_file())
            self.assertEqual(
                json.loads((inversion_dir / "window_index.json").read_text(encoding="utf-8"))["marker"],
                "previous",
            )
            failed_runs = list((inversion_dir / ".pyfocal-failed-runs").iterdir())
            self.assertEqual(len(failed_runs), 1)

    def test_successful_rerun_archives_only_replaced_artifacts(self) -> None:
        engine = InversionEngine()
        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir) / "event"
            inversion_dir = event_root / "inversion"
            self._prior_inversion(inversion_dir)

            def staged_success(_request: InversionRequest, staging_dir: Path, *, progress=None) -> InversionResult:
                (staging_dir / "windows").mkdir()
                (staging_dir / "windows" / "current-window.sac").write_text(
                    "current window",
                    encoding="utf-8",
                )
                (staging_dir / "results.json").write_text(
                    json.dumps({"status": "ok", "marker": "current"}),
                    encoding="utf-8",
                )
                return InversionResult(
                    status="ok",
                    summary="Synthetic staged inversion.",
                    output_file=staging_dir / "results.json",
                )

            with mock.patch.object(engine, "_run_in_directory", side_effect=staged_success):
                result = engine.run(self._request(event_root, inversion_dir))

            self.assertEqual(result.status, "ok")
            self.assertTrue((inversion_dir / "windows" / "current-window.sac").is_file())
            self.assertEqual((inversion_dir / "user-note.txt").read_text(encoding="utf-8"), "keep this")
            history_runs = list((inversion_dir / ".pyfocal-history").iterdir())
            self.assertEqual(len(history_runs), 1)
            archive = history_runs[0]
            self.assertEqual(
                json.loads((archive / "results.json").read_text(encoding="utf-8"))["marker"],
                "previous",
            )
            self.assertTrue((archive / "windows" / "previous-window.sac").is_file())

