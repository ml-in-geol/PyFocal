from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from pyfocal.models import DownloadRequest, SeismicEvent
from pyfocal.paths import default_cache_root, default_runs_root


class PathTests(unittest.TestCase):
    def test_source_checkout_uses_top_level_runs_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary)
            (checkout / "pyproject.toml").write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    default_runs_root(checkout),
                    (checkout / "pyfocal_runs").resolve(),
                )

    def test_environment_override_takes_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            configured = Path(temporary) / "external-runs"
            with patch.dict(
                os.environ,
                {"PYFOCAL_RUNS_DIR": str(configured)},
                clear=True,
            ):
                self.assertEqual(
                    default_runs_root(Path("/unused")),
                    configured.resolve(),
                )

    def test_download_request_uses_canonical_runs_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            configured = Path(temporary) / "runs"
            with patch.dict(
                os.environ,
                {"PYFOCAL_RUNS_DIR": str(configured)},
                clear=True,
            ):
                request = DownloadRequest(
                    event=SeismicEvent(
                        event_id="test",
                        origin_time=datetime(2024, 1, 1),
                        latitude=0.0,
                        longitude=0.0,
                        depth_km=1.0,
                        magnitude=1.0,
                        place="test",
                    ),
                    provider="IRIS",
                )
            self.assertEqual(request.output_root, configured.resolve())

    def test_cache_environment_override_takes_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            configured = Path(temporary) / "cache"
            with patch.dict(
                os.environ,
                {"PYFOCAL_CACHE_DIR": str(configured)},
                clear=True,
            ):
                self.assertEqual(default_cache_root(), configured.resolve())


if __name__ == "__main__":
    unittest.main()
