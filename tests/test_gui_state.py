from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from pyfocal.gui.defaults import GUIPathDefaults, discover_gui_path_defaults
from pyfocal.gui.state import AppState
from pyfocal.models import SeismicEvent


class GUIStateTests(unittest.TestCase):
    def _paths(self, root: Path) -> GUIPathDefaults:
        return GUIPathDefaults(
            runs_root=root,
            instaseis_database=None,
            pyfk_model=None,
            crust1_directory=None,
            path_model_cache=root / "cache",
        )

    def _event(self) -> SeismicEvent:
        return SeismicEvent(
            event_id="test",
            origin_time=datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            latitude=1.0,
            longitude=2.0,
            depth_km=3.0,
            magnitude=4.0,
            place="Test event",
        )

    def test_selected_event_publishes_expected_event_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = AppState(paths=self._paths(root))
            updates: list[Path | None] = []
            state.subscribe_event_root(updates.append)

            event = self._event()
            state.set_selected_event(event)

            expected = root / "events" / event.event_key
            self.assertEqual(state.event_root, expected.resolve())
            self.assertEqual(
                state.inversion_dir,
                (expected / "inversion").resolve(),
            )
            self.assertEqual(updates, [None, expected.resolve()])

    def test_project_root_change_moves_selected_event_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = AppState(paths=self._paths(root / "first"))
            state.set_selected_event(self._event())
            state.set_project_root(root / "second")
            self.assertEqual(
                state.event_root,
                (root / "second" / "events" / self._event().event_key).resolve(),
            )
            state.set_inversion_dir(state.event_root / "inversion" / "named")
            self.assertEqual(
                state.inversion_dir,
                (state.event_root / "inversion" / "named").resolve(),
            )

    def test_packaged_pyfk_default_is_readable(self) -> None:
        path = discover_gui_path_defaults().pyfk_model
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
