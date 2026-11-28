from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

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

    def test_loading_older_project_resets_omitted_form_options(self) -> None:
        try:
            import tkinter as tk
            from tkinter import ttk
        except ImportError as exc:
            self.skipTest(str(exc))
        from pyfocal.gui.inversion_tab import InversionSetupSubtab
        from pyfocal.services.inversion import InversionEngine

        # Real Tk variables with an in-memory Tcl interpreter need no display.
        interpreter = tk.Tcl()
        string_var, boolean_var = tk.StringVar, tk.BooleanVar
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                mock.patch.object(ttk.Frame, "__init__", return_value=None),
                mock.patch.object(InversionSetupSubtab, "rowconfigure"),
                mock.patch.object(InversionSetupSubtab, "columnconfigure"),
                mock.patch("pyfocal.gui.inversion_tab.ttk"),
                mock.patch.object(tk, "Canvas"),
                mock.patch.object(tk, "StringVar", side_effect=lambda **kw: string_var(interpreter, **kw)),
                mock.patch.object(tk, "BooleanVar", side_effect=lambda **kw: boolean_var(interpreter, **kw)),
            ):
                form = InversionSetupSubtab(None, AppState(paths=self._paths(root)), InversionEngine())

            path = root / "config.json"
            first = {"method": "least_squares", "extra_options": {
                "grid_search_depth": True, "p_period_range_s": "2-5", "custom_option": "first"
            }}
            path.write_text(json.dumps(first), encoding="utf-8")
            self.assertTrue(form.load_saved_config(root))
            self.assertTrue(form.grid_depth_search_var.get())
            self.assertEqual(form.p_period_var.get(), "2-5")

            path.write_text('{"extra_options": {"regional_reference_velocity_km_s": "3.2"}}', encoding="utf-8")
            self.assertTrue(form.load_saved_config(root))
            self.assertEqual(form.method_var.get(), "grid_search")
            self.assertFalse(form.grid_depth_search_var.get())
            self.assertEqual(form.p_period_var.get(), "10-30")
            self.assertEqual(form.regional_rayleigh_velocity_var.get(), "3.2")
            self.assertEqual(form.regional_love_velocity_var.get(), "3.2")
            self.assertNotIn("custom_option", form._loaded_extra_options)

            self.assertFalse(form.load_saved_config(None))
            self.assertEqual(form.regional_love_velocity_var.get(), "3.6")
            self.assertEqual(form._loaded_extra_options, {})

    def test_packaged_pyfk_default_is_readable(self) -> None:
        path = discover_gui_path_defaults().pyfk_model
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
