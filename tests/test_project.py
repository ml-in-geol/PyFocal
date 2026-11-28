from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from unittest import mock

from pyfocal.services.project import (
    ProjectError,
    _portable_path,
    _resolve_path,
    load_project,
    save_project,
    save_project_for_inversion,
)


class ProjectTests(unittest.TestCase):
    def _event_root(self, parent: Path) -> Path:
        event_root = parent / "events" / "20240102T030405_test"
        metadata = event_root / "metadata"
        metadata.mkdir(parents=True)
        (metadata / "event.json").write_text(
            json.dumps(
                {
                    "event_id": "test",
                    "origin_time": "2024-01-02T03:04:05+00:00",
                    "latitude": 1.0,
                    "longitude": 2.0,
                    "depth_km": 3.0,
                    "magnitude": 4.0,
                    "place": "Test event",
                }
            ),
            encoding="utf-8",
        )
        return event_root

    def test_project_paths_remain_portable_with_event_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            event_root = self._event_root(bundle)
            inversion_dir = event_root / "inversion" / "diagnostic"
            inversion_dir.mkdir(parents=True)
            project_path = inversion_dir / "project.pyfocal.json"
            saved = save_project(
                project_path,
                event_root=event_root,
                inversion_dir=inversion_dir,
                selected_stations={"XX.BBB.00", "XX.AAA.00"},
                waveform_units="velocity",
                name="Portable diagnostic",
            )
            self.assertEqual(saved.waveform_units, "VEL")
            stored = json.loads(project_path.read_text(encoding="utf-8"))["paths"]["event_root"]
            self.assertEqual(stored, "../..")
            self.assertEqual(PureWindowsPath(stored).parts, ("..", ".."))

            moved = root / "moved"
            shutil.copytree(bundle, moved)
            moved_project = (
                moved
                / "events"
                / event_root.name
                / "inversion"
                / "diagnostic"
                / project_path.name
            )
            loaded = load_project(moved_project)

            self.assertEqual(
                loaded.event_root,
                (moved / "events" / event_root.name).resolve(),
            )
            self.assertEqual(
                loaded.inversion_dir,
                (
                    moved
                    / "events"
                    / event_root.name
                    / "inversion"
                    / "diagnostic"
                ).resolve(),
            )
            self.assertEqual(
                loaded.selected_stations,
                ("XX.AAA.00", "XX.BBB.00"),
            )

    def test_legacy_windows_separators_load_in_shared_project(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            event = self._event_root(bundle)
            inversion = event / "inversion"
            inversion.mkdir()
            manifest = bundle / "manifests" / "shared.pyfocal.json"
            save_project(manifest, event_root=event, inversion_dir=inversion)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            for key, relative in payload["paths"].items():
                payload["paths"][key] = str(PureWindowsPath(relative))
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            loaded = load_project(manifest)
            self.assertEqual(loaded.event_root, event.resolve())
            self.assertEqual(loaded.inversion_dir, inversion.resolve())

    def test_absolute_paths_on_different_volumes_stay_absolute(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with mock.patch("pyfocal.services.project.os.path.relpath", side_effect=ValueError):
                stored = _portable_path(directory, directory.parent)
            self.assertEqual(stored, str(directory.resolve()))
            self.assertEqual(_resolve_path(stored, directory.parent, "event"), directory.resolve())

    @unittest.skipIf(os.name == "nt", "Backslash is a path separator on Windows")
    def test_native_directory_with_literal_backslash_takes_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            event = bundle / r"local\event"
            event.mkdir()
            self.assertEqual(_resolve_path(event.name, bundle, "event"), event.resolve())

    def test_project_can_be_created_from_inversion_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            event_root = self._event_root(root)
            inversion_dir = event_root / "inversion" / "run"
            inversion_dir.mkdir(parents=True)
            (inversion_dir / "config.json").write_text(
                json.dumps(
                    {
                        "event_root": str(event_root),
                        "extra_options": {
                            "selected_stations": "XX.BBB.00,XX.AAA.00",
                            "waveform_units": "DISP",
                        },
                    }
                ),
                encoding="utf-8",
            )

            saved = save_project_for_inversion(inversion_dir)
            loaded = load_project(saved.path)

            self.assertEqual(loaded.inversion_dir, inversion_dir.resolve())
            self.assertEqual(
                loaded.selected_stations,
                ("XX.AAA.00", "XX.BBB.00"),
            )
            self.assertEqual(loaded.waveform_units, "DISP")

    def test_invalid_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.pyfocal.json"
            path.write_text(
                json.dumps(
                    {
                        "format": "pyfocal-project",
                        "schema_version": 999,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ProjectError):
                load_project(path)


if __name__ == "__main__":
    unittest.main()
