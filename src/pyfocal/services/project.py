from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

from pyfocal.utils import normalize_waveform_unit, read_event_metadata


PROJECT_FORMAT = "pyfocal-project"
PROJECT_SCHEMA_VERSION = 1
DEFAULT_PROJECT_FILENAME = "project.pyfocal.json"


class ProjectError(RuntimeError):
    """Raised when a PyFocal project manifest is invalid or incomplete."""


@dataclass(frozen=True, slots=True)
class PyFocalProject:
    path: Path
    event_root: Path
    inversion_dir: Path | None
    selected_stations: tuple[str, ...]
    waveform_units: str
    name: str


def _portable_path(path: Path | None, parent: Path) -> str | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    try:
        return Path(os.path.relpath(resolved, parent)).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_path(value: Any, parent: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ProjectError(f"Project manifest has no {label} path.")
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    native = parent / path
    if os.name != "nt" and "\\" in value and not native.exists():
        # Schema-v1 files saved on Windows used native path separators.
        # An existing POSIX path can itself have a literal backslash.
        windows = PureWindowsPath(value)
        if windows.anchor:
            raise ProjectError(f"Project {label} uses a Windows-specific path: {value}")
        return parent.joinpath(*windows.parts).resolve()
    return native.resolve()


def save_project(
    path: Path,
    *,
    event_root: Path,
    inversion_dir: Path | None = None,
    selected_stations: set[str] | tuple[str, ...] | list[str] = (),
    waveform_units: str = "DISP",
    name: str | None = None,
) -> PyFocalProject:
    path = Path(path).expanduser().resolve()
    event_root = Path(event_root).expanduser().resolve()
    inversion_dir = (
        Path(inversion_dir).expanduser().resolve()
        if inversion_dir is not None
        else None
    )
    event = read_event_metadata(event_root)
    if event is None:
        raise ProjectError(
            f"Expected readable event metadata at {event_root / 'metadata' / 'event.json'}."
        )
    if inversion_dir is not None and not inversion_dir.is_dir():
        raise ProjectError(f"Inversion directory does not exist: {inversion_dir}")

    stations = tuple(
        sorted(
            {
                str(station).strip()
                for station in selected_stations
                if str(station).strip()
            }
        )
    )
    units = normalize_waveform_unit(waveform_units)
    display_name = str(name or f"{event.event_id} inversion").strip()
    payload = {
        "format": PROJECT_FORMAT,
        "schema_version": PROJECT_SCHEMA_VERSION,
        "name": display_name,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "event_id": event.event_id,
        "paths": {
            "event_root": _portable_path(event_root, path.parent),
            "inversion_dir": _portable_path(inversion_dir, path.parent),
        },
        "data_selection": {
            "selected_stations": list(stations),
            "waveform_units": units,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return PyFocalProject(
        path=path,
        event_root=event_root,
        inversion_dir=inversion_dir,
        selected_stations=stations,
        waveform_units=units,
        name=display_name,
    )


def load_project(path: Path) -> PyFocalProject:
    path = Path(path).expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProjectError(f"Could not read project manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ProjectError("Project manifest must contain a JSON object.")
    if payload.get("format") != PROJECT_FORMAT:
        raise ProjectError(
            f"Not a {PROJECT_FORMAT} manifest: {path}"
        )
    try:
        schema_version = int(payload.get("schema_version"))
    except (TypeError, ValueError) as exc:
        raise ProjectError("Project manifest has no valid schema version.") from exc
    if schema_version != PROJECT_SCHEMA_VERSION:
        raise ProjectError(
            f"Unsupported project schema {schema_version}; "
            f"this PyFocal build supports {PROJECT_SCHEMA_VERSION}."
        )

    paths = payload.get("paths")
    if not isinstance(paths, dict):
        raise ProjectError("Project manifest has no paths object.")
    event_root = _resolve_path(
        paths.get("event_root"),
        path.parent,
        "event root",
    )
    event = read_event_metadata(event_root)
    if event is None:
        raise ProjectError(
            f"Project event metadata is missing or invalid under {event_root}."
        )
    expected_event_id = str(payload.get("event_id", "")).strip()
    if expected_event_id and expected_event_id != event.event_id:
        raise ProjectError(
            f"Project expected event {expected_event_id}, but event metadata "
            f"contains {event.event_id}."
        )

    inversion_value = paths.get("inversion_dir")
    inversion_dir = (
        _resolve_path(inversion_value, path.parent, "inversion directory")
        if inversion_value
        else None
    )
    if inversion_dir is not None and not inversion_dir.is_dir():
        raise ProjectError(
            f"Project inversion directory does not exist: {inversion_dir}"
        )

    selection = payload.get("data_selection")
    if not isinstance(selection, dict):
        selection = {}
    raw_stations = selection.get("selected_stations", [])
    if not isinstance(raw_stations, list):
        raise ProjectError("Project selected_stations must be a JSON array.")
    stations = tuple(
        sorted(
            {
                str(station).strip()
                for station in raw_stations
                if str(station).strip()
            }
        )
    )
    raw_units = selection.get("waveform_units", "DISP")
    if not isinstance(raw_units, str) or raw_units.strip().upper() not in {
        "DISP", "DISPLACEMENT", "VEL", "VELOCITY", "ACC", "ACCELERATION",
    }:
        raise ProjectError("Project waveform_units must identify DISP, VEL, or ACC units.")
    units = normalize_waveform_unit(raw_units)
    return PyFocalProject(
        path=path,
        event_root=event_root,
        inversion_dir=inversion_dir,
        selected_stations=stations,
        waveform_units=units,
        name=str(payload.get("name") or f"{event.event_id} inversion"),
    )


def save_project_for_inversion(
    inversion_dir: Path,
    *,
    path: Path | None = None,
    name: str | None = None,
) -> PyFocalProject:
    inversion_dir = Path(inversion_dir).expanduser().resolve()
    config_path = inversion_dir / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProjectError(
            f"Could not build a project from {config_path}: {exc}"
        ) from exc
    if not isinstance(config, dict):
        raise ProjectError(f"Inversion configuration is not a JSON object: {config_path}")
    event_root = _resolve_path(
        config.get("event_root"),
        inversion_dir,
        "event root",
    )
    options = config.get("extra_options")
    if not isinstance(options, dict):
        options = {}
    stations = {
        station.strip()
        for station in str(options.get("selected_stations", "")).split(",")
        if station.strip()
    }
    project_path = (
        Path(path).expanduser().resolve()
        if path is not None
        else inversion_dir / DEFAULT_PROJECT_FILENAME
    )
    return save_project(
        project_path,
        event_root=event_root,
        inversion_dir=inversion_dir,
        selected_stations=stations,
        waveform_units=str(options.get("waveform_units", "DISP")),
        name=name,
    )
