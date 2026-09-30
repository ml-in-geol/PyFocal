from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pyfocal.gui.defaults import GUIPathDefaults, discover_gui_path_defaults
from pyfocal.models import SeismicEvent
from pyfocal.utils import AppLogger


@dataclass
class AppState:
    selected_event: SeismicEvent | None = None
    event_root: Path | None = None
    inversion_dir: Path | None = None
    project_file: Path | None = None
    logger: AppLogger | None = None
    selected_stations: set[str] = field(default_factory=set)
    waveform_units: str = "DISP"
    paths: GUIPathDefaults = field(default_factory=discover_gui_path_defaults)
    project_root: Path = field(init=False)
    _event_root_subscribers: list[Callable[[Path | None], None]] = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.project_root = self.paths.runs_root

    def set_selected_event(self, event: SeismicEvent | None) -> None:
        self.selected_event = event
        self.selected_stations.clear()
        self.project_file = None
        if event is None:
            self.set_event_root(None)
            return
        self.set_event_root(self.project_root / "events" / event.event_key)

    def set_project_root(self, root: Path) -> None:
        self.project_root = root.expanduser().resolve()
        if self.selected_event is not None:
            self.set_event_root(
                self.project_root / "events" / self.selected_event.event_key
            )

    def set_event_root(self, root: Path | None) -> None:
        normalized = root.expanduser().resolve() if root is not None else None
        if normalized == self.event_root:
            return
        self.event_root = normalized
        self.inversion_dir = (
            normalized / "inversion"
            if normalized is not None
            else None
        )
        for callback in tuple(self._event_root_subscribers):
            callback(normalized)

    def set_inversion_dir(self, path: Path | None) -> None:
        self.inversion_dir = (
            path.expanduser().resolve()
            if path is not None
            else (
                self.event_root / "inversion"
                if self.event_root is not None
                else None
            )
        )

    def set_project_file(self, path: Path | None) -> None:
        self.project_file = (
            path.expanduser().resolve()
            if path is not None
            else None
        )

    def subscribe_event_root(
        self,
        callback: Callable[[Path | None], None],
        *,
        notify_immediately: bool = True,
    ) -> None:
        self._event_root_subscribers.append(callback)
        if notify_immediately:
            callback(self.event_root)
