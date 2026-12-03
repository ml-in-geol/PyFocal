from __future__ import annotations

from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("tkinter")
from pyfocal.gui.download_tab import DataDownloadTab


@pytest.fixture
def tab(tmp_path):
    # No window is needed to test the button action and its Tk timer callback.
    widget = DataDownloadTab.__new__(DataDownloadTab)
    widget.tk = None
    event = SimpleNamespace(event_id="evt", event_key="evt")
    request = SimpleNamespace(provider="FDSN", event=event, output_root=tmp_path)
    widget._build_request = Mock(return_value=request)
    widget._download_queue = None
    widget._closing = Event()
    widget.app_state = Mock(event_root=tmp_path / "events" / "evt", selected_event=event)
    widget.downloader = Mock()
    widget.status_var = Mock()
    widget.progress_bar = Mock()
    widget.preview_button = Mock()
    widget.download_button = Mock()
    widget.after = Mock()
    return widget


def poll(tab):
    _, callback, *args = tab.after.call_args.args
    callback(*args)


def test_download_shows_progress_while_provider_is_blocked(tab, tmp_path):
    reported = Event()
    finish_request = Event()
    worker = []
    original_root = tab.app_state.event_root

    def download(request, *, on_progress):
        worker.append(current_thread())
        on_progress("Requesting waveforms for XX.TEST (1 of 2)")
        reported.set()
        assert finish_request.wait(5)
        return original_root, "Wrote two SAC files."

    main_thread = current_thread()

    def require_main_thread(message):
        assert current_thread() is main_thread

    tab.status_var.set.side_effect = require_main_thread
    tab.downloader.download.side_effect = download
    try:
        tab._download()
        assert reported.wait(5)
        assert worker[0] is not current_thread()
        poll(tab)
        assert "XX.TEST" in tab.status_var.set.call_args.args[0]
        tab.progress_bar.grid.assert_called_once()
        tab.progress_bar.start.assert_called_once()
        tab.download_button.state.assert_called_with(["disabled"])
        tab.preview_button.state.assert_called_with(["disabled"])
        tab._download()
        tab.downloader.download.assert_called_once()

        tab.app_state.event_root = tmp_path / "another-event"
    finally:
        finish_request.set()
        if worker and worker[0] is not current_thread():
            worker[0].join(5)
    poll(tab)
    tab.app_state.set_event_root.assert_not_called()
    assert tab._download_queue is None
    tab.progress_bar.stop.assert_called_once()
    tab.progress_bar.grid_remove.assert_called_once()
    tab.download_button.state.assert_called_with(["!disabled"])
    tab.preview_button.state.assert_called_with(["!disabled"])


def test_closing_window_stops_worker_before_next_station(tab):
    first_station = Event()
    stopped = Event()
    downloaded = []

    def download(request, *, on_progress):
        try:
            on_progress("Requesting station A")
            downloaded.append("A")
            first_station.set()
            assert tab._closing.wait(5)
            on_progress("Requesting station B")
            downloaded.append("B")
            return tab.app_state.event_root, "Finished."
        finally:
            stopped.set()

    tab.downloader.download.side_effect = download
    tab._download()
    try:
        assert first_station.wait(5)
    finally:
        tab._closing.set()
    assert stopped.wait(5)
    assert downloaded == ["A"]


def test_failed_download_allows_retry_and_shows_final_result(tab):
    # Run this short worker inline for deterministic failure and retry ordering.
    with (
        patch("pyfocal.gui.download_tab.Thread",
              side_effect=lambda *, target, **kwargs: SimpleNamespace(start=target)),
        patch("pyfocal.gui.download_tab.messagebox.showerror") as alert,
    ):
        tab.downloader.download.side_effect = [
            OSError("provider timed out"),
            (tab.app_state.event_root, "Wrote one SAC file."),
        ]
        tab._download()
        poll(tab)
        alert.assert_called_once()
        assert "provider timed out" in tab.status_var.set.call_args.args[0]
        assert tab._download_queue is None
        tab.download_button.state.assert_called_with(["!disabled"])

        tab._download()
        poll(tab)
        assert "Wrote one SAC file." in tab.status_var.set.call_args.args[0]
        assert tab.downloader.download.call_count == 2
        assert tab.progress_bar.stop.call_count == 2
