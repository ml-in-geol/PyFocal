from __future__ import annotations

import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from tkinter import filedialog, messagebox, ttk

from pyfocal.gui.map_common import GeoMapPanel
from pyfocal.gui.state import AppState
from pyfocal.models import DownloadRequest
from pyfocal.services import WaveformDownloader


class DataDownloadTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app_state: AppState, downloader: WaveformDownloader) -> None:
        super().__init__(master)
        self.app_state = app_state
        self.downloader = downloader
        self._closing = Event()
        self._download_queue: Queue[str | Exception | tuple[Path, str]] | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=2)
        self.rowconfigure(1, weight=3)

        top_row = ttk.Frame(self)
        top_row.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        top_row.columnconfigure(0, weight=1)
        top_row.columnconfigure(1, weight=1)
        top_row.rowconfigure(0, weight=1)

        self._build_form(top_row)
        self._build_map(top_row)
        self._build_status(self)

    def destroy(self) -> None:
        self._closing.set()
        super().destroy()

    def _build_form(self, parent: ttk.Frame) -> None:
        frm = ttk.LabelFrame(parent, text="Waveform Download")
        frm.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.provider_var = tk.StringVar(value="IRIS")
        self.network_var = tk.StringVar(value="*")
        self.station_var = tk.StringVar(value="*")
        self.location_var = tk.StringVar(value="*")
        self.channel_var = tk.StringVar(value="BH*")
        self.pre_var = tk.StringVar(value="120")
        self.post_var = tk.StringVar(value="900")
        self.min_epi_var = tk.StringVar(value="0")
        self.max_epi_var = tk.StringVar(value="180")
        self.output_root_var = tk.StringVar(value=str(self.app_state.project_root))

        entries = [
            ("Provider (FDSN)", self.provider_var),
            ("Network", self.network_var),
            ("Station", self.station_var),
            ("Location", self.location_var),
            ("Channel", self.channel_var),
            ("Seconds before origin", self.pre_var),
            ("Seconds after origin", self.post_var),
            ("Min epicentral dist (deg)", self.min_epi_var),
            ("Max epicentral dist (deg)", self.max_epi_var),
            ("Output root", self.output_root_var),
        ]

        for i, (label, var) in enumerate(entries):
            ttk.Label(frm, text=label).grid(row=i, column=0, sticky=tk.W, padx=6, pady=4)
            ttk.Entry(frm, textvariable=var, width=34).grid(row=i, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Button(frm, text="Browse", command=self._choose_output_root).grid(row=9, column=2, padx=6, pady=4)

        actions = ttk.Frame(frm)
        actions.grid(row=10, column=0, columnspan=3, sticky=tk.W, padx=6, pady=10)
        self.preview_button = ttk.Button(actions, text="Preview Stations", command=self._update_station_preview)
        self.preview_button.pack(side=tk.LEFT, padx=4)
        self.download_button = ttk.Button(actions, text="Download Data", command=self._download)
        self.download_button.pack(side=tk.LEFT, padx=4)

    def _build_map(self, parent: ttk.Frame) -> None:
        frm = ttk.LabelFrame(parent, text="Data Availability Map")
        frm.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        self.map_panel = GeoMapPanel(frm)
        self.map_panel.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_status(self, parent: ttk.Frame) -> None:
        frm = ttk.LabelFrame(parent, text="Download Status")
        frm.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        self.status_var = tk.StringVar(value="Select an event in Event Selection, then adjust channel filters.")
        frm.columnconfigure(0, weight=1)
        ttk.Label(frm, textvariable=self.status_var, wraplength=1000, justify=tk.LEFT).grid(
            row=0, column=0, sticky=tk.W, padx=6, pady=8,
        )
        self.progress_bar = ttk.Progressbar(frm, mode="indeterminate")
        self.progress_bar.grid(row=1, column=0, sticky=tk.EW, padx=6, pady=(0, 8))
        self.progress_bar.grid_remove()

    def _choose_output_root(self) -> None:
        selected = filedialog.askdirectory()
        if selected:
            self.output_root_var.set(selected)
            self.app_state.set_project_root(Path(selected))

    def _build_request(self, *, silent: bool) -> DownloadRequest | None:
        event = self.app_state.selected_event
        if event is None:
            if not silent:
                messagebox.showinfo("No event", "Select an event in the Event Selection tab first.")
            return None

        try:
            req = DownloadRequest(
                event=event,
                provider=self.provider_var.get().strip(),
                network=self.network_var.get().strip(),
                station=self.station_var.get().strip(),
                location=self.location_var.get().strip(),
                channel=self.channel_var.get().strip(),
                before_origin_s=int(self.pre_var.get()),
                after_origin_s=int(self.post_var.get()),
                min_epicentral_distance_deg=float(self.min_epi_var.get()),
                max_epicentral_distance_deg=float(self.max_epi_var.get()),
                output_root=Path(self.output_root_var.get().strip()),
            )
            if req.min_epicentral_distance_deg < 0 or req.max_epicentral_distance_deg > 180:
                raise ValueError("Epicentral distance must be within 0-180 degrees.")
            if req.min_epicentral_distance_deg > req.max_epicentral_distance_deg:
                raise ValueError("Min epicentral distance must be <= max epicentral distance.")
            self.app_state.set_project_root(req.output_root)
            return req
        except ValueError as exc:
            if not silent:
                messagebox.showerror("Invalid download settings", str(exc))
            return None

    def _update_station_preview(self, *, silent: bool = False) -> None:
        req = self._build_request(silent=silent)
        if req is None:
            return

        self.map_panel.set_focus_event(req.event)

        try:
            stations, msg = self.downloader.preview_stations(req)
        except Exception as exc:
            if not silent:
                messagebox.showerror("Station preview error", str(exc))
            self.status_var.set(f"Station preview failed: {exc}")
            return

        self.map_panel.set_station_points(stations)
        points = [(req.event.latitude, req.event.longitude)] + [(lat, lon) for lat, lon, _ in stations]
        self.map_panel.set_view_to_points(points)
        self.status_var.set(msg)

    def _download(self) -> None:
        if self._download_queue is not None:
            return
        req = self._build_request(silent=False)
        if req is None:
            return

        updates: Queue[str | Exception | tuple[Path, str]] = Queue()
        self._download_queue = updates
        self.download_button.state(["disabled"])
        self.preview_button.state(["disabled"])
        self.status_var.set(f"Starting download from {req.provider}…")
        self.progress_bar.grid()
        self.progress_bar.start()

        download = self.downloader.download
        closing = self._closing

        def report(message: str) -> None:
            if closing.is_set():
                raise InterruptedError("Download window closed.")
            updates.put(message)

        def worker() -> None:
            try:
                updates.put(download(req, on_progress=report))
            except Exception as exc:
                updates.put(exc)

        # Finish any in-progress file replacement even if the window closes.
        Thread(target=worker, daemon=False).start()
        self.after(100, self._poll_download)

    def _poll_download(self) -> None:
        updates = self._download_queue
        if updates is None:
            return
        latest = None
        try:
            while True:
                item = updates.get_nowait()
                if not isinstance(item, str):
                    break
                latest = item
        except Empty:
            if latest is not None:
                self.status_var.set(latest)
            self.after(100, self._poll_download)
            return

        self._download_queue = None
        self.progress_bar.stop()
        self.progress_bar.grid_remove()
        self.download_button.state(["!disabled"])
        self.preview_button.state(["!disabled"])
        if isinstance(item, Exception):
            self.status_var.set(f"Download failed: {item}")
            messagebox.showerror("Download error", str(item))
            return

        # The request already selected its event root. The user may have
        # switched events while the data were downloading.
        _, summary = item
        self.status_var.set(summary)
