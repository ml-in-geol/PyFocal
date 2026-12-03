from __future__ import annotations

import tkinter as tk
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from tkinter import messagebox, ttk

from pyfocal.gui.map_common import GeoMapPanel
from pyfocal.gui.state import AppState
from pyfocal.models import EventQuery, SeismicEvent
from pyfocal.services import CatalogClient
from pyfocal.utils import DATE_FMT, parse_date


class EventSelectionTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app_state: AppState, catalog: CatalogClient) -> None:
        super().__init__(master)
        self.app_state = app_state
        self.catalog = catalog
        self.events: list[SeismicEvent] = []
        self._bounds_update_id: str | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=2)
        self.rowconfigure(1, weight=3)

        top_row = ttk.Frame(self)
        top_row.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        top_row.columnconfigure(0, weight=1)
        top_row.columnconfigure(1, weight=1)
        top_row.rowconfigure(0, weight=1)

        self._build_filters(top_row)
        self._build_map(top_row)
        self._build_results(self)

    def _build_filters(self, parent: ttk.Frame) -> None:
        frm = ttk.LabelFrame(parent, text="Catalog Search Filters")
        frm.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        today = datetime.utcnow().date()
        last_week = today - timedelta(days=7)

        self.start_var = tk.StringVar(value=last_week.strftime("%Y-%m-%d"))
        self.end_var = tk.StringVar(value=today.strftime("%Y-%m-%d"))
        self.min_mag_var = tk.StringVar(value="5.5")
        self.max_mag_var = tk.StringVar(value="9.9")
        self.min_depth_var = tk.StringVar(value="0")
        self.max_depth_var = tk.StringVar(value="700")
        self.min_lat_var = tk.StringVar(value="-90")
        self.max_lat_var = tk.StringVar(value="90")
        self.min_lon_var = tk.StringVar(value="-180")
        self.max_lon_var = tk.StringVar(value="180")
        self.limit_var = tk.StringVar(value="100")

        for var in [self.min_lat_var, self.max_lat_var, self.min_lon_var, self.max_lon_var]:
            var.trace_add("write", self._schedule_bounds_update)

        # Three columns avoids clipping fields when the map is visible.
        rows = [
            [
                ("Start (YYYY-MM-DD)", self.start_var),
                ("End (YYYY-MM-DD)", self.end_var),
                ("Limit", self.limit_var),
            ],
            [
                ("Min Mw", self.min_mag_var),
                ("Max Mw", self.max_mag_var),
                ("Min Depth km", self.min_depth_var),
            ],
            [
                ("Max Depth km", self.max_depth_var),
                ("Min Lat", self.min_lat_var),
                ("Max Lat", self.max_lat_var),
            ],
            [
                ("Min Lon", self.min_lon_var),
                ("Max Lon", self.max_lon_var),
            ],
        ]

        for row_idx, row in enumerate(rows):
            for col_idx, (label, var) in enumerate(row):
                ttk.Label(frm, text=label).grid(row=row_idx * 2, column=col_idx, sticky=tk.W, padx=4, pady=2)
                ttk.Entry(frm, textvariable=var, width=16).grid(
                    row=row_idx * 2 + 1,
                    column=col_idx,
                    sticky=tk.W,
                    padx=4,
                    pady=2,
                )

        actions = ttk.Frame(frm)
        actions.grid(row=9, column=0, columnspan=3, sticky=tk.W, padx=4, pady=6)
        ttk.Button(actions, text="Search Events", command=self._search_events).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            actions,
            text="Draw Search Box",
            command=lambda: self.map_panel.set_box_selection_enabled(True),
        ).pack(side=tk.LEFT, padx=4)

    def _build_map(self, parent: ttk.Frame) -> None:
        frm = ttk.LabelFrame(parent, text="Event Map")
        frm.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        self.map_panel = GeoMapPanel(
            frm,
            on_pick_event=self._select_event_by_index,
            on_select_bounds=self._set_bounds_from_map,
        )
        self.map_panel.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_results(self, parent: ttk.Frame) -> None:
        frm = ttk.LabelFrame(parent, text="Search Results")
        frm.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        columns = ("id", "time", "mag", "depth", "lat", "lon", "place")
        self.tree = ttk.Treeview(frm, columns=columns, show="headings", height=8)
        for col, w in [
            ("id", 130),
            ("time", 165),
            ("mag", 60),
            ("depth", 80),
            ("lat", 90),
            ("lon", 90),
            ("place", 420),
        ]:
            self.tree.heading(col, text=col.upper())
            self.tree.column(col, width=w, anchor=tk.W)
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        self.selection_var = tk.StringVar(value="No event selected")
        ttk.Label(frm, textvariable=self.selection_var).pack(anchor=tk.W, padx=4, pady=4)

    def _search_events(self) -> None:
        try:
            query = EventQuery(
                start_time=parse_date(self.start_var.get()),
                # Calendar-date filters are inclusive at the UI boundary.
                end_time=parse_date(self.end_var.get(), end_of_day=True),
                min_magnitude=float(self.min_mag_var.get()),
                max_magnitude=float(self.max_mag_var.get()),
                min_depth_km=float(self.min_depth_var.get()),
                max_depth_km=float(self.max_depth_var.get()),
                min_latitude=float(self.min_lat_var.get()),
                max_latitude=float(self.max_lat_var.get()),
                min_longitude=float(self.min_lon_var.get()),
                max_longitude=float(self.max_lon_var.get()),
                limit=int(self.limit_var.get()),
            )
            if query.start_time > query.end_time:
                raise ValueError("Start date must be on or before end date.")
        except ValueError as exc:
            messagebox.showerror("Invalid filters", f"Check filter values. Date format: {DATE_FMT}.\n{exc}")
            return

        try:
            events = self.catalog.search_events(query)
        except Exception as exc:
            messagebox.showerror("Catalog error", str(exc))
            return

        criteria = {
            **asdict(query),
            "provider": type(self.catalog).__name__,
            "start_time": query.start_time.isoformat(),
            "end_time": query.end_time.isoformat(),
        }
        endpoint = getattr(self.catalog, "BASE_URL", None)
        if endpoint:
            criteria["endpoint"] = endpoint
        self.events = [replace(event, catalog_search=criteria) for event in events]
        self.app_state.set_selected_event(None)
        self.tree.delete(*self.tree.get_children())
        for idx, ev in enumerate(events):
            self.tree.insert(
                "",
                tk.END,
                iid=str(idx),
                values=(
                    ev.event_id,
                    ev.origin_time.isoformat(sep=" ", timespec="seconds"),
                    f"{ev.magnitude:.2f}",
                    f"{ev.depth_km:.1f}",
                    f"{ev.latitude:.3f}",
                    f"{ev.longitude:.3f}",
                    ev.place,
                ),
            )

        self.map_panel.set_events(events)
        self.map_panel.set_focus_event(None)
        self.map_panel.set_station_points([])
        self.map_panel.set_view_bounds(
            query.min_longitude,
            query.max_longitude,
            query.min_latitude,
            query.max_latitude,
        )
        self.selection_var.set("No event selected")

    def _schedule_bounds_update(self, *_: object) -> None:
        if self._bounds_update_id is not None:
            self.after_cancel(self._bounds_update_id)
        self._bounds_update_id = self.after(250, self._update_map_bounds_from_filters)

    def _update_map_bounds_from_filters(self) -> None:
        self._bounds_update_id = None
        try:
            min_lon = float(self.min_lon_var.get())
            max_lon = float(self.max_lon_var.get())
            min_lat = float(self.min_lat_var.get())
            max_lat = float(self.max_lat_var.get())
        except ValueError:
            return
        self.map_panel.set_view_bounds(min_lon, max_lon, min_lat, max_lat)

    def _set_bounds_from_map(
        self,
        min_lon: float,
        max_lon: float,
        min_lat: float,
        max_lat: float,
    ) -> None:
        self.min_lon_var.set(f"{min_lon:.4f}")
        self.max_lon_var.set(f"{max_lon:.4f}")
        self.min_lat_var.set(f"{min_lat:.4f}")
        self.max_lat_var.set(f"{max_lat:.4f}")
        self.map_panel.set_view_bounds(min_lon, max_lon, min_lat, max_lat)

    def _select_event_by_index(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.events):
            return
        self.tree.selection_set(str(idx))
        self.tree.focus(str(idx))
        self.tree.see(str(idx))
        self._set_selected_event(idx)

    def _set_selected_event(self, idx: int) -> None:
        event = self.events[idx]
        self.app_state.set_selected_event(event)
        self.map_panel.set_selected_event(idx)
        self.selection_var.set(
            f"Selected {event.event_id} | M{event.magnitude:.2f} | {event.origin_time.isoformat()} | {event.place}"
        )

    def show_loaded_event(self, event: SeismicEvent) -> None:
        """Display a project event without changing its restored paths."""
        self.events = [event]
        self.tree.delete(*self.tree.get_children())
        self.tree.insert(
            "",
            tk.END,
            iid="0",
            values=(
                event.event_id,
                event.origin_time.isoformat(sep=" ", timespec="seconds"),
                f"{event.magnitude:.2f}",
                f"{event.depth_km:.1f}",
                f"{event.latitude:.3f}",
                f"{event.longitude:.3f}",
                event.place,
            ),
        )
        self.tree.selection_set("0")
        self.tree.focus("0")
        self.map_panel.set_events([event], selected_idx=0)
        self.map_panel.set_focus_event(event)
        self.selection_var.set(
            f"Loaded {event.event_id} | M{event.magnitude:.2f} | "
            f"{event.origin_time.isoformat()} | {event.place}"
        )

    def _on_select(self, _: object) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        self._set_selected_event(idx)
