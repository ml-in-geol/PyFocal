from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable

import requests

from pyfocal.models import SeismicEvent
from pyfocal.paths import default_cache_root

PLATE_BOUNDARY_BASE_URL = "https://raw.githubusercontent.com/fraxen/tectonicplates/master"
PLATE_BOUNDARY_FILES = [
    "PB2002_boundaries.shp",
    "PB2002_boundaries.shx",
    "PB2002_boundaries.dbf",
    "PB2002_boundaries.prj",
]


class GeoMapPanel(ttk.Frame):
    def __init__(
        self,
        master: tk.Misc,
        on_pick_event: Callable[[int], None] | None = None,
        on_select_bounds: Callable[[float, float, float, float], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.on_pick_event = on_pick_event
        self.on_select_bounds = on_select_bounds

        self.events: list[SeismicEvent] = []
        self.selected_event_idx: int | None = None
        self.focus_event: SeismicEvent | None = None
        self.station_points: list[tuple[float, float, str]] = []

        self._scatter_events = None
        self._scatter_stations = None
        self._scatter_focus = None
        self._event_to_display_idx: list[int] = []
        self._detail_artists: list[object] = []
        self._detail_level = "global"
        self._rectangle_selector = None

        self.info_var = tk.StringVar(value="Map view ready")
        self._mpl_ready = False

        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
            from matplotlib.figure import Figure
            from matplotlib.widgets import RectangleSelector
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            from cartopy.io import shapereader
        except Exception as exc:
            ttk.Label(
                self,
                text=(
                    "Could not load the Cartopy map. Check the Python installation used to run PyFocal.\n"
                    f"Reason: {exc}"
                ),
                justify=tk.LEFT,
                wraplength=700,
            ).pack(fill=tk.X, padx=6, pady=6)
            ttk.Label(self, textvariable=self.info_var).pack(anchor=tk.W, padx=6, pady=4)
            return

        self.FigureCanvasTkAgg = FigureCanvasTkAgg
        self.NavigationToolbar2Tk = NavigationToolbar2Tk
        self.ccrs = ccrs
        self.cfeature = cfeature
        self.shapereader = shapereader
        self.RectangleSelector = RectangleSelector

        self.figure = Figure(figsize=(6.2, 3.15), dpi=100)
        self.ax = self.figure.add_subplot(1, 1, 1, projection=self.ccrs.PlateCarree())
        self.ax.set_global()

        self._draw_basemap()
        self._draw_plate_boundaries()

        self.canvas = self.FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.draw()
        toolbar = self.NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=tk.X, padx=2, pady=(2, 0))
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("pick_event", self._on_pick)
        self.canvas.mpl_connect("draw_event", self._on_draw)

        if self.on_select_bounds is not None:
            self._rectangle_selector = self.RectangleSelector(
                self.ax,
                self._on_box_select,
                useblit=True,
                button=[1],
                minspanx=0.05,
                minspany=0.05,
                spancoords="data",
                interactive=True,
                props={
                    "facecolor": "#3182bd",
                    "edgecolor": "#08519c",
                    "alpha": 0.18,
                    "linewidth": 1.2,
                },
            )
            self._rectangle_selector.set_active(False)

        ttk.Label(self, textvariable=self.info_var).pack(anchor=tk.W, padx=6, pady=4)
        self._mpl_ready = True

    def set_events(self, events: list[SeismicEvent], selected_idx: int | None = None) -> None:
        self.events = events
        self.selected_event_idx = selected_idx
        self.info_var.set(f"Map view: {len(events)} events")
        self._render()

    def set_selected_event(self, idx: int | None) -> None:
        self.selected_event_idx = idx
        self._render()

    def set_focus_event(self, event: SeismicEvent | None) -> None:
        self.focus_event = event
        self._render()

    def set_station_points(self, stations: list[tuple[float, float, str]]) -> None:
        self.station_points = stations
        self.info_var.set(f"Map view: {len(stations)} stations")
        self._render()

    def set_view_bounds(self, min_lon: float, max_lon: float, min_lat: float, max_lat: float) -> None:
        if not self._mpl_ready:
            return
        if min_lon >= max_lon or min_lat >= max_lat:
            return
        self.ax.set_extent([min_lon, max_lon, min_lat, max_lat], crs=self.ccrs.PlateCarree())
        self.canvas.draw_idle()

    def set_box_selection_enabled(self, enabled: bool) -> None:
        if self._rectangle_selector is None:
            return
        self._rectangle_selector.set_active(enabled)
        self.info_var.set(
            "Drag on the map to set catalog bounds."
            if enabled
            else "Map box selection off."
        )

    def set_view_to_points(self, points: list[tuple[float, float]]) -> None:
        if not points:
            return
        lats = [p[0] for p in points]
        lons = [p[1] for p in points]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        lat_pad = max(1.0, (max_lat - min_lat) * 0.2)
        lon_pad = max(1.0, (max_lon - min_lon) * 0.2)
        self.set_view_bounds(
            max(-180.0, min_lon - lon_pad),
            min(180.0, max_lon + lon_pad),
            max(-90.0, min_lat - lat_pad),
            min(90.0, max_lat + lat_pad),
        )

    def _add_map_feature(self, feature, scale, **style):
        # Cartopy normally fetches geometry during canvas.draw(), outside the
        # layer's error handler. Resolve it here so offline maps still render.
        fixed = feature.with_scale(scale)
        try:
            fixed.geometries()
        except Exception as exc:
            self.info_var.set(f"Map layer {fixed.name} ({scale}) unavailable: {exc}")
            return None
        return self.ax.add_feature(fixed, **style)

    def _draw_basemap(self) -> None:
        self._add_map_feature(self.cfeature.LAND, "110m", facecolor="#f2f5f7", zorder=0)
        self._add_map_feature(self.cfeature.OCEAN, "110m", facecolor="#e8f1f7", zorder=0)
        self._add_map_feature(self.cfeature.COASTLINE, "110m", linewidth=0.8, edgecolor="#455a64", zorder=1)
        self.ax.gridlines(draw_labels=False, linewidth=0.4, color="#b8c4cc", alpha=0.8, linestyle="--", zorder=0)

    def _on_draw(self, _: object) -> None:
        if not self._mpl_ready:
            return
        self._update_adaptive_detail()

    def _update_adaptive_detail(self) -> None:
        try:
            min_lon, max_lon, min_lat, max_lat = self.ax.get_extent(
                crs=self.ccrs.PlateCarree()
            )
        except Exception:
            return
        span = max(abs(max_lon - min_lon), abs(max_lat - min_lat))
        if span <= 15.0:
            level = "local"
            resolution = "10m"
        elif span <= 60.0:
            level = "regional"
            resolution = "50m"
        else:
            level = "global"
            resolution = "110m"
        if level == self._detail_level:
            return

        for artist in self._detail_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._detail_artists = []
        self._detail_level = level
        if level == "global":
            self.canvas.draw_idle()
            return

        layers = [
            (self.cfeature.COASTLINE, dict(linewidth=0.65, edgecolor="#37474f", zorder=1.4)),
            (self.cfeature.BORDERS, dict(linewidth=0.55, edgecolor="#64727b", zorder=1.5)),
            (self.cfeature.STATES, dict(linewidth=0.45 if level == "regional" else 0.6,
                                        edgecolor="#87949c", linestyle=":", zorder=1.6)),
        ]
        if level == "local":
            layers.append((self.cfeature.LAKES, dict(facecolor="#e8f1f7", edgecolor="#78909c",
                                                     linewidth=0.45, zorder=1.3)))
        for feature, style in layers:
            artist = self._add_map_feature(feature, resolution, **style)
            if artist is not None:
                self._detail_artists.append(artist)
        self.canvas.draw_idle()

    def _on_box_select(self, click: object, release: object) -> None:
        if self.on_select_bounds is None:
            return
        x0 = getattr(click, "xdata", None)
        y0 = getattr(click, "ydata", None)
        x1 = getattr(release, "xdata", None)
        y1 = getattr(release, "ydata", None)
        if None in {x0, y0, x1, y1}:
            return
        min_lon, max_lon = sorted((float(x0), float(x1)))
        min_lat, max_lat = sorted((float(y0), float(y1)))
        min_lon = max(-180.0, min_lon)
        max_lon = min(180.0, max_lon)
        min_lat = max(-90.0, min_lat)
        max_lat = min(90.0, max_lat)
        if min_lon >= max_lon or min_lat >= max_lat:
            return
        self.on_select_bounds(min_lon, max_lon, min_lat, max_lat)
        if self._rectangle_selector is not None:
            self._rectangle_selector.set_active(False)
        self.info_var.set(
            f"Search box: lon {min_lon:.2f} to {max_lon:.2f}, "
            f"lat {min_lat:.2f} to {max_lat:.2f}"
        )

    def _plate_boundary_cache_dir(self) -> Path:
        # Never depend on the process working directory: launching the GUI
        # from a package subdirectory previously created run trees in src/.
        return default_cache_root() / "tectonicplates"

    def _ensure_plate_boundary_shapefile(self) -> Path | None:
        cache_dir = self._plate_boundary_cache_dir()
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.info_var.set(f"Plate-boundary cache unavailable: {exc}")
            return None

        missing = [name for name in PLATE_BOUNDARY_FILES if not (cache_dir / name).exists()]
        for name in missing:
            url = f"{PLATE_BOUNDARY_BASE_URL}/{name}"
            try:
                resp = requests.get(url, timeout=20)
                resp.raise_for_status()
                (cache_dir / name).write_bytes(resp.content)
            except Exception as exc:
                self.info_var.set(f"Plate-boundary shapefile unavailable ({name}): {exc}")
                return None

        shp = cache_dir / "PB2002_boundaries.shp"
        return shp if shp.exists() else None

    def _draw_plate_boundaries(self) -> None:
        shp_path = self._ensure_plate_boundary_shapefile()
        if shp_path is None:
            return

        try:
            reader = self.shapereader.Reader(str(shp_path))
            geoms = list(reader.geometries())
        except Exception as exc:
            self.info_var.set(f"Failed reading plate boundaries: {exc}")
            return

        self.ax.add_geometries(
            geoms,
            self.ccrs.PlateCarree(),
            facecolor="none",
            edgecolor="#c25100",
            linewidth=0.7,
            alpha=0.9,
            zorder=2,
        )

    def _render(self) -> None:
        if not self._mpl_ready:
            return

        if self._scatter_events is not None:
            self._scatter_events.remove()
            self._scatter_events = None
        if self._scatter_stations is not None:
            self._scatter_stations.remove()
            self._scatter_stations = None
        if self._scatter_focus is not None:
            self._scatter_focus.remove()
            self._scatter_focus = None

        if self.station_points:
            station_lats = [s[0] for s in self.station_points]
            station_lons = [s[1] for s in self.station_points]
            self._scatter_stations = self.ax.scatter(
                station_lons,
                station_lats,
                s=25,
                c="#3182bd",
                marker="^",
                edgecolors="#08519c",
                linewidths=0.5,
                transform=self.ccrs.PlateCarree(),
                zorder=4,
            )

        if self.events:
            lons = [ev.longitude for ev in self.events]
            lats = [ev.latitude for ev in self.events]
            sizes: list[float] = []
            facecolors: list[str] = []
            edgecolors: list[str] = []
            self._event_to_display_idx = []
            for idx, ev in enumerate(self.events):
                mag_size = max(25.0, min(170.0, ev.magnitude * 18.0))
                if idx == self.selected_event_idx:
                    sizes.append(mag_size * 1.35)
                    facecolors.append("#e6550d")
                    edgecolors.append("#7f2704")
                else:
                    sizes.append(mag_size)
                    facecolors.append("#3182bd")
                    edgecolors.append("#08519c")
                self._event_to_display_idx.append(idx)

            self._scatter_events = self.ax.scatter(
                lons,
                lats,
                s=sizes,
                c=facecolors,
                edgecolors=edgecolors,
                linewidths=0.8,
                transform=self.ccrs.PlateCarree(),
                zorder=5,
                picker=self.on_pick_event is not None,
            )

        if self.focus_event is not None:
            self._scatter_focus = self.ax.scatter(
                [self.focus_event.longitude],
                [self.focus_event.latitude],
                s=220,
                c="#ffff33",
                marker="*",
                edgecolors="#333333",
                linewidths=0.8,
                transform=self.ccrs.PlateCarree(),
                zorder=6,
            )

        self.canvas.draw_idle()

    def _on_pick(self, event: object) -> None:
        if self.on_pick_event is None or self._scatter_events is None:
            return
        artist = getattr(event, "artist", None)
        if artist is not self._scatter_events:
            return

        indices = getattr(event, "ind", None)
        if not indices:
            return
        display_idx = int(indices[0])
        if display_idx < 0 or display_idx >= len(self._event_to_display_idx):
            return

        self.on_pick_event(self._event_to_display_idx[display_idx])
