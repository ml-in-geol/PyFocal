from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

import numpy as np

from pyfocal.services.appraisal import WaveformFitDataset
from pyfocal.services.inversion import InversionEngine


TENSOR_COMPONENTS = ("m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp")
ANGLE_COMPONENTS = ("strike_deg", "dip_deg", "rake_deg")


def focal_mechanism_radiation(solution: dict[str, Any], east, north):
    """Signed P radiation on a unit-radius, lower-hemisphere equal-area plot."""
    if all(name in solution for name in TENSOR_COMPONENTS):
        rr, tt, pp, rt, rp, tp = (float(solution[name]) for name in TENSOR_COMPONENTS)
    else:
        tt, pp, rr, tp, rt, rp = InversionEngine()._double_couple_coefficients(
            *(float(solution[name]) for name in ANGLE_COMPONENTS)
        )
    tensor = np.array([[rr, rt, rp], [rt, tt, tp], [rp, tp, pp]])
    scale = np.max(np.abs(tensor))
    if not np.isfinite(scale) or scale == 0.0:
        raise ValueError("The mechanism has no finite, nonzero moment tensor.")
    radius_squared = east**2 + north**2
    horizontal_scale = np.sqrt(np.maximum(0.0, 2.0 - radius_squared))
    # Spherical components use up, south, east. At the center the ray is down.
    ray = np.array([radius_squared - 1.0, -north * horizontal_scale, east * horizontal_scale])
    return np.einsum("ij,i...,j...->...", tensor / scale, ray, ray)


def draw_focal_mechanism(axis, solution: dict[str, Any]) -> None:
    from matplotlib.patches import Circle

    grid = np.linspace(-1.05, 1.05, 241)
    east, north = np.meshgrid(grid, grid)
    radiation = focal_mechanism_radiation(solution, east, north)
    limit = float(np.max(np.abs(radiation))) + 1.0
    colors = axis.contourf(
        east, north, radiation, levels=(-limit, 0.0, limit),
        colors=("#ffffff", "#3b78a0"), zorder=1,
    )
    outline = Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#151515", linewidth=0.8, zorder=2)
    axis.add_patch(outline)
    colors.set_clip_path(outline)
    axis.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal")
    axis.set_axis_off()


class RecordSectionFigure(tk.Toplevel):
    """Independent canvas for waveform sections and station geometry."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        self.title("PyFocal Record Sections")
        self.geometry("1280x820")
        self.minsize(760, 480)
        self.status = tk.StringVar(
            value="Click a station to highlight its traces. Drag a synthetic when pan and zoom are off."
        )
        controls = ttk.Frame(self, padding=(8, 4))
        controls.pack(fill=tk.X)
        ttk.Label(controls, text="Windows").pack(side=tk.LEFT)
        self.phase = tk.StringVar(value="All windows")
        self.phase_selector = ttk.Combobox(controls, textvariable=self.phase, width=16, state="readonly")
        self.phase_selector.pack(side=tk.LEFT, padx=6)
        self.save_button = ttk.Button(controls, text="Save Shifts")
        self.save_button.pack(side=tk.LEFT, padx=6)

        self.figure = Figure(figsize=(12.8, 7.8), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        ttk.Label(self, textvariable=self.status, padding=(8, 4)).pack(fill=tk.X)
        self.artists = {}
        self.axis_records = {}
        self.station_artists = {}

    def make_axes(self, phases: list[str], dataset: WaveformFitDataset):
        self.figure.clear()
        self.artists.clear()
        self.axis_records.clear()
        self.station_artists.clear()
        columns = min(len(phases), 3 if len(phases) > 4 else 2)
        rows = (len(phases) + columns - 1) // columns
        grid = self.figure.add_gridspec(rows, columns + 1, width_ratios=[1] * columns + [1.25])
        sections = {
            phase: self.figure.add_subplot(grid[index // columns, index % columns])
            for index, phase in enumerate(phases)
        }
        self.station_artists.update(draw_station_map(self.figure, grid[:, -1], dataset, phases))
        self.toolbar.update()
        return sections


def draw_station_map(figure, slot, dataset: WaveformFitDataset, phases: list[str]) -> dict:
    station_artists = {}
    event = dataset.request.event if dataset.request is not None else None
    if event is None:
        axis = figure.add_subplot(slot)
        axis.set_title("Station map")
        axis.text(0.5, 0.5, "Source coordinates unavailable", ha="center")
        axis.set_axis_off()
        return station_artists

    try:
        import cartopy.crs as ccrs
    except ImportError:
        axis = figure.add_subplot(slot)
        axis.grid(alpha=0.3)
        axis.set_xlabel("Longitude relative to source (°)")
        axis.set_ylabel("Latitude (°)")
    else:
        axis = figure.add_subplot(slot, projection=ccrs.PlateCarree(central_longitude=event.longitude))
        _draw_cached_boundaries(axis, ccrs.PlateCarree())
        labels = axis.gridlines(
            draw_labels=True, linewidth=0.4, color="#a0a8af", linestyle="--",
        )
        labels.top_labels = labels.right_labels = False
        labels.xlabel_style = labels.ylabel_style = {"size": 8}

    used = {station for station, phase in dataset.used_windows if phase in phases}
    locations = {
        key: ((lon - event.longitude + 180.0) % 360.0 - 180.0, lat)
        for key, (lat, lon) in dataset.station_locations.items()
    }
    for is_used, label, color in (
        (False, "Not used", "#8a929b"), (True, "Used", "#1b668d"),
    ):
        names = [key for key in sorted(locations) if (key in used) == is_used]
        points = [locations[key] for key in names]
        x, y = zip(*points) if points else ([], [])
        marker = axis.scatter(
            x, y, marker="^", s=32 if is_used else 25,
            c=color, edgecolors="white", linewidths=0.55, zorder=5 + is_used,
            label=f"{label} ({len(names)})", picker=6,
        )
        station_artists[marker] = names

    axis.scatter(
        [0], [event.latitude], marker="*", s=115, c="#a63225",
        edgecolors="white", linewidths=0.7, zorder=8, label="Source",
    )
    axis.legend(loc="lower left", fontsize=8, framealpha=0.93)
    axis.set_title("Stations for plotted windows", fontsize=11)
    x, y = zip(*locations.values()) if locations else ((), ())
    width = max(x + (0,)) - min(x + (0,))
    height = max(y + (event.latitude,)) - min(y + (event.latitude,))
    axis.set_xlim(max(-180, min(x + (0,)) - max(0.6, width * 0.14)),
                  min(180, max(x + (0,)) + max(0.6, width * 0.14)))
    axis.set_ylim(max(-90, min(y + (event.latitude,)) - max(0.6, height * 0.16)),
                  min(90, max(y + (event.latitude,)) + max(0.6, height * 0.16)))
    if dataset.solution:
        mechanism = axis.inset_axes([0.76, 0.75, 0.22, 0.22])
        try:
            draw_focal_mechanism(mechanism, dataset.solution)
        except (KeyError, ValueError):
            mechanism.remove()
        else:
            mechanism.set_title("Saved mechanism", fontsize=7, pad=2)
    return station_artists


def _draw_cached_boundaries(axis, crs) -> None:
    from cartopy import config
    from cartopy.io import shapereader

    for category, feature, scale in (
        ("physical", "coastline", "110m"),
        ("cultural", "admin_1_states_provinces_lines", "50m"),
        ("cultural", "admin_0_boundary_lines_land", "110m"),
    ):
        relative = f"shapefiles/natural_earth/{category}/ne_{scale}_{feature}.shp"
        for key in ("pre_existing_data_dir", "data_dir"):
            path = config[key] / relative
            if path.is_file():
                try:
                    shapes = list(shapereader.Reader(path).geometries())
                except (OSError, ValueError):
                    continue
                axis.add_geometries(shapes, crs, facecolor="none",
                                    edgecolor="#9da7ae", linewidth=0.55, zorder=1)
                break
