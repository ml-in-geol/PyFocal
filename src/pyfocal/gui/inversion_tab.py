from __future__ import annotations

import json
import math
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Callable
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from pyfocal.gui.results_report import RecordSectionFigure, draw_focal_mechanism
from pyfocal.gui.state import AppState
from pyfocal.models import InversionRequest, InversionResult, SeismicEvent
from pyfocal.services.inversion import DEFAULT_PHASE_RAYLEIGH_REFERENCE_VELOCITY, GridSearchProgress
from pyfocal.services.path_models import PathModelError
from pyfocal.services.tomography_models import discover_eus_dgr_model
from pyfocal.services import (
    InversionEngine,
    PPickStore,
    WaveformAppraiser,
    WaveformFitDataset,
    WaveformFitRecord,
    load_appraisal_shifts,
    save_appraisal_shifts,
    shift_synthetic_fixed_support,
    suggest_p_pick_sta_lta,
    waveform_correlation,
    waveform_variance_reduction,
)
from pyfocal.utils import (
    convert_stream_units,
    normalize_waveform_unit,
    read_event_metadata,
    read_waveform_unit_from_event_root,
)


def _station_key(tr) -> str:
    loc = tr.stats.location if tr.stats.location else "--"
    return f"{tr.stats.network}.{tr.stats.station}.{loc}"


def _trace_distance_deg(tr) -> float:
    if hasattr(tr.stats, "sac"):
        sac = tr.stats.sac
        if getattr(sac, "gcarc", None) is not None:
            return float(sac.gcarc)
        if getattr(sac, "dist", None) is not None:
            return float(sac.dist) / 111.19
    return 0.0


def _station_components(traces) -> dict[str, object]:
    comps: dict[str, object] = {}
    for tr in traces:
        ch = str(tr.stats.channel)
        if not ch:
            continue
        end = ch[-1]
        if end in {"Z", "R", "T", "N", "E", "1", "2"} and end not in comps:
            comps[end] = tr

    out: dict[str, object] = {}
    out["Z"] = comps.get("Z")
    out["R"] = comps.get("R") or comps.get("N") or comps.get("1")
    out["T"] = comps.get("T") or comps.get("E") or comps.get("2")
    return out


class InversionTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app_state: AppState, inverter: InversionEngine) -> None:
        super().__init__(master)
        self.app_state = app_state
        self.inverter = inverter
        self.setup_tab = InversionSetupSubtab(self, app_state, inverter)
        self.setup_tab.pack(fill=tk.BOTH, expand=True)


class DataSelectionTab(ttk.Frame):
    def __init__(
        self,
        master: tk.Misc,
        app_state: AppState,
        setup_tab: InversionSetupSubtab,
    ) -> None:
        super().__init__(master)
        self.app_state = app_state
        self.setup_tab = setup_tab
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.waveform_tab = WaveformSelectionSubtab(self.notebook, app_state, self.setup_tab)
        self.record_section_tab = RecordSectionSubtab(self.notebook, self.waveform_tab)

        self.notebook.add(self.waveform_tab, text="Waveforms")
        self.notebook.add(self.record_section_tab, text="Record Section")

        self.notebook.bind("<<NotebookTabChanged>>", self._on_notebook_changed)

    def activate(self) -> None:
        self.waveform_tab.activate()

    def load_project(self) -> None:
        self.waveform_tab.load_project()

    def _on_notebook_changed(self, _: object) -> None:
        current = self.notebook.select()
        if current == str(self.record_section_tab):
            self.record_section_tab.draw_record_sections()


class InversionSetupSubtab(ttk.Frame):
    def __init__(self, master: tk.Misc, app_state: AppState, inverter: InversionEngine) -> None:
        super().__init__(master)
        self.app_state = app_state
        self.inverter = inverter
        self._loaded_extra_options: dict[str, str] = {}
        self.on_inversion_complete: Callable[[], None] | None = None
        self._inversion_queue: Queue[GridSearchProgress | InversionResult | Exception] | None = None
        self._build_form()
        self._form_defaults = [
            (variable, variable.get())
            for name, variable in vars(self).items()
            if isinstance(variable, tk.Variable) and name != "status_var"
        ]

    def _build_form(self) -> None:
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        canvas = tk.Canvas(self, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(self, orient=tk.VERTICAL, command=canvas.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(self, orient=tk.HORIZONTAL, command=canvas.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        canvas.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )

        frm = ttk.LabelFrame(canvas, text="Focal Mechanism Inversion")
        form_window = canvas.create_window((8, 8), window=frm, anchor="nw")

        def update_scroll_region(_: object) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def fit_form_to_canvas(event: tk.Event) -> None:
            canvas.itemconfigure(
                form_window,
                width=max(event.width - 16, frm.winfo_reqwidth()),
            )

        frm.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", fit_form_to_canvas)
        self._setup_canvas = canvas

        self.method_var = tk.StringVar(value="grid_search")
        self.velocity_model_var = tk.StringVar(value="ak135")
        self.forward_solver_var = tk.StringVar(value="instaseis")
        self.instaseis_db_path_var = tk.StringVar(
            value=(
                str(self.app_state.paths.instaseis_database)
                if self.app_state.paths.instaseis_database
                else ""
            )
        )
        self.pyfk_model_path_var = tk.StringVar(
            value=(
                str(self.app_state.paths.pyfk_model)
                if self.app_state.paths.pyfk_model
                else ""
            )
        )
        self.pyfk_model_mode_var = tk.StringVar(value="fixed")
        try:
            eus_dgr_path = str(discover_eus_dgr_model())
        except PathModelError:
            eus_dgr_path = ""
        self.eus_dgr_data_path_var = tk.StringVar(value=eus_dgr_path)
        self.crust1_data_path_var = tk.StringVar(
            value=(
                str(self.app_state.paths.crust1_directory)
                if self.app_state.paths.crust1_directory
                else ""
            )
        )
        self.pyfk_path_cache_var = tk.StringVar(
            value=str(self.app_state.paths.path_model_cache)
        )
        self.pyfk_path_sample_step_var = tk.StringVar(value="50")
        self.pyfk_path_mantle_splice_var = tk.StringVar(value="60")
        self.pyfk_dt_var = tk.StringVar(value="0.5")
        self.pyfk_npt_var = tk.StringVar(value="2048")
        self.pyfk_samples_before_var = tk.StringVar(value="100")
        self.pyfk_nd_max_depth_var = tk.StringVar(value="800")
        self.pyfk_flattening_var = tk.BooleanVar(value=True)
        self.waveform_units_var = tk.StringVar(value=normalize_waveform_unit(self.app_state.waveform_units))
        self.phase_tt_var = tk.StringVar(value="taup")
        self.use_p_var = tk.BooleanVar(value=True)
        self.use_s_var = tk.BooleanVar(value=True)
        self.use_rayleigh_var = tk.BooleanVar(value=True)
        self.use_love_var = tk.BooleanVar(value=True)
        self.p_window_var = tk.StringVar(value="30")
        self.s_window_var = tk.StringVar(value="30")
        self.rayleigh_window_var = tk.StringVar(value="120")
        self.phase_rayleigh_velocity_var = tk.StringVar(value=f"{DEFAULT_PHASE_RAYLEIGH_REFERENCE_VELOCITY:g}")
        self.love_window_var = tk.StringVar(value="120")
        self.p_period_var = tk.StringVar(value="10-30")
        self.s_period_var = tk.StringVar(value="10-30")
        self.rayleigh_period_var = tk.StringVar(value="20-60")
        self.love_period_var = tk.StringVar(value="20-60")
        self.grid_strike_step_var = tk.StringVar(value="30")
        self.grid_dip_step_var = tk.StringVar(value="15")
        self.grid_rake_step_var = tk.StringVar(value="30")
        self.grid_top_n_var = tk.StringVar(value="10")
        self.grid_misfit_mode_var = tk.StringVar(value="waveform")
        self.spectral_weight_var = tk.StringVar(value="0.5")
        self.spectral_taper_var = tk.StringVar(value="0.05")
        self.spectral_frequency_weighting_var = tk.StringVar(value="log")
        self.surface_alignment_var = tk.StringVar(value="waveform_xcorr")
        self.surface_max_shift_var = tk.StringVar(value="20")
        self.surface_seed_max_shift_var = tk.StringVar(value="50")
        self.surface_residual_max_shift_var = tk.StringVar(value="5")
        self.minimum_inversion_distance_var = tk.StringVar(value="0")
        self.maximum_inversion_distance_var = tk.StringVar(value="10")
        self.windowing_mode_var = tk.StringVar(value="phase_windows")
        self.regional_period_var = tk.StringVar(value="14.3-33.3")
        self.regional_rayleigh_velocity_var = tk.StringVar(value="3.3")
        self.regional_love_velocity_var = tk.StringVar(value="3.6")
        self.regional_pre_window_var = tk.StringVar(value="40")
        self.regional_post_window_var = tk.StringVar(value="50")
        self.regional_processing_style_var = tk.StringVar(value="pyfocal")
        self.regional_include_p_var = tk.BooleanVar(value=False)
        self.p_alignment_var = tk.StringVar(value="phase_pick_anchored")
        self.p_max_shift_var = tk.StringVar(value="30")
        self.trace_weight_mode_var = tk.StringVar(value="station_balanced")
        self.trace_distance_reference_var = tk.StringVar(value="100")
        self.minimum_coverage_var = tk.StringVar(value="0.9")
        self.minimum_snr_var = tk.StringVar(value="0")
        self.noise_window_var = tk.StringVar(value="60")
        self.grid_depth_search_var = tk.BooleanVar(value=False)
        self.grid_depth_min_var = tk.StringVar(value="3")
        self.grid_depth_max_var = tk.StringVar(value="30")
        self.grid_depth_step_var = tk.StringVar(value="3")

        ttk.Label(frm, text="Method").grid(row=0, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Combobox(
            frm,
            textvariable=self.method_var,
            values=list(self.inverter.SUPPORTED_METHODS.keys()),
            width=36,
            state="readonly",
        ).grid(row=0, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="TauP model").grid(row=1, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.velocity_model_var, width=40).grid(
            row=1,
            column=1,
            sticky=tk.W,
            padx=6,
            pady=4,
        )

        forward_frame = ttk.LabelFrame(frm, text="Forward Solver")
        forward_frame.grid(
            row=2,
            column=0,
            columnspan=3,
            sticky="ew",
            padx=6,
            pady=4,
        )
        ttk.Label(forward_frame, text="Backend").grid(
            row=0, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Combobox(
            forward_frame,
            textvariable=self.forward_solver_var,
            values=["instaseis", "pyfk"],
            width=14,
            state="readonly",
        ).grid(row=0, column=1, sticky=tk.W, padx=4, pady=4)
        ttk.Label(forward_frame, text="Instaseis DB").grid(
            row=0, column=2, sticky=tk.W, padx=(16, 4), pady=4
        )
        ttk.Entry(
            forward_frame,
            textvariable=self.instaseis_db_path_var,
            width=45,
        ).grid(row=0, column=3, sticky=tk.W, padx=4, pady=4)
        ttk.Button(
            forward_frame,
            text="Browse",
            command=self._choose_instaseis_db,
        ).grid(row=0, column=4, padx=4, pady=4)

        ttk.Label(forward_frame, text="PyFK model").grid(
            row=1, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Entry(
            forward_frame,
            textvariable=self.pyfk_model_path_var,
            width=45,
        ).grid(row=1, column=1, columnspan=3, sticky=tk.W, padx=4, pady=4)
        ttk.Button(
            forward_frame,
            text="Browse",
            command=self._choose_pyfk_model,
        ).grid(row=1, column=4, padx=4, pady=4)

        ttk.Label(forward_frame, text="PyFK model mode").grid(
            row=2, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Combobox(
            forward_frame,
            textvariable=self.pyfk_model_mode_var,
            values=["fixed", "crust1_path_average", "eus_dgr_2022_path_average"],
            width=29,
            state="readonly",
        ).grid(row=2, column=1, sticky=tk.W, padx=4, pady=4)
        ttk.Label(forward_frame, text="CRUST1.0 data").grid(
            row=2, column=2, sticky=tk.W, padx=(16, 4), pady=4
        )
        ttk.Entry(
            forward_frame,
            textvariable=self.crust1_data_path_var,
            width=45,
        ).grid(row=2, column=3, sticky=tk.W, padx=4, pady=4)
        ttk.Button(
            forward_frame,
            text="Browse",
            command=self._choose_crust1_data,
        ).grid(row=2, column=4, padx=4, pady=4)

        ttk.Label(forward_frame, text="Path-model cache").grid(
            row=3, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Entry(
            forward_frame,
            textvariable=self.pyfk_path_cache_var,
            width=45,
        ).grid(row=3, column=1, columnspan=3, sticky=tk.W, padx=4, pady=4)
        ttk.Button(
            forward_frame,
            text="Browse",
            command=self._choose_path_cache,
        ).grid(row=3, column=4, padx=4, pady=4)

        ttk.Label(forward_frame, text="PyFK dt (s)").grid(
            row=4, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Entry(forward_frame, textvariable=self.pyfk_dt_var, width=8).grid(
            row=4, column=1, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(forward_frame, text="npt").grid(
            row=4, column=2, sticky=tk.E, padx=(16, 4), pady=4
        )
        ttk.Entry(forward_frame, textvariable=self.pyfk_npt_var, width=9).grid(
            row=4, column=3, sticky=tk.W, padx=4, pady=4
        )
        pyfk_options = ttk.Frame(forward_frame)
        pyfk_options.grid(row=5, column=0, columnspan=5, sticky=tk.W, padx=6, pady=(0, 4))
        ttk.Label(pyfk_options, text="Path sample (km)").pack(side=tk.LEFT)
        ttk.Entry(
            pyfk_options,
            textvariable=self.pyfk_path_sample_step_var,
            width=7,
        ).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(pyfk_options, text="Mantle splice (km)").pack(side=tk.LEFT)
        ttk.Entry(
            pyfk_options,
            textvariable=self.pyfk_path_mantle_splice_var,
            width=7,
        ).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(pyfk_options, text="Samples before arrival").pack(side=tk.LEFT)
        ttk.Entry(
            pyfk_options,
            textvariable=self.pyfk_samples_before_var,
            width=7,
        ).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(pyfk_options, text="ND half-space (km)").pack(side=tk.LEFT)
        ttk.Entry(
            pyfk_options,
            textvariable=self.pyfk_nd_max_depth_var,
            width=7,
        ).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Checkbutton(
            pyfk_options,
            text="Earth flattening",
            variable=self.pyfk_flattening_var,
        ).pack(side=tk.LEFT)

        ttk.Label(forward_frame, text="EUS-DGR-2022 NetCDF").grid(
            row=6, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Entry(forward_frame, textvariable=self.eus_dgr_data_path_var, width=65).grid(
            row=6, column=1, columnspan=3, sticky=tk.W, padx=4, pady=4
        )
        ttk.Button(forward_frame, text="Browse", command=self._choose_eus_dgr_data).grid(
            row=6, column=4, padx=4, pady=4
        )

        ttk.Label(frm, text="Waveform units").grid(row=3, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Combobox(
            frm,
            textvariable=self.waveform_units_var,
            values=["DISP", "VEL", "ACC"],
            width=12,
            state="readonly",
        ).grid(row=3, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="Phase Travel Times").grid(row=4, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Combobox(
            frm,
            textvariable=self.phase_tt_var,
            values=["taup"],
            width=36,
            state="readonly",
        ).grid(row=4, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="Phases").grid(row=5, column=0, sticky=tk.NW, padx=6, pady=4)
        phase_box = ttk.Frame(frm)
        phase_box.grid(row=5, column=1, sticky=tk.W, padx=6, pady=4)
        ttk.Checkbutton(phase_box, text="P", variable=self.use_p_var).grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Checkbutton(phase_box, text="S", variable=self.use_s_var).grid(row=0, column=1, sticky=tk.W, padx=(0, 10))
        ttk.Checkbutton(phase_box, text="Rayleigh", variable=self.use_rayleigh_var).grid(
            row=0, column=2, sticky=tk.W, padx=(0, 10)
        )
        ttk.Checkbutton(phase_box, text="Love", variable=self.use_love_var).grid(row=0, column=3, sticky=tk.W)

        ttk.Label(frm, text="P window duration (s)").grid(row=6, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.p_window_var, width=12).grid(row=6, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="S window duration (s)").grid(row=7, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.s_window_var, width=12).grid(row=7, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="Rayleigh window duration (s)").grid(row=8, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.rayleigh_window_var, width=12).grid(
            row=8, column=1, sticky=tk.W, padx=6, pady=4
        )

        ttk.Label(frm, text="Love window duration (s)").grid(row=9, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.love_window_var, width=12).grid(row=9, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="P wave period range (s)").grid(row=10, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.p_period_var, width=20).grid(row=10, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="S wave period range (s)").grid(row=11, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.s_period_var, width=20).grid(row=11, column=1, sticky=tk.W, padx=6, pady=4)

        ttk.Label(frm, text="Rayleigh period range (s)").grid(row=12, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.rayleigh_period_var, width=20).grid(row=12, column=1, sticky=tk.W, padx=6, pady=4)
        rayleigh_timing = ttk.Frame(frm)
        rayleigh_timing.grid(row=12, column=2, sticky=tk.W, padx=6, pady=4)
        ttk.Label(rayleigh_timing, text="Rayleigh window reference (km/s)").pack(side=tk.LEFT)
        ttk.Entry(rayleigh_timing, textvariable=self.phase_rayleigh_velocity_var, width=7).pack(side=tk.LEFT, padx=6)

        ttk.Label(frm, text="Love period range (s)").grid(row=13, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(frm, textvariable=self.love_period_var, width=20).grid(row=13, column=1, sticky=tk.W, padx=6, pady=4)

        regional_frame = ttk.LabelFrame(frm, text="Regional Full-Waveform (Mwr-style)")
        regional_frame.grid(row=14, column=0, columnspan=3, sticky="ew", padx=6, pady=(8, 4))
        ttk.Label(regional_frame, text="Window mode").grid(row=0, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Combobox(
            regional_frame,
            textvariable=self.windowing_mode_var,
            values=["phase_windows", "regional_full_waveform"],
            width=22,
            state="readonly",
        ).grid(row=0, column=1, sticky=tk.W, padx=4, pady=4)
        ttk.Label(regional_frame, text="Period range (s)").grid(
            row=0, column=2, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(regional_frame, textvariable=self.regional_period_var, width=12).grid(
            row=0, column=3, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(regional_frame, text="Rayleigh vref (km/s)").grid(
            row=0, column=4, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(
            regional_frame,
            textvariable=self.regional_rayleigh_velocity_var,
            width=8,
        ).grid(
            row=0, column=5, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(regional_frame, text="Love vref (km/s)").grid(
            row=0, column=6, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(
            regional_frame,
            textvariable=self.regional_love_velocity_var,
            width=8,
        ).grid(
            row=0, column=7, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(regional_frame, text="Pre / post (s)").grid(
            row=0, column=8, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(regional_frame, textvariable=self.regional_pre_window_var, width=7).grid(
            row=0, column=9, sticky=tk.W, padx=(4, 1), pady=4
        )
        ttk.Entry(regional_frame, textvariable=self.regional_post_window_var, width=7).grid(
            row=0, column=10, sticky=tk.W, padx=(1, 4), pady=4
        )
        ttk.Label(regional_frame, text="Trace weighting").grid(row=1, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Combobox(
            regional_frame,
            textvariable=self.trace_weight_mode_var,
            values=["station_balanced", "component_balanced", "noise", "distance", "none"],
            width=22,
            state="readonly",
        ).grid(row=1, column=1, sticky=tk.W, padx=4, pady=4)
        ttk.Label(regional_frame, text="Min coverage").grid(
            row=1, column=2, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(regional_frame, textvariable=self.minimum_coverage_var, width=8).grid(
            row=1, column=3, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(regional_frame, text="Min SNR").grid(
            row=1, column=4, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(regional_frame, textvariable=self.minimum_snr_var, width=8).grid(
            row=1, column=5, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(regional_frame, text="Noise window (s)").grid(
            row=1, column=6, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(regional_frame, textvariable=self.noise_window_var, width=8).grid(
            row=1, column=7, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(regional_frame, text="Processing").grid(
            row=2, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Combobox(
            regional_frame,
            textvariable=self.regional_processing_style_var,
            values=["pyfocal", "slu_cps"],
            width=22,
            state="readonly",
        ).grid(row=2, column=1, sticky=tk.W, padx=4, pady=4)
        ttk.Label(regional_frame, text="Distance weight reference (km)").grid(
            row=2, column=2, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(
            regional_frame,
            textvariable=self.trace_distance_reference_var,
            width=8,
        ).grid(row=2, column=3, sticky=tk.W, padx=4, pady=4)
        ttk.Checkbutton(
            regional_frame,
            text="Include Pz/Pr windows",
            variable=self.regional_include_p_var,
        ).grid(row=2, column=4, columnspan=3, sticky=tk.W, padx=(14, 4), pady=4)
        ttk.Label(regional_frame, text="P alignment").grid(
            row=3, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Combobox(
            regional_frame,
            textvariable=self.p_alignment_var,
            values=[
                "phase_pick_anchored",
                "shared_waveform_xcorr",
                "none",
            ],
            width=22,
            state="readonly",
        ).grid(row=3, column=1, sticky=tk.W, padx=4, pady=4)
        ttk.Label(regional_frame, text="Max P correction (s)").grid(
            row=3, column=2, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(
            regional_frame,
            textvariable=self.p_max_shift_var,
            width=8,
        ).grid(row=3, column=3, sticky=tk.W, padx=4, pady=4)

        grid_frame = ttk.LabelFrame(frm, text="Inversion Search / Alignment")
        grid_frame.grid(row=15, column=0, columnspan=3, sticky="ew", padx=6, pady=(8, 4))
        ttk.Label(grid_frame, text="Strike step (deg)").grid(row=0, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(grid_frame, textvariable=self.grid_strike_step_var, width=8).grid(row=0, column=1, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Dip step (deg)").grid(row=0, column=2, sticky=tk.W, padx=(14, 6), pady=4)
        ttk.Entry(grid_frame, textvariable=self.grid_dip_step_var, width=8).grid(row=0, column=3, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Rake step (deg)").grid(row=0, column=4, sticky=tk.W, padx=(14, 6), pady=4)
        ttk.Entry(grid_frame, textvariable=self.grid_rake_step_var, width=8).grid(row=0, column=5, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Retain top N").grid(row=0, column=6, sticky=tk.W, padx=(14, 6), pady=4)
        ttk.Entry(grid_frame, textvariable=self.grid_top_n_var, width=8).grid(row=0, column=7, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Surface alignment").grid(row=1, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Combobox(
            grid_frame,
            textvariable=self.surface_alignment_var,
            values=["seeded_station_waveform_xcorr", "isotropic_envelope", "waveform_xcorr", "none"],
            width=18,
            state="readonly",
        ).grid(row=1, column=1, columnspan=2, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Max shift (s)").grid(row=1, column=3, sticky=tk.W, padx=(14, 6), pady=4)
        ttk.Entry(grid_frame, textvariable=self.surface_max_shift_var, width=8).grid(
            row=1, column=4, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(grid_frame, text="Seed max (s)").grid(row=1, column=5, sticky=tk.W, padx=(14, 4), pady=4)
        ttk.Entry(grid_frame, textvariable=self.surface_seed_max_shift_var, width=8).grid(
            row=1, column=6, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(grid_frame, text="Shared residual (s)").grid(row=1, column=7, sticky=tk.W, padx=(14, 4), pady=4)
        ttk.Entry(grid_frame, textvariable=self.surface_residual_max_shift_var, width=8).grid(
            row=1, column=8, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(grid_frame, text="Grid misfit").grid(
            row=2, column=0, sticky=tk.W, padx=6, pady=4
        )
        ttk.Combobox(
            grid_frame,
            textvariable=self.grid_misfit_mode_var,
            values=["waveform", "amplitude_spectrum", "hybrid"],
            width=20,
            state="readonly",
        ).grid(row=2, column=1, columnspan=2, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Spectral weight").grid(
            row=2, column=3, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(grid_frame, textvariable=self.spectral_weight_var, width=8).grid(
            row=2, column=4, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(grid_frame, text="Spectral taper").grid(
            row=2, column=5, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(grid_frame, textvariable=self.spectral_taper_var, width=8).grid(
            row=2, column=6, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(grid_frame, text="Frequency weighting").grid(
            row=2, column=7, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Combobox(
            grid_frame,
            textvariable=self.spectral_frequency_weighting_var,
            values=["log", "linear"],
            width=8,
            state="readonly",
        ).grid(row=2, column=8, sticky=tk.W, padx=4, pady=4)
        ttk.Checkbutton(grid_frame, text="Search source depth", variable=self.grid_depth_search_var).grid(
            row=3, column=0, columnspan=2, sticky=tk.W, padx=6, pady=4
        )
        ttk.Label(grid_frame, text="Min (km)").grid(row=3, column=2, sticky=tk.W, padx=(14, 4), pady=4)
        ttk.Entry(grid_frame, textvariable=self.grid_depth_min_var, width=8).grid(row=3, column=3, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Max (km)").grid(row=3, column=4, sticky=tk.W, padx=(14, 4), pady=4)
        ttk.Entry(grid_frame, textvariable=self.grid_depth_max_var, width=8).grid(row=3, column=5, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Step (km)").grid(row=3, column=6, sticky=tk.W, padx=(14, 4), pady=4)
        ttk.Entry(grid_frame, textvariable=self.grid_depth_step_var, width=8).grid(row=3, column=7, sticky=tk.W, padx=4, pady=4)
        ttk.Label(grid_frame, text="Min inversion distance (deg)").grid(row=4, column=0, columnspan=2, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(grid_frame, textvariable=self.minimum_inversion_distance_var, width=8).grid(
            row=4, column=2, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(grid_frame, text="Max inversion distance (deg)").grid(
            row=4, column=3, columnspan=2, sticky=tk.W, padx=(14, 4), pady=4
        )
        ttk.Entry(grid_frame, textvariable=self.maximum_inversion_distance_var, width=8).grid(
            row=4, column=5, sticky=tk.W, padx=4, pady=4
        )
        ttk.Label(grid_frame, text="Correlation uses fixed support; positive shifts delay synthetics").grid(
            row=4, column=6, columnspan=3, sticky=tk.W, padx=(14, 4), pady=4
        )

        self.run_button = ttk.Button(frm, text="Run Inversion", command=self._run_inversion)
        self.run_button.grid(
            row=16,
            column=0,
            padx=6,
            pady=10,
            sticky=tk.W,
        )

        self.grid_progress_frame = ttk.Frame(frm)
        self.grid_progress_frame.grid(row=16, column=1, columnspan=2, sticky="ew", padx=6, pady=6)
        self.grid_progress_label = ttk.Label(self.grid_progress_frame)
        self.grid_progress_label.pack(anchor=tk.W)
        self.grid_progress_bar = ttk.Progressbar(self.grid_progress_frame, length=240)
        self.grid_progress_bar.pack(fill=tk.X)
        self.grid_progress_frame.grid_remove()

        self.status_var = tk.StringVar(
            value=(
                "Choose grid_search for a double couple or least_squares for a full moment tensor."
            )
        )
        ttk.Label(frm, textvariable=self.status_var, wraplength=980).grid(
            row=17,
            column=0,
            columnspan=3,
            sticky=tk.W,
            padx=6,
            pady=10,
        )

    def _choose_instaseis_db(self) -> None:
        selected = filedialog.askdirectory(title="Select Instaseis database directory")
        if selected:
            self.instaseis_db_path_var.set(selected)

    def _choose_pyfk_model(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select PyFK layered-Earth model",
            filetypes=[
                ("Layered model", "*.nd *.fk *.txt *.dat"),
                ("All files", "*"),
            ],
        )
        if selected:
            self.pyfk_model_path_var.set(selected)

    def _choose_crust1_data(self) -> None:
        selected = filedialog.askdirectory(title="Select unpacked CRUST1.0 directory")
        if selected:
            self.crust1_data_path_var.set(selected)

    def _choose_eus_dgr_data(self) -> None:
        selected = filedialog.askopenfilename(title="Select EUS-DGR-2022 NetCDF model",
            filetypes=[("NetCDF", "*.nc"), ("All files", "*")])
        if selected:
            self.eus_dgr_data_path_var.set(selected)

    def _choose_path_cache(self) -> None:
        selected = filedialog.askdirectory(title="Select path-model cache directory")
        if selected:
            self.pyfk_path_cache_var.set(selected)

    def _run_inversion(self) -> None:
        req = self.build_request()
        if req is None:
            return
        if not self.app_state.selected_stations:
            self.status_var.set("No stations selected. Select data before running an inversion.")
            messagebox.showinfo("No stations selected", "Select at least one station in Select Data.")
            return
        if self._inversion_queue is not None:
            return
        if str(req.extra_options.get("forward_solver", "")).lower() == "pyfk":
            try:
                # PyFK installs its interrupt handler on first import, which
                # must happen on Tk's main thread rather than the worker below.
                __import__("pyfk")
            except Exception as exc:
                self.status_var.set(f"[error] PyFK import failed: {exc}")
                messagebox.showerror("PyFK unavailable", str(exc))
                return

        queue: Queue[GridSearchProgress | InversionResult | Exception] = Queue()
        self._inversion_queue = queue
        grid_search = req.method == "grid_search"
        if grid_search:
            self._show_grid_progress(GridSearchProgress("Preparing data windows"))
        self.run_button.state(["disabled"])
        self.status_var.set("Running inversion in the background. Data windows will be regenerated once with the current settings.")

        def worker() -> None:
            try:
                queue.put(self.inverter.run(req, progress=queue.put if grid_search else None))
            except Exception as exc:  # The main thread owns all Tk updates.
                queue.put(exc)

        workspace = (self.app_state.event_root, self.app_state.inversion_dir, self.app_state.project_file)
        Thread(target=worker, daemon=True).start()
        self.after(100, self._poll_inversion, workspace)

    def _show_grid_progress(self, update: GridSearchProgress) -> None:
        label = update.stage
        bar = self.grid_progress_bar
        if update.total is None:
            if str(bar.cget("mode")) != "indeterminate":
                bar.configure(mode="indeterminate", maximum=100, value=0)
                bar.start(40)
        else:
            if str(bar.cget("mode")) == "indeterminate":
                bar.stop()
            bar.configure(mode="determinate", maximum=update.total, value=update.completed)
            label += f" ({update.completed:,}/{update.total:,})"
        self.grid_progress_label.configure(text=label)
        self.grid_progress_frame.grid()

    def _hide_grid_progress(self) -> None:
        self.grid_progress_bar.stop()
        self.grid_progress_bar.configure(mode="determinate", maximum=100, value=0)
        self.grid_progress_frame.grid_remove()

    def _poll_inversion(self, workspace: tuple[Path | None, Path | None, Path | None]) -> None:
        queue = self._inversion_queue
        if queue is None:
            return
        current_workspace = (self.app_state.event_root, self.app_state.inversion_dir, self.app_state.project_file)
        latest_progress = None
        while True:
            try:
                item = queue.get_nowait()
            except Empty:
                if workspace != current_workspace:
                    self._hide_grid_progress()
                elif latest_progress is not None:
                    self._show_grid_progress(latest_progress)
                self.after(100, self._poll_inversion, workspace)
                return
            if not isinstance(item, GridSearchProgress):
                break
            latest_progress = item

        self._inversion_queue = None
        self._hide_grid_progress()
        self.run_button.state(["!disabled"])
        if workspace != current_workspace:
            # The completed run belongs to the workspace that started it.
            return
        if isinstance(item, Exception):
            self.status_var.set(f"[error] {item}")
            messagebox.showerror("Inversion error", str(item))
            return

        result = item
        if result.status != "error" and result.output_file is not None:
            inversion_dir = result.output_file.parent.resolve()
            self.app_state.set_inversion_dir(inversion_dir)
            project_file = inversion_dir / "project.pyfocal.json"
            if project_file.is_file():
                self.app_state.set_project_file(project_file)
        self.status_var.set(f"[{result.status}] {result.summary} Output: {result.output_file}")
        if self.on_inversion_complete is not None:
            self.on_inversion_complete()

    def load_saved_config(self, inversion_dir: Path | None) -> bool:
        # Older projects may omit fields introduced after they were saved.
        for variable, default in self._form_defaults:
            variable.set(default)
        self._loaded_extra_options = {}
        if inversion_dir is None:
            return False
        config_path = Path(inversion_dir) / "config.json"
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.status_var.set(f"Could not restore inversion settings: {exc}")
            return False
        if not isinstance(payload, dict):
            self.status_var.set(
                f"Could not restore inversion settings: invalid JSON object at {config_path}"
            )
            return False
        options = payload.get("extra_options")
        if not isinstance(options, dict):
            options = {}
        self._loaded_extra_options = {
            str(key): str(value)
            for key, value in options.items()
        }
        self.method_var.set(str(payload.get("method", self.method_var.get())))
        self.velocity_model_var.set(
            str(payload.get("velocity_model", self.velocity_model_var.get()))
        )

        text_options = {
            "forward_solver": self.forward_solver_var,
            "instaseis_db_path": self.instaseis_db_path_var,
            "pyfk_model_path": self.pyfk_model_path_var,
            "pyfk_model_mode": self.pyfk_model_mode_var,
            "crust1_data_path": self.crust1_data_path_var,
            "eus_dgr_data_path": self.eus_dgr_data_path_var,
            "pyfk_path_cache_dir": self.pyfk_path_cache_var,
            "pyfk_path_sample_step_km": self.pyfk_path_sample_step_var,
            "pyfk_path_mantle_splice_depth_km": self.pyfk_path_mantle_splice_var,
            "pyfk_dt_s": self.pyfk_dt_var,
            "pyfk_npt": self.pyfk_npt_var,
            "pyfk_samples_before_first_arrival": self.pyfk_samples_before_var,
            "pyfk_nd_max_depth_km": self.pyfk_nd_max_depth_var,
            "waveform_units": self.waveform_units_var,
            "phase_travel_times": self.phase_tt_var,
            "p_window_s": self.p_window_var,
            "s_window_s": self.s_window_var,
            "rayleigh_window_s": self.rayleigh_window_var,
            "phase_rayleigh_reference_velocity_km_s": self.phase_rayleigh_velocity_var,
            "love_window_s": self.love_window_var,
            "p_period_range_s": self.p_period_var,
            "s_period_range_s": self.s_period_var,
            "rayleigh_period_range_s": self.rayleigh_period_var,
            "love_period_range_s": self.love_period_var,
            "windowing_mode": self.windowing_mode_var,
            "regional_period_range_s": self.regional_period_var,
            "regional_rayleigh_reference_velocity_km_s": (
                self.regional_rayleigh_velocity_var
            ),
            "regional_love_reference_velocity_km_s": (
                self.regional_love_velocity_var
            ),
            "regional_pre_window_s": self.regional_pre_window_var,
            "regional_post_window_s": self.regional_post_window_var,
            "regional_processing_style": self.regional_processing_style_var,
            "p_time_alignment": self.p_alignment_var,
            "p_max_time_shift_s": self.p_max_shift_var,
            "trace_weight_mode": self.trace_weight_mode_var,
            "trace_distance_reference_km": self.trace_distance_reference_var,
            "minimum_window_coverage_fraction": self.minimum_coverage_var,
            "minimum_window_snr": self.minimum_snr_var,
            "noise_window_s": self.noise_window_var,
            "grid_strike_step_deg": self.grid_strike_step_var,
            "grid_dip_step_deg": self.grid_dip_step_var,
            "grid_rake_step_deg": self.grid_rake_step_var,
            "grid_top_n": self.grid_top_n_var,
            "grid_misfit_mode": self.grid_misfit_mode_var,
            "spectral_weight": self.spectral_weight_var,
            "spectral_taper_fraction": self.spectral_taper_var,
            "spectral_frequency_weighting": self.spectral_frequency_weighting_var,
            "surface_time_alignment": self.surface_alignment_var,
            "surface_max_time_shift_s": self.surface_max_shift_var,
            "surface_seed_max_shift_s": self.surface_seed_max_shift_var,
            "surface_residual_max_shift_s": self.surface_residual_max_shift_var,
            "minimum_inversion_distance_deg": self.minimum_inversion_distance_var,
            "maximum_inversion_distance_deg": self.maximum_inversion_distance_var,
            "grid_depth_min_km": self.grid_depth_min_var,
            "grid_depth_max_km": self.grid_depth_max_var,
            "grid_depth_step_km": self.grid_depth_step_var,
        }
        legacy_regional_velocity = options.get(
            "regional_reference_velocity_km_s"
        )
        if legacy_regional_velocity is not None:
            if "regional_rayleigh_reference_velocity_km_s" not in options:
                self.regional_rayleigh_velocity_var.set(
                    str(legacy_regional_velocity)
                )
            if "regional_love_reference_velocity_km_s" not in options:
                self.regional_love_velocity_var.set(
                    str(legacy_regional_velocity)
                )
        for key, variable in text_options.items():
            if key in options:
                variable.set(str(options[key]))

        boolean_options = {
            "pyfk_flattening": self.pyfk_flattening_var,
            "use_p": self.use_p_var,
            "use_s": self.use_s_var,
            "use_rayleigh": self.use_rayleigh_var,
            "use_love": self.use_love_var,
            "regional_include_p": self.regional_include_p_var,
            "grid_search_depth": self.grid_depth_search_var,
        }
        for key, variable in boolean_options.items():
            if key in options:
                variable.set(
                    str(options[key]).strip().lower()
                    in {"1", "true", "yes", "on"}
                )

        selected = {
            station.strip()
            for station in str(options.get("selected_stations", "")).split(",")
            if station.strip()
        }
        if "selected_stations" in options:
            self.app_state.selected_stations = selected
        self.app_state.waveform_units = normalize_waveform_unit(
            self.waveform_units_var.get()
        )
        self.status_var.set(f"Restored inversion settings from {config_path}")
        return True

    def build_request(self, *, silent: bool = False) -> InversionRequest | None:
        event_root = self.app_state.event_root
        if event_root is None:
            if not silent:
                messagebox.showinfo(
                    "Missing event root",
                    "Select or browse an event using the Current Event workspace bar.",
                )
            return None
        if not event_root.is_dir():
            if not silent:
                messagebox.showinfo(
                    "Missing event root",
                    "The current event directory does not exist. Download data first.",
                )
            return None
        event = self.app_state.selected_event
        if event is None:
            event = read_event_metadata(event_root)
            if event is not None:
                self.app_state.selected_event = event
        if event is None:
            if not silent:
                messagebox.showinfo("No event", "Select an event first or provide event metadata under event root.")
            return None
        target_units = normalize_waveform_unit(self.waveform_units_var.get())
        self.app_state.waveform_units = target_units

        return InversionRequest(
            event=event,
            event_root=event_root,
            method=self.method_var.get(),
            velocity_model=self.velocity_model_var.get().strip(),
            frequency_band="phase_specific_period_ranges",
            extra_options={
                **self._loaded_extra_options,
                "forward_solver": self.forward_solver_var.get().strip(),
                "instaseis_db_path": self.instaseis_db_path_var.get().strip(),
                "pyfk_model_path": self.pyfk_model_path_var.get().strip(),
                "pyfk_model_mode": self.pyfk_model_mode_var.get().strip(),
                "crust1_data_path": self.crust1_data_path_var.get().strip(),
                "eus_dgr_data_path": self.eus_dgr_data_path_var.get().strip(),
                "pyfk_path_cache_dir": self.pyfk_path_cache_var.get().strip(),
                "pyfk_path_sample_step_km": self.pyfk_path_sample_step_var.get().strip(),
                "pyfk_path_mantle_splice_depth_km": self.pyfk_path_mantle_splice_var.get().strip(),
                "pyfk_dt_s": self.pyfk_dt_var.get().strip(),
                "pyfk_npt": self.pyfk_npt_var.get().strip(),
                "pyfk_samples_before_first_arrival": self.pyfk_samples_before_var.get().strip(),
                "pyfk_nd_max_depth_km": self.pyfk_nd_max_depth_var.get().strip(),
                "pyfk_flattening": str(self.pyfk_flattening_var.get()),
                "phase_travel_times": self.phase_tt_var.get().strip(),
                "use_p": str(self.use_p_var.get()),
                "use_s": str(self.use_s_var.get()),
                "use_rayleigh": str(self.use_rayleigh_var.get()),
                "use_love": str(self.use_love_var.get()),
                "p_window_s": self.p_window_var.get().strip(),
                "s_window_s": self.s_window_var.get().strip(),
                "rayleigh_window_s": self.rayleigh_window_var.get().strip(),
                "phase_rayleigh_reference_velocity_km_s": self.phase_rayleigh_velocity_var.get().strip(),
                "love_window_s": self.love_window_var.get().strip(),
                "p_period_range_s": self.p_period_var.get().strip(),
                "s_period_range_s": self.s_period_var.get().strip(),
                "rayleigh_period_range_s": self.rayleigh_period_var.get().strip(),
                "love_period_range_s": self.love_period_var.get().strip(),
                "windowing_mode": self.windowing_mode_var.get().strip(),
                "regional_period_range_s": self.regional_period_var.get().strip(),
                "regional_rayleigh_reference_velocity_km_s": (
                    self.regional_rayleigh_velocity_var.get().strip()
                ),
                "regional_love_reference_velocity_km_s": (
                    self.regional_love_velocity_var.get().strip()
                ),
                "regional_pre_window_s": self.regional_pre_window_var.get().strip(),
                "regional_post_window_s": self.regional_post_window_var.get().strip(),
                "regional_processing_style": self.regional_processing_style_var.get().strip(),
                "regional_include_p": str(self.regional_include_p_var.get()),
                "p_time_alignment": self.p_alignment_var.get().strip(),
                "p_max_time_shift_s": self.p_max_shift_var.get().strip(),
                "trace_weight_mode": self.trace_weight_mode_var.get().strip(),
                "trace_distance_reference_km": self.trace_distance_reference_var.get().strip(),
                "minimum_window_coverage_fraction": self.minimum_coverage_var.get().strip(),
                "minimum_window_snr": self.minimum_snr_var.get().strip(),
                "noise_window_s": self.noise_window_var.get().strip(),
                "waveform_units": target_units,
                "selected_stations": ",".join(sorted(self.app_state.selected_stations)),
                "grid_strike_step_deg": self.grid_strike_step_var.get().strip(),
                "grid_dip_step_deg": self.grid_dip_step_var.get().strip(),
                "grid_rake_step_deg": self.grid_rake_step_var.get().strip(),
                "grid_top_n": self.grid_top_n_var.get().strip(),
                "grid_misfit_mode": self.grid_misfit_mode_var.get().strip(),
                "spectral_weight": self.spectral_weight_var.get().strip(),
                "spectral_taper_fraction": self.spectral_taper_var.get().strip(),
                "spectral_frequency_weighting": self.spectral_frequency_weighting_var.get().strip(),
                "surface_time_alignment": self.surface_alignment_var.get().strip(),
                "surface_max_time_shift_s": self.surface_max_shift_var.get().strip(),
                "surface_seed_max_shift_s": self.surface_seed_max_shift_var.get().strip(),
                "surface_residual_max_shift_s": self.surface_residual_max_shift_var.get().strip(),
                "minimum_inversion_distance_deg": self.minimum_inversion_distance_var.get().strip(),
                "maximum_inversion_distance_deg": self.maximum_inversion_distance_var.get().strip(),
                "grid_search_depth": str(self.grid_depth_search_var.get()),
                "grid_depth_min_km": self.grid_depth_min_var.get().strip(),
                "grid_depth_max_km": self.grid_depth_max_var.get().strip(),
                "grid_depth_step_km": self.grid_depth_step_var.get().strip(),
                "inversion_output_dir": str(
                    self.app_state.inversion_dir
                    or (event_root / "inversion")
                ),
            },
        )

class WaveformSelectionSubtab(ttk.Frame):
    def __init__(self, master: tk.Misc, app_state: AppState, setup_tab: InversionSetupSubtab) -> None:
        super().__init__(master)
        self.app_state = app_state
        self.setup_tab = setup_tab

        self.source_stream = None
        self.filtered_stream = None
        self.source_waveform_units = "DISP"
        self.source_origin = "processed"
        self.station_keys: list[str] = []
        self.station_components: dict[str, dict[str, object]] = {}
        self.selected_stations: set[str] = set()
        self.station_check_vars: dict[str, tk.BooleanVar] = {}
        self.origin_time_utc = None
        self._taup_model = None
        self._taup_model_name: str | None = None
        self._taup_cache: dict[tuple[str, float, float], tuple[float | None, float | None]] = {}
        self.loaded_event_root: Path | None = None

        self._build_layout()
        self.app_state.subscribe_event_root(self._on_event_root_changed)

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        controls = ttk.LabelFrame(self, text="Waveform Selection Controls")
        controls.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=8)

        self.freq_min_var = tk.StringVar(value="0.02")
        self.freq_max_var = tk.StringVar(value="0.08")

        ttk.Label(controls, text="Bandpass min (Hz)").grid(row=0, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(controls, textvariable=self.freq_min_var, width=10).grid(row=0, column=1, sticky=tk.W, padx=6, pady=4)
        ttk.Label(controls, text="Bandpass max (Hz)").grid(row=0, column=1, sticky=tk.W, padx=(100, 6), pady=4)
        ttk.Entry(controls, textvariable=self.freq_max_var, width=10).grid(row=0, column=1, sticky=tk.W, padx=(220, 6), pady=4)

        ttk.Button(controls, text="Load Waveforms", command=self._load_waveforms).grid(row=0, column=2, padx=6, pady=4)
        ttk.Button(controls, text="Refresh Selection View", command=self._refresh_station_panels).grid(row=0, column=3, padx=6, pady=4)

        self.status_var = tk.StringVar(value="Load waveforms to build station selection list.")
        ttk.Label(controls, textvariable=self.status_var).grid(row=1, column=0, columnspan=4, sticky=tk.W, padx=6, pady=6)

        left = ttk.LabelFrame(self, text="Station Waveforms (Z | R | T)")
        left.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        self.scroll_canvas = tk.Canvas(left)
        self.scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.scroll_canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.scroll_canvas.configure(yscrollcommand=scrollbar.set)

        self.station_container = ttk.Frame(self.scroll_canvas)
        self.container_window = self.scroll_canvas.create_window((0, 0), window=self.station_container, anchor="nw")
        self.station_container.bind("<Configure>", self._on_station_container_configure)
        self.scroll_canvas.bind("<Configure>", self._on_canvas_configure)

        right = ttk.LabelFrame(self, text="Stations To Use")
        right.grid(row=1, column=1, sticky="nsew", padx=(0, 8), pady=(0, 8))
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        self.selected_list = tk.Listbox(right, height=25)
        self.selected_list.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        ttk.Button(right, text="Select All", command=self._select_all).grid(row=1, column=0, sticky="w", padx=6, pady=(0, 4))
        ttk.Button(right, text="Select None", command=self._select_none).grid(row=2, column=0, sticky="w", padx=6, pady=(0, 6))

    def _on_station_container_configure(self, _: object) -> None:
        self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.scroll_canvas.itemconfigure(self.container_window, width=event.width)

    def activate(self) -> None:
        root = self.app_state.event_root
        if root is not None and root != self.loaded_event_root:
            self._load_waveforms(silent=True)

    def _on_event_root_changed(self, root: Path | None) -> None:
        if root == self.loaded_event_root:
            return
        self.source_stream = None
        self.filtered_stream = None
        self.loaded_event_root = None
        self.status_var.set(
            f"Current event: {root}. Open this tab to load waveforms."
            if root is not None
            else "Select or browse an event first."
        )

    def load_project(self) -> None:
        self._load_waveforms(
            silent=True,
            preferred_selection=set(self.app_state.selected_stations),
        )

    def _load_waveforms(
        self,
        *,
        silent: bool = False,
        preferred_selection: set[str] | None = None,
    ) -> None:
        root = self.app_state.event_root
        if root is None:
            if not silent:
                messagebox.showinfo(
                    "Missing event root",
                    "Select or browse an event using the Current Event workspace bar.",
                )
            return

        try:
            from obspy import read
        except Exception as exc:
            messagebox.showerror("ObsPy missing", f"Cannot load waveforms: {exc}")
            return

        self.origin_time_utc = self._resolve_origin_time(root)
        processed_dir = root / "waveforms" / "processed"
        raw_file = root / "waveforms" / "raw" / "waveforms.mseed"

        if processed_dir.exists() and list(processed_dir.glob("*.sac")):
            self.source_stream = read(str(processed_dir / "*.sac"))
            self.source_origin = "processed"
            self.source_waveform_units = read_waveform_unit_from_event_root(root) or "DISP"
        elif raw_file.exists():
            self.source_stream = read(str(raw_file))
            self.source_origin = "raw"
            self.source_waveform_units = "COUNTS"
        else:
            if not silent:
                messagebox.showerror(
                    "No waveforms",
                    "No processed SAC files or raw MSEED found under the current event.",
                )
            else:
                self.status_var.set(
                    f"No downloaded waveforms found yet under {root}."
                )
            return

        self.loaded_event_root = root
        self._set_load_status()
        self._refresh_station_panels(
            reset_selection=preferred_selection is None,
            preferred_selection=preferred_selection,
        )

    def _resolve_origin_time(self, event_root: Path):
        try:
            from obspy import UTCDateTime
        except Exception:
            return None

        if self.app_state.selected_event is not None:
            try:
                return UTCDateTime(self.app_state.selected_event.origin_time.isoformat())
            except Exception:
                pass

        metadata = event_root / "metadata" / "event.json"
        if metadata.exists():
            try:
                payload = json.loads(metadata.read_text(encoding="utf-8"))
                origin = payload.get("origin_time")
                if origin:
                    return UTCDateTime(origin)
            except Exception:
                pass
        return None

    def _get_filter_parameters(self) -> tuple[float, float] | None:
        try:
            fmin = float(self.freq_min_var.get())
            fmax = float(self.freq_max_var.get())
        except ValueError:
            messagebox.showerror("Invalid parameters", "Bandpass parameters must be numeric.")
            return None
        if fmin <= 0 or fmax <= fmin:
            messagebox.showerror("Invalid parameters", "Require 0 < fmin < fmax.")
            return None
        return fmin, fmax

    def _build_filtered_stream(self):
        if self.source_stream is None:
            return None
        params = self._get_filter_parameters()
        if params is None:
            return None
        fmin, fmax = params

        base = self._build_analysis_stream()
        if base is None:
            return None

        try:
            from obspy import Stream
        except Exception:
            return None
        filtered = Stream()
        for tr in base:
            out = self._filter_trace_for_display(tr, fmin, fmax)
            if out is not None and out.stats.npts > 1:
                filtered.append(out)
        if len(filtered) == 0:
            return None
        return filtered

    def _target_waveform_units(self) -> str:
        return normalize_waveform_unit(self.setup_tab.waveform_units_var.get())

    def _build_analysis_stream(self):
        if self.source_stream is None:
            return None
        target = self._target_waveform_units()
        source = normalize_waveform_unit(self.source_waveform_units)
        if self.source_waveform_units == "COUNTS":
            return self.source_stream.copy()
        try:
            return convert_stream_units(self.source_stream, source, target)
        except Exception as exc:
            self.status_var.set(f"Waveform unit conversion failed: {exc}")
            return None

    def _set_load_status(self) -> None:
        if self.source_stream is None:
            return
        target = self._target_waveform_units()
        if self.source_origin == "raw":
            self.status_var.set(
                f"Loaded {len(self.source_stream)} traces from raw MSEED file (native COUNTS; no physical-unit conversion)."
            )
            return
        if self.source_waveform_units == target:
            self.status_var.set(
                f"Loaded {len(self.source_stream)} traces from processed SAC files ({self.source_waveform_units})."
            )
            return
        self.status_var.set(
            f"Loaded {len(self.source_stream)} processed traces ({self.source_waveform_units}) and converting to {target} for display/inversion."
        )

    def _filter_trace_for_display(self, tr, fmin: float, fmax: float):
        w = tr.copy()
        w.detrend("demean")
        w.detrend("linear")

        # Reduce filtfilt boundary artifacts by filtering a reflect-padded copy,
        # then trimming back to the original time extent.
        orig_start = w.stats.starttime
        orig_end = w.stats.endtime
        pad_n = 0
        try:
            dt = float(w.stats.delta)
            npts = int(w.stats.npts)
            if dt > 0 and npts > 8:
                pad_n = int(round(60.0 / dt))
                pad_n = max(1, min(pad_n, npts // 4))
            if pad_n > 0:
                arr = w.data
                if np.ma.isMaskedArray(arr):
                    arr = arr.filled(0.0)
                arr = np.asarray(arr, dtype=np.float64)
                arr = np.pad(arr, (pad_n, pad_n), mode="reflect")
                w.data = arr
                w.stats.starttime = orig_start - pad_n * dt
        except Exception:
            pad_n = 0

        try:
            w.taper(max_percentage=0.05, type="hann")
            w.filter("bandpass", freqmin=fmin, freqmax=fmax, corners=2, zerophase=True)
            w.taper(max_percentage=0.05, type="hann")
            if pad_n > 0:
                w.trim(starttime=orig_start, endtime=orig_end, pad=False)
            w.normalize()
            return w
        except Exception:
            return None

    def _refresh_station_panels(
        self,
        reset_selection: bool = False,
        preferred_selection: set[str] | None = None,
    ) -> None:
        if self.source_stream is None:
            messagebox.showinfo("No waveforms", "Load waveforms first.")
            return

        st = self._build_filtered_stream()
        if st is None:
            return
        self.filtered_stream = st

        by_station: dict[str, list[object]] = {}
        for tr in st:
            by_station.setdefault(_station_key(tr), []).append(tr)

        station_keys = sorted(by_station.keys())
        self.station_keys = station_keys
        self.station_components = {k: _station_components(by_station[k]) for k in station_keys}

        if preferred_selection is not None:
            self.selected_stations = {
                key for key in preferred_selection if key in station_keys
            }
        elif reset_selection:
            self.selected_stations = set(station_keys)
        else:
            self.selected_stations = {k for k in self.selected_stations if k in station_keys}
            for k in station_keys:
                if k not in self.selected_stations and k not in self.station_check_vars:
                    self.selected_stations.add(k)

        self._render_station_cards()
        self._refresh_selected_list()
        self.app_state.selected_stations = set(self.selected_stations)
        self.status_var.set(f"Showing {len(station_keys)} stations. Selected: {len(self.selected_stations)}")

    def _render_station_cards(self) -> None:
        for child in self.station_container.winfo_children():
            child.destroy()
        self.station_check_vars.clear()

        for idx, station in enumerate(self.station_keys):
            traces = self.station_components[station]

            card = ttk.LabelFrame(self.station_container, text=station)
            card.grid(row=idx, column=0, sticky="ew", padx=6, pady=4)
            card.columnconfigure(0, weight=1)

            selected = station in self.selected_stations
            var = tk.BooleanVar(value=selected)
            self.station_check_vars[station] = var
            station_actions = ttk.Frame(card)
            station_actions.grid(row=0, column=0, sticky="w", padx=6, pady=2)
            ttk.Button(
                station_actions,
                text=station,
                command=lambda s=station: self._open_station_detail(s),
            ).pack(side=tk.LEFT)
            ttk.Checkbutton(
                station_actions,
                text="Use station",
                variable=var,
                command=lambda s=station, v=var: self._toggle_station(s, v.get()),
            ).pack(side=tk.LEFT, padx=(12, 0))

            meta = self._station_metadata_text(traces)
            ttk.Label(card, text=meta).grid(row=1, column=0, sticky="w", padx=6, pady=(0, 4))

            comp_frame = ttk.Frame(card)
            comp_frame.grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 6))

            for col, comp in enumerate(["Z", "R", "T"]):
                pane = ttk.LabelFrame(comp_frame, text=comp)
                pane.grid(row=0, column=col, sticky="nsew", padx=4)
                canvas = tk.Canvas(pane, width=220, height=80, background="white", highlightthickness=1, highlightbackground="#cfcfcf")
                canvas.pack(fill=tk.BOTH, expand=True)
                tr = traces.get(comp)
                if tr is None:
                    canvas.create_text(110, 40, text="No trace", fill="#777777")
                else:
                    self._draw_trace_canvas(canvas, tr)

    def _open_station_detail(self, station: str) -> None:
        traces = self.station_components.get(station)
        if not traces:
            return
        try:
            from matplotlib.backends.backend_tkagg import (
                FigureCanvasTkAgg,
                NavigationToolbar2Tk,
            )
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror(
                "Plotting unavailable",
                f"Matplotlib is required for the station detail view: {exc}",
            )
            return

        event_root = self.app_state.event_root
        event = self.app_state.selected_event
        if event is None and event_root is not None:
            event = read_event_metadata(event_root)
            if event is not None:
                self.app_state.selected_event = event
        pick_store = (
            PPickStore(event_root, event)
            if event_root is not None and event is not None
            else None
        )
        reference_trace = traces.get("Z") or traces.get("R") or traces.get("T")
        arrivals = (
            self._predict_p_s_times(reference_trace)
            if reference_trace is not None
            else None
        )
        taup_p_time = arrivals[0] if arrivals is not None else None
        taup_s_time = arrivals[1] if arrivals is not None else None
        automatic_pick = None
        picker_trace = self._picker_velocity_trace(station)
        picker_display = self._picker_display_trace(picker_trace)
        if (
            picker_trace is not None
            and self.origin_time_utc is not None
            and taup_p_time is not None
        ):
            automatic_pick = suggest_p_pick_sta_lta(
                picker_trace,
                self.origin_time_utc,
                taup_p_time,
            )
        if pick_store is not None:
            pick_store.set_suggestions(
                station,
                taup_time_s=taup_p_time,
                automatic=automatic_pick,
            )

        detail = tk.Toplevel(self)
        detail.title(f"PyFocal Station Detail: {station}")
        detail.geometry("1200x760")

        header = ttk.Frame(detail, padding=(10, 8))
        header.pack(fill=tk.X)
        ttk.Label(
            header,
            text=f"{station}  |  {self._station_metadata_text(traces)}",
        ).pack(anchor=tk.W)
        ttk.Label(
            header,
            text=(
                "Z uses a P-picking velocity band; R/T retain the Data "
                "Selection display filter. STA/LTA searches +/-20 s of TauP."
            ),
            foreground="#555555",
        ).pack(anchor=tk.W, pady=(3, 0))
        pick_controls = ttk.Frame(header)
        pick_controls.pack(fill=tk.X, pady=(6, 0))
        pick_status = tk.StringVar(value="")
        pick_mode = {"active": False}
        pick_button_text = tk.StringVar(value="Pick P On Z")

        figure = Figure(figsize=(11.5, 6.6), dpi=100)
        axes = [figure.add_subplot(3, 1, index + 1) for index in range(3)]
        xlabel = (
            "Time after origin (s)"
            if self.origin_time_utc is not None
            else "Time after trace start (s)"
        )
        for axis, component in zip(axes, ("Z", "R", "T")):
            trace = (
                picker_display[0]
                if component == "Z" and picker_display is not None
                else traces.get(component)
            )
            label = (
                f"Z VEL\n{picker_display[1][0]:g}-{picker_display[1][1]:g} Hz"
                if component == "Z" and picker_display is not None
                else component
            )
            axis.set_ylabel(label)
            axis.grid(True, color="#e1e6e9", linewidth=0.55)
            if trace is None:
                axis.text(
                    0.5,
                    0.5,
                    "No trace",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    color="#777777",
                )
                continue

            if self.origin_time_utc is not None:
                start_offset = float(trace.stats.starttime - self.origin_time_utc)
                time = start_offset + trace.times()
                if taup_s_time is not None:
                    axis.axvline(
                        taup_s_time,
                        color="#ff7f0e",
                        linestyle="--",
                        linewidth=1.0,
                        label="TauP S",
                    )
            else:
                time = trace.times()
            axis.plot(time, trace.data, color="black", linewidth=0.65)
            axis.set_xlim(float(time[0]), float(time[-1]))
        axes[-1].set_xlabel(xlabel)
        figure.tight_layout()

        canvas = FigureCanvasTkAgg(figure, master=detail)
        pick_lines: list[object] = []

        def render_pick_lines() -> None:
            for line in pick_lines:
                try:
                    line.remove()
                except Exception:
                    pass
            pick_lines.clear()
            entry = pick_store.station(station) if pick_store is not None else {}
            values = [
                ("taup", entry.get("taup"), "#1f77b4", "--", 1.0, "TauP P"),
                (
                    "automatic",
                    entry.get("automatic"),
                    "#2ca02c",
                    ":",
                    1.2,
                    "STA/LTA P",
                ),
                (
                    "manual",
                    entry.get("manual"),
                    "#d62728",
                    "-.",
                    1.2,
                    "Manual P",
                ),
            ]
            preferred = (
                pick_store.preferred(station) if pick_store is not None else None
            )
            for _source, value, color, style, width, label in values:
                if not isinstance(value, dict):
                    continue
                try:
                    time_s = float(value["time_relative_origin_s"])
                except (KeyError, TypeError, ValueError):
                    continue
                for axis_index, axis in enumerate(axes):
                    pick_lines.append(
                        axis.axvline(
                            time_s,
                            color=color,
                            linestyle=style,
                            linewidth=width,
                            label=label if axis_index == 0 else None,
                            zorder=5,
                        )
                    )
            if preferred is not None:
                preferred_time, preferred_source = preferred
                for axis_index, axis in enumerate(axes):
                    pick_lines.append(
                        axis.axvline(
                            preferred_time,
                            color="#7b3294",
                            linewidth=2.0,
                            alpha=0.85,
                            label=(
                                f"Preferred P ({preferred_source})"
                                if axis_index == 0
                                else None
                            ),
                            zorder=6,
                        )
                    )
                residual = (
                    preferred_time - taup_p_time
                    if taup_p_time is not None
                    else None
                )
                residual_text = (
                    f" | observed-TauP {residual:+.2f} s"
                    if residual is not None
                    else ""
                )
                pick_status.set(
                    f"Preferred P: {preferred_time:.3f} s after origin "
                    f"({preferred_source}){residual_text}"
                )
            else:
                pick_status.set("No preferred P pick.")
            handles, labels = axes[0].get_legend_handles_labels()
            if handles:
                axes[0].legend(handles, labels, loc="upper right", fontsize=8)
            canvas.draw_idle()

        def enable_manual_pick() -> None:
            if pick_store is None or self.origin_time_utc is None:
                pick_status.set("An event origin and writable event root are required.")
                return
            pick_mode["active"] = True
            pick_button_text.set("Click Z Trace...")
            pick_status.set("Exit toolbar pan/zoom, then click the P onset on Z.")

        def choose_source(source: str) -> None:
            if pick_store is None:
                return
            try:
                pick_store.set_preferred_source(station, source)
            except ValueError as exc:
                pick_status.set(str(exc))
                return
            render_pick_lines()

        def clear_manual() -> None:
            if pick_store is None:
                return
            pick_store.clear_manual(station)
            render_pick_lines()

        def on_plot_click(event: object) -> None:
            if not pick_mode["active"]:
                return
            if getattr(toolbar, "mode", ""):
                pick_status.set("Exit toolbar pan/zoom before placing the P pick.")
                return
            if getattr(event, "inaxes", None) is not axes[0]:
                pick_status.set("Manual P picks must be placed on the Z panel.")
                return
            time_s = getattr(event, "xdata", None)
            if time_s is None or pick_store is None:
                return
            pick_store.set_manual(station, float(time_s))
            pick_mode["active"] = False
            pick_button_text.set("Pick P On Z")
            render_pick_lines()

        ttk.Button(
            pick_controls,
            textvariable=pick_button_text,
            command=enable_manual_pick,
        ).pack(side=tk.LEFT)
        automatic_button = ttk.Button(
            pick_controls,
            text="Accept STA/LTA",
            command=lambda: choose_source("automatic"),
        )
        automatic_button.pack(side=tk.LEFT, padx=(6, 0))
        if automatic_pick is None:
            automatic_button.state(["disabled"])
        taup_button = ttk.Button(
            pick_controls,
            text="Use TauP",
            command=lambda: choose_source("taup"),
        )
        taup_button.pack(side=tk.LEFT, padx=(6, 0))
        if taup_p_time is None:
            taup_button.state(["disabled"])
        ttk.Button(
            pick_controls,
            text="Clear Manual",
            command=clear_manual,
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(pick_controls, textvariable=pick_status).pack(
            side=tk.LEFT,
            padx=(12, 0),
        )

        toolbar = NavigationToolbar2Tk(canvas, detail, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=tk.X, padx=8)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        canvas.mpl_connect("button_press_event", on_plot_click)
        render_pick_lines()
        canvas.draw()
        detail._pyfocal_figure_canvas = canvas
        detail._pyfocal_toolbar = toolbar

    def _picker_velocity_trace(self, station: str):
        if self.source_stream is None or self.source_waveform_units == "COUNTS":
            return None
        source_traces = [
            trace
            for trace in self.source_stream
            if _station_key(trace) == station
        ]
        source_components = _station_components(source_traces)
        vertical = source_components.get("Z")
        if vertical is None:
            return None
        try:
            from obspy import Stream

            stream = Stream([vertical.copy()])
            source_units = normalize_waveform_unit(self.source_waveform_units)
            if source_units != "VEL":
                stream = convert_stream_units(stream, source_units, "VEL")
            return stream[0]
        except Exception:
            return None

    def _picker_display_trace(self, trace):
        if trace is None:
            return None
        work = trace.copy()
        try:
            delta = float(work.stats.delta)
            nyquist = 0.5 / delta
            upper = min(8.0, 0.8 * nyquist)
            lower = min(0.5, 0.5 * upper)
            if lower <= 0.0 or upper <= lower:
                return None
            work.detrend("demean")
            work.detrend("linear")
            work.taper(max_percentage=0.05, type="hann")
            work.filter(
                "bandpass",
                freqmin=lower,
                freqmax=upper,
                corners=2,
                zerophase=True,
            )
            work.normalize()
            return work, (lower, upper)
        except Exception:
            return None

    def _station_metadata_text(self, traces: dict[str, object]) -> str:
        tr = traces.get("Z") or traces.get("R") or traces.get("T")
        if tr is None:
            return "No metadata"
        parts: list[str] = [f"Start: {tr.stats.starttime.isoformat()}"]
        if hasattr(tr.stats, "sac"):
            sac = tr.stats.sac
            if getattr(sac, "gcarc", None) is not None:
                parts.append(f"Dist: {float(sac.gcarc):.2f} deg")
            elif getattr(sac, "dist", None) is not None:
                parts.append(f"Dist: {float(sac.dist)/111.19:.2f} deg")
            if getattr(sac, "az", None) is not None and getattr(sac, "baz", None) is not None:
                parts.append(f"Az/Baz: {float(sac.az):.1f}/{float(sac.baz):.1f}")
        return " | ".join(parts)

    def _draw_trace_canvas(self, canvas: tk.Canvas, tr) -> None:
        w = int(canvas["width"])
        h = int(canvas["height"])
        data = tr.data
        if len(data) == 0:
            canvas.create_text(w // 2, h // 2, text="Empty")
            return

        max_points = max(50, w - 10)
        step = max(1, len(data) // max_points)
        sampled_raw = data[::step]
        sampled: list[float] = []
        for v in sampled_raw:
            try:
                fv = float(v)
            except Exception:
                fv = float("nan")
            sampled.append(fv)

        x_left = 24
        x_right = w - 6
        y_top = 6
        y_bottom = h - 18
        y_center = (y_top + y_bottom) / 2.0
        amp = (y_bottom - y_top) * 0.45
        x_span = max(1, x_right - x_left)
        n = len(sampled)

        # Axes: amplitude (left) and time (bottom).
        canvas.create_line(x_left, y_top, x_left, y_bottom, fill="#c8c8c8")
        canvas.create_line(x_left, y_bottom, x_right, y_bottom, fill="#c8c8c8")
        canvas.create_text(2, y_top, text="1", anchor="nw", fill="#666666")
        canvas.create_text(2, y_center, text="0", anchor="w", fill="#666666")
        canvas.create_text(2, y_bottom - 2, text="-1", anchor="sw", fill="#666666")
        canvas.create_text(x_left, h - 2, text="0", anchor="sw", fill="#666666")
        canvas.create_text(x_right, h - 2, text=f"{tr.stats.npts * tr.stats.delta:.0f}s", anchor="se", fill="#666666")

        segment: list[float] = []
        for i, val in enumerate(sampled):
            x = x_left + (i / max(1, n - 1)) * x_span
            if not math.isfinite(val):
                if len(segment) >= 4:
                    canvas.create_line(*segment, fill="lightgray", width=1.0)
                segment = []
                continue
            y = y_center - val * amp
            segment.extend([x, y])
        if len(segment) >= 4:
            canvas.create_line(*segment, fill="lightgray", width=1.0)
        canvas.create_line(x_left, y_center, x_right, y_center, fill="#e8e8e8")
        self._draw_taup_markers(canvas, tr, x_left, x_right, y_top, y_bottom)

    def _draw_taup_markers(self, canvas: tk.Canvas, tr, x_left: int, x_right: int, y_top: int, y_bottom: int) -> None:
        if self.origin_time_utc is None:
            return
        arrivals = self._predict_p_s_times(tr)
        if arrivals is None:
            return
        p_time, s_time = arrivals
        duration = float(tr.stats.npts) * float(tr.stats.delta)
        origin_offset = float(self.origin_time_utc - tr.stats.starttime)

        if p_time is not None:
            p_rel = origin_offset + p_time
            self._draw_marker_if_visible(
                canvas, p_rel, duration, x_left, x_right, y_top, y_bottom, "#1f77b4", "P"
            )
        if s_time is not None:
            s_rel = origin_offset + s_time
            self._draw_marker_if_visible(
                canvas, s_rel, duration, x_left, x_right, y_top, y_bottom, "#ff7f0e", "S"
            )

    def _draw_marker_if_visible(
        self,
        canvas: tk.Canvas,
        t_rel: float,
        duration: float,
        x_left: int,
        x_right: int,
        y_top: int,
        y_bottom: int,
        color: str,
        label: str,
    ) -> None:
        if duration <= 0:
            return
        if t_rel < 0:
            x = x_left
        elif t_rel > duration:
            x = x_right
        else:
            frac = t_rel / duration
            x = x_left + frac * (x_right - x_left)
        canvas.create_line(x, y_top, x, y_bottom, fill=color, dash=(4, 3), width=1.8)
        canvas.create_text(x + 2, y_top + 2, text=label, anchor="nw", fill=color)

    def _predict_p_s_times(self, tr) -> tuple[float | None, float | None] | None:
        depth_km = 0.0
        dist_deg = None
        if hasattr(tr.stats, "sac"):
            sac = tr.stats.sac
            depth_km = float(getattr(sac, "evdp", 0.0) or 0.0)
            if getattr(sac, "gcarc", None) is not None:
                dist_deg = float(sac.gcarc)
            elif getattr(sac, "dist", None) is not None:
                dist_deg = float(sac.dist) / 111.19

            if dist_deg is None and all(
                getattr(sac, k, None) is not None for k in ("evla", "evlo", "stla", "stlo")
            ):
                try:
                    from obspy.geodetics import gps2dist_azimuth

                    dist_m, _az, _baz = gps2dist_azimuth(
                        float(sac.evla),
                        float(sac.evlo),
                        float(sac.stla),
                        float(sac.stlo),
                    )
                    dist_deg = dist_m / (6371000.0 * 3.141592653589793 / 180.0)
                except Exception:
                    dist_deg = None

        if dist_deg is None:
            return None
        model_name = self.setup_tab.velocity_model_var.get().strip() or "ak135"
        key = (model_name, round(depth_km, 3), round(dist_deg, 3))
        if key in self._taup_cache:
            return self._taup_cache[key]

        if self._taup_model is None or self._taup_model_name != model_name:
            try:
                from obspy.taup import TauPyModel
                self._taup_model = TauPyModel(model=model_name)
                self._taup_model_name = model_name
            except Exception:
                return None

        try:
            p_arr = self._taup_model.get_travel_times(
                source_depth_in_km=depth_km,
                distance_in_degree=dist_deg,
                phase_list=["P"],
            )
            s_arr = self._taup_model.get_travel_times(
                source_depth_in_km=depth_km,
                distance_in_degree=dist_deg,
                phase_list=["S"],
            )
            p_time = float(p_arr[0].time) if p_arr else None
            s_time = float(s_arr[0].time) if s_arr else None
            self._taup_cache[key] = (p_time, s_time)
            return p_time, s_time
        except Exception:
            return None

    def _toggle_station(self, station: str, enabled: bool) -> None:
        if enabled:
            self.selected_stations.add(station)
        else:
            self.selected_stations.discard(station)
        self.app_state.selected_stations = set(self.selected_stations)
        self._refresh_selected_list()

    def _refresh_selected_list(self) -> None:
        self.selected_list.delete(0, tk.END)
        for station in sorted(self.selected_stations):
            self.selected_list.insert(tk.END, station)

    def _select_all(self) -> None:
        self.selected_stations = set(self.station_keys)
        for key, var in self.station_check_vars.items():
            var.set(True)
        self.app_state.selected_stations = set(self.selected_stations)
        self._refresh_selected_list()

    def _select_none(self) -> None:
        self.selected_stations.clear()
        for key, var in self.station_check_vars.items():
            var.set(False)
        self.app_state.selected_stations = set(self.selected_stations)
        self._refresh_selected_list()


class RecordSectionSubtab(ttk.Frame):
    def __init__(self, master: tk.Misc, waveform_tab: WaveformSelectionSubtab) -> None:
        super().__init__(master)
        self.waveform_tab = waveform_tab
        self._has_mpl = False
        self._build_layout()

    def _build_layout(self) -> None:
        frm = ttk.LabelFrame(self, text="Record Section")
        frm.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        controls = ttk.Frame(frm)
        controls.pack(fill=tk.X, padx=6, pady=4)

        self.plot_mode_var = tk.StringVar(value="distance_deg")
        self.scale_factor_var = tk.StringVar(value="1.0")
        ttk.Label(controls, text="Y mode").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Combobox(
            controls,
            textvariable=self.plot_mode_var,
            values=["index", "distance_deg"],
            width=14,
            state="readonly",
        ).pack(side=tk.LEFT)
        ttk.Label(controls, text="Scale factor").pack(side=tk.LEFT, padx=(12, 6))
        ttk.Entry(controls, textvariable=self.scale_factor_var, width=8).pack(side=tk.LEFT)
        ttk.Button(controls, text="Redraw", command=self.draw_record_sections).pack(side=tk.LEFT, padx=10)

        self.status_var = tk.StringVar(value="Open this tab after selecting stations in Data Selection.")
        ttk.Label(frm, textvariable=self.status_var).pack(anchor="w", padx=6, pady=4)

        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except Exception as exc:
            ttk.Label(frm, text=f"Matplotlib unavailable: {exc}").pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
            return

        self._has_mpl = True
        self.FigureCanvasTkAgg = FigureCanvasTkAgg
        self.figure = Figure(figsize=(10.5, 4.8), dpi=100)
        self.axes = [
            self.figure.add_subplot(1, 3, 1),
            self.figure.add_subplot(1, 3, 2),
            self.figure.add_subplot(1, 3, 3),
        ]
        self.figure.tight_layout()

        self.canvas = self.FigureCanvasTkAgg(self.figure, master=frm)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def draw_record_sections(self) -> None:
        if not self._has_mpl:
            return
        if self.waveform_tab.source_stream is None:
            self.status_var.set("No waveforms loaded. Load waveforms in Data Selection first.")
            return

        st = self.waveform_tab._build_filtered_stream()
        if st is None:
            return

        selected = set(self.waveform_tab.selected_stations)
        if not selected:
            self.status_var.set("No stations selected.")
            for ax, comp in zip(self.axes, ["Z", "R", "T"]):
                ax.clear()
                ax.set_title(comp)
            self.canvas.draw_idle()
            return

        by_station: dict[str, list[object]] = {}
        for tr in st:
            skey = _station_key(tr)
            if skey in selected:
                by_station.setdefault(skey, []).append(tr)

        station_components = {k: _station_components(v) for k, v in by_station.items()}

        mode = self.plot_mode_var.get().strip()
        if mode not in {"index", "distance_deg"}:
            mode = "index"

        if mode == "distance_deg":
            order = sorted(
                station_components.keys(),
                key=lambda k: (
                    _trace_distance_deg(
                        station_components[k].get("Z") or station_components[k].get("R") or station_components[k].get("T")
                    ),
                    k,
                ),
            )
        else:
            order = sorted(station_components.keys())

        try:
            scale = float(self.scale_factor_var.get())
        except ValueError:
            scale = 1.0
        if scale <= 0:
            scale = 1.0

        for ax, comp in zip(self.axes, ["Z", "R", "T"]):
            ax.clear()
            p_curve: list[tuple[float, float]] = []
            s_curve: list[tuple[float, float]] = []
            for idx, station in enumerate(order):
                tr = station_components[station].get(comp)
                if tr is None:
                    continue
                baseline = idx if mode == "index" else _trace_distance_deg(tr)
                y = tr.data * scale + baseline
                ax.plot(tr.times(), y, color="black", linewidth=0.5)

                if self.waveform_tab.origin_time_utc is not None:
                    arrivals = self.waveform_tab._predict_p_s_times(tr)
                    if arrivals is not None:
                        p_time, s_time = arrivals
                        origin_offset = float(self.waveform_tab.origin_time_utc - tr.stats.starttime)
                        if p_time is not None:
                            p_curve.append((origin_offset + p_time, baseline))
                        if s_time is not None:
                            s_curve.append((origin_offset + s_time, baseline))

            if len(p_curve) >= 2:
                p_curve.sort(key=lambda x: x[1])
                ax.plot(
                    [x for x, _ in p_curve],
                    [y for _, y in p_curve],
                    linestyle="--",
                    color="#1f77b4",
                    linewidth=1.4,
                    label="P pred",
                    zorder=5,
                )
            if len(s_curve) >= 2:
                s_curve.sort(key=lambda x: x[1])
                ax.plot(
                    [x for x, _ in s_curve],
                    [y for _, y in s_curve],
                    linestyle="--",
                    color="#ff7f0e",
                    linewidth=1.4,
                    label="S pred",
                    zorder=5,
                )

            ax.set_title(f"{comp} ({len(order)} stations)")
            if mode == "index":
                ax.set_ylabel("Trace index")
            else:
                ax.set_ylabel("Epicentral distance (deg)")
            ax.set_xlabel("Time (s)")
            ax.grid(True, color="#e0e0e0", linewidth=0.5)
            if len(p_curve) >= 2 or len(s_curve) >= 2:
                ax.legend(loc="upper right", fontsize=8)

        self.figure.tight_layout()
        self.canvas.draw_idle()
        self.status_var.set(f"Plotted {len(order)} selected stations in record section mode='{mode}'.")


_FitSource = tuple[Path, Path, tuple[tuple[int, int] | None, ...]]


class InversionResultsSubtab(ttk.Frame):
    _STATION_FIT_GROUPS = {
        "Regional": (("Z", "Regional_z"), ("R", "Regional_r"), ("T", "Regional_t")),
        "Surface waves": (("Rayleigh Z", "Rayleigh_z"), ("Love T", "Love_t")),
        "P waves": (("Z", "Pz"), ("R", "Pr")),
        "S waves": (("Z", "Sz"), ("R", "Sr"), ("T", "St")),
    }

    def __init__(self, master: tk.Misc, app_state: AppState, setup_tab: InversionSetupSubtab, inverter: InversionEngine) -> None:
        super().__init__(master)
        self.app_state = app_state
        self.setup_tab = setup_tab
        self.inverter = inverter
        self.appraiser = WaveformAppraiser(inverter)
        self.station_windows: dict[str, dict[str, Path]] = {}
        self.fit_dataset: WaveformFitDataset | None = None
        self.fit_manual_shifts: dict[tuple[str, str], float] = {}
        self.fit_excluded_keys: set[tuple[str, str]] = set()
        self.fit_artists: dict[object, dict[str, object]] = {}
        self.fit_axes: dict[object, object] = {}
        self.fit_axis_records: dict[object, list[WaveformFitRecord]] = {}
        self.fit_cell_annotations: dict[tuple[str, str], object] = {}
        self.fit_cell_records: dict[
            tuple[str, str],
            WaveformFitRecord,
        ] = {}
        self.fit_station_page = 0
        self.fit_selected_key: tuple[str, str] | None = None
        self.fit_drag_state: dict[str, object] | None = None
        self._fit_source: _FitSource | None = None
        self._last_fit_attempt: _FitSource | None = None
        self._loaded_window_source: _FitSource | None = None
        self._record_section_figure: RecordSectionFigure | None = None
        self._appraisal_queue: Queue | None = None
        self._full_mt_queue: Queue | None = None
        self._pdf_report_queue: Queue | None = None
        self._build_layout()

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        results_header = ttk.Frame(self)
        results_header.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=12,
            pady=8,
        )
        results_header.columnconfigure(0, weight=1)
        self.solution_var = tk.StringVar(
            value=(
                "Run an inversion or open a saved project to inspect its waveform fits."
            )
        )
        summary = ttk.Frame(results_header)
        summary.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Label(
            summary,
            textvariable=self.solution_var,
            justify=tk.LEFT,
            wraplength=940,
        ).pack(fill=tk.X)
        self.pdf_report_button = ttk.Button(
            summary, text="Make Pretty PDF Report",
            command=self._start_pdf_report, state="disabled",
        )
        self.pdf_report_button.pack(anchor=tk.W, pady=(8, 0))
        self._build_result_beachball(results_header)

        self.results_notebook = ttk.Notebook(self)
        self.results_notebook.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=8,
            pady=(0, 8),
        )
        self.appraisal_tab = ttk.Frame(self.results_notebook)
        self.metrics_tab = ttk.Frame(self.results_notebook)
        self.windowed_tab = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.appraisal_tab, text="Waveform Fits")
        self.results_notebook.add(self.metrics_tab, text="Fit Metrics")
        self.results_notebook.add(self.windowed_tab, text="Windowed Data")

        window_controls = ttk.Frame(self.windowed_tab, padding=(6, 6))
        window_controls.pack(fill=tk.X)
        ttk.Button(
            window_controls,
            text="Reload Windowed Data",
            command=self._load_windowed_data,
        ).pack(side=tk.LEFT)
        self.status_var = tk.StringVar(value="No windowed data loaded.")
        ttk.Label(
            window_controls,
            textvariable=self.status_var,
        ).pack(side=tk.LEFT, padx=10)

        body = ttk.LabelFrame(self.windowed_tab, text="Windowed Data By Station")
        body.pack(fill=tk.BOTH, expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)

        self.scroll_canvas = tk.Canvas(body)
        self.scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.scroll_canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.scroll_canvas.configure(yscrollcommand=scrollbar.set)

        self.station_container = ttk.Frame(self.scroll_canvas)
        self.container_window = self.scroll_canvas.create_window((0, 0), window=self.station_container, anchor="nw")
        self.station_container.bind("<Configure>", self._on_station_container_configure)
        self.scroll_canvas.bind("<Configure>", self._on_canvas_configure)
        self._build_appraisal_layout()
        self._build_fit_metrics_layout()
        self.results_notebook.bind("<<NotebookTabChanged>>", self._on_results_view_changed)

    def _build_result_beachball(self, master: tk.Misc) -> None:
        host = ttk.Frame(master, width=350, height=145)
        host.grid(row=0, column=1, sticky="e")
        host.grid_propagate(False)
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except Exception as exc:
            self.result_beachball_has_mpl = False
            ttk.Label(
                host,
                text=f"Mechanism plot unavailable:\n{exc}",
                justify=tk.CENTER,
            ).pack(fill=tk.BOTH, expand=True)
            return

        self.result_beachball_has_mpl = True
        self.result_beachball_figure = Figure(
            figsize=(3.5, 1.4),
            dpi=100,
        )
        self.result_dc_axis = self.result_beachball_figure.add_subplot(1, 2, 1)
        self.result_full_mt_axis = (
            self.result_beachball_figure.add_subplot(1, 2, 2)
        )
        # Retain the old name for small external GUI test helpers.
        self.result_beachball_axis = self.result_dc_axis
        self.result_beachball_canvas = FigureCanvasTkAgg(
            self.result_beachball_figure,
            master=host,
        )
        self.result_beachball_canvas.get_tk_widget().pack(
            fill=tk.BOTH,
            expand=True,
        )
        self._clear_result_beachball("No solution")

    def _clear_result_beachball(self, message: str) -> None:
        if not getattr(self, "result_beachball_has_mpl", False):
            return
        self._clear_result_mechanism_axis(
            self.result_dc_axis,
            message,
            "Best DC",
        )
        self._clear_result_mechanism_axis(
            self.result_full_mt_axis,
            message,
            "Full MT",
        )
        self.result_beachball_figure.tight_layout(pad=0.15)
        self.result_beachball_canvas.draw_idle()

    @staticmethod
    def _clear_result_mechanism_axis(
        axis: object,
        message: str,
        title: str,
    ) -> None:
        axis.clear()
        axis.set_title(
            title,
            fontsize=9,
            fontweight="bold",
            pad=1,
        )
        axis.text(
            0.5,
            0.5,
            message,
            transform=axis.transAxes,
            ha="center",
            va="center",
            color="#777777",
            fontsize=8,
        )
        axis.set_axis_off()

    @staticmethod
    def _result_focal_mechanism(
        solution: dict[str, object],
    ) -> tuple[list[float], str]:
        sdr_keys = ("strike_deg", "dip_deg", "rake_deg")
        if all(key in solution for key in sdr_keys):
            strike, dip, rake = (
                float(solution[key])
                for key in sdr_keys
            )
            return (
                [strike, dip, rake],
                f"{strike:.0f}/{dip:.0f}/{rake:.0f}",
            )

        tensor_keys = (
            "m_rr",
            "m_tt",
            "m_pp",
            "m_rt",
            "m_rp",
            "m_tp",
        )
        if all(key in solution for key in tensor_keys):
            return (
                [float(solution[key]) for key in tensor_keys],
                "Full MT",
            )
        raise ValueError(
            "Solution has neither strike/dip/rake nor a complete moment tensor."
        )

    def _draw_result_beachball(
        self,
        solution: dict[str, object],
        *,
        target: str = "dc",
        title: str | None = None,
    ) -> None:
        if not getattr(self, "result_beachball_has_mpl", False):
            return
        if target == "full_mt":
            axis = self.result_full_mt_axis
            default_title = "Full MT"
        else:
            axis = self.result_dc_axis
            default_title = "Best DC"
        axis.clear()
        try:
            _, caption = self._result_focal_mechanism(solution)
            draw_focal_mechanism(axis, solution)
        except Exception as exc:
            self._clear_result_mechanism_axis(
                axis,
                f"Plot failed.\n{exc}",
                title or default_title,
            )
            self.result_beachball_canvas.draw_idle()
            return

        axis.set_ylim(-1.42, 1.05)
        axis.set_aspect("equal")
        axis.set_title(
            title or default_title,
            fontsize=9,
            fontweight="bold",
            pad=1,
        )
        axis.text(
            0.0,
            -1.12,
            caption,
            ha="center",
            va="top",
            fontsize=8,
        )
        axis.set_axis_off()
        self.result_beachball_figure.tight_layout(pad=0.15)
        self.result_beachball_canvas.draw_idle()

    def _build_appraisal_layout(self) -> None:
        self.appraisal_tab.columnconfigure(0, weight=1)
        self.appraisal_tab.rowconfigure(2, weight=1)

        controls = ttk.Frame(self.appraisal_tab, padding=(6, 6))
        controls.grid(row=0, column=0, sticky="ew")
        self.build_fit_button = ttk.Button(
            controls,
            text="Reload Fits",
            command=lambda: self.load_saved_results(reload_fits=True),
        )
        self.build_fit_button.grid(row=0, column=0, padx=(0, 8), pady=2)
        ttk.Button(
            controls, text="Open Record Sections", command=self._open_record_sections,
        ).grid(row=1, column=0, padx=(0, 8), pady=2)

        self.fit_view_var = tk.StringVar(value="station by station")
        ttk.Label(controls, text="View").grid(
            row=0,
            column=1,
            padx=(4, 3),
            pady=2,
        )
        self.fit_view_box = ttk.Combobox(
            controls,
            textvariable=self.fit_view_var,
            values=[
                "station by station",
                "single phase",
                "all record sections",
            ],
            width=18,
            state="readonly",
        )
        self.fit_view_box.grid(row=0, column=2, padx=(0, 8), pady=2)
        self.fit_view_box.bind(
            "<<ComboboxSelected>>",
            lambda _: self._on_fit_view_changed(),
        )

        self.fit_phase_var = tk.StringVar(value="")
        ttk.Label(controls, text="Windows").grid(
            row=0, column=3, padx=(4, 3), pady=2,
        )
        self.fit_phase_box = ttk.Combobox(
            controls, textvariable=self.fit_phase_var, width=14, state="disabled",
        )
        self.fit_group_var = tk.StringVar(value="")
        self.fit_group_box = ttk.Combobox(
            controls, textvariable=self.fit_group_var, width=14, state="disabled",
        )
        for box in (self.fit_phase_box, self.fit_group_box):
            box.grid(row=0, column=4, padx=(0, 8), pady=2)
            box.bind("<<ComboboxSelected>>", lambda _: self._reset_fit_station_page())
        self.fit_phase_box.grid_remove()

        self.fit_y_mode_var = tk.StringVar(value="distance_deg")
        ttk.Label(controls, text="Y order").grid(
            row=0,
            column=5,
            padx=(4, 3),
            pady=2,
        )
        order_box = ttk.Combobox(
            controls,
            textvariable=self.fit_y_mode_var,
            values=["distance_deg", "index"],
            width=12,
            state="readonly",
        )
        order_box.grid(row=0, column=6, padx=(0, 8), pady=2)
        order_box.bind("<<ComboboxSelected>>", lambda _: self._draw_waveform_fits())

        self.fit_scale_var = tk.StringVar(value="1.0")
        ttk.Label(controls, text="Scale").grid(
            row=0,
            column=7,
            padx=(4, 3),
            pady=2,
        )
        ttk.Entry(
            controls,
            textvariable=self.fit_scale_var,
            width=7,
        ).grid(row=0, column=8, padx=(0, 8), pady=2)

        self.fit_stride_var = tk.StringVar(value="1")
        ttk.Label(controls, text="Stride").grid(
            row=0,
            column=9,
            padx=(4, 3),
            pady=2,
        )
        ttk.Entry(
            controls,
            textvariable=self.fit_stride_var,
            width=6,
        ).grid(row=0, column=10, padx=(0, 8), pady=2)

        self.fit_start_var = tk.StringVar(value="0")
        ttk.Label(controls, text="Start (s)").grid(
            row=1,
            column=1,
            padx=(4, 3),
            pady=2,
        )
        ttk.Entry(
            controls,
            textvariable=self.fit_start_var,
            width=8,
        ).grid(row=1, column=2, padx=(0, 8), pady=2)
        self.fit_duration_var = tk.StringVar(value="")
        ttk.Label(controls, text="Duration (s)").grid(
            row=1,
            column=3,
            padx=(4, 3),
            pady=2,
        )
        ttk.Entry(
            controls,
            textvariable=self.fit_duration_var,
            width=8,
        ).grid(row=1, column=4, padx=(0, 8), pady=2)

        self.fit_drag_enabled_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls,
            text="Drag synthetics horizontally",
            variable=self.fit_drag_enabled_var,
        ).grid(row=1, column=5, columnspan=2, padx=(4, 8), pady=2)
        ttk.Button(
            controls,
            text="Redraw",
            command=self._draw_waveform_fits,
        ).grid(row=1, column=7, padx=4, pady=2)
        ttk.Button(
            controls,
            text="Reset Selected",
            command=self._reset_selected_fit_shift,
        ).grid(row=1, column=8, padx=4, pady=2)
        ttk.Button(
            controls,
            text="Reset All",
            command=self._reset_all_fit_shifts,
        ).grid(row=1, column=9, padx=4, pady=2)
        ttk.Button(
            controls,
            text="Save Shifts",
            command=self._save_fit_shifts,
        ).grid(row=1, column=10, padx=4, pady=2)

        self.fit_rows_per_page_var = tk.StringVar(value="8")
        ttk.Label(controls, text="Stations/page").grid(
            row=2,
            column=1,
            padx=(4, 3),
            pady=2,
        )
        rows_entry = ttk.Entry(
            controls,
            textvariable=self.fit_rows_per_page_var,
            width=8,
        )
        rows_entry.grid(row=2, column=2, padx=(0, 8), pady=2)
        rows_entry.bind("<Return>", lambda _: self._reset_fit_station_page())
        ttk.Button(
            controls,
            text="Previous Stations",
            command=lambda: self._change_fit_station_page(-1),
        ).grid(row=2, column=3, columnspan=2, padx=4, pady=2)
        self.fit_page_var = tk.StringVar(value="No station page loaded")
        ttk.Label(
            controls,
            textvariable=self.fit_page_var,
            anchor=tk.CENTER,
        ).grid(row=2, column=5, columnspan=3, sticky="ew", padx=8, pady=2)
        ttk.Button(
            controls,
            text="Next Stations",
            command=lambda: self._change_fit_station_page(1),
        ).grid(row=2, column=8, columnspan=2, padx=4, pady=2)

        self.fit_cc_threshold_var = tk.StringVar(value="0.5")
        ttk.Label(controls, text="CC threshold").grid(
            row=3,
            column=1,
            padx=(4, 3),
            pady=2,
        )
        ttk.Entry(
            controls,
            textvariable=self.fit_cc_threshold_var,
            width=8,
        ).grid(row=3, column=2, padx=(0, 8), pady=2)
        ttk.Button(
            controls,
            text="Remove on CC threshold",
            command=self._apply_fit_cc_threshold,
        ).grid(
            row=3,
            column=3,
            columnspan=2,
            padx=4,
            pady=2,
        )
        self.fit_selection_var = tk.StringVar(
            value="Selected 0 | Removed 0"
        )
        ttk.Label(
            controls,
            textvariable=self.fit_selection_var,
            anchor=tk.CENTER,
        ).grid(
            row=3,
            column=5,
            columnspan=3,
            sticky="ew",
            padx=8,
            pady=2,
        )
        self.full_mt_button = ttk.Button(
            controls,
            text="Perform Full Moment Tensor Inversion",
            state="disabled",
            command=self._start_full_mt_inversion,
        )
        self.full_mt_button.grid(
            row=3,
            column=8,
            columnspan=3,
            padx=4,
            pady=2,
        )

        self.fit_status_var = tk.StringVar(
            value=(
                "Open a saved inversion to see observed and synthetic waveforms."
            )
        )
        fit_status = ttk.Label(
            self.appraisal_tab, textvariable=self.fit_status_var, justify=tk.LEFT,
        )
        fit_status.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 5))
        self.appraisal_tab.bind(
            "<Configure>",
            lambda event: fit_status.configure(wraplength=max(100, event.width - 20)),
        )

        plot_frame = ttk.Frame(self.appraisal_tab)
        plot_frame.grid(row=2, column=0, sticky="nsew")
        try:
            from matplotlib.backends.backend_tkagg import (
                FigureCanvasTkAgg,
                NavigationToolbar2Tk,
            )
            from matplotlib.figure import Figure
        except Exception as exc:
            self.fit_has_mpl = False
            ttk.Label(
                plot_frame,
                text=f"Matplotlib unavailable: {exc}",
            ).pack(fill=tk.BOTH, expand=True)
            return

        self.fit_has_mpl = True
        self.fit_figure = Figure(figsize=(11.5, 6.2), dpi=100)
        self.fit_axis = self.fit_figure.add_subplot(1, 1, 1)
        self.fit_axes = {"": self.fit_axis}
        self.fit_axis.set_title("No waveform fits loaded")
        self.fit_canvas = FigureCanvasTkAgg(
            self.fit_figure,
            master=plot_frame,
        )
        self.fit_toolbar = NavigationToolbar2Tk(
            self.fit_canvas,
            plot_frame,
            pack_toolbar=False,
        )
        self.fit_toolbar.update()
        self.fit_toolbar.pack(fill=tk.X)
        self.fit_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.fit_canvas.mpl_connect("pick_event", self._on_fit_pick)
        self.fit_canvas.mpl_connect(
            "motion_notify_event",
            self._on_fit_drag,
        )
        self.fit_canvas.mpl_connect(
            "button_release_event",
            self._on_fit_release,
        )
        self.fit_canvas.draw()

    def _build_fit_metrics_layout(self) -> None:
        self.metrics_tab.columnconfigure(0, weight=1)
        self.metrics_tab.rowconfigure(1, weight=1)
        self.fit_metrics_summary_var = tk.StringVar(value="No waveform fits loaded.")
        ttk.Label(self.metrics_tab, textvariable=self.fit_metrics_summary_var).grid(
            row=0, column=0, sticky="ew", padx=10, pady=8,
        )
        self.fit_metrics = ttk.Treeview(
            self.metrics_tab, show="headings", selectmode="browse",
            columns=("station", "window", "distance", "azimuth", "shift", "cc", "vr", "selection"),
        )
        headings = ("Station", "Window", "Distance (°)", "Azimuth (°)", "Shift (s)", "CC", "VR (%)", "Selection")
        widths = (150, 125, 95, 95, 85, 75, 85, 110)
        for column, label, width in zip(self.fit_metrics["columns"], headings, widths):
            self.fit_metrics.heading(
                column, text=label, command=lambda name=column: self._sort_fit_metrics(name),
            )
            self.fit_metrics.column(column, width=width, anchor=tk.CENTER, stretch=True)
        self.fit_metrics.grid(row=1, column=0, sticky="nsew", padx=(8, 0))
        scrollbar = ttk.Scrollbar(self.metrics_tab, orient=tk.VERTICAL, command=self.fit_metrics.yview)
        scrollbar.grid(row=1, column=1, sticky="ns", padx=(0, 8))
        self.fit_metrics.configure(yscrollcommand=scrollbar.set)
        self.fit_metrics.bind("<Double-1>", self._inspect_fit_metric)
        self.fit_metrics.bind("<Return>", self._inspect_fit_metric)
        ttk.Button(self.metrics_tab, text="Show Selected Fit", command=self._inspect_fit_metric).grid(
            row=2, column=0, sticky="w", padx=8, pady=8,
        )
        self._fit_metrics_order = ("distance", False)
        self._fit_metrics_records: dict[str, WaveformFitRecord] = {}
        self._fit_metrics_values: dict[str, dict[str, str | float]] = {}

    def _on_results_view_changed(self, _: object) -> None:
        selected = self.results_notebook.select()
        if selected == str(self.windowed_tab):
            if self._loaded_window_source != self._fit_source or self._fit_source is None:
                self._load_windowed_data()
        elif selected == str(self.metrics_tab):
            self._refresh_fit_metrics()

    def _refresh_fit_metrics(self) -> None:
        dataset = self.fit_dataset
        children = self.fit_metrics.get_children()
        if children:
            self.fit_metrics.delete(*children)
        self._fit_metrics_records.clear()
        self._fit_metrics_values.clear()
        if dataset is None:
            self.fit_metrics_summary_var.set(self.fit_status_var.get())
            return

        selected = self._selected_fit_keys()
        for record in dataset.records:
            key = (record.station, record.phase)
            shift = self._fit_total_shift(record)
            cc = waveform_correlation(record, shift)
            vr = 100 * waveform_variance_reduction([record], self.fit_manual_shifts)
            selection = "Included" if key in selected else "Excluded"
            values = (
                record.station, record.phase, record.distance_deg, record.azimuth_deg,
                shift, cc, vr, selection,
            )
            row = (
                record.station, record.phase, f"{record.distance_deg:.2f}",
                f"{record.azimuth_deg:.0f}", f"{shift:+.2f}",
                f"{cc:.3f}" if math.isfinite(cc) else "—",
                f"{vr:.1f}" if math.isfinite(vr) else "—", selection,
            )
            item = self.fit_metrics.insert("", tk.END, values=row)
            self._fit_metrics_records[item] = record
            self._fit_metrics_values[item] = dict(zip(self.fit_metrics["columns"], values))

        fit_vr = waveform_variance_reduction(dataset.records, self.fit_manual_shifts)
        vr_label = f"{fit_vr:.1%}" if math.isfinite(fit_vr) else "unavailable"
        station_count = len({record.station for record in dataset.records})
        self.fit_metrics_summary_var.set(
            f"{station_count} stations · {len(dataset.records)} fits · "
            f"Reconstructed waveform VR {vr_label} · {len(selected)} selected for full MT"
        )
        self._sort_fit_metrics()

    def _sort_fit_metrics(self, column: str | None = None) -> None:
        current, descending = self._fit_metrics_order
        if column is not None:
            current, descending = column, column == current and not descending
            self._fit_metrics_order = (current, descending)
        items = self._fit_metrics_values
        sortable = [
            item for item, values in items.items()
            if not isinstance(values[current], float) or math.isfinite(values[current])
        ]
        sortable.sort(key=lambda item: items[item][current], reverse=descending)
        remaining = items.keys() - set(sortable)
        for index, item in enumerate(sortable + sorted(remaining)):
            self.fit_metrics.move(item, "", index)

    def _inspect_fit_metric(self, event: object = None) -> None:
        if getattr(event, "num", None) == 1:
            row = self.fit_metrics.identify_row(event.y)
            if not row:
                return
            self.fit_metrics.selection_set(row)
        selection = self.fit_metrics.selection()
        dataset = self.fit_dataset
        if not selection or dataset is None:
            return
        record = self._fit_metrics_records[selection[0]]
        group = next(
            name for name, columns in self._STATION_FIT_GROUPS.items()
            if any(phase == record.phase for _, phase in columns)
        )
        if self._record_section_figure is not None:
            self._close_record_sections(return_to_stations=False)
        self.fit_view_var.set("station by station")
        self.fit_group_var.set(group)
        self.fit_stride_var.set("1")
        self.fit_start_var.set("0")
        self.fit_duration_var.set("")
        self._configure_fit_window_selector()
        stations = self._fit_stations(dataset.records, self._station_fit_columns(dataset))
        self.fit_station_page = stations.index(record.station) // self._fit_rows_per_page()
        self.fit_selected_key = (record.station, record.phase)
        self.results_notebook.select(self.appraisal_tab)
        self._draw_waveform_fits()

    def _on_station_container_configure(self, _: object) -> None:
        self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.scroll_canvas.itemconfigure(self.container_window, width=event.width)

    def _start_build_waveform_fits(self, source: _FitSource) -> None:
        if not self.fit_has_mpl or self._appraisal_queue is not None or self._full_mt_queue is not None:
            return
        self._last_fit_attempt = source
        event_root, inversion_dir, stamps = source
        if stamps[0] is None:
            self.fit_status_var.set("Run an inversion to see waveform fits.")
            return
        missing = [
            filename for filename, stamp in zip(("config.json", "window_index.json"), stamps[1:])
            if stamp is None
        ]
        if missing:
            self.fit_status_var.set(f"Saved inversion files are missing ({', '.join(missing)}).")
            return
        try:
            config = json.loads((inversion_dir / "config.json").read_text(encoding="utf-8"))
            options = config.get("extra_options") or {}
            if str(options.get("forward_solver", "")).strip().lower() == "pyfk":
                # cysignals registers process signal handlers on first import.
                __import__("pyfk")
        except Exception as exc:
            self.fit_status_var.set(f"Could not prepare the saved forward model. {exc}")
            return

        queue: Queue = Queue()
        self._appraisal_queue = queue
        self.build_fit_button.state(["disabled"])
        self.full_mt_button.state(["disabled"])
        self.fit_status_var.set("Preparing the saved forward model…")

        def worker() -> None:
            try:
                dataset = self.appraiser.build(
                    event_root, inversion_dir=inversion_dir,
                    progress=lambda message: queue.put(("progress", message)),
                )
            except Exception as exc:
                queue.put(("error", exc))
                return
            queue.put(("result", dataset))

        Thread(target=worker, daemon=True).start()
        self.after(100, self._poll_waveform_fits, source)

    def _poll_waveform_fits(self, source: _FitSource) -> None:
        queue = self._appraisal_queue
        if queue is None:
            return
        latest_progress: object | None = None
        terminal: tuple[str, object] | None = None
        while True:
            try:
                kind, value = queue.get_nowait()
            except Empty:
                break
            if kind == "progress":
                latest_progress = value
            else:
                terminal = (kind, value)
                break
        if terminal is None:
            if latest_progress is not None and self._fit_source == source:
                self.fit_status_var.set(str(latest_progress))
            self.after(100, self._poll_waveform_fits, source)
            return

        self._appraisal_queue = None
        self.build_fit_button.state(["!disabled"])
        self.full_mt_button.state(["!disabled"] if self.fit_dataset else ["disabled"])
        if source != self._fit_source or source != self._current_fit_source():
            self.load_saved_results()
            return
        kind, value = terminal
        if kind == "error":
            self.fit_status_var.set(f"Could not build waveform fits: {value}")
        elif not isinstance(value, WaveformFitDataset):
            self.fit_status_var.set("Waveform appraisal returned no dataset.")
        else:
            if self.fit_dataset is None:
                self.fit_manual_shifts = load_appraisal_shifts(value.inversion_dir)
            for record in value.records:
                key = (record.station, record.phase)
                if key in self.fit_manual_shifts:
                    self.fit_manual_shifts[key] = (
                        record.limit_shift(record.initial_shift_s + self.fit_manual_shifts[key])
                        - record.initial_shift_s
                    )
            self.fit_dataset = value
            self.full_mt_button.state(["!disabled"])
            if self._pdf_report_queue is None:
                self.pdf_report_button.state(["!disabled"])
            phases = value.phases
            self.fit_phase_box.configure(values=phases)
            if self.fit_phase_var.get() not in phases:
                self.fit_phase_var.set(phases[0] if phases else "")
            groups = self._available_station_fit_groups(value)
            self.fit_group_box.configure(values=groups)
            if self.fit_group_var.get() not in groups:
                self.fit_group_var.set(groups[0] if groups else "")
            self._configure_fit_window_selector()
            self.fit_drag_state = None
            self._apply_fit_cc_threshold(redraw=False, notify=False)
            self._draw_waveform_fits()
            self.fit_status_var.set(
                f"{len(value.records)} waveform fits · {value.forward_solver} · "
                f"{value.source_depth_km:.1f} km depth · {value.waveform_units}"
                + (f" · {len(value.skipped)} skipped. {value.skipped[0]}" if value.skipped else "")
            )
        if self.results_notebook.select() == str(self.metrics_tab):
            self._refresh_fit_metrics()

    def _fit_cc_threshold(self) -> float:
        try:
            threshold = float(self.fit_cc_threshold_var.get())
        except ValueError:
            threshold = 0.5
        if not math.isfinite(threshold):
            threshold = 0.5
        threshold = min(1.0, max(-1.0, threshold))
        self.fit_cc_threshold_var.set(f"{threshold:g}")
        return threshold

    def _fit_total_shift(self, record: WaveformFitRecord) -> float:
        return record.initial_shift_s + float(
            self.fit_manual_shifts.get(
                (record.station, record.phase),
                0.0,
            )
        )

    def _selected_fit_keys(self) -> set[tuple[str, str]]:
        dataset = self.fit_dataset
        if dataset is None:
            return set()
        return {
            (record.station, record.phase)
            for record in dataset.records
            if (record.station, record.phase) not in self.fit_excluded_keys
        }

    def _update_fit_selection_status(self) -> None:
        dataset = self.fit_dataset
        total = len(dataset.records) if dataset is not None else 0
        removed = len(self.fit_excluded_keys)
        self.fit_selection_var.set(
            f"Selected {max(0, total - removed)} | Removed {removed}"
        )

    def _apply_fit_cc_threshold(
        self,
        *,
        redraw: bool = True,
        notify: bool = True,
    ) -> int:
        dataset = self.fit_dataset
        if dataset is None:
            self.fit_excluded_keys.clear()
            self._update_fit_selection_status()
            if notify:
                self.fit_status_var.set(
                    "Build waveform fits before applying a CC threshold."
                )
            return 0

        threshold = self._fit_cc_threshold()
        excluded: set[tuple[str, str]] = set()
        for record in dataset.records:
            correlation = waveform_correlation(
                record,
                self._fit_total_shift(record),
            )
            if not math.isfinite(correlation) or correlation < threshold:
                excluded.add((record.station, record.phase))
        self.fit_excluded_keys = excluded
        self.fit_selected_key = (
            None
            if self.fit_selected_key in excluded
            else self.fit_selected_key
        )
        self._update_fit_selection_status()
        if redraw:
            self._draw_waveform_fits()
        if notify:
            self.fit_status_var.set(
                f"Removed {len(excluded)} of {len(dataset.records)} "
                f"station-phase channels with CC < {threshold:.2f}. "
                "Change the threshold and press the button again to restore "
                "or remove channels."
            )
        return len(excluded)

    def _start_full_mt_inversion(self) -> None:
        dataset = self.fit_dataset
        source = self._fit_source
        if dataset is None or dataset.request is None or source is None:
            self.fit_status_var.set(
                "Build waveform fits before performing a full-MT inversion."
            )
            return
        if self._full_mt_queue is not None or self._appraisal_queue is not None:
            return
        if source != self._current_fit_source():
            self.load_saved_results()
            return

        selected = self._selected_fit_keys()
        if not selected:
            self.fit_status_var.set(
                "No channels remain after CC-threshold removal."
            )
            return
        shifts = {
            key: self._fit_total_shift(record)
            for record in dataset.records
            if (key := (record.station, record.phase)) in selected
        }
        margins = {
            (record.station, record.phase): record.synthetic_margin_samples for record in dataset.records
            if (record.station, record.phase) in selected
        }
        threshold = self._fit_cc_threshold()
        removed = sorted(self.fit_excluded_keys)
        selection_metadata = {
            "correlation_threshold": threshold,
            "selected_channel_count": len(selected),
            "removed_channel_count": len(removed),
            "removed_channels": [
                {"station": station, "window": phase}
                for station, phase in removed
            ],
            "alignment_source": (
                "Best-DC appraisal shifts plus saved/in-memory manual "
                "adjustments; only synthetics are shifted."
            ),
        }

        queue: Queue = Queue()
        self._full_mt_queue = queue
        self.full_mt_button.state(["disabled"])
        self.build_fit_button.state(["disabled"])
        self.fit_status_var.set(
            f"Building a full-MT G matrix from {len(selected)} retained "
            "station-phase channels..."
        )

        def worker() -> None:
            try:
                result = self.inverter.run_aligned_full_moment_tensor(
                    dataset.request,
                    dataset.inversion_dir,
                    window_shifts=shifts,
                    selected_windows=selected,
                    synthetic_margins=margins,
                    progress=lambda message: queue.put(
                        ("progress", message)
                    ),
                    forward_solver=dataset.forward_solver_instance,
                )
            except Exception as exc:
                queue.put(("error", exc))
                return
            queue.put(
                (
                    "result",
                    (
                        result,
                        selection_metadata,
                    ),
                )
            )

        Thread(target=worker, daemon=True).start()
        self.after(100, self._poll_full_mt_inversion, source)

    def _poll_full_mt_inversion(self, source: _FitSource) -> None:
        queue = self._full_mt_queue
        if queue is None:
            return
        latest_progress: object | None = None
        terminal: tuple[str, object] | None = None
        while True:
            try:
                kind, value = queue.get_nowait()
            except Empty:
                break
            if kind == "progress":
                latest_progress = value
            else:
                terminal = (kind, value)
                break
        if terminal is None:
            if latest_progress is not None and self._fit_source == source:
                self.fit_status_var.set(str(latest_progress))
            self.after(100, self._poll_full_mt_inversion, source)
            return

        self._full_mt_queue = None
        self.full_mt_button.state(["!disabled"])
        self.build_fit_button.state(["!disabled"])
        if source != self._fit_source or source != self._current_fit_source():
            self.load_saved_results()
            return
        kind, value = terminal
        if kind == "error":
            self.fit_status_var.set(f"Full-MT inversion failed: {value}")
            return
        if (
            not isinstance(value, tuple)
            or len(value) != 2
            or not isinstance(value[0], dict)
            or not isinstance(value[1], dict)
        ):
            self.fit_status_var.set(
                "Full-MT inversion returned an invalid result."
            )
            return

        result, selection_metadata = value
        result["channel_selection"] = selection_metadata
        results_path = source[1] / "results.json"
        try:
            payload = (
                json.loads(results_path.read_text(encoding="utf-8"))
                if results_path.exists()
                else {}
            )
            if not isinstance(payload, dict):
                payload = {}
            payload["appraisal_full_moment_tensor"] = result
            temporary = results_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
            temporary.replace(results_path)
        except Exception as exc:
            self.fit_status_var.set(
                f"Full MT solved but results could not be saved: {exc}"
            )
            return

        # This adds the full-MT summary beside the solution already plotted.
        self._fit_source = self._current_fit_source()
        self._last_fit_attempt = self._fit_source
        if self._loaded_window_source == source:
            self._loaded_window_source = self._fit_source
        self._load_result_summary(results_path)
        solution = result.get("solution", {})
        variance_reduction = (
            float(solution.get("variance_reduction", float("nan")))
            if isinstance(solution, dict)
            else float("nan")
        )
        self.fit_status_var.set(
            f"Saved the aligned full-MT inversion using "
            f"{result.get('waveform_count', 0)} channels; "
            f"variance reduction {variance_reduction * 100.0:.1f}%."
        )

    def _configure_fit_window_selector(self) -> None:
        view = self.fit_view_var.get()
        for box, applicable in (
            (self.fit_group_box, view == "station by station"),
            (self.fit_phase_box, view == "single phase"),
        ):
            if applicable:
                box.configure(state="readonly" if self.fit_dataset else "disabled")
                box.grid()
            else:
                box.grid_remove()

    def _on_fit_view_changed(self) -> None:
        if self.fit_view_var.get() == "station by station":
            self._close_record_sections(return_to_stations=False)
        self._configure_fit_window_selector()
        self._reset_fit_station_page()

    def _open_record_sections(self) -> None:
        if self.fit_dataset is None:
            self.fit_status_var.set("Load waveform fits to open record sections.")
            return
        if self.fit_view_var.get() == "station by station":
            self.fit_view_var.set("all record sections")
        self._on_fit_view_changed()
        if self._record_section_figure is not None:
            self._record_section_figure.lift()

    def _close_record_sections(self, *, return_to_stations: bool = True) -> None:
        view = self._record_section_figure
        self._record_section_figure = None
        if view is not None:
            self.fit_drag_state = None
            view.destroy()
        if return_to_stations:
            self.fit_view_var.set("station by station")
            self._configure_fit_window_selector()
            self._draw_waveform_fits()

    def _set_record_section_phase(self, phase: str) -> None:
        if phase == "All windows":
            self.fit_view_var.set("all record sections")
        else:
            self.fit_phase_var.set(phase)
            self.fit_view_var.set("single phase")
        self._on_fit_view_changed()

    def _reset_fit_station_page(self) -> None:
        self.fit_station_page = 0
        self._draw_waveform_fits()

    def _change_fit_station_page(self, delta: int) -> None:
        if self.fit_view_var.get() != "station by station":
            self.fit_status_var.set(
                "Station paging is available in station-by-station view."
            )
            return
        self.fit_station_page += int(delta)
        self._draw_waveform_fits()

    def _configure_fit_axes(self, phases: list[str]) -> None:
        self.fit_figure.clear()
        count = max(1, len(phases))
        if count <= 3:
            rows, columns = 1, count
        elif count <= 6:
            rows, columns = 2, 3
        else:
            columns = 3
            rows = int(math.ceil(count / columns))
        self.fit_axes = {}
        labels = phases or [""]
        for index, phase in enumerate(labels, start=1):
            self.fit_axes[phase] = self.fit_figure.add_subplot(
                rows,
                columns,
                index,
            )
        self.fit_axis = next(iter(self.fit_axes.values()))
        toolbar = getattr(self, "fit_toolbar", None)
        if toolbar is not None:
            toolbar.update()

    def _draw_waveform_fits(self) -> None:
        if not getattr(self, "fit_has_mpl", False):
            return
        dataset = self.fit_dataset
        if dataset is None:
            self._configure_fit_axes([""])
            self.fit_artists.clear()
            self.fit_axis_records.clear()
            self.fit_cell_records.clear()
            self.fit_cell_annotations.clear()
            self.fit_page_var.set("No station page loaded")
            self.fit_axis.set_axis_off()
            self.fit_axis.set_title("Waveform fits appear here for the saved solution")
            self.fit_canvas.draw_idle()
            return

        try:
            stride = max(1, int(round(float(self.fit_stride_var.get()))))
        except (OverflowError, ValueError):
            stride = 1
            self.fit_stride_var.set("1")
        try:
            scale_factor = float(self.fit_scale_var.get())
        except ValueError:
            scale_factor = 1.0
            self.fit_scale_var.set("1.0")
        if not math.isfinite(scale_factor) or scale_factor <= 0.0:
            scale_factor = 1.0
            self.fit_scale_var.set("1.0")
        mode = self.fit_y_mode_var.get().strip()
        if mode not in {"distance_deg", "index"}:
            mode = "distance_deg"
            self.fit_y_mode_var.set(mode)
        try:
            start_s = float(self.fit_start_var.get())
            if not math.isfinite(start_s):
                raise ValueError
        except ValueError:
            start_s = 0.0
            self.fit_start_var.set("0")
        duration_text = self.fit_duration_var.get().strip()
        try:
            duration_s = float(duration_text) if duration_text else None
        except ValueError:
            duration_s = None
            self.fit_duration_var.set("")
        if duration_s is not None and (
            not math.isfinite(duration_s) or duration_s <= 0.0
        ):
            duration_s = None
            self.fit_duration_var.set("")

        station_view = self.fit_view_var.get() == "station by station"
        if station_view:
            self._draw_station_fit_page(
                dataset,
                scale_factor=scale_factor,
                stride=stride,
                start_s=start_s,
                duration_s=duration_s,
            )
            self.fit_canvas.draw_idle()
            return

        all_sections = self.fit_view_var.get() == "all record sections"
        phases = (
            list(dataset.phases)
            if all_sections
            else [self.fit_phase_var.get().strip()]
        )
        phases = [phase for phase in phases if phase]
        if not phases:
            self.fit_status_var.set("No saved inversion record sections are available.")
            return

        view = self._record_section_figure
        if view is None:
            view = RecordSectionFigure(self)
            self._record_section_figure = view
            view.protocol("WM_DELETE_WINDOW", self._close_record_sections)
            view.phase_selector.bind(
                "<<ComboboxSelected>>", lambda _: self._set_record_section_phase(view.phase.get()),
            )
            view.save_button.configure(command=self._save_fit_shifts)
            view.canvas.mpl_connect("pick_event", lambda event: self._on_fit_pick(event, view))
            view.canvas.mpl_connect("motion_notify_event", lambda event: self._on_fit_drag(event, view))
            view.canvas.mpl_connect("button_release_event", lambda event: self._on_fit_release(event, view))
        view.phase_selector.configure(values=["All windows", *dataset.phases])
        view.phase.set("All windows" if all_sections else phases[0])

        self.fit_page_var.set("Record sections are open in a separate window")
        self.fit_drag_state = None
        axes = view.make_axes(phases, dataset)
        for phase, axis in axes.items():
            records = sorted(
                (record for record in dataset.records if record.phase == phase),
                key=lambda record: (record.distance_deg, record.station),
            )[::stride]
            view.axis_records[axis] = records
            if not records:
                axis.set_title(f"{phase} has no records")
                axis.set_axis_off()
                continue
            self._draw_fit_record_section(
                axis, records, scale_factor=scale_factor, mode=mode,
                start_s=start_s, duration_s=duration_s, artists=view.artists,
            )
        self._update_fit_title(view)
        view.figure.suptitle(
            f"{dataset.solution_label}  |  {dataset.forward_solver} · "
            f"{dataset.source_depth_km:g} km · {dataset.waveform_units}",
            fontsize=11,
        )
        view.canvas.draw_idle()

    def _available_station_fit_groups(self, dataset: WaveformFitDataset) -> list[str]:
        available = set(dataset.phases)
        return [
            name for name, columns in self._STATION_FIT_GROUPS.items()
            if any(phase in available for _, phase in columns)
        ]

    def _station_fit_columns(self, dataset: WaveformFitDataset) -> list[tuple[str, str]]:
        groups = self._available_station_fit_groups(dataset)
        if not groups:
            return []
        group_var = getattr(self, "fit_group_var", None)
        group = group_var.get() if group_var is not None else groups[0]
        if group not in groups:
            group = groups[0]
        return [
            (label, phase) for label, phase in self._STATION_FIT_GROUPS[group]
            if phase in dataset.phases
        ]

    @staticmethod
    def _fit_stations(
        records: list[WaveformFitRecord], columns: list[tuple[str, str]],
    ) -> list[str]:
        phases = {phase for _, phase in columns}
        distances = {
            record.station: record.distance_deg for record in records if record.phase in phases
        }
        return sorted(distances, key=lambda station: (distances[station], station))

    def _fit_rows_per_page(self) -> int:
        try:
            rows = int(round(float(self.fit_rows_per_page_var.get())))
        except (OverflowError, ValueError):
            rows = 8
        rows = min(20, max(1, rows))
        self.fit_rows_per_page_var.set(str(rows))
        return rows

    def _draw_station_fit_page(
        self,
        dataset: WaveformFitDataset,
        *,
        scale_factor: float,
        stride: int,
        start_s: float,
        duration_s: float | None,
    ) -> None:
        columns = self._station_fit_columns(dataset)
        phase_names = {phase for _, phase in columns}
        records = [
            record
            for record in dataset.records
            if record.phase in phase_names
        ]
        lookup = {
            (record.station, record.phase): record
            for record in records
        }
        station_meta: dict[str, WaveformFitRecord] = {}
        for record in records:
            station_meta.setdefault(record.station, record)
        stations = self._fit_stations(records, columns)[::stride]

        rows_per_page = self._fit_rows_per_page()
        page_count = max(
            1,
            int(math.ceil(len(stations) / rows_per_page)),
        )
        self.fit_station_page = min(
            page_count - 1,
            max(0, self.fit_station_page),
        )
        first = self.fit_station_page * rows_per_page
        page_stations = stations[first:first + rows_per_page]

        self.fit_figure.clear()
        self.fit_drag_state = None
        self.fit_artists.clear()
        self.fit_axes.clear()
        self.fit_axis_records.clear()
        self.fit_cell_annotations.clear()
        self.fit_cell_records.clear()
        self.fit_display_records = []

        if not page_stations:
            self.fit_axis = self.fit_figure.add_subplot(1, 1, 1)
            self.fit_axes[""] = self.fit_axis
            self.fit_axis.set_title(
                "No station/component waveform fits are available"
            )
            self.fit_page_var.set("No matching stations")
            return

        station_column = len(columns)
        grid = self.fit_figure.add_gridspec(
            len(page_stations) + 1,
            station_column + 1,
            height_ratios=[0.28] + [1.0] * len(page_stations),
            width_ratios=[1.0] * station_column + [0.34],
            hspace=0.10,
            wspace=0.08,
        )
        for column_index, (component, _) in enumerate(columns):
            header = self.fit_figure.add_subplot(grid[0, column_index])
            header.set_axis_off()
            header.text(
                0.5,
                0.2,
                component,
                transform=header.transAxes,
                ha="center",
                va="bottom",
                fontsize=16,
                fontweight="bold",
            )
        meta_header = self.fit_figure.add_subplot(grid[0, station_column])
        meta_header.set_axis_off()
        meta_header.text(
            0.0,
            0.2,
            "Station",
            transform=meta_header.transAxes,
            ha="left",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

        for row_index, station in enumerate(page_stations, start=1):
            representative = station_meta[station]
            for column_index, (_, phase) in enumerate(columns):
                axis = self.fit_figure.add_subplot(
                    grid[row_index, column_index]
                )
                axis.set_facecolor("white")
                key = (station, phase)
                record = lookup.get(key)
                self.fit_axes[key] = axis
                if record is None:
                    self._style_station_fit_axis(
                        axis,
                        start_s=start_s,
                        duration_s=duration_s,
                        maximum_time=start_s + 1.0,
                    )
                    axis.text(
                        0.5,
                        0.5,
                        "N/A",
                        transform=axis.transAxes,
                        ha="center",
                        va="center",
                        color="#a0a0a0",
                        fontsize=8,
                    )
                    continue
                self.fit_axis_records[axis] = [record]
                self.fit_display_records.append(record)
                self.fit_cell_records[(record.station, record.phase)] = record
                self._draw_station_fit_cell(
                    axis,
                    record,
                    scale_factor=scale_factor,
                    start_s=start_s,
                    duration_s=duration_s,
                    show_ticks=row_index == len(page_stations),
                )

            meta_axis = self.fit_figure.add_subplot(grid[row_index, station_column])
            meta_axis.set_axis_off()
            meta_axis.text(
                0.0,
                0.5,
                self._station_fit_metadata(representative),
                transform=meta_axis.transAxes,
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                linespacing=1.25,
            )

        self.fit_axis = next(iter(self.fit_axes.values()))
        self.fit_figure.suptitle(
            f"{dataset.solution_label}  |  {dataset.forward_solver} · "
            f"{dataset.source_depth_km:g} km · {dataset.waveform_units}\n"
            "Observed in blue · Synthetic in red · Excluded from full MT in gray",
            fontsize=10,
            y=0.995,
        )
        self.fit_figure.supxlabel("Time after window start (s)", fontsize=9, y=0.01)
        self.fit_figure.subplots_adjust(
            left=0.035,
            right=0.985,
            top=0.89,
            bottom=0.10,
        )
        toolbar = getattr(self, "fit_toolbar", None)
        if toolbar is not None:
            toolbar.update()

        last = first + len(page_stations)
        self.fit_page_var.set(
            f"Stations {first + 1}-{last} of {len(stations)}  |  "
            f"Page {self.fit_station_page + 1}/{page_count}"
        )

    def _draw_station_fit_cell(
        self,
        axis: object,
        record: WaveformFitRecord,
        *,
        scale_factor: float,
        start_s: float,
        duration_s: float | None,
        show_ticks: bool = False,
    ) -> None:
        key = (record.station, record.phase)
        excluded = key in self.fit_excluded_keys
        if excluded:
            axis.set_facecolor("#fff0ed")
        observed_peak = self._finite_peak(record.observed)
        synthetic_support = record.extended_synthetic if record.extended_synthetic is not None else record.synthetic
        synthetic_peak = self._finite_peak(synthetic_support)
        normalizer = max(observed_peak, synthetic_peak, 1.0e-30)
        observed_y = scale_factor * record.observed / normalizer
        shifted = shift_synthetic_fixed_support(record, self._fit_total_shift(record))
        synthetic_y = scale_factor * shifted / normalizer

        axis.axhline(0.0, color="#d5d5d5", linewidth=0.45, zorder=1)
        axis.plot(
            record.time_s,
            observed_y,
            color="C0",
            linewidth=0.8,
            alpha=0.35 if excluded else 1.0,
            zorder=2,
        )
        synthetic_line = axis.plot(
            record.time_s,
            synthetic_y,
            linewidth=0.8,
            zorder=3,
            picker=6,
        )[0]
        self.fit_artists[synthetic_line] = {
            "record": record,
            "baseline": 0.0,
            "normalizer": normalizer,
            "amplitude": scale_factor,
        }
        self._style_fit_synthetic_line(
            synthetic_line,
            record,
            selected=key == self.fit_selected_key,
        )

        axis.text(
            0.01,
            0.94,
            self._fit_amplitude_text(observed_peak),
            transform=axis.transAxes,
            ha="left",
            va="top",
            color="C0",
            fontsize=7.5,
            fontweight="bold",
        )
        annotation = axis.text(
            0.99,
            0.94,
            self._fit_cell_annotation(record),
            transform=axis.transAxes,
            ha="right",
            va="top",
            color="#8c2f20" if excluded else "#202020",
            fontsize=7,
            linespacing=0.95,
        )
        self.fit_cell_annotations[
            key
        ] = annotation
        self._style_station_fit_axis(
            axis,
            start_s=start_s,
            duration_s=duration_s,
            maximum_time=float(record.time_s[-1]),
            show_ticks=show_ticks,
        )

    def _style_station_fit_axis(
        self,
        axis: object,
        *,
        start_s: float,
        duration_s: float | None,
        maximum_time: float,
        show_ticks: bool = False,
    ) -> None:
        end_s = (
            start_s + duration_s
            if duration_s is not None
            else maximum_time
        )
        if end_s <= start_s:
            end_s = start_s + 1.0
        axis.set_xlim(start_s, end_s)
        axis.set_ylim(-1.2, 1.2)
        if show_ticks:
            from matplotlib.ticker import MaxNLocator

            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.tick_params(axis="x", labelsize=7, length=2, pad=1)
        else:
            axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    @staticmethod
    def _finite_peak(values: object) -> float:
        array = np.asarray(values, dtype=float)
        finite = np.isfinite(array)
        if not np.any(finite):
            return 0.0
        return float(np.max(np.abs(array[finite])))

    @staticmethod
    def _fit_amplitude_text(amplitude: float) -> str:
        if not math.isfinite(amplitude) or amplitude <= 0.0:
            return "0.00"
        exponent = int(math.floor(math.log10(amplitude)))
        mantissa = amplitude / (10.0 ** exponent)
        return rf"${mantissa:.2f}\times10^{{{exponent}}}$"

    def _fit_cell_annotation(
        self,
        record: WaveformFitRecord,
    ) -> str:
        manual_shift = float(
            self.fit_manual_shifts.get(
                (record.station, record.phase),
                0.0,
            )
        )
        total_shift = record.initial_shift_s + manual_shift
        correlation = self._fit_correlation(record, total_shift)
        correlation_text = (
            f"{correlation * 100.0:.0f}%"
            if math.isfinite(correlation)
            else "n/a"
        )
        vr = waveform_variance_reduction([record], self.fit_manual_shifts)
        vr_text = f"{vr:.0%}" if math.isfinite(vr) else "n/a"
        removed_text = (
            "\nREMOVED"
            if (record.station, record.phase) in self.fit_excluded_keys
            else ""
        )
        return f"{total_shift:+.2f} s\nCC {correlation_text} · VR {vr_text}{removed_text}"

    @staticmethod
    def _fit_correlation(
        record: WaveformFitRecord,
        total_shift_s: float,
    ) -> float:
        return waveform_correlation(record, total_shift_s)

    def _style_fit_synthetic_line(
        self,
        line: object,
        record: WaveformFitRecord,
        *,
        selected: bool,
    ) -> None:
        excluded = (
            record.station,
            record.phase,
        ) in self.fit_excluded_keys
        line.set_color(
            "C1"
            if selected
            else "#9b9b9b"
            if excluded
            else "C3"
        )
        line.set_linewidth(1.4 if selected else 0.8)
        line.set_alpha(0.65 if excluded and not selected else 1.0)

    @staticmethod
    def _station_fit_metadata(record: WaveformFitRecord) -> str:
        parts = record.station.split(".")
        station = " ".join(parts[:2])
        location = (
            parts[2]
            if len(parts) > 2 and parts[2] not in {"", "--", "00"}
            else ""
        )
        if location:
            station += f" {location}"
        distance_km = float(record.distance_deg) * 111.195
        return (
            f"{station}\n"
            f"{distance_km:.0f} km\n"
            f"{float(record.azimuth_deg):.0f}\N{DEGREE SIGN}"
        )

    def _draw_fit_record_section(
        self,
        axis: object,
        records: list[WaveformFitRecord],
        *,
        scale_factor: float,
        mode: str,
        start_s: float,
        duration_s: float | None,
        artists: dict,
    ) -> None:
        if mode == "distance_deg":
            unique_distances = sorted(
                {float(record.distance_deg) for record in records}
            )
            spacings = [
                right - left
                for left, right in zip(
                    unique_distances,
                    unique_distances[1:],
                )
                if right - left > 1.0e-8
            ]
            spacing = (
                float(np.median(spacings))
                if spacings
                else max(
                    0.25,
                    0.05 * max(unique_distances, default=1.0),
                )
            )
            amplitude = 0.42 * spacing * scale_factor
        else:
            amplitude = 0.42 * scale_factor

        baselines: list[float] = []
        station_labels: list[str] = []
        maximum_time = start_s + 1.0
        for index, record in enumerate(records):
            baseline = (
                float(record.distance_deg)
                if mode == "distance_deg"
                else float(index)
            )
            baselines.append(baseline)
            station_labels.append(record.station)
            shift = self._fit_total_shift(record)
            synthetic_support = (
                record.extended_synthetic if record.extended_synthetic is not None else record.synthetic
            )
            normalizer = max(
                self._finite_peak(record.observed),
                self._finite_peak(synthetic_support),
                1.0e-30,
            )
            observed_y = (
                baseline
                + amplitude * record.observed / normalizer
            )
            synthetic_y = (
                baseline
                + amplitude * shift_synthetic_fixed_support(record, shift) / normalizer
            )
            axis.plot(
                record.time_s,
                observed_y,
                color="black",
                linewidth=0.5,
                alpha=0.35 if (record.station, record.phase) in self.fit_excluded_keys else 1.0,
                zorder=2,
            )
            synthetic_line = axis.plot(
                record.time_s,
                synthetic_y,
                linewidth=0.8,
                zorder=3,
                picker=6,
            )[0]
            artists[synthetic_line] = {
                "record": record,
                "baseline": baseline,
                "normalizer": normalizer,
                "amplitude": amplitude,
            }
            self._style_fit_synthetic_line(
                synthetic_line,
                record,
                selected=(
                    record.station,
                    record.phase,
                ) == self.fit_selected_key,
            )
            maximum_time = max(maximum_time, float(record.time_s[-1]))

        end_s = (
            start_s + duration_s
            if duration_s is not None
            else maximum_time
        )
        if end_s <= start_s:
            end_s = start_s + 1.0
        axis.set_xlim(start_s, end_s)

        if mode == "distance_deg":
            margin = max(amplitude * 1.25, 0.05)
            axis.set_ylim(
                min(baselines) - margin,
                max(baselines) + margin,
            )
            axis.set_ylabel("Epicentral distance (deg)")
        else:
            axis.set_ylim(-0.8, max(0.8, len(records) - 0.2))
            tick_indices = sorted(
                {
                    int(round(value))
                    for value in np.linspace(
                        0,
                        len(records) - 1,
                        min(12, len(records)),
                    )
                }
            )
            axis.set_yticks(tick_indices)
            axis.set_yticklabels(
                [station_labels[item] for item in tick_indices],
                fontsize=8,
            )
            axis.set_ylabel("Station")
        axis.set_xlabel("Time after window start (s)")
        axis.grid(axis="x", color="#dedede", linewidth=0.55)
        axis.plot([], [], color="black", linewidth=0.8, label="Observed")
        axis.plot([], [], color="C3", linewidth=1.0, label="Synthetic")
        if any((record.station, record.phase) in self.fit_excluded_keys for record in records):
            axis.plot([], [], color="#9b9b9b", linewidth=1.0, label="Excluded from full MT")
        axis.legend(loc="upper right", fontsize=7)

    def _update_fit_title(self, view: RecordSectionFigure | None = None) -> None:
        if view is None:
            for key, annotation in self.fit_cell_annotations.items():
                record = self.fit_cell_records.get(key)
                if record is not None:
                    annotation.set_text(self._fit_cell_annotation(record))
            return
        for axis, records in view.axis_records.items():
            if not records:
                continue
            vr = waveform_variance_reduction(records, self.fit_manual_shifts)
            text = f"{vr:.1%}" if math.isfinite(vr) else "unavailable"
            axis.set_title(f"{records[0].phase} | {len(records)} traces | Fit VR {text}", fontsize=9)

    def _on_fit_pick(self, event: object, view: RecordSectionFigure | None = None) -> None:
        artist = getattr(event, "artist", None)
        artists = self.fit_artists if view is None else view.artists
        canvas = self.fit_canvas if view is None else view.canvas
        status = self.fit_status_var if view is None else view.status
        toolbar = self.fit_toolbar if view is None else view.toolbar
        if getattr(toolbar, "mode", ""):
            return
        if view is not None and artist in view.station_artists and len(event.ind):
            station = view.station_artists[artist][int(event.ind[0])]
            visible = 0
            for line, info in artists.items():
                record = info["record"]
                selected = record.station == station
                self._style_fit_synthetic_line(line, record, selected=selected)
                visible += int(selected)
            status.set(f"{station} · {visible} displayed waveform windows")
            canvas.draw_idle()
            return
        if not self.fit_drag_enabled_var.get():
            return
        info = artists.get(artist)
        mouse_event = getattr(event, "mouseevent", None)
        mouse_x = getattr(mouse_event, "xdata", None)
        if info is None or mouse_x is None:
            return
        record = info["record"]
        key = (record.station, record.phase)
        manual_shift = float(self.fit_manual_shifts.get(key, 0.0))
        self.fit_selected_key = key
        for line, line_info in artists.items():
            self._style_fit_synthetic_line(line, line_info["record"], selected=line is artist)
        self.fit_drag_state = {
            "artist": artist,
            "record": record,
            "view": view,
            "press_x": float(mouse_x),
            "start_manual_shift_s": manual_shift,
        }
        status.set(f"{record.station} {record.phase} · synthetic shift {self._fit_total_shift(record):+.2f} s")
        canvas.draw_idle()

    def _on_fit_drag(self, event: object, view: RecordSectionFigure | None = None) -> None:
        state = self.fit_drag_state
        if state is None or state["view"] is not view:
            return
        mouse_x = getattr(event, "xdata", None)
        record = state["record"]
        artist = state["artist"]
        if mouse_x is None or getattr(event, "inaxes", None) is not artist.axes:
            return
        manual_shift = float(state["start_manual_shift_s"]) + (float(mouse_x) - float(state["press_x"]))
        key = (record.station, record.phase)
        total_shift = record.limit_shift(record.initial_shift_s + manual_shift)
        self.fit_manual_shifts[key] = total_shift - record.initial_shift_s
        artists = self.fit_artists if view is None else view.artists
        canvas = self.fit_canvas if view is None else view.canvas
        status = self.fit_status_var if view is None else view.status
        info = artists[artist]
        shifted = shift_synthetic_fixed_support(record, total_shift)
        artist.set_ydata(info["baseline"] + info["amplitude"] * shifted / info["normalizer"])
        if view is None and key in self.fit_cell_annotations:
            self.fit_cell_annotations[key].set_text(self._fit_cell_annotation(record))
        status.set(f"{record.station} {record.phase} · synthetic shift {total_shift:+.2f} s")
        canvas.draw_idle()

    def _on_fit_release(self, _: object, view: RecordSectionFigure | None = None) -> None:
        state = self.fit_drag_state
        if state is None or state["view"] is not view:
            return
        record = state["record"]
        self.fit_drag_state = None
        self._update_fit_title(view)
        status = self.fit_status_var if view is None else view.status
        canvas = self.fit_canvas if view is None else view.canvas
        status.set(
            f"{record.station} {record.phase} · synthetic shift {self._fit_total_shift(record):+.2f} s. "
            "Press Save Shifts to keep this adjustment."
        )
        canvas.draw_idle()

    def _reset_selected_fit_shift(self) -> None:
        if self.fit_selected_key is None:
            self.fit_status_var.set("Select a red synthetic trace first.")
            return
        self.fit_manual_shifts.pop(self.fit_selected_key, None)
        self._draw_waveform_fits()
        self.fit_status_var.set(
            f"Reset manual adjustment for "
            f"{self.fit_selected_key[0]} {self.fit_selected_key[1]}."
        )

    def _reset_all_fit_shifts(self) -> None:
        self.fit_manual_shifts.clear()
        self.fit_selected_key = None
        self._draw_waveform_fits()
        self.fit_status_var.set(
            "Reset all in-memory manual appraisal adjustments."
        )

    def _save_fit_shifts(self) -> None:
        dataset = self.fit_dataset
        if dataset is None:
            self.fit_status_var.set("Build waveform fits before saving shifts.")
            return
        try:
            path = save_appraisal_shifts(
                dataset.inversion_dir,
                self.fit_manual_shifts,
            )
        except Exception as exc:
            self.fit_status_var.set(f"Could not save appraisal shifts: {exc}")
            return
        message = f"Saved {len(self.fit_manual_shifts)} manual appraisal adjustments to {path.name}."
        self.fit_status_var.set(message)
        view = self._record_section_figure
        if view is not None:
            view.status.set(message)

    def _start_pdf_report(self) -> None:
        dataset = self.fit_dataset
        if dataset is None or dataset.request is None or self._pdf_report_queue is not None:
            return
        if self._fit_source != self._current_fit_source():
            self.load_saved_results()
            return
        selected = filedialog.asksaveasfilename(
            parent=self, title="Save PyFocal Inversion Report", defaultextension=".pdf",
            filetypes=[("PDF report", "*.pdf")], initialdir=dataset.inversion_dir,
            initialfile=f"{dataset.request.event.event_key}_inversion_report.pdf",
        )
        if not selected:
            return
        from pyfocal.gui.pdf_report import save_inversion_pdf

        destination = Path(selected)
        queue: Queue = Queue()
        self._pdf_report_queue = queue
        self.pdf_report_button.state(["disabled"])
        self.fit_status_var.set("Preparing vector figures and inversion tables…")

        def export() -> None:
            try:
                save_inversion_pdf(dataset, destination)
            except Exception as exc:
                queue.put(exc)
            else:
                queue.put(destination)

        Thread(target=export, daemon=True).start()
        self.after(100, self._poll_pdf_report)

    def _poll_pdf_report(self) -> None:
        queue = self._pdf_report_queue
        if queue is None:
            return
        try:
            result = queue.get_nowait()
        except Empty:
            self.after(100, self._poll_pdf_report)
            return
        self._pdf_report_queue = None
        if self.fit_dataset is not None:
            self.pdf_report_button.state(["!disabled"])
        if isinstance(result, Exception):
            self.fit_status_var.set("Could not create the PDF report.")
            messagebox.showerror("PDF report failed", str(result), parent=self)
            return
        self.fit_status_var.set(f"Saved PDF report to {result}")
        messagebox.showinfo("PDF report saved", str(result), parent=self)

    def _current_fit_source(self) -> _FitSource | None:
        event_root = self.app_state.event_root
        if event_root is None:
            return None
        inversion_dir = self.app_state.inversion_dir or event_root / "inversion"
        stamps: list[tuple[int, int] | None] = []
        for filename in ("results.json", "config.json", "window_index.json"):
            try:
                stat = (inversion_dir / filename).stat()
            except OSError:
                stamps.append(None)
            else:
                stamps.append((stat.st_mtime_ns, stat.st_size))
        return event_root, inversion_dir, tuple(stamps)

    def load_saved_results(self, *, reload_fits: bool = False) -> None:
        source = self._current_fit_source()
        if source != self._fit_source:
            if self._record_section_figure is not None:
                self._close_record_sections(return_to_stations=False)
                self.fit_view_var.set("station by station")
            self._fit_source = source
            self._last_fit_attempt = None
            self._loaded_window_source = None
            self.fit_dataset = None
            self.full_mt_button.state(["disabled"])
            self.pdf_report_button.state(["disabled"])
            self.fit_manual_shifts.clear()
            self.fit_excluded_keys.clear()
            self.fit_selected_key = None
            self.fit_drag_state = None
            self.fit_station_page = 0
            self.fit_status_var.set("Loading the saved inversion…")
            self.fit_group_var.set("")
            self.fit_phase_var.set("")
            self._update_fit_selection_status()
            self._configure_fit_window_selector()
            self._draw_waveform_fits()
            self._clear_windowed_data()
            self.results_notebook.select(self.appraisal_tab)

        if source is None:
            self._clear_result_beachball("No solution")
            self.solution_var.set("Select an event or open a saved project.")
            self.fit_status_var.set("Open a saved inversion to see waveform fits.")
            return

        self._load_result_summary(source[1] / "results.json")
        if reload_fits or source != self._last_fit_attempt:
            self._start_build_waveform_fits(source)
        if self.results_notebook.select() == str(self.metrics_tab):
            self._refresh_fit_metrics()

    def _clear_windowed_data(self) -> None:
        self.station_windows.clear()
        for child in self.station_container.winfo_children():
            child.destroy()
        self.status_var.set("No windowed data loaded.")

    def _load_windowed_data(self) -> None:
        self._clear_windowed_data()
        source = self._current_fit_source()
        self._loaded_window_source = source
        if source is None:
            self.status_var.set("Select or browse an event first.")
            return
        _, inversion_dir, _ = source
        windows_root = inversion_dir / "windows"
        if not windows_root.exists():
            self.status_var.set(
                "Loaded the inversion summary, but no saved window SAC "
                f"directory was found at {windows_root}."
            )
            return

        for station_dir in sorted(p for p in windows_root.iterdir() if p.is_dir()):
            entries: dict[str, Path] = {}
            for f in station_dir.glob("*.sac"):
                entries[f.stem] = f
            if entries:
                self.station_windows[station_dir.name] = entries

        stations = sorted(self.station_windows.keys())
        if not stations:
            self.status_var.set("Windowed results exist but no SAC windows were found.")
            return

        self.status_var.set(f"Loaded saved windowed results for {len(stations)} stations.")
        self._render_station_cards()

    def _load_result_summary(self, results_path: Path) -> None:
        if not results_path.exists():
            self._clear_result_beachball("No solution")
            self.solution_var.set(
                "No saved inversion result yet. Run Inversion after selecting a "
                "forward solver and model."
            )
            return
        try:
            payload = json.loads(results_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self._clear_result_beachball("Read error")
            self.solution_var.set(f"Could not read saved inversion result: {exc}")
            return

        if not isinstance(payload, dict):
            self._clear_result_beachball("No mechanism")
            self.solution_var.set("The saved inversion result is not an object.")
            return

        grid = payload.get("grid_search")
        if (
            not isinstance(grid, dict)
            and isinstance(payload.get("best_solution"), dict)
        ):
            grid = payload
        best = grid.get("best_solution") if isinstance(grid, dict) else None

        direct = payload.get("appraisal_full_moment_tensor")
        if not isinstance(direct, dict):
            direct = payload.get("direct_least_squares")
        direct_solution = (
            direct.get("solution")
            if isinstance(direct, dict)
            else None
        )

        summaries: list[str] = []
        if isinstance(best, dict):
            self._draw_result_beachball(best, target="dc", title="Best DC")
            top_count = len(grid.get("top_solutions", []))
            alignment = grid.get("surface_time_alignment", {})
            objective = grid.get("misfit_objective", {})
            objective_mode = (
                str(objective.get("mode", "waveform"))
                if isinstance(objective, dict)
                else "waveform"
            )
            score_label = "VR" if objective_mode == "waveform" else "Objective"
            score_detail = ""
            if objective_mode != "waveform":
                waveform_vr = best.get("waveform_variance_reduction")
                spectral_vr = best.get("spectral_variance_reduction")
                if isinstance(waveform_vr, (int, float)) and isinstance(
                    spectral_vr, (int, float)
                ):
                    score_detail = (
                        f" (waveform {float(waveform_vr) * 100.0:.1f}%, "
                        f"spectrum {float(spectral_vr) * 100.0:.1f}%)"
                    )
            alignment_text = ""
            if (
                isinstance(alignment, dict)
                and alignment.get("mode") == "waveform_xcorr"
            ):
                shifts = alignment.get("best_solution_shifts", [])
                alignment_text = (
                    f" Xcorr used {len(shifts)} shifts within "
                    f"+/-{float(alignment.get('effective_max_shift_s', 0.0)):.1f} s."
                )
            summaries.append(
                "Best DC: "
                f"{float(best['strike_deg']):.1f}/"
                f"{float(best['dip_deg']):.1f}/"
                f"{float(best['rake_deg']):.1f}, "
                f"Mw {float(best['moment_magnitude']):.2f}, "
                f"{score_label} {float(best['variance_reduction']) * 100.0:.1f}%"
                f"{score_detail}; "
                f"{grid.get('evaluated_candidates', 0)} candidates, "
                f"{top_count} retained.{alignment_text}"
            )
        else:
            if getattr(self, "result_beachball_has_mpl", False):
                self._clear_result_mechanism_axis(
                    self.result_dc_axis,
                    "No DC solution",
                    "Best DC",
                )

        if isinstance(direct_solution, dict) and isinstance(direct, dict):
            self._draw_result_beachball(
                direct_solution,
                target="full_mt",
                title="Full MT",
            )
            alignment = direct.get("surface_envelope_alignment", {})
            shifts = (
                alignment.get("station_shifts", [])
                if isinstance(alignment, dict)
                else []
            )
            selection = direct.get("channel_selection", {})
            decomposition = direct.get("source_type_decomposition", {})
            source_type_text = (
                f" ISO {float(decomposition['signed_isotropic_percent']):+.1f}%,"
                f" DC {float(decomposition['double_couple_percent']):.1f}%,"
                f" CLVD {float(decomposition['clvd_percent']):.1f}%;"
                if isinstance(decomposition, dict)
                and all(
                    key in decomposition
                    for key in (
                        "signed_isotropic_percent",
                        "double_couple_percent",
                        "clvd_percent",
                    )
                )
                else ""
            )
            selected_count = (
                int(
                    selection.get(
                        "selected_channel_count",
                        direct.get("waveform_count", 0),
                    )
                )
                if isinstance(selection, dict)
                else int(direct.get("waveform_count", 0))
            )
            if isinstance(selection, dict) and (
                "correlation_threshold" in selection
            ):
                self.fit_cc_threshold_var.set(
                    f"{float(selection['correlation_threshold']):g}"
                )
            summaries.append(
                "Full MT: "
                f"Mw {float(direct_solution['moment_magnitude']):.2f}, "
                f"M0 {float(direct_solution['scalar_moment_nm']):.3e} Nm, "
                f"VR {float(direct_solution['variance_reduction']) * 100.0:.1f}%, "
                f"{source_type_text} "
                f"rank {direct.get('matrix_rank', 0)}, "
                f"condition {float(direct.get('condition_number', float('nan'))):.2e}; "
                f"{selected_count} channels and {len(shifts)} fixed shifts."
            )
        else:
            if getattr(self, "result_beachball_has_mpl", False):
                self._clear_result_mechanism_axis(
                    self.result_full_mt_axis,
                    "Not run",
                    "Full MT",
                )

        if summaries:
            self.solution_var.set("\n".join(summaries))
        else:
            self.solution_var.set(
                str(payload.get("summary", "No inversion mechanism saved."))
            )
        if getattr(self, "result_beachball_has_mpl", False):
            self.result_beachball_figure.tight_layout(pad=0.15)
            self.result_beachball_canvas.draw_idle()

    def _render_station_cards(self) -> None:
        try:
            from obspy import read
        except Exception as exc:
            self.status_var.set(f"ObsPy unavailable for results plotting: {exc}")
            return

        regional = any(
            any(name.startswith("Regional_") for name in entries)
            for entries in self.station_windows.values()
        )
        layout = (
            [["Regional_z", "Regional_r", "Regional_t"]]
            if regional
            else [
                ["Pz", "Pr", None],
                ["Sz", "Sr", "St"],
                ["Rayleigh_z", "Love_t", None],
            ]
        )

        for row, station in enumerate(sorted(self.station_windows.keys())):
            entries = self.station_windows[station]
            card = ttk.LabelFrame(self.station_container, text=station)
            card.grid(row=row, column=0, sticky="ew", padx=6, pady=6)
            meta = f"Window traces: {len(entries)} | Available: {', '.join(sorted(entries.keys()))}"
            ttk.Label(card, text=meta).grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=(2, 6))
            for column in range(3):
                card.columnconfigure(column, weight=1)

            for r, layout_row in enumerate(layout):
                for c, phase in enumerate(layout_row):
                    pane_title = phase if phase is not None else ""
                    pane = ttk.LabelFrame(card, text=pane_title)
                    pane.grid(row=r + 1, column=c, sticky="nsew", padx=4, pady=4)
                    canvas = tk.Canvas(pane, width=210, height=85, background="white", highlightthickness=1, highlightbackground="#cfcfcf")
                    canvas.pack(fill=tk.BOTH, expand=True)

                    if phase is None:
                        continue
                    if phase not in entries:
                        canvas.create_text(105, 42, text="N/A", fill="#777777")
                        continue
                    try:
                        tr = read(str(entries[phase]))[0]
                    except Exception:
                        canvas.create_text(105, 42, text="Read error", fill="#aa3333")
                        continue
                    self._draw_trace_canvas(canvas, tr)

    def _draw_trace_canvas(self, canvas: tk.Canvas, tr) -> None:
        w = int(canvas["width"])
        h = int(canvas["height"])
        data = tr.data
        if len(data) == 0:
            canvas.create_text(w // 2, h // 2, text="Empty")
            return

        max_points = max(50, w - 10)
        step = max(1, len(data) // max_points)
        sampled_raw = data[::step]
        sampled: list[float] = []
        for v in sampled_raw:
            try:
                fv = float(v)
            except Exception:
                fv = float("nan")
            sampled.append(fv)

        finite = [abs(v) for v in sampled if math.isfinite(v)]
        maxabs = max(finite) if finite else 1.0
        if maxabs <= 0:
            maxabs = 1.0

        x_left = 24
        x_right = w - 6
        y_top = 6
        y_bottom = h - 18
        y_center = (y_top + y_bottom) / 2.0
        amp = (y_bottom - y_top) * 0.45
        x_span = max(1, x_right - x_left)
        n = len(sampled)

        canvas.create_line(x_left, y_top, x_left, y_bottom, fill="#c8c8c8")
        canvas.create_line(x_left, y_bottom, x_right, y_bottom, fill="#c8c8c8")
        canvas.create_text(2, y_top, text="1", anchor="nw", fill="#666666")
        canvas.create_text(2, y_center, text="0", anchor="w", fill="#666666")
        canvas.create_text(2, y_bottom - 2, text="-1", anchor="sw", fill="#666666")
        canvas.create_text(x_left, h - 2, text="0", anchor="sw", fill="#666666")
        canvas.create_text(x_right, h - 2, text=f"{tr.stats.npts * tr.stats.delta:.0f}s", anchor="se", fill="#666666")

        segment: list[float] = []
        for i, val in enumerate(sampled):
            x = x_left + (i / max(1, n - 1)) * x_span
            if not math.isfinite(val):
                if len(segment) >= 4:
                    canvas.create_line(*segment, fill="black", width=0.7)
                segment = []
                continue
            y = y_center - (val / maxabs) * amp
            segment.extend([x, y])
        if len(segment) >= 4:
            canvas.create_line(*segment, fill="black", width=0.7)
        canvas.create_line(x_left, y_center, x_right, y_center, fill="#e8e8e8")


InversionResultsTab = InversionResultsSubtab
