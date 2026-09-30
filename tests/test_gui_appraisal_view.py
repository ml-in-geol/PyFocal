from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from matplotlib.figure import Figure

from pyfocal.gui.inversion_tab import InversionResultsSubtab
from pyfocal.services import WaveformFitDataset, WaveformFitRecord


class _Value:
    def __init__(self, value: str) -> None:
        self.value = value

    def get(self) -> str:
        return self.value

    def set(self, value: str) -> None:
        self.value = value


def _regional_dataset(station_count: int = 9) -> WaveformFitDataset:
    time_s = np.linspace(0.0, 60.0, 121)
    records: list[WaveformFitRecord] = []
    for station_index in range(station_count):
        station = f"XX.S{station_index:02d}.00"
        for phase_index, phase in enumerate(
            ("Regional_z", "Regional_r", "Regional_t")
        ):
            observed = np.sin(
                2.0 * np.pi * time_s / 15.0 + 0.2 * phase_index
            )
            records.append(
                WaveformFitRecord(
                    station=station,
                    phase=phase,
                    distance_deg=1.0 + 0.25 * station_index,
                    azimuth_deg=20.0 + 10.0 * station_index,
                    time_s=time_s,
                    observed=observed,
                    synthetic=observed.copy(),
                    initial_shift_s=0.0,
                    delta_s=0.5,
                )
            )
    return WaveformFitDataset(
        event_root=Path("/tmp/event"),
        inversion_dir=Path("/tmp/event/inversion"),
        solution_type="grid_search",
        solution_label="Grid SDR 10.0/20.0/30.0; Mw 4.50",
        forward_solver="test",
        waveform_units="DISP",
        source_depth_km=8.0,
        records=records,
        skipped=[],
    )


def _renderer() -> InversionResultsSubtab:
    renderer = InversionResultsSubtab.__new__(InversionResultsSubtab)
    renderer.fit_figure = Figure(figsize=(11.5, 6.2), dpi=100)
    renderer.fit_toolbar = None
    renderer.fit_manual_shifts = {}
    renderer.fit_excluded_keys = set()
    renderer.fit_artists = {}
    renderer.fit_axes = {}
    renderer.fit_axis_records = {}
    renderer.fit_cell_annotations = {}
    renderer.fit_cell_records = {}
    renderer.fit_station_page = 0
    renderer.fit_selected_key = None
    renderer.fit_drag_state = None
    renderer.fit_rows_per_page_var = _Value("8")
    renderer.fit_page_var = _Value("")
    return renderer


def test_station_fit_view_pages_regional_zrt_records() -> None:
    renderer = _renderer()
    dataset = _regional_dataset()

    renderer._draw_station_fit_page(
        dataset,
        scale_factor=1.0,
        stride=1,
        start_s=0.0,
        duration_s=60.0,
    )

    assert "Stations 1-8 of 9" in renderer.fit_page_var.get()
    assert len(renderer.fit_display_records) == 24
    assert len(renderer.fit_artists) == 24
    assert len(renderer.fit_cell_annotations) == 24
    assert renderer._fit_cell_annotation(dataset.records[0]) == "+0.00\n100%"
    assert renderer._fit_amplitude_text(3.95e-5) == (
        r"$3.95\times10^{-5}$"
    )
    assert renderer._station_fit_metadata(dataset.records[0]).startswith(
        "XX S00\n"
    )

    renderer.fit_station_page = 1
    renderer._draw_station_fit_page(
        dataset,
        scale_factor=1.0,
        stride=1,
        start_s=0.0,
        duration_s=60.0,
    )

    assert "Stations 9-9 of 9" in renderer.fit_page_var.get()
    assert len(renderer.fit_display_records) == 3
    assert len(renderer.fit_artists) == 3


def test_result_focal_mechanism_supports_grid_and_direct_solutions() -> None:
    grid_mechanism, grid_caption = (
        InversionResultsSubtab._result_focal_mechanism(
            {
                "strike_deg": 235.0,
                "dip_deg": 80.0,
                "rake_deg": -50.0,
            }
        )
    )
    assert grid_mechanism == [235.0, 80.0, -50.0]
    assert grid_caption == "235/80/-50"

    direct_mechanism, direct_caption = (
        InversionResultsSubtab._result_focal_mechanism(
            {
                "m_rr": 1.0,
                "m_tt": 2.0,
                "m_pp": 3.0,
                "m_rt": 4.0,
                "m_rp": 5.0,
                "m_tp": 6.0,
            }
        )
    )
    assert direct_mechanism == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert direct_caption == "Full MT"


def test_cc_threshold_removes_individual_station_phase_channels() -> None:
    renderer = _renderer()
    dataset = _regional_dataset(station_count=1)
    dataset.records[-1].synthetic = -dataset.records[-1].observed
    renderer.fit_dataset = dataset
    renderer.fit_cc_threshold_var = _Value("0.5")
    renderer.fit_selection_var = _Value("")
    renderer.fit_status_var = _Value("")

    removed = renderer._apply_fit_cc_threshold(redraw=False)

    assert removed == 1
    assert renderer.fit_excluded_keys == {
        ("XX.S00.00", "Regional_t")
    }
    assert renderer._selected_fit_keys() == {
        ("XX.S00.00", "Regional_z"),
        ("XX.S00.00", "Regional_r"),
    }
    assert renderer.fit_selection_var.get() == "Selected 2 | Removed 1"
    assert renderer._fit_cell_annotation(dataset.records[-1]).endswith(
        "REMOVED"
    )
