from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from matplotlib.figure import Figure

from pyfocal.gui.inversion_tab import InversionResultsSubtab
from pyfocal.gui.results_report import focal_mechanism_radiation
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
    assert renderer._fit_cell_annotation(dataset.records[0]) == "+0.00 s\nCC 100% · VR 100%"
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


def test_station_report_shows_p_windows_from_a_mixed_regional_run() -> None:
    renderer = _renderer()
    dataset = _regional_dataset(station_count=1)
    dataset.records.append(replace(dataset.records[0], phase="Pz"))
    assert renderer._available_station_fit_groups(dataset) == ["Regional", "P waves"]

    renderer.fit_group_var = _Value("P waves")
    renderer._draw_station_fit_page(
        dataset, scale_factor=1.0, stride=1, start_s=0.0, duration_s=None,
    )

    assert [record.phase for record in renderer.fit_display_records] == ["Pz"]
    assert len(renderer.fit_artists) == 1


def test_results_loads_fits_once_and_refreshes_replaced_results(tmp_path: Path) -> None:
    results = _renderer()
    results.app_state = SimpleNamespace(event_root=tmp_path, inversion_dir=None)
    results._fit_source = None
    results._record_section_figure = None
    results._last_fit_attempt = None
    results.pdf_report_button = Mock()
    results.fit_dataset = None
    results.fit_group_var = _Value("")
    results.fit_phase_var = _Value("")
    results.fit_selection_var = _Value("")
    results.fit_status_var = _Value("")
    results.full_mt_button = Mock()
    results.results_notebook = Mock()
    results.appraisal_tab, results.metrics_tab = "fits", "metrics"
    results._load_result_summary = Mock()
    results._configure_fit_window_selector = Mock()
    results._draw_waveform_fits = Mock()
    results._clear_windowed_data = Mock()

    def start_build(source):
        results._last_fit_attempt = source

    results._start_build_waveform_fits = Mock(side_effect=start_build)
    inversion = tmp_path / "inversion"
    inversion.mkdir()
    saved_results = inversion / "results.json"
    saved_results.write_text("{}")
    results.load_saved_results()
    results.load_saved_results()
    results._start_build_waveform_fits.assert_called_once()
    results.results_notebook.select.assert_any_call("fits")

    results.fit_dataset = _regional_dataset(station_count=1)
    saved_results.write_text('{"generation": 2}')
    results.load_saved_results()
    assert results.fit_dataset is None
    assert results._start_build_waveform_fits.call_count == 2

    results.load_saved_results(reload_fits=True)
    assert results._start_build_waveform_fits.call_count == 3


def test_delayed_waveform_fits_are_discarded_after_saved_run_changes(tmp_path: Path) -> None:
    results = _renderer()
    results.app_state = SimpleNamespace(event_root=tmp_path, inversion_dir=None)
    results._fit_source = results._current_fit_source()
    assert results._fit_source is not None
    results._appraisal_queue = Queue()
    results._appraisal_queue.put(("result", _regional_dataset(station_count=1)))
    results.fit_dataset = None
    results.build_fit_button = Mock()
    results.full_mt_button = Mock()
    results.load_saved_results = Mock()

    results.app_state.event_root = tmp_path / "different-event"
    results._poll_waveform_fits(results._fit_source)

    assert results.fit_dataset is None
    assert results._appraisal_queue is None
    results.load_saved_results.assert_called_once()


def test_station_fit_plots_shifted_synthetic_on_observed_sample_times() -> None:
    renderer = _renderer()
    dataset = _regional_dataset(station_count=1)
    record = dataset.records[0]
    record.initial_shift_s = 1.0
    renderer._draw_station_fit_page(
        dataset, scale_factor=1.0, stride=1, start_s=0.0, duration_s=None,
    )

    line = next(artist for artist, info in renderer.fit_artists.items() if info["record"] is record)
    np.testing.assert_array_equal(line.get_xdata(), record.time_s)
    np.testing.assert_allclose(line.get_ydata()[:2], [0.0, 0.0])
    np.testing.assert_allclose(line.get_ydata()[2:], record.synthetic[:-2] / np.max(np.abs(record.synthetic)))


def test_signed_beachball_keeps_strike_slip_quadrants_and_the_isotropic_term() -> None:
    east = np.array([0.55, -0.55, -0.55, 0.55])
    north = np.array([0.55, 0.55, -0.55, -0.55])
    sdr = {"strike_deg": 0.0, "dip_deg": 90.0, "rake_deg": 0.0}
    dc = dict(m_rr=0.0, m_tt=0.0, m_pp=0.0, m_rt=0.0, m_rp=0.0, m_tp=-1.0)
    np.testing.assert_allclose(
        focal_mechanism_radiation(sdr, east, north),
        focal_mechanism_radiation(dc, east, north),
        atol=1e-14,
    )
    assert (focal_mechanism_radiation(dc, east, north) > 0).tolist() == [
        True, False, True, False,
    ]

    implosive = dict(dc, m_rr=-2.0, m_tt=-2.0, m_pp=-2.0)
    implosive_signs = focal_mechanism_radiation(implosive, east, north)
    assert np.all(implosive_signs < 0)
    opposite = {key: -value for key, value in implosive.items()}
    np.testing.assert_allclose(focal_mechanism_radiation(opposite, east, north), -implosive_signs)
