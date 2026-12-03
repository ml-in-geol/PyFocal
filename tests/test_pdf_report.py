from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from obspy import Trace, UTCDateTime
from pypdf import PdfReader

from pyfocal.gui.pdf_report import _draw_origin_section, save_inversion_pdf
from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.appraisal import WaveformFitDataset, WaveformFitRecord


def test_pdf_report_keeps_vector_figures_and_saved_settings(tmp_path: Path) -> None:
    station = "XX.REPORT.00"
    phase = "Love_t"
    event = SeismicEvent(
        "report-event", datetime(2024, 1, 1), 38.0, -87.0, 12.0, 5.0, "Report test",
        catalog_search={"min_magnitude": 4.25},
    )
    request = InversionRequest(event=event, event_root=tmp_path, method="grid_search")
    time = np.arange(40.0)
    observed = np.sin(time / 4.0)
    solution = {"strike_deg": 120, "dip_deg": 60, "rake_deg": 30, "moment_magnitude": 4.9}
    dataset = WaveformFitDataset(
        event_root=tmp_path, inversion_dir=tmp_path, solution_type="grid_search",
        solution_label="Grid SDR 120/60/30", forward_solver="test", waveform_units="VEL",
        source_depth_km=12.0, records=[
            WaveformFitRecord(
                station, phase, 5.0, 60.0, time, observed, observed, 1.25, 1.0,
                window_start_rel_s=10.5, band_hz=(0.02, 0.1),
            ),
        ],
        skipped=[], request=request, solution=solution,
        station_locations={station: (40, -81)}, used_windows={(station, phase)},
    )
    artifacts = {
        "config.json": {
            "event": {"catalog_search": event.catalog_search},
            "method": "grid_search",
            "extra_options": {"love_window_s": "40", "trace_weight_mode": "station_balanced"},
            "waveform_processing": {"download_request": {"provider": "TEST_FDSN", "channel": "BH*"}},
        },
        "results.json": {"grid_search": {
            "best_solution": solution, "misfit_objective": {"mode": "spectral"},
            "used_windows": [{"station": station, "window": phase, "weight": 0.375}],
            "surface_time_alignment": {"best_solution_shifts": [
                {"station": station, "window": phase, "shift_s": 1.25},
            ]},
        }},
        "window_index.json": {station: {"meta": {
            "distance_deg": 5.0, "azimuth_deg": 60.0, phase: {
                "window_start_rel_s": 10.5, "window_duration_s": 40.0,
                "filter_band_hz": [0.02, 0.1], "coverage_fraction": 0.95, "snr": 8.5,
            },
        }}},
    }
    for filename, contents in artifacts.items():
        (tmp_path / filename).write_text(json.dumps(contents), encoding="utf-8")

    context_times = np.arange(120.0)
    context_data = np.sin(context_times / 4.0)
    processed = tmp_path / "waveforms" / "processed"
    processed.mkdir(parents=True)
    trace = Trace(data=context_data)
    trace.stats.network = "XX"
    trace.stats.station = "REPORT"
    trace.stats.location = "00"
    trace.stats.channel = "BHT"
    trace.stats.starttime = UTCDateTime(event.origin_time)
    trace.write(str(processed / "XX.REPORT.00.BHT.sac"), format="SAC")

    axis = Figure().subplots()
    _draw_origin_section(axis, [(dataset.records[0], context_times, context_data)], 100.0)
    assert axis.get_xlim() == (0.0, 100.0)
    assert axis.lines[0].get_xdata()[0] == 0.0
    np.testing.assert_array_equal(axis.lines[-1].get_xdata(), time + 10.5)
    assert axis.patches[0].get_x() == 10.5
    assert axis.patches[0].get_width() == 39.0

    destination = tmp_path / "report.pdf"
    save_inversion_pdf(dataset, destination)
    report = PdfReader(destination)
    figure = report.pages[0]
    assert "Report test" in figure.extract_text()
    assert not figure.images
    assert b" l" in figure.get_contents().get_data()
    context_figure = report.pages[1]
    assert "Waveform context from event origin" in context_figure.extract_text()
    assert "Time after event origin" in context_figure.extract_text()
    assert not context_figure.images
    text = "\n".join(page.extract_text() for page in report.pages[2:])
    for expected in (
        "Stations used", station, "Best source properties", "grid_search",
        "min_magnitude", "TEST_FDSN", "spectral", "love_window_s",
        "0.375", "+1.25", "0.0200 to 0.1000",
    ):
        assert expected in text
