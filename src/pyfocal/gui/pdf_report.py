from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import timezone
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import wrap
from typing import Any
from xml.sax.saxutils import escape

import numpy as np

from pyfocal.gui.results_report import draw_station_map
from pyfocal.services.appraisal import (
    WaveformAppraiser,
    WaveformFitDataset,
    WaveformFitRecord,
    shift_synthetic_fixed_support,
)
from pyfocal.services.inversion import InversionEngine
from pyfocal.utils.waveform_units import convert_trace_units, read_waveform_unit_from_event_root

_INK = "#172c3a"
_MUTED = "#526673"
_ACCENT = "#a53f2c"
_PAGE = (792, 612)
_MARGIN = 38


def _read_object(path: Path, *, optional: bool = False) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object.")
        return value
    except (ValueError, OSError):
        if optional:
            return {}
        raise


def _fmt(value: Any, pattern: str = "") -> str:
    if value is None or value == "":
        return "Unavailable"
    if isinstance(value, float) and not math.isfinite(value):
        return "Unavailable"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return format(value, pattern) if pattern and isinstance(value, (int, float)) else str(value)


def _window_keys(details: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(item["station"]), str(item["window"])): item
        for item in details.get("used_windows", [])
        if isinstance(item, dict) and "station" in item and "window" in item
    }


def _event_time(dataset: WaveformFitDataset) -> str:
    origin = dataset.request.event.origin_time
    return (origin.astimezone(timezone.utc) if origin.tzinfo else origin).strftime("%Y-%m-%d  %H:%M:%S UTC")


def _record_section(axis, records) -> None:
    records = sorted(records, key=lambda record: (record.distance_deg, record.station))
    distances = np.array([record.distance_deg for record in records])
    spacing = np.diff(np.unique(distances))
    height = 0.4 * (float(np.median(spacing)) if len(spacing) else 0.2)
    for record in records:
        observed = np.asarray(record.observed)
        synthetic = shift_synthetic_fixed_support(record, record.initial_shift_s)
        peak = max(float(np.max(np.abs(observed))), float(np.max(np.abs(synthetic))), 1e-30)
        for values, color in ((observed, _INK), (synthetic, _ACCENT)):
            axis.plot(record.time_s, record.distance_deg + height * values / peak,
                      color=color, linewidth=0.47)
    axis.set_xlim(0, max(float(r.time_s[-1]) for r in records))
    axis.set_ylim(float(distances.min()) - height, float(distances.max()) + height)
    axis.set_xlabel("Time after window start (s)", fontsize=8)
    axis.set_ylabel("Epicentral distance (deg)", fontsize=8)
    axis.tick_params(labelsize=7, width=0.6)
    axis.grid(axis="x", color="#e1e7ea", linewidth=0.45)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#9aadb5")
        spine.set_linewidth(0.55)


def _origin_context(dataset, processing, config_path):
    """Load the matching full-length observations available in the event folder."""
    from obspy import read

    local_processing_path = dataset.event_root / "waveforms" / "processing.json"
    local_processing = _read_object(local_processing_path, optional=True)
    saved_time = processing.get("generated_utc")
    if saved_time:
        different_processing = saved_time != local_processing.get("generated_utc")
    else:
        different_processing = (
            local_processing_path.is_file()
            and local_processing_path.stat().st_mtime_ns > config_path.stat().st_mtime_ns
        )
    if different_processing:
        return {}, "The available processed waveforms could not be matched to the saved processing run."

    eligible = [
        record for record in dataset.records
        if record.window_start_rel_s is not None and record.band_hz is not None
    ]
    engine = InversionEngine()
    wanted = {(record.station, engine._WINDOW_COMPONENTS[record.phase]) for record in eligible}
    paths = defaultdict(list)
    for path in sorted((dataset.event_root / "waveforms" / "processed").glob("*.sac")):
        try:
            trace = read(str(path), headonly=True)[0]
        except Exception:
            continue
        key = (engine._station_key(trace), trace.stats.channel[-1:])
        if key in wanted:
            paths[key].append((path, trace.stats.starttime, trace.stats.endtime))

    source_units = read_waveform_unit_from_event_root(dataset.event_root) or "DISP"
    origin = engine._event_origin_utc(dataset.request)
    context: dict[str, list[tuple[WaveformFitRecord, np.ndarray, np.ndarray]]] = defaultdict(list)
    for record in eligible:
        key = (record.station, engine._WINDOW_COMPONENTS[record.phase])
        start = origin + record.window_start_rel_s
        end = start + float(record.time_s[-1])
        tolerance_s = record.delta_s / 2
        candidates = (
            (path, t0) for path, t0, t1 in paths[key]
            if t0 <= start + tolerance_s and t1 >= end - tolerance_s
        )
        match = min(candidates, key=lambda value: value[1], default=None)
        if match is None:
            continue
        try:
            trace = convert_trace_units(read(str(match[0]))[0], source_units, dataset.waveform_units)
            low, high = record.band_hz
            trace.taper(max_percentage=0.05, type="hann")
            trace.filter("bandpass", freqmin=low, freqmax=high, corners=2, zerophase=True)
            time = float(trace.stats.starttime - origin) + trace.times()
            observed = engine._trace_array(trace, np)
        except Exception:
            continue
        if np.isfinite(observed).all():
            context[record.phase].append((record, time, observed))

    if not context:
        return {}, "Matching full-length processed traces were unavailable for the saved fitting windows."
    return context, ""


def _draw_origin_section(axis, records, end_s: float) -> None:
    from matplotlib.patches import Rectangle

    distances = np.array([record.distance_deg for record, _, _ in records])
    spacing = np.diff(np.unique(distances))
    height = 0.40 * (float(np.median(spacing)) if len(spacing) else 0.2)
    for record, times, observed in sorted(records, key=lambda row: (row[0].distance_deg, row[0].station)):
        if record.window_start_rel_s is None:
            continue
        fit_times = record.window_start_rel_s + record.time_s
        synthetic = shift_synthetic_fixed_support(record, record.initial_shift_s)
        visible = (times >= 0) & (times <= end_s)
        values = observed[visible]
        peak = max(np.max(np.abs(record.observed)), np.max(np.abs(synthetic)),
                   np.max(np.abs(values), initial=0.0), 1.0e-30)
        axis.add_patch(Rectangle(
            (fit_times[0], record.distance_deg - height), fit_times[-1] - fit_times[0], 2 * height,
            facecolor="#e8f1f8", edgecolor="#7d9bb0", linewidth=0.48, zorder=1,
        ))
        axis.plot(times[visible], record.distance_deg + height * values / peak,
                  color="#687781", linewidth=0.45, zorder=2)
        axis.plot(fit_times, record.distance_deg + height * record.observed / peak,
                  color=_INK, linewidth=0.58, zorder=3)
        axis.plot(fit_times, record.distance_deg + height * synthetic / peak,
                  color=_ACCENT, linewidth=0.61, zorder=4)
    axis.set_xlim(0, end_s)
    axis.set_ylim(float(distances.min()) - height * 1.15, float(distances.max()) + height * 1.15)
    axis.set_xlabel("Time after event origin (s)", fontsize=8)
    axis.set_ylabel("Epicentral distance (deg)", fontsize=8)
    axis.tick_params(labelsize=7, width=0.6)
    axis.grid(axis="x", color="#e1e7ea", linewidth=0.45)
    axis.set_axisbelow(True)


def _origin_context_pages(pdf, dataset, context, first_page: int) -> int:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if not context:
        return 0
    phases = [phase for phase in dataset.phases if phase in context]
    groups = [phases[start:start + 2] for start in range(0, len(phases), 2)]
    rows = [row for group in context.values() for row in group]
    fit_end = max(float(record.window_start_rel_s + record.time_s[-1]) for record, _, _ in rows)
    duration = max(float(record.time_s[-1]) for record, _, _ in rows)
    data_end = max(float(times[-1]) for _, times, _ in rows)
    end_s = max(fit_end, min(data_end, fit_end + duration))

    for page, group in enumerate(groups, start=first_page):
        figure = Figure(figsize=(_PAGE[0] / 72, _PAGE[1] / 72), facecolor="white")
        event = dataset.request.event
        figure.text(.052, .95, f"PYFOCAL INVERSION REPORT  /  {event.event_id}",
                    fontsize=8, color=_MUTED, weight="bold")
        figure.text(.052, .89, "Waveform context from event origin", fontsize=16, color=_INK, weight="bold")
        figure.text(.052, .852, f"{_event_time(dataset)}  |  {event.place or event.event_id}",
                    fontsize=8.2, color=_MUTED)
        figure.legend(handles=[
            Line2D([], [], color="#687781", label="Observed context"),
            Line2D([], [], color=_INK, label="Observed fit"),
            Line2D([], [], color=_ACCENT, label="Synthetic fit"),
            Patch(facecolor="#e8f1f8", edgecolor="#7d9bb0", label="Fitted window"),
        ], loc="upper left", bbox_to_anchor=(.049, .831), ncol=4, frameon=False, fontsize=8)
        axes = figure.subplots(1, len(group), squeeze=False)[0]
        figure.subplots_adjust(left=.09, right=.951, bottom=.16, top=.75, wspace=.27)
        for axis, phase in zip(axes, group):
            _draw_origin_section(axis, context[phase], end_s)
            total = sum(record.phase == phase for record in dataset.records)
            label = phase.replace("_", " ").replace(" z", " Z").replace(" r", " R").replace(" t", " T")
            axis.set_title(f"{label}  |  {len(context[phase])} of {total} windows with context",
                           fontsize=9.5, color=_INK)
        figure.text(.052, .077,
                    "Context uses the saved phase passband. Each outlined interval shows the observed and synthetic samples used in the fit.",
                    fontsize=7.6, color=_MUTED)
        figure.text(.947, .052, str(page), ha="right", fontsize=8, color=_MUTED)
        pdf.savefig(figure)
    return len(groups)


def _figure_pages(dataset: WaveformFitDataset, target: BytesIO, context) -> int:
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    event = dataset.request.event
    phases = dataset.phases
    # Two panels leave enough width for waveforms, axis labels, and a legible map.
    groups = [phases[first:first + 2] for first in range(0, len(phases), 2)]
    with rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}), PdfPages(target) as pdf:
        for page, group in enumerate(groups, start=1):
            figure = Figure(figsize=(_PAGE[0] / 72, _PAGE[1] / 72), facecolor="white")
            figure.text(.052, .95, f"PYFOCAL INVERSION REPORT  /  {event.event_id}",
                        fontsize=8, color=_MUTED, weight="bold")
            figure.text(.052, .897, "\n".join(wrap(event.place or event.event_id, 68)),
                        fontsize=16, color=_INK, weight="bold", va="top")
            figure.text(.052, .791,
                        f"{_event_time(dataset)}  |  {event.latitude:.3f}°, {event.longitude:.3f}°"
                        f"  |  {dataset.forward_solver}  |  {dataset.source_depth_km:g} km"
                        f"  |  {dataset.waveform_units}",
                        fontsize=8.2, color=_MUTED)
            figure.text(.052, .76, dataset.solution_label.replace(";", "  |  "),
                        fontsize=9, color=_INK)
            grid = figure.add_gridspec(
                1, len(group) + 1, left=.084, right=.947, bottom=.17, top=.70,
                width_ratios=[1] * len(group) + [1.22], wspace=.44,
            )
            for column, phase in enumerate(group):
                axis = figure.add_subplot(grid[0, column])
                records = [record for record in dataset.records if record.phase == phase]
                _record_section(axis, records)
                label = phase.replace("_", " ").replace(" z", " Z").replace(" r", " R").replace(" t", " T")
                axis.set_title(f"{label}  |  {len(records)} windows", fontsize=9.5, color=_INK)
            draw_station_map(figure, grid[0, -1], dataset, group)
            figure.text(.052, .104, "Observed", fontsize=8, color=_INK, weight="bold")
            figure.text(.134, .104, "Synthetic", fontsize=8, color=_ACCENT, weight="bold")
            figure.text(.052, .076,
                        "Each observed/synthetic pair shares one peak-amplitude scale. Synthetics use the saved shifts.",
                        fontsize=7.6, color=_MUTED)
            figure.text(.947, .052, str(page), ha="right", fontsize=8, color=_MUTED)
            pdf.savefig(figure)
        context_count = _origin_context_pages(pdf, dataset, context, len(groups) + 1)
    return len(groups) + context_count


def _detail_pages(dataset, config, results, index, qc, processing, target, page_offset, context_note) -> None:
    from matplotlib import get_data_path
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle

    fonts = Path(get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("ReportSans", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("ReportSansBold", str(fonts / "DejaVuSans-Bold.ttf")))
    doc = SimpleDocTemplate(
        target, pagesize=_PAGE, leftMargin=_MARGIN, rightMargin=_MARGIN,
        topMargin=48, bottomMargin=41, title="PyFocal inversion report",
    )
    body = ParagraphStyle("Body", fontName="ReportSans", fontSize=8, leading=10.5, textColor=colors.HexColor(_INK))
    head = ParagraphStyle("Head", parent=body, fontName="ReportSansBold", textColor=colors.white)
    title = ParagraphStyle("Title", parent=body, fontName="ReportSansBold", fontSize=19, leading=23, spaceAfter=9)
    subsection = ParagraphStyle("Section", parent=body, fontName="ReportSansBold", fontSize=11, leading=15,
                                spaceBefore=11, spaceAfter=4, keepWithNext=True)
    story: list = []
    event = dataset.request.event

    def paragraph(value, style=body):
        return Paragraph(escape(_fmt(value)).replace("\n", "<br/>"), style)

    def heading(text, *, page=False):
        if page:
            story.append(PageBreak())
        story.append(paragraph(text, title if page or not story else subsection))

    def table(labels, values, widths):
        cells = [[paragraph(label, head) for label in labels]]
        cells.extend([paragraph(value) for value in row] for row in values)
        grid = LongTable(cells, colWidths=widths, repeatRows=1, splitInRow=1, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_INK)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#eef3f5"), colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.extend((grid, Spacer(1, 8)))

    def settings(values, missing):
        if values:
            table(("Setting", "Saved value"), values.items(), (237, 467))
        else:
            story.append(paragraph(missing))

    def header(canvas, current):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(_MUTED))
        canvas.setFont("ReportSans", 8)
        canvas.drawString(_MARGIN, _PAGE[1] - 27, f"PYFOCAL  /  {event.event_id}  /  INVERSION REPORT")
        canvas.setStrokeColor(colors.HexColor("#b9c9cf"))
        canvas.line(_MARGIN, _PAGE[1] - 34, _PAGE[0] - _MARGIN, _PAGE[1] - 34)
        canvas.drawRightString(_PAGE[0] - _MARGIN, 22, str(page_offset + current.page))
        canvas.restoreState()

    solution_type, primary_solution, primary = WaveformAppraiser()._saved_solution(results)
    primary_label = "Best double couple" if solution_type == "grid_search" else "Direct full moment tensor"
    solutions = [(primary_label, primary_solution, primary, _window_keys(primary))]
    alternative = results.get("appraisal_full_moment_tensor")
    if isinstance(alternative, dict) and isinstance(alternative.get("solution"), dict):
        solutions.append(("Aligned full moment tensor", alternative["solution"], alternative, _window_keys(alternative)))

    if not solutions[0][3]:
        solutions[0][3].update({
            (record.station, record.phase): {"weight": record.weight}
            for record in dataset.records
        })
    station_windows: dict[str, list[list[str]]] = defaultdict(lambda: [[] for _ in solutions])
    for column, (_, _, _, windows) in enumerate(solutions):
        for station, phase in windows:
            station_windows[station][column].append(phase)
    heading("Stations used")
    story.append(paragraph(f"{len(station_windows)} distinct station/location codes across the saved solutions."))
    story.append(Spacer(1, 8))
    counts = len(solutions)
    rows = []
    for station in sorted(station_windows):
        meta = index.get(station, {}).get("meta", {})
        lat, lon = dataset.station_locations.get(station, (None, None))
        rows.append([
            station, _fmt(lat, ".3f"), _fmt(lon, ".3f"),
            _fmt(meta.get("distance_deg"), ".2f"), _fmt(meta.get("azimuth_deg"), ".1f"),
            *(", ".join(sorted(phases)) if phases else "None" for phases in station_windows[station]),
        ])
    table(("Station", "Latitude", "Longitude", "Distance (deg)", "Azimuth (deg)",
           *(label + " windows" for label, *_ in solutions)),
          rows, (128, 74, 74, 88, 83, *([257 / counts] * counts)))

    heading("Best source properties", page=True)
    source_rows = [
        ("Event origin", _event_time(dataset)),
        ("Epicenter (latitude, longitude)", f"{event.latitude:.5f}°, {event.longitude:.5f}°"),
        ("Catalog magnitude", _fmt(event.magnitude, ".2f")),
        ("Catalog depth (km)", _fmt(config.get("event", {}).get("depth_km"), ".3f")),
    ]
    table(("Event property", "Value"), source_rows, (237, 467))
    properties = [
        ("Mw", "moment_magnitude", ".3f"),
        ("Scalar moment (N m)", "scalar_moment_nm", ".4e"),
        ("Strike (deg)", "strike_deg", ".2f"), ("Dip (deg)", "dip_deg", ".2f"), ("Rake (deg)", "rake_deg", ".2f"),
        *((f"{key.upper().replace('_', '')} (N m, up/south/east basis)", key, ".4e")
          for key in ("m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp")),
        ("Waveform variance reduction (%)", "waveform_variance_reduction", ".2f"),
        ("Spectral variance reduction (%)", "spectral_variance_reduction", ".2f"),
        ("Objective reduction (%)", "objective_reduction", ".2f"),
    ]

    def property_value(label, solution, details, key, pattern):
        value = solution.get(key)
        if key == "waveform_variance_reduction" and value is None:
            mode = details.get("misfit_objective", {}).get("mode", "waveform")
            if mode == "waveform":
                value = solution.get("variance_reduction")
        return _fmt(100 * value if value is not None and "(%)" in label else value, pattern)

    source_rows = [
        ("Inverted depth (km)", *(_fmt(d.get("source_depth_km", event.depth_km), ".3f") for _, _, d, _ in solutions)),
        *((label, *(property_value(label, sol, details, key, pattern) for _, sol, details, _ in solutions))
          for label, key, pattern in properties
          if any(property_value(label, sol, details, key, pattern) != "Unavailable"
                 for _, sol, details, _ in solutions)),
        *( (label, *(_fmt(d.get("source_type_decomposition", {}).get(key), ".2f") for _, _, d, _ in solutions))
           for label, key in (("Double couple (%)", "double_couple_percent"),
                              ("CLVD (%)", "clvd_percent"), ("Signed isotropic (%)", "signed_isotropic_percent"))
           if any(key in d.get("source_type_decomposition", {}) for _, _, d, _ in solutions)),
    ]
    table(("Solution property", *(label for label, *_ in solutions)), source_rows, (237, *([467 / counts] * counts)))

    heading("Acquisition and inversion settings", page=True)
    if context_note:
        story.append(paragraph(f"Origin-time record sections were unavailable. {context_note}"))
    heading("Catalog search")
    settings(config.get("event", {}).get("catalog_search") or {}, "Catalog search filters were not saved for this run.")
    heading("Waveform download")
    settings(processing.get("download_request") or {}, "Waveform provider and query filters were not saved for this run.")
    heading("Waveform processing")
    settings({key: value for key, value in processing.items() if key != "download_request"},
             "No waveform processing metadata accompanied this run.")
    heading("Effective inversion and window settings")
    objective = primary.get("misfit_objective", {})
    method = config.get("method")
    effective = {
        "Method": dataset.request.method if method is None else method,
        "Forward solver": primary.get("forward_solver", dataset.forward_solver),
        "Forward model or database": primary.get("forward_model_path") or primary.get("database_path"),
        "TauP model": config.get("velocity_model"),
        "Frequency-band configuration": config.get("frequency_band"),
        "Window mode": primary.get("windowing_mode") or qc.get("windowing_mode"),
        "Synthetic shift support": primary.get("synthetic_lag_support", "legacy_zero_padding"),
        "Waveform units": dataset.waveform_units,
        "Misfit": objective or {"mode": "waveform", "criterion": "least squares" if solution_type != "grid_search" else "waveform residual"},
        "Trace weighting mode": primary.get("trace_weighting", {}).get("mode"),
        "Inversion distance range (deg)": qc.get("distance_range_deg"),
        "Minimum coverage": qc.get("minimum_coverage_fraction"),
        "Minimum SNR": qc.get("minimum_snr"),
        "Noise window length (s)": qc.get("noise_window_s"),
        "Grid or depth search": primary.get("grid"),
    }
    if "phase_rayleigh_reference_velocity_km_s" in qc:
        effective["Rayleigh phase-window reference (km/s)"] = qc["phase_rayleigh_reference_velocity_km_s"]
    for name in ("p_time_alignment", "surface_time_alignment", "surface_envelope_alignment", "polarity_constraints"):
        value = primary.get(name)
        if isinstance(value, dict):
            effective[name] = {key: item for key, item in value.items() if not isinstance(item, (list, dict))}
    settings(effective, "")
    if dataset.skipped:
        heading("Waveform reconstructions skipped")
        for reason in dataset.skipped:
            story.append(paragraph(reason))
    if len(solutions) > 1:
        heading("Aligned full moment tensor")
        details = solutions[1][2]
        settings({
            "Method": "Six-component least squares with fixed synthetic shifts",
            "Trace weighting mode": details.get("trace_weighting", {}).get("mode"),
            "Synthetic shift support": details.get("synthetic_lag_support", "legacy_zero_padding"),
            "Matrix rank": details.get("matrix_rank"),
            "Condition number": details.get("condition_number"),
            "Selection": {key: value for key, value in details.get("channel_selection", {}).items()
                          if not isinstance(value, (list, dict))},
        }, "")
    heading("Saved configuration fields")
    story.append(paragraph("These fields include settings for available options that were inactive in the saved run."))
    story.append(Spacer(1, 7))
    settings(dict(sorted(config.get("extra_options", {}).items())), "No extra options were saved.")

    for label, _, details, windows in solutions:
        heading(f"Windows and weights / {label}", page=True)
        mode = "grid_search" if label == "Best double couple" else "direct_least_squares"
        shifts = WaveformAppraiser()._initial_shifts(mode, details)
        rows = []
        for (station, phase), item in sorted(windows.items()):
            meta = index.get(station, {}).get("meta", {}).get(phase, {})
            band = meta.get("filter_band_hz")
            rows.append((
                station, phase, _fmt(meta.get("window_start_rel_s"), ".2f"),
                _fmt(meta.get("window_duration_s"), ".2f"),
                " to ".join(_fmt(frequency, ".4f") for frequency in band) if band else "Unavailable",
                _fmt(item.get("weight"), ".5g"), _fmt(shifts.get((station, phase), 0.0), "+.2f"),
                _fmt(meta.get("coverage_fraction"), ".2f"), _fmt(meta.get("snr"), ".2f"),
            ))
        table(("Station", "Window", "Start (s)", "Length (s)", "Filter (Hz)", "Weight",
               "Shift (s)", "Coverage", "SNR"), rows, (124, 93, 70, 66, 100, 72, 63, 65, 51))
    doc.build(story, onFirstPage=header, onLaterPages=header)


def save_inversion_pdf(dataset: WaveformFitDataset, destination: Path) -> None:
    """Write a vector PDF for the saved inversion and its waveform appraisal."""
    from pypdf import PdfWriter

    if dataset.request is None or not dataset.records:
        raise ValueError("Saved waveform fits are required for the report.")
    root = dataset.inversion_dir
    config_path = root / "config.json"
    config = _read_object(config_path)
    results = _read_object(root / "results.json")
    if dataset.solution and WaveformAppraiser()._saved_solution(results)[1] != dataset.solution:
        raise ValueError("The saved solution changed. Reload Fits and export the report again.")
    index = _read_object(root / "window_index.json")
    qc = _read_object(root / "window_qc.json", optional=True)
    processing = config.get("waveform_processing")
    if processing is None:  # Older runs can use processing metadata only if it predates the inversion.
        path = dataset.event_root / "waveforms" / "processing.json"
        processing = (
            _read_object(path, optional=True)
            if path.is_file() and path.stat().st_mtime_ns <= config_path.stat().st_mtime_ns else {}
        )
    context, context_note = _origin_context(dataset, processing, config_path)
    with BytesIO() as figures, BytesIO() as details:
        page_count = _figure_pages(dataset, figures, context)
        _detail_pages(dataset, config, results, index, qc, processing, details, page_count, context_note)
        writer = PdfWriter()
        for pages in (figures, details):
            pages.seek(0)
            writer.append(pages, import_outline=False)
        writer.add_metadata({"/Title": f"{dataset.request.event.event_id} | PyFocal inversion report",
                             "/Creator": "PyFocal"})
        with NamedTemporaryFile(dir=destination.parent, suffix=".pdf", delete=False) as output:
            temporary = Path(output.name)
        try:
            writer.write(temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
