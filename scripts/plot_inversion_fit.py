#!/usr/bin/env python3
"""Plot saved inversion windows against the best forward-model solution."""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path


USGS_MINERAL_EVENT_ID = "se609212"
USGS_MINERAL_URL = "https://earthquake.usgs.gov/earthquakes/eventpage/se609212/moment-tensor"
USGS_W_PHASE_SDR = (178.0, 57.0, 71.0)
USGS_W_PHASE_MW = 5.8
USGS_W_PHASE_DEPTH_KM = 11.0


def _parse_sdr(value: str) -> tuple[float, float, float]:
    try:
        strike, dip, rake = (float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected strike,dip,rake.") from exc
    return strike, dip, rake


def _phase_variance_reduction(records: list[dict[str, object]], synthetic_key: str = "synthetic") -> float:
    import numpy as np

    data_energy = 0.0
    residual_energy = 0.0
    for item in records:
        valid = np.isfinite(item["observed"]) & np.isfinite(item[synthetic_key])
        if not np.any(valid):
            continue
        observed = item["observed"][valid]
        synthetic = item[synthetic_key][valid]
        data_energy += float(np.dot(observed, observed))
        residual_energy += float(np.dot(observed - synthetic, observed - synthetic))
    return 1.0 - residual_energy / data_energy if data_energy > 0.0 else float("nan")


def _best_waveform_xcorr_shift(synthetic, observed, max_shift_samples: int | None = None):
    """Return a signed-normalized waveform-correlation lag with optional cap."""
    import numpy as np
    from scipy.signal import correlate, correlation_lags

    npts = min(len(synthetic), len(observed))
    if npts < 4:
        return 0, None
    synthetic = np.asarray(synthetic[:npts], dtype=float)
    observed = np.asarray(observed[:npts], dtype=float)
    lags = correlation_lags(npts, npts, mode="full")
    numerator = correlate(observed, synthetic, mode="full", method="fft")
    overlap = npts - np.abs(lags)
    valid = overlap >= 4
    if max_shift_samples is not None:
        valid &= np.abs(lags) <= max_shift_samples
    prefix_syn = np.concatenate(([0.0], np.cumsum(synthetic * synthetic)))
    prefix_obs = np.concatenate(([0.0], np.cumsum(observed * observed)))
    syn_start = np.maximum(0, -lags)
    obs_start = np.maximum(0, lags)
    syn_energy = prefix_syn[syn_start + overlap] - prefix_syn[syn_start]
    obs_energy = prefix_obs[obs_start + overlap] - prefix_obs[obs_start]
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = numerator / np.sqrt(syn_energy * obs_energy)
    correlation[~valid | ~np.isfinite(correlation)] = -np.inf
    if not np.isfinite(correlation).any():
        return 0, None
    index = int(np.argmax(correlation))
    return int(lags[index]), (float(correlation[index]) if math.isfinite(float(correlation[index])) else None)


def _add_beachball(ax, sdr: tuple[float, float, float], title: str, detail: str, color: str) -> None:
    from obspy.imaging.beachball import beach

    ball = beach(sdr, xy=(0.0, 0.0), width=170.0, facecolor=color, edgecolor="black", linewidth=0.8)
    ax.add_collection(ball)
    ax.set(xlim=(-100.0, 100.0), ylim=(-100.0, 100.0), aspect="equal")
    ax.set_title(title, fontsize=11)
    ax.text(0.0, -118.0, detail, ha="center", va="top", fontsize=9)
    ax.axis("off")


def _plot_record_section(
    ax,
    records: list[dict[str, object]],
    title: str,
    duration_s: float,
    total_count: int,
    synthetic_label: str,
    usgs_label: str,
    *,
    amplitude_scale: float = 1.0,
    compact_title: bool = False,
    annotate_usgs_shifts: bool = False,
    show_usgs_synthetic: bool = True,
) -> None:
    import numpy as np

    records.sort(key=lambda item: (float(item["distance_deg"]), str(item["station"])))
    for index, item in enumerate(records):
        observed = item["observed"]
        synthetic = item["synthetic"]
        usgs_synthetic = item["usgs_synthetic"]
        # A shared per-trace scale keeps large synthetic amplitude mismatches
        # visible without allowing a few traces to obscure the record section.
        finite_synthetic = synthetic[np.isfinite(synthetic)]
        scale = max(
            float(np.max(np.abs(observed))),
            float(np.max(np.abs(finite_synthetic))) if len(finite_synthetic) else 0.0,
            1.0e-30,
        )
        time = item["time_s"]
        amplitude = 0.36 * amplitude_scale
        ax.plot(time, index + amplitude * observed / scale, color="black", linewidth=0.42, zorder=2)
        if show_usgs_synthetic:
            ax.plot(time, index + amplitude * usgs_synthetic / scale, color="C2", linewidth=0.72, zorder=3)
        ax.plot(time, index + amplitude * synthetic / scale, color="C3", linewidth=0.78, zorder=4)
        if show_usgs_synthetic and annotate_usgs_shifts:
            ax.text(
                duration_s + 1.5,
                index,
                f"{float(item['usgs_shift_s']):+.0f}",
                fontsize=6.5,
                ha="left",
                va="center",
                color="C2",
                clip_on=False,
            )

    count = len(records)
    ticks = sorted(set(int(round(value)) for value in np.linspace(0, max(0, count - 1), min(6, count))))
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{records[item]['distance_deg']:.2f}" for item in ticks])
    ax.set(
        xlim=(0.0, duration_s + (20.0 if show_usgs_synthetic and annotate_usgs_shifts else 0.0)),
        ylim=(-0.8, max(0.8, count - 0.2)),
        xlabel="Time after window start (s)",
        ylabel="Distance (deg; sorted traces)",
        title=(
            f"{title}\n{count} traces; VR={_phase_variance_reduction(records) * 100.0:.1f}%"
            if compact_title
            else
            f"{title} ({count} displayed of {total_count}; "
            f"PyFocal VR={_phase_variance_reduction(records) * 100.0:.1f}%"
            + (f"; Ref VR={_phase_variance_reduction(records, 'usgs_synthetic') * 100.0:.1f}%" if show_usgs_synthetic else "")
            + ")"
        ),
    )
    ax.grid(axis="x", color="0.88", linewidth=0.7)
    if show_usgs_synthetic and annotate_usgs_shifts:
        ax.text(
            duration_s + 1.5,
            max(0, count - 0.25),
            "USGS\nshift (s)",
            fontsize=7,
            ha="left",
            va="bottom",
            color="C2",
            clip_on=False,
        )
    ax.plot([], [], color="black", linewidth=1.0, label="Observed")
    if show_usgs_synthetic:
        ax.plot([], [], color="C2", linewidth=1.1, label=usgs_label)
    ax.plot([], [], color="C3", linewidth=1.2, label=synthetic_label)
    ax.legend(loc="upper right", fontsize=8, frameon=True)


def _display_subset(records: list[dict[str, object]], stride: int, duration_s: float):
    """Keep evenly distributed traces and the requested initial time span."""
    selected: list[dict[str, object]] = []
    for item in sorted(records, key=lambda value: (float(value["distance_deg"]), str(value["station"])))[::stride]:
        keep = item["time_s"] <= duration_s
        if int(keep.sum()) < 4:
            continue
        selected.append({
            **item,
            "observed": item["observed"][keep],
            "synthetic": item["synthetic"][keep],
            "usgs_synthetic": item["usgs_synthetic"][keep],
            "time_s": item["time_s"][keep],
        })
    return selected


def make_plot(
    event_root: Path,
    output: Path,
    usgs_sdr: tuple[float, float, float] | None,
    usgs_label: str,
    *,
    record_stride: int = 1,
    duration_s: float = 300.0,
    usgs_magnitude: float = USGS_W_PHASE_MW,
    usgs_depth_km: float = USGS_W_PHASE_DEPTH_KM,
    align_usgs_waveforms: bool = False,
    usgs_max_shift_s: float | None = None,
    inversion_dir: Path | None = None,
    minimum_distance_deg: float = 0.0,
    amplitude_scale: float = 1.0,
    horizontal_scale: float = 1.0,
    annotate_usgs_shifts: bool = False,
    show_usgs_synthetic: bool = True,
    show_reference: bool = True,
    reference_title: str = "USGS preferred W-phase",
) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np
    from obspy import read

    from pyfocal.models import InversionRequest, SeismicEvent
    from pyfocal.services import InversionEngine
    from pyfocal.services.forward import open_forward_solver
    from pyfocal.utils import waveform_unit_to_kind

    inversion_dir = inversion_dir or event_root / "inversion"
    config = json.loads((inversion_dir / "config.json").read_text(encoding="utf-8"))
    result_payload = json.loads((inversion_dir / "results.json").read_text(encoding="utf-8"))
    window_index = json.loads((inversion_dir / "window_index.json").read_text(encoding="utf-8"))
    grid = result_payload.get("grid_search", result_payload)
    direct = result_payload.get(
        "appraisal_full_moment_tensor",
        result_payload.get("direct_least_squares", {}),
    )
    options = config.get("extra_options", {})
    forward_solver_name = str(options.get("forward_solver", "instaseis"))
    model_option = (
        "pyfk_model_path"
        if forward_solver_name.lower() == "pyfk"
        else "instaseis_db_path"
    )
    forward_model_path = Path(str(options.get(model_option, ""))).expanduser()
    if (
        forward_solver_name.lower() == "pyfk"
        and str(options.get("pyfk_model_mode", "fixed")).lower()
        == "crust1_path_average"
    ):
        database_label = "CRUST1.0 path averages"
    else:
        database_label = forward_model_path.name or forward_solver_name
    is_direct = isinstance(direct, dict) and isinstance(direct.get("solution"), dict)
    if is_direct:
        best = direct["solution"]
        alignment = direct.get("surface_envelope_alignment", {})
        pyfocal_depth_km = float(direct.get("source_depth_km", config.get("event", {}).get("depth_km", 0.0)))
        station_shifts = {
            str(item.get("station")): float(item.get("shift_s", 0.0))
            for item in alignment.get("station_shifts", [])
            if isinstance(item, dict)
        }
        alignment_shifts: dict[tuple[str, str], float] = {}
    else:
        best = grid["best_solution"]
        alignment = grid.get("surface_time_alignment", {})
        p_alignment = grid.get("p_time_alignment", {})
        pyfocal_depth_km = float(grid.get("source_depth_km", config.get("event", {}).get("depth_km", 0.0)))
        alignment_shifts = {
            (str(item.get("station")), str(item.get("window"))): float(item.get("shift_s", 0.0))
            for item in (
                alignment.get("best_solution_shifts", [])
                + p_alignment.get("best_solution_shifts", [])
            )
            if isinstance(item, dict)
        }
        if (
            str(alignment.get("mode", "none")) == "none"
            and str(p_alignment.get("mode", "none")) != "none"
        ):
            alignment = p_alignment
        station_shifts = {}
    event_data = config["event"]
    event = SeismicEvent(
        event_id=event_data["event_id"],
        origin_time=__import__("datetime").datetime.fromisoformat(event_data["origin_time"]),
        latitude=float(event_data["latitude"]),
        longitude=float(event_data["longitude"]),
        depth_km=float(event_data["depth_km"]),
        magnitude=float(event_data["magnitude"]),
        place=event_data["place"],
    )
    request = InversionRequest(
        event=event,
        event_root=event_root,
        method=config["method"],
        velocity_model=config["velocity_model"],
        frequency_band=config.get("frequency_band", ""),
        extra_options=config["extra_options"],
    )
    engine = InversionEngine()
    origin = engine._event_origin_utc(request)
    options = request.extra_options
    rayleigh_periods = options.get("rayleigh_period_range_s", "20-60")
    love_periods = options.get("love_period_range_s", "20-60")
    regional_periods = options.get("regional_period_range_s", "14.3-33.3")
    p_periods = options.get("p_period_range_s", "10-30")
    window_description = options.get("surface_window_description")
    forward_solver = open_forward_solver(options)
    kind = waveform_unit_to_kind(options.get("waveform_units", "DISP"))
    mt_vector = np.asarray(
        [best[key] for key in ("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp")], dtype=float
    )
    usgs_mt_vector = None
    if show_usgs_synthetic:
        if usgs_sdr is None:
            raise ValueError("A reference SDR is required for reference synthetics.")
        usgs_scalar_moment = 10.0 ** (1.5 * usgs_magnitude + 9.1)
        usgs_mt_vector = engine._double_couple_coefficients(*usgs_sdr) * usgs_scalar_moment

    has_regional = any(
        any(phase in entry for phase in ("Regional_z", "Regional_r", "Regional_t"))
        for entry in window_index.values()
        if isinstance(entry, dict)
    )
    has_p = any(
        any(phase in entry for phase in ("Pz", "Pr"))
        for entry in window_index.values()
        if isinstance(entry, dict)
    )
    records: dict[str, list[dict[str, object]]] = (
        {
            **({"Pz": [], "Pr": []} if has_p else {}),
            "Regional_z": [],
            "Regional_r": [],
            "Regional_t": [],
        }
        if has_regional
        else {"Pz": [], "Pr": []}
        if has_p
        else {"Rayleigh_z": [], "Love_t": []}
    )
    if not window_description:
        window_description = (
            "DIST/3.3 -40/+50 s regional windows"
            if has_regional
            else "TauP P-wave windows"
            if has_p
            else "surface-wave windows beginning at 5 km/s"
        )
    usgs_alignment_details: list[dict[str, object]] = []
    receiver_distances = [
        float(entry.get("meta", {}).get("distance_deg"))
        for entry in window_index.values()
        if isinstance(entry, dict)
        and entry.get("meta", {}).get("distance_deg") is not None
        and float(entry.get("meta", {}).get("distance_deg")) >= minimum_distance_deg
    ]
    receiver_contexts = []
    for station, entry in window_index.items():
        if not isinstance(entry, dict):
            continue
        meta = entry.get("meta", {})
        try:
            distance = float(meta["distance_deg"])
            latitude = float(meta["station_latitude_deg"])
            longitude = float(meta["station_longitude_deg"])
        except (KeyError, TypeError, ValueError):
            continue
        if distance < minimum_distance_deg:
            continue
        receiver_contexts.append(
            {
                "receiver_id": station,
                "distance_deg": distance,
                "latitude": latitude,
                "longitude": longitude,
            }
        )
    forward_solver.prepare(
        receiver_distances,
        pyfocal_depth_km,
        origin,
        kind,
        receivers=receiver_contexts,
        source_latitude=event.latitude,
        source_longitude=event.longitude,
    )
    if show_usgs_synthetic and abs(usgs_depth_km - pyfocal_depth_km) > 1.0e-6:
        forward_solver.prepare(
            receiver_distances,
            usgs_depth_km,
            origin,
            kind,
            receivers=receiver_contexts,
            source_latitude=event.latitude,
            source_longitude=event.longitude,
        )
    for station, entry in sorted(window_index.items()):
        meta = entry.get("meta", {})
        try:
            distance_deg = float(meta["distance_deg"])
            azimuth_deg = float(meta["azimuth_deg"])
        except (KeyError, TypeError, ValueError):
            continue
        if distance_deg < minimum_distance_deg:
            continue
        greens = forward_solver.get_greens_function(
            epicentral_distance_in_degree=distance_deg,
            source_depth_in_m=pyfocal_depth_km * 1000.0,
            origin_time=origin,
            kind=kind,
            return_obspy_stream=True,
            receiver_id=station,
        )
        usgs_greens = greens
        if show_usgs_synthetic and abs(usgs_depth_km - event.depth_km) > 1.0e-6:
            usgs_greens = forward_solver.get_greens_function(
                epicentral_distance_in_degree=distance_deg,
                source_depth_in_m=usgs_depth_km * 1000.0,
                origin_time=origin,
                kind=kind,
                return_obspy_stream=True,
                receiver_id=station,
            )
        for phase in records:
            filename = entry.get(phase)
            if not filename:
                continue
            trace = read(filename)[0]
            design = engine._forward_design_matrix(
                forward_solver,
                greens,
                phase,
                trace,
                origin,
                azimuth_deg,
                engine._band_for_window(request, phase),
                kind,
                processing_style=engine._regional_processing_style(request),
            )
            if design is None:
                continue
            observed = engine._trace_array(trace, np)
            synthetic = design @ mt_vector
            if show_usgs_synthetic:
                usgs_design = design if usgs_greens is greens else engine._forward_design_matrix(
                    forward_solver,
                    usgs_greens,
                    phase,
                    trace,
                    origin,
                    azimuth_deg,
                    engine._band_for_window(request, phase),
                    kind,
                    processing_style=engine._regional_processing_style(request),
                )
                if usgs_design is None:
                    continue
                usgs_synthetic = usgs_design @ usgs_mt_vector
            else:
                usgs_synthetic = np.full_like(synthetic, np.nan)
            time_s = trace.times()
            shift_s = station_shifts.get(station, 0.0) if is_direct else alignment_shifts.get((station, phase), 0.0)
            # Positive saved shifts delay the synthetic. Interpolation leaves
            # non-overlapping edges out of the display rather than wrapping.
            if shift_s:
                synthetic = np.interp(time_s - shift_s, time_s, synthetic, left=np.nan, right=np.nan)
            valid = np.isfinite(observed) & np.any(np.abs(design) > 0.0, axis=1)
            if int(valid.sum()) < 4:
                continue
            observed = observed[valid]
            synthetic = synthetic[valid]
            usgs_synthetic = usgs_synthetic[valid]
            time_s = time_s[valid]
            usgs_shift_s = 0.0
            usgs_correlation: float | None = None
            if align_usgs_waveforms and phase in engine._ALIGNMENT_WINDOWS:
                max_shift_samples = (
                    int(round(usgs_max_shift_s / trace.stats.delta)) if usgs_max_shift_s is not None else None
                )
                lag, usgs_correlation = _best_waveform_xcorr_shift(
                    usgs_synthetic,
                    observed,
                    max_shift_samples,
                )
                usgs_shift_s = float(lag * trace.stats.delta)
                if lag:
                    usgs_synthetic = np.interp(
                        time_s - usgs_shift_s,
                        time_s,
                        usgs_synthetic,
                        left=np.nan,
                        right=np.nan,
                    )
                usgs_alignment_details.append(
                    {
                        "station": station,
                        "window": phase,
                        "shift_s": usgs_shift_s,
                        "correlation": usgs_correlation,
                    }
                )
            records[phase].append(
                {
                    "station": station,
                    "distance_deg": distance_deg,
                    "observed": observed,
                    "synthetic": synthetic,
                    "usgs_synthetic": usgs_synthetic,
                    "time_s": time_s,
                    "shift_s": shift_s,
                    "usgs_shift_s": usgs_shift_s,
                }
            )

    display_records = {
        phase: _display_subset(phase_records, record_stride, duration_s)
        for phase, phase_records in records.items()
    }
    direct_vr = _phase_variance_reduction([item for phase_records in records.values() for item in phase_records])
    usgs_vr = _phase_variance_reduction(
        [item for phase_records in records.values() for item in phase_records], "usgs_synthetic"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    base_figure_size = (
        (18.0, 24.0)
        if has_regional and has_p
        else (18.0, 17.25)
        if has_regional
        else (15.0, 17.25)
    )
    figure = plt.figure(
        figsize=(base_figure_size[0] * horizontal_scale, base_figure_size[1]),
        layout="constrained",
    )
    narrow_layout = horizontal_scale < 0.6
    grid_spec = figure.add_gridspec(
        2,
        2,
        height_ratios=((3.0, 8.0) if narrow_layout else (2.0, 8.0)),
    )
    if show_reference:
        if usgs_sdr is None:
            raise ValueError("A reference SDR is required for a reference beachball.")
        top = (
            grid_spec[0, :].subgridspec(2, 2, height_ratios=(1.7, 1.0))
            if narrow_layout
            else grid_spec[0, :].subgridspec(1, 3, width_ratios=(1.0, 1.0, 2.6))
        )
        _add_beachball(
            figure.add_subplot(top[0, 0]),
            usgs_sdr,
            "USGS W-phase" if narrow_layout else reference_title,
            f"{usgs_label}\nSDR {usgs_sdr[0]:.0f}/{usgs_sdr[1]:.0f}/{usgs_sdr[2]:.0f}",
            "C0",
        )
        solution_axis = figure.add_subplot(top[0, 1])
        details_axis = figure.add_subplot(top[1, :] if narrow_layout else top[0, 2])
    else:
        top = grid_spec[0, :].subgridspec(1, 2, width_ratios=(1.0, 3.6))
        solution_axis = figure.add_subplot(top[0, 0])
        details_axis = figure.add_subplot(top[0, 1])
    solution_mechanism = (
        (best["m_rr"], best["m_tt"], best["m_pp"], best["m_rt"], best["m_rp"], best["m_tp"])
        if is_direct
        else (float(best["strike_deg"]), float(best["dip_deg"]), float(best["rake_deg"]))
    )
    active_phase_specs = (
        (
            [
                ("Pz", "P Z", p_periods),
                ("Pr", "P R", p_periods),
            ]
            if has_p
            else []
        )
        + [
            ("Regional_z", "Regional Z", regional_periods),
            ("Regional_r", "Regional R", regional_periods),
            ("Regional_t", "Regional T", regional_periods),
        ]
        if has_regional
        else [
            ("Pz", "P Z", p_periods),
            ("Pr", "P R", p_periods),
        ]
        if has_p
        else [
            ("Rayleigh_z", "Rayleigh Z", rayleigh_periods),
            ("Love_t", "Love T", love_periods),
        ]
    )
    active_phase_specs = [item for item in active_phase_specs if records[item[0]]]
    regional_components = "/".join(
        title.rsplit(" ", 1)[-1]
        for phase, title, _periods in active_phase_specs
        if phase.startswith("Regional_")
    )
    phase_period_text = (
        (
            f"P Z/R, {p_periods} s; Regional {regional_components}, {regional_periods} s"
            if has_p
            else f"Regional {regional_components}, {regional_periods} s"
        )
        if has_regional
        else ", ".join(
            f"{name.split()[0]} {periods} s"
            for _phase, name, periods in active_phase_specs
        )
    )
    solution_title = (
        "PyFocal Direct Full MT"
        if is_direct
        else "PyFocal regional + P grid"
        if has_regional and has_p
        else "PyFocal regional grid"
        if has_regional
        else "PyFocal P-only grid"
        if has_p
        else f"PyFocal {'/'.join(name.split()[0] for _phase, name, _periods in active_phase_specs)} grid"
    )
    solution_detail = (
        f"Full MT; Mw {best['moment_magnitude']:.2f}"
        if is_direct
        else f"SDR {best['strike_deg']:.0f}/{best['dip_deg']:.0f}/{best['rake_deg']:.0f}; Mw {best['moment_magnitude']:.2f}"
    )
    _add_beachball(
        solution_axis,
        solution_mechanism,
        "PyFocal solution" if narrow_layout else solution_title,
        solution_detail,
        "C3",
    )
    details = details_axis
    details.axis("off")
    details.text(
        0.0,
        0.94,
        (
            f"{event.place}, "
            f"{event.origin_time.date().isoformat()} ({event.event_id})"
        ),
        fontsize=10 if narrow_layout else 13,
        fontweight="bold",
        transform=details.transAxes,
    )
    details.text(
        0.0,
        0.50,
        textwrap.fill(
            f"{database_label} {forward_solver.name} forward model; {kind}; {phase_period_text}; "
            f"{duration_s:.0f} s displayed from {window_description}; "
            "black = observed, red = synthetic. "
            + (
                f"Green = reference ({usgs_magnitude:.2f}, {usgs_depth_km:.1f} km; "
                f"{'waveform aligned +/-' + f'{usgs_max_shift_s:.0f} s' if usgs_max_shift_s is not None else 'unrestricted waveform aligned' if align_usgs_waveforms else 'unshifted'}); "
                if show_usgs_synthetic
                else ""
            )
            + f"red alignment: {alignment.get('mode', 'none')}; "
            f"PyFocal source depth: {pyfocal_depth_km:.1f} km.",
            width=62,
        )
        if narrow_layout
        else
        f"{database_label} {forward_solver.name} forward model; {kind}; {phase_period_text};\n"
        f"{duration_s:.0f} s displayed from {window_description}; black = observed, red = synthetic.\n"
        + (
            f"Green = reference ({usgs_magnitude:.2f}, {usgs_depth_km:.1f} km; "
            f"{'waveform aligned +/-' + f'{usgs_max_shift_s:.0f} s' if usgs_max_shift_s is not None else 'unrestricted waveform aligned' if align_usgs_waveforms else 'unshifted'}); "
            if show_usgs_synthetic else ""
        )
        + f"red alignment: {alignment.get('mode', 'none')}; PyFocal source depth: {pyfocal_depth_km:.1f} km.",
        fontsize=7.5 if narrow_layout else 10,
        transform=details.transAxes,
    )
    details.text(
        0.0,
        0.08,
        textwrap.fill(
            f"Unweighted plotted-window VR: {'Direct MT' if is_direct else 'Grid'} {direct_vr * 100.0:.1f}%"
            + (f"; reference {usgs_vr * 100.0:.1f}%" if show_usgs_synthetic else "")
            + f" across {sum(len(phase_records) for phase_records in records.values())} traces. "
            f"Distance >= {minimum_distance_deg:.1f} deg; displaying every {record_stride} trace; "
            f"amplitudes normalized per trace at {amplitude_scale:.1f}x.",
            width=62,
        )
        if narrow_layout
        else
        f"Unweighted plotted-window VR: {'Direct MT' if is_direct else 'Grid'} {direct_vr * 100.0:.1f}%"
        + (f"; reference {usgs_vr * 100.0:.1f}%" if show_usgs_synthetic else "")
        + f" across {sum(len(phase_records) for phase_records in records.values())} traces. "
        f"Distance >= {minimum_distance_deg:.1f} deg; displaying every {record_stride} trace; "
        f"amplitudes are normalized per trace and displayed at {amplitude_scale:.1f}x.",
        fontsize=7 if narrow_layout else 9,
        transform=details.transAxes,
    )
    if has_regional and has_p:
        phase_grid = grid_spec[1, :].subgridspec(2, 6)
        phase_positions = {
            "Pz": (0, slice(0, 3)),
            "Pr": (0, slice(3, 6)),
            "Regional_z": (1, slice(0, 2)),
            "Regional_r": (1, slice(2, 4)),
            "Regional_t": (1, slice(4, 6)),
        }
    else:
        phase_grid = grid_spec[1, :].subgridspec(1, len(active_phase_specs))
        phase_positions = {
            phase: (0, index)
            for index, (phase, _title, _periods) in enumerate(active_phase_specs)
        }
    for phase, title, _periods in active_phase_specs:
        panel_duration_s = min(
            duration_s,
            max(
                (
                    float(item["time_s"][-1])
                    for item in display_records[phase]
                    if len(item["time_s"])
                ),
                default=duration_s,
            ),
        )
        _plot_record_section(
            figure.add_subplot(phase_grid[phase_positions[phase]]),
            display_records[phase],
            title,
            panel_duration_s,
            len(records[phase]),
            "Direct MT synthetic" if is_direct else "Best grid synthetic",
            "Reference synthetic (waveform aligned)" if align_usgs_waveforms else "Reference synthetic (unshifted)",
            amplitude_scale=amplitude_scale,
            compact_title=narrow_layout,
            annotate_usgs_shifts=annotate_usgs_shifts,
            show_usgs_synthetic=show_usgs_synthetic,
        )
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)

    metadata = {
        "event_id": event.event_id,
        "solution_type": "direct_least_squares" if is_direct else "grid_search",
        "forward_solver": forward_solver.name,
        "forward_model_path": str(forward_solver.path),
        "best_grid_solution": best,
        "surface_time_alignment": alignment,
        "usgs_waveform_alignment": {
            "mode": "waveform_xcorr" if align_usgs_waveforms else "none",
            "max_shift_s": usgs_max_shift_s,
            "shift_convention": "Positive values delay the synthetic relative to observed data.",
            "trace_shifts": usgs_alignment_details,
            "variance_reduction": usgs_vr,
        },
        "usgs_preferred_w_phase": {
            "source_url": (
                USGS_MINERAL_URL if event.event_id == USGS_MINERAL_EVENT_ID else None
            ) if show_reference else None,
            "nodal_plane_1_sdr_deg": list(usgs_sdr) if show_reference else None,
            "label": usgs_label if show_reference else None,
        } if show_reference else None,
        "waveform_display": {
            "record_stride": record_stride,
            "duration_s": duration_s,
            "phase_counts": {
                phase: len(phase_records)
                for phase, phase_records in display_records.items()
            },
            "phase_variance_reduction": {
                phase: _phase_variance_reduction(phase_records)
                for phase, phase_records in display_records.items()
            },
            "direct_variance_reduction": direct_vr,
            "amplitude_normalization": "Each observed/synthetic trace pair is divided by their shared maximum absolute amplitude in the saved window.",
            "minimum_distance_deg": minimum_distance_deg,
            "amplitude_scale": amplitude_scale,
            "horizontal_scale": horizontal_scale,
            "usgs_shifts_annotated": annotate_usgs_shifts,
            "synthetics_shown": show_usgs_synthetic,
            "reference_shown": show_reference,
        },
    }
    output.with_name(f"{output.stem}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_root", type=Path, help="PyFocal event directory containing inversion artifacts.")
    parser.add_argument("--output", type=Path, help="Output PNG path. Defaults to inversion/waveform_fit_rayleigh_love.png.")
    parser.add_argument(
        "--usgs-sdr",
        type=_parse_sdr,
        help="Reference strike,dip,rake for comparison. Omit when no reference solution exists.",
    )
    parser.add_argument(
        "--usgs-label",
        default="Mww 5.8, centroid depth 11 km",
        help="Short label below the USGS beachball.",
    )
    parser.add_argument(
        "--reference-title",
        default="USGS preferred W-phase",
        help="Title above the blue comparison beachball.",
    )
    parser.add_argument("--record-stride", type=int, default=1, help="Plot every Nth distance-sorted trace (default: 1).")
    parser.add_argument("--duration-s", type=float, default=300.0, help="Displayed time after window start in seconds (default: 300).")
    parser.add_argument("--usgs-mw", type=float, default=USGS_W_PHASE_MW, help="USGS W-phase magnitude for green synthetics.")
    parser.add_argument("--usgs-depth-km", type=float, default=USGS_W_PHASE_DEPTH_KM, help="USGS W-phase source depth for green synthetics.")
    parser.add_argument(
        "--align-usgs-waveforms",
        action="store_true",
        help="Apply unrestricted signed waveform cross-correlation shifts to green USGS synthetics.",
    )
    parser.add_argument(
        "--usgs-max-shift-s",
        type=float,
        help="Maximum absolute waveform-correlation shift for green USGS synthetics; omit for no limit.",
    )
    parser.add_argument(
        "--inversion-dir",
        type=Path,
        help="Directory containing config.json, results.json, and window_index.json; defaults to EVENT_ROOT/inversion.",
    )
    parser.add_argument("--min-distance-deg", type=float, default=0.0, help="Only plot stations at or beyond this distance.")
    parser.add_argument("--amplitude-scale", type=float, default=1.0, help="Vertical display multiplier after per-trace normalization.")
    parser.add_argument(
        "--horizontal-scale",
        type=float,
        default=1.0,
        help="Multiply the figure width by this factor without changing its height.",
    )
    parser.add_argument(
        "--annotate-usgs-shifts",
        action="store_true",
        help="Write each fitted USGS waveform shift in seconds to the right of its trace.",
    )
    parser.add_argument(
        "--hide-usgs-synthetic",
        action="store_true",
        help="Keep the USGS beachball but omit USGS synthetic traces from waveform panels.",
    )
    parser.add_argument(
        "--hide-reference",
        action="store_true",
        help="Omit the reference beachball and reference synthetic traces.",
    )
    args = parser.parse_args()
    event_root = args.event_root.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else event_root / "inversion" / "waveform_fit_rayleigh_love.png"
    if args.record_stride < 1:
        parser.error("--record-stride must be at least 1.")
    if args.duration_s <= 0.0:
        parser.error("--duration-s must be positive.")
    if args.usgs_max_shift_s is not None and args.usgs_max_shift_s <= 0.0:
        parser.error("--usgs-max-shift-s must be positive.")
    if args.min_distance_deg < 0.0 or args.min_distance_deg > 180.0:
        parser.error("--min-distance-deg must be in the range 0-180.")
    if args.amplitude_scale <= 0.0:
        parser.error("--amplitude-scale must be positive.")
    if args.horizontal_scale <= 0.0:
        parser.error("--horizontal-scale must be positive.")
    inversion_dir = (
        args.inversion_dir.expanduser().resolve()
        if args.inversion_dir
        else event_root / "inversion"
    )
    try:
        event_id = str(
            json.loads((inversion_dir / "config.json").read_text(encoding="utf-8"))
            .get("event", {})
            .get("event_id", "")
        )
    except Exception:
        event_id = ""
    reference_sdr = args.usgs_sdr
    if reference_sdr is None and event_id == USGS_MINERAL_EVENT_ID:
        reference_sdr = USGS_W_PHASE_SDR
    show_reference = not args.hide_reference and reference_sdr is not None
    print(
        make_plot(
            event_root,
            output,
            reference_sdr,
            args.usgs_label,
            record_stride=args.record_stride,
            duration_s=args.duration_s,
            usgs_magnitude=args.usgs_mw,
            usgs_depth_km=args.usgs_depth_km,
            align_usgs_waveforms=args.align_usgs_waveforms and show_reference,
            usgs_max_shift_s=args.usgs_max_shift_s,
            inversion_dir=inversion_dir,
            minimum_distance_deg=args.min_distance_deg,
            amplitude_scale=args.amplitude_scale,
            horizontal_scale=args.horizontal_scale,
            annotate_usgs_shifts=args.annotate_usgs_shifts,
            show_usgs_synthetic=show_reference and not args.hide_usgs_synthetic,
            show_reference=show_reference,
            reference_title=args.reference_title,
        )
    )


if __name__ == "__main__":
    main()
