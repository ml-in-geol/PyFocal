from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.utils import normalize_waveform_unit, waveform_unit_to_kind

from .forward import ForwardModelError
from .inversion import InversionEngine
from .waveform_support import sample_lagged_window


APPRAISAL_SHIFT_FILENAME = "waveform_appraisal_shifts.json"


class AppraisalError(RuntimeError):
    """Raised when saved inversion artifacts cannot form waveform fits."""


@dataclass
class WaveformFitRecord:
    station: str
    phase: str
    distance_deg: float
    azimuth_deg: float
    time_s: Any
    observed: Any
    synthetic: Any
    initial_shift_s: float
    delta_s: float
    weight: float = 1.0
    extended_synthetic: Any | None = None
    synthetic_margin_samples: int = 0
    window_start_rel_s: float | None = None
    band_hz: tuple[float, float] | None = None

    def limit_shift(self, shift_s: float) -> float:
        if self.extended_synthetic is None:
            return shift_s
        margin_s = self.synthetic_margin_samples * self.delta_s
        return min(margin_s, max(-margin_s, shift_s))


@dataclass
class WaveformFitDataset:
    event_root: Path
    inversion_dir: Path
    solution_type: str
    solution_label: str
    forward_solver: str
    waveform_units: str
    source_depth_km: float
    records: list[WaveformFitRecord]
    skipped: list[str]
    request: InversionRequest | None = None
    forward_solver_instance: Any | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    solution: dict[str, Any] = field(default_factory=dict)
    station_locations: dict[str, tuple[float, float]] = field(default_factory=dict)
    used_windows: set[tuple[str, str]] = field(default_factory=set)

    @property
    def phases(self) -> list[str]:
        order = (
            "Pz",
            "Pr",
            "Sz",
            "Sr",
            "St",
            "Rayleigh_z",
            "Love_t",
            "Regional_z",
            "Regional_r",
            "Regional_t",
        )
        available = {record.phase for record in self.records}
        return [phase for phase in order if phase in available]


class WaveformAppraiser:
    """Rebuild best-solution synthetics for interactive GUI appraisal."""

    def __init__(self, engine: InversionEngine | None = None) -> None:
        self.engine = engine or InversionEngine()

    def build(
        self,
        event_root: Path,
        *,
        inversion_dir: Path | None = None,
        forward_solver: Any | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> WaveformFitDataset:
        try:
            import numpy as np
            from obspy import read
        except Exception as exc:
            raise AppraisalError(
                f"NumPy and ObsPy are required for waveform appraisal ({exc})."
            ) from exc

        event_root = Path(event_root).expanduser().resolve()
        inversion_dir = (
            Path(inversion_dir).expanduser().resolve()
            if inversion_dir is not None
            else event_root / "inversion"
        )
        config = self._read_json(inversion_dir / "config.json", "inversion config")
        results = self._read_json(
            inversion_dir / "results.json",
            "inversion results",
        )
        window_index = self._read_json(
            inversion_dir / "window_index.json",
            "window index",
        )
        request = self._request_from_config(config, event_root)
        (
            solution_type,
            solution,
            result_details,
        ) = self._saved_solution(results)
        source_depth_km = float(
            result_details.get("source_depth_km", request.event.depth_km)
        )
        request = replace(
            request,
            event=replace(request.event, depth_km=source_depth_km),
        )
        try:
            moment = np.asarray(
                [
                    float(solution[key])
                    for key in (
                        "m_tt",
                        "m_pp",
                        "m_rr",
                        "m_tp",
                        "m_rt",
                        "m_rp",
                    )
                ],
                dtype=float,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AppraisalError(
                "The saved solution does not contain a complete moment tensor."
            ) from exc

        origin = self.engine._event_origin_utc(request)
        kind = waveform_unit_to_kind(
            request.extra_options.get("waveform_units", "DISP")
        )
        solver = forward_solver or self.engine._open_forward_solver(request)
        if solution_type == "direct_least_squares":
            enable_full_mt = getattr(solver, "enable_full_moment_tensor_basis", None)
            if callable(enable_full_mt):
                enable_full_mt()
        minimum_distance, maximum_distance = (
            self.engine._inversion_distance_limits(request)
        )
        self.engine._prepare_forward_solver(
            solver,
            window_index,
            request,
            origin,
            kind,
            minimum_distance,
            maximum_distance,
        )

        used_window_items = [
            item
            for item in result_details.get("used_windows", [])
            if isinstance(item, dict)
            and item.get("station") is not None
            and item.get("window") is not None
        ]
        used_windows = {
            (str(item.get("station")), str(item.get("window")))
            for item in used_window_items
        }
        window_weights: dict[tuple[str, str], float] = {}
        for item in used_window_items:
            weight = self._finite_float(item.get("weight"))
            window_weights[
                (str(item.get("station")), str(item.get("window")))
            ] = 1.0 if weight is None else weight
        initial_shifts = self._initial_shifts(solution_type, result_details)
        extended_support = result_details.get("synthetic_lag_support") == "extended_green_functions"
        fit_rate_hz = None
        margins: dict[tuple[str, str], int] = {}
        if extended_support:
            alignment_key = (
                "surface_envelope_alignment" if solution_type == "direct_least_squares"
                else "surface_time_alignment"
            )
            alignment = result_details.get(alignment_key)
            if isinstance(alignment, dict):
                fit_rate_hz = self._finite_float(alignment.get("fit_sample_rate_hz"))
            fit_rate_hz = fit_rate_hz or self.engine._grid_fit_sample_rate_hz(request)
            margins = {
                (str(item["station"]), str(item["window"])): int(item.get("synthetic_margin_samples", 0))
                for item in used_window_items
            }
        records: list[WaveformFitRecord] = []
        skipped: list[str] = []
        station_entries = [
            (station, entry)
            for station, entry in sorted(window_index.items())
            if isinstance(entry, dict)
        ]
        total_stations = len(station_entries)
        for station_number, (station, entry) in enumerate(
            station_entries,
            start=1,
        ):
            meta = entry.get("meta", {})
            try:
                distance_deg = float(meta["distance_deg"])
                azimuth_deg = float(meta["azimuth_deg"])
            except (KeyError, TypeError, ValueError):
                skipped.append(f"{station}: missing distance or azimuth")
                continue
            if not minimum_distance <= distance_deg <= maximum_distance:
                continue
            if progress is not None:
                progress(
                    f"Generating synthetics for {station} "
                    f"({station_number}/{total_stations})"
                )
            try:
                greens = solver.get_greens_function(
                    epicentral_distance_in_degree=distance_deg,
                    source_depth_in_m=source_depth_km * 1000.0,
                    origin_time=origin,
                    kind=kind,
                    return_obspy_stream=True,
                    receiver_id=station,
                )
            except Exception as exc:
                skipped.append(
                    f"{station}: Green's functions unavailable ({exc})"
                )
                continue

            for phase in self.engine._WINDOW_COMPONENTS:
                if used_windows and (station, phase) not in used_windows:
                    continue
                filename = entry.get(phase)
                if not filename:
                    continue
                path = self._window_path(
                    inversion_dir,
                    station,
                    phase,
                    filename,
                )
                try:
                    trace = read(str(path))[0]
                except Exception as exc:
                    skipped.append(f"{station} {phase}: read failed ({exc})")
                    continue
                band = self.engine._band_for_window(request, phase)
                margin = margins.get((station, phase), 0)
                extended_synthetic = None
                if extended_support:
                    try:
                        design, observed, delta = self.engine._prepare_extended_fit_window(
                            solver, greens, request, phase, trace, origin, azimuth_deg,
                            band, kind, fit_rate_hz, margin, np,
                        )
                    except ForwardModelError as exc:
                        skipped.append(f"{station} {phase}: {exc}")
                        continue
                    time_s = np.arange(len(observed), dtype=float) * delta
                    extended_synthetic = design @ moment
                    synthetic = sample_lagged_window(extended_synthetic, len(observed), margin, 0)
                else:
                    design = self.engine._forward_design_matrix(
                        solver, greens, phase, trace, origin, azimuth_deg, band, kind,
                        self.engine._regional_processing_style(request),
                    )
                    if design is None:
                        skipped.append(f"{station} {phase}: invalid Green's-function window")
                        continue
                    delta = float(trace.stats.delta)
                    observed = self.engine._trace_array(trace, np)
                    synthetic = np.asarray(design @ moment, dtype=float)
                    time_s = np.asarray(trace.times(), dtype=float)
                    sample_count = min(len(time_s), len(observed), len(synthetic))
                    if sample_count < 4:
                        skipped.append(f"{station} {phase}: fewer than four samples")
                        continue
                    time_s = time_s[:sample_count]
                    observed = np.asarray(observed[:sample_count], dtype=float)
                    synthetic = synthetic[:sample_count]
                if not np.isfinite(observed).all():
                    skipped.append(
                        f"{station} {phase}: observed samples are non-finite"
                    )
                    continue
                if not np.isfinite(synthetic).all():
                    skipped.append(
                        f"{station} {phase}: synthetic samples are non-finite"
                    )
                    continue
                records.append(
                    WaveformFitRecord(
                        station=station,
                        phase=phase,
                        distance_deg=distance_deg,
                        azimuth_deg=azimuth_deg,
                        time_s=time_s,
                        observed=observed,
                        synthetic=synthetic,
                        initial_shift_s=float(
                            initial_shifts.get((station, phase), 0.0)
                        ),
                        delta_s=delta,
                        weight=float(window_weights.get((station, phase), 1.0)),
                        extended_synthetic=extended_synthetic,
                        synthetic_margin_samples=margin,
                        window_start_rel_s=float(trace.stats.starttime - origin),
                        band_hz=band,
                    )
                )

        if not records:
            detail = f" First issue: {skipped[0]}" if skipped else ""
            raise AppraisalError(
                f"No observed/synthetic waveform pairs could be built.{detail}"
            )
        solver_name = str(getattr(solver, "name", "unknown"))
        units = normalize_waveform_unit(
            request.extra_options.get("waveform_units", "DISP")
        )
        return WaveformFitDataset(
            event_root=event_root,
            inversion_dir=inversion_dir,
            solution_type=solution_type,
            solution_label=self._solution_label(solution_type, solution),
            forward_solver=solver_name,
            waveform_units=units,
            source_depth_km=source_depth_km,
            records=records,
            skipped=skipped,
            request=request,
            forward_solver_instance=solver,
            solution=solution,
            station_locations=self._station_locations(event_root, window_index),
            used_windows=used_windows or {(record.station, record.phase) for record in records},
        )

    def _station_locations(
        self, event_root: Path, window_index: dict[str, Any],
    ) -> dict[str, tuple[float, float]]:
        from obspy import read, read_inventory

        locations: dict[str, tuple[float, float]] = {}
        for station, entry in window_index.items():
            meta = entry.get("meta") if isinstance(entry, dict) else None
            if isinstance(meta, dict):
                lat = self._finite_float(meta.get("station_latitude_deg"))
                lon = self._finite_float(meta.get("station_longitude_deg"))
                if lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180:
                    locations[station] = (lat, lon)

        processed = event_root / "waveforms" / "processed"
        for path in processed.glob("*.sac"):
            try:
                trace = read(str(path), headonly=True)[0]
            except Exception:
                continue
            station = self.engine._station_key(trace)
            if station in locations:
                continue
            lat, lon = self.engine._station_coordinates(trace)
            if lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180:
                locations[station] = (lat, lon)

        inventory_path = event_root / "waveforms" / "raw" / "stations.xml"
        if inventory_path.is_file():
            try:
                inventory = read_inventory(str(inventory_path))
            except Exception:
                return locations
            for network in inventory:
                for station in network:
                    lat, lon = station.latitude, station.longitude
                    if lat is None or lon is None or not (abs(lat) <= 90 and abs(lon) <= 180):
                        continue
                    location_codes = {channel.location_code or "--" for channel in station}
                    for loc in location_codes or {"--"}:
                        key = f"{network.code}.{station.code}.{loc}"
                        locations.setdefault(key, (float(lat), float(lon)))
        return locations

    def _read_json(self, path: Path, label: str) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AppraisalError(f"Could not read {label} at {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise AppraisalError(f"The saved {label} is not a JSON object: {path}")
        return payload

    def _request_from_config(
        self,
        config: dict[str, Any],
        event_root: Path,
    ) -> InversionRequest:
        event_data = config.get("event")
        if not isinstance(event_data, dict):
            raise AppraisalError("The inversion config has no event metadata.")
        try:
            origin_text = str(event_data["origin_time"]).replace("Z", "+00:00")
            event = SeismicEvent(
                event_id=str(event_data["event_id"]),
                origin_time=datetime.fromisoformat(origin_text),
                latitude=float(event_data["latitude"]),
                longitude=float(event_data["longitude"]),
                depth_km=float(event_data["depth_km"]),
                magnitude=float(event_data["magnitude"]),
                place=str(event_data.get("place", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AppraisalError(
                "The inversion config contains invalid event metadata."
            ) from exc
        options = config.get("extra_options", {})
        if not isinstance(options, dict):
            options = {}
        return InversionRequest(
            event=event,
            event_root=event_root,
            method=str(config.get("method", "grid_search")),
            velocity_model=str(config.get("velocity_model", "ak135")),
            frequency_band=str(config.get("frequency_band", "")),
            extra_options={
                str(key): str(value)
                for key, value in options.items()
            },
        )

    def _saved_solution(
        self,
        results: dict[str, Any],
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        direct = results.get("direct_least_squares")
        if isinstance(direct, dict) and isinstance(
            direct.get("solution"),
            dict,
        ):
            return "direct_least_squares", direct["solution"], direct
        grid = results.get("grid_search")
        if isinstance(grid, dict) and isinstance(
            grid.get("best_solution"),
            dict,
        ):
            return "grid_search", grid["best_solution"], grid
        if isinstance(results.get("best_solution"), dict):
            # Standalone benchmark runners save the grid-search payload at the
            # top level rather than under the GUI engine's grid_search key.
            return "grid_search", results["best_solution"], results
        raise AppraisalError(
            "No completed grid-search or direct least-squares solution is saved."
        )

    def _initial_shifts(
        self,
        solution_type: str,
        details: dict[str, Any],
    ) -> dict[tuple[str, str], float]:
        shifts: dict[tuple[str, str], float] = {}
        if solution_type == "direct_least_squares":
            alignment = details.get("surface_envelope_alignment", {})
            if isinstance(alignment, dict):
                for item in alignment.get("station_shifts", []):
                    if not isinstance(item, dict):
                        continue
                    station = str(item.get("station", ""))
                    shift = self._finite_float(item.get("shift_s"))
                    if not station or shift is None:
                        continue
                    phase = str(item.get("window", "")).strip()
                    if phase in self.engine._WINDOW_COMPONENTS:
                        # Appraisal-triggered direct inversions persist one
                        # shift per channel. Keep those independently rather
                        # than collapsing them to a station-wide lag.
                        shifts[(station, phase)] = shift
                    else:
                        # Legacy direct results only have station-wide surface
                        # shifts, which apply to every surface-wave window.
                        for surface_phase in self.engine._ALIGNMENT_WINDOWS:
                            shifts[(station, surface_phase)] = shift
        else:
            alignment = details.get("surface_time_alignment", {})
            self._add_phase_shifts(shifts, alignment)
        self._add_phase_shifts(shifts, details.get("p_time_alignment", {}))
        return shifts

    def _add_phase_shifts(
        self,
        target: dict[tuple[str, str], float],
        alignment: Any,
    ) -> None:
        if not isinstance(alignment, dict):
            return
        for item in alignment.get("best_solution_shifts", []):
            if not isinstance(item, dict):
                continue
            station = str(item.get("station", ""))
            phase = str(item.get("window", ""))
            shift = self._finite_float(item.get("shift_s"))
            if station and phase and shift is not None:
                target[(station, phase)] = shift

    def _finite_float(self, value: Any) -> float | None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _window_path(
        self,
        inversion_dir: Path,
        station: str,
        phase: str,
        configured_path: Any,
    ) -> Path:
        return self.engine._window_path(inversion_dir, station, phase, configured_path)

    def _solution_label(
        self,
        solution_type: str,
        solution: dict[str, Any],
    ) -> str:
        if solution_type == "grid_search":
            return (
                f"Grid SDR {float(solution['strike_deg']):.1f}/"
                f"{float(solution['dip_deg']):.1f}/"
                f"{float(solution['rake_deg']):.1f}; "
                f"Mw {float(solution['moment_magnitude']):.2f}"
            )
        return (
            "Direct full MT; "
            f"Mw {float(solution['moment_magnitude']):.2f}"
        )


def shift_synthetic_fixed_support(
    record: WaveformFitRecord,
    total_shift_s: float,
):
    """Sample a delayed synthetic on the unchanged observation grid."""
    import numpy as np

    if record.extended_synthetic is not None:
        return sample_lagged_window(
            record.extended_synthetic, len(record.observed), record.synthetic_margin_samples,
            float(total_shift_s) / record.delta_s,
        )
    return np.interp(
        record.time_s - float(total_shift_s),
        record.time_s,
        record.synthetic,
        left=0.0,
        right=0.0,
    )


def waveform_correlation(
    record: WaveformFitRecord,
    total_shift_s: float,
) -> float:
    """Return the demeaned correlation after shifting only the synthetic."""
    import numpy as np

    synthetic = shift_synthetic_fixed_support(record, total_shift_s)
    observed = np.asarray(record.observed, dtype=float)
    synthetic = np.asarray(synthetic, dtype=float)
    valid = np.isfinite(observed) & np.isfinite(synthetic)
    if np.count_nonzero(valid) < 2:
        return float("nan")
    observed = observed[valid]
    synthetic = synthetic[valid]
    observed = observed - float(np.mean(observed))
    synthetic = synthetic - float(np.mean(synthetic))
    denominator = float(
        np.linalg.norm(observed) * np.linalg.norm(synthetic)
    )
    if denominator <= 0.0:
        return float("nan")
    return float(np.dot(observed, synthetic) / denominator)


def waveform_variance_reduction(
    records: list[WaveformFitRecord],
    manual_shifts: dict[tuple[str, str], float],
) -> float:
    import numpy as np

    data_energy = 0.0
    residual_energy = 0.0
    for record in records:
        manual = float(manual_shifts.get((record.station, record.phase), 0.0))
        synthetic = shift_synthetic_fixed_support(
            record,
            record.initial_shift_s + manual,
        )
        valid = np.isfinite(record.observed) & np.isfinite(synthetic)
        if not np.any(valid):
            continue
        observed = record.observed[valid]
        synthetic = synthetic[valid]
        weight = float(record.weight)
        observed = observed * weight
        synthetic = synthetic * weight
        data_energy += float(np.dot(observed, observed))
        residual = observed - synthetic
        residual_energy += float(np.dot(residual, residual))
    return (
        1.0 - residual_energy / data_energy
        if data_energy > 0.0
        else float("nan")
    )


def load_appraisal_shifts(
    inversion_dir: Path,
) -> dict[tuple[str, str], float]:
    path = Path(inversion_dir) / APPRAISAL_SHIFT_FILENAME
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    entries = payload.get("shifts", []) if isinstance(payload, dict) else []
    shifts: dict[tuple[str, str], float] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        station = str(item.get("station", ""))
        phase = str(item.get("phase", ""))
        try:
            value = float(item["manual_adjustment_s"])
        except (KeyError, TypeError, ValueError):
            continue
        if station and phase and math.isfinite(value):
            shifts[(station, phase)] = value
    return shifts


def save_appraisal_shifts(
    inversion_dir: Path,
    shifts: dict[tuple[str, str], float],
) -> Path:
    inversion_dir = Path(inversion_dir)
    path = inversion_dir / APPRAISAL_SHIFT_FILENAME
    payload = {
        "schema_version": 1,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Manual appraisal adjustments relative to saved inversion shifts. "
            "These values do not modify results.json or rerun the inversion."
        ),
        "shift_convention": (
            "Positive values delay only the synthetic relative to observation."
        ),
        "shifts": [
            {
                "station": station,
                "phase": phase,
                "manual_adjustment_s": float(value),
            }
            for (station, phase), value in sorted(shifts.items())
            if math.isfinite(float(value)) and abs(float(value)) > 1.0e-12
        ],
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path
