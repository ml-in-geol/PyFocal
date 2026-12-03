from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import timezone
from pathlib import Path
from typing import Any, Callable, TypeVar
from uuid import uuid4

from pyfocal.models import InversionRequest, InversionResult
from pyfocal.services.picks import load_preferred_p_picks
from pyfocal.utils import (
    convert_stream_units,
    normalize_waveform_unit,
    read_waveform_unit_from_event_root,
    waveform_unit_to_kind,
)
from pyfocal.services.forward import (
    ForwardModelError, PyFKForwardSolver, open_forward_solver, require_green_function_coverage,
)
from pyfocal.services.waveform_support import sample_lagged_window
from pyfocal.services.project import save_project_for_inversion


DEFAULT_PHASE_RAYLEIGH_REFERENCE_VELOCITY = 4.5


class GridSearchError(RuntimeError):
    """Raised when an inversion cannot form a valid forward/data vector."""


@dataclass(frozen=True)
class GridSearchProgress:
    stage: str
    completed: int = 0
    total: int | None = None


GridProgressCallback = Callable[[GridSearchProgress], None]
_T = TypeVar("_T")


def _track_grid_progress(
    items: Sequence[_T], stage: str, progress: GridProgressCallback | None
) -> Iterator[_T]:
    if progress is None or not items:
        yield from items
        return
    total = len(items)
    stride = max(1, math.ceil(total / 200))
    for completed, item in enumerate(items):
        if completed % stride == 0:
            progress(GridSearchProgress(stage, completed, total))
        yield item
    progress(GridSearchProgress(stage, total, total))


class InversionEngine:
    """Window selected data and run the available focal-mechanism solvers.

    The first implemented solver is a double-couple strike/dip/rake grid search.
    Instaseis uses Minson-Dreger Green's-function recombination. PyFK uses
    an equivalent six-column moment-tensor basis for a layered Earth model.
    """

    SUPPORTED_METHODS = {
        "least_squares": "Direct least-squares moment tensor inversion",
        "grid_search": "Double-couple strike/dip/rake grid search",
    }

    _WINDOW_COMPONENTS = {
        "Pz": "Z",
        "Pr": "R",
        "Sz": "Z",
        "Sr": "R",
        "St": "T",
        "Rayleigh_z": "Z",
        "Love_t": "T",
        "Regional_z": "Z",
        "Regional_r": "R",
        "Regional_t": "T",
    }
    _ALIGNMENT_WINDOWS = frozenset(
        {"Rayleigh_z", "Love_t", "Regional_z", "Regional_r", "Regional_t"}
    )

    def run(
        self, req: InversionRequest, *, progress: GridProgressCallback | None = None
    ) -> InversionResult:
        """Run the inversion and optionally report grid search progress."""
        if req.method == "bayesian_mcmc":
            # Older configurations could select MCMC even though it never had a solver.
            return InversionResult(
                status="not_implemented",
                summary="Choose grid_search or least_squares to run this saved configuration.",
            )
        if req.method not in self.SUPPORTED_METHODS:
            return InversionResult(status="error", summary=f"Unknown method: {req.method}")
        if error := self._phase_travel_time_error(req):
            return InversionResult(status="error", summary=error)

        inversion_dir = self._inversion_output_dir(req)
        had_prior_results = inversion_dir.exists()
        staging_dir = self._staging_directory(inversion_dir)

        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            staged_result = self._run_in_directory(req, staging_dir, progress=progress)
        except Exception as exc:
            failed_dir = self._retain_failed_stage(staging_dir, inversion_dir)
            return InversionResult(
                status="error",
                summary=(
                    f"Inversion failed before results could be finalized: {exc}."
                    + self._failed_stage_message(failed_dir)
                ),
                output_file=(failed_dir / "results.json") if failed_dir else None,
            )

        if staged_result.status == "error" and had_prior_results:
            failed_dir = self._retain_failed_stage(staging_dir, inversion_dir)
            return replace(
                staged_result,
                summary=(
                    f"{staged_result.summary} Existing inversion artifacts were preserved."
                    + self._failed_stage_message(failed_dir)
                ),
                output_file=(failed_dir / "results.json") if failed_dir else None,
            )

        try:
            archive_dir = self._promote_staged_artifacts(staging_dir, inversion_dir)
        except Exception as exc:
            failed_dir = self._retain_failed_stage(staging_dir, inversion_dir)
            return InversionResult(
                status="error",
                summary=(
                    f"Inversion completed but could not finalize its output: {exc}."
                    + self._failed_stage_message(failed_dir)
                ),
                output_file=(failed_dir / "results.json") if failed_dir else None,
            )

        final_result = replace(
            staged_result,
            output_file=inversion_dir / "results.json",
        )
        self._rewrite_result_output_file(final_result.output_file)
        if archive_dir is not None:
            final_result = replace(
                final_result,
                summary=(
                    f"{final_result.summary} Replaced inversion artifacts were archived to {archive_dir}."
                ),
            )
        return final_result

    def _run_in_directory(
        self,
        req: InversionRequest,
        inversion_dir: Path,
        *,
        progress: GridProgressCallback | None = None,
    ) -> InversionResult:
        """Run one inversion in an isolated, disposable staging directory."""
        self._write_config(req, inversion_dir)

        if req.method == "grid_search" and progress is not None:
            progress(GridSearchProgress("Preparing data windows"))
        window_summary = self._window_waveforms(req, inversion_dir)
        if not window_summary.startswith("Windowing complete"):
            result = InversionResult(
                status="error",
                summary=window_summary,
                output_file=inversion_dir / "results.json",
            )
            self._write_result(result, inversion_dir, {"windowing": window_summary})
            return result

        if req.method == "grid_search":
            try:
                if self._bool_opt(req, "grid_search_depth", False):
                    depth_result = self._run_instaseis_depth_grid_search(
                        req, inversion_dir, progress=progress
                    )
                    grid_result = depth_result["best_grid_search"]
                else:
                    depth_result = None
                    grid_result = self._run_instaseis_grid_search(req, inversion_dir, progress=progress)
            except GridSearchError as exc:
                result = InversionResult(
                    status="error",
                    summary=f"Grid search failed: {exc} {window_summary}",
                    output_file=inversion_dir / "results.json",
                )
                self._write_result(result, inversion_dir, {"windowing": window_summary})
                return result

            best = grid_result["best_solution"]
            objective = grid_result.get("misfit_objective", {})
            fit_label = (
                "VR"
                if objective.get("mode", "waveform") == "waveform"
                else "objective reduction"
            )
            result = InversionResult(
                status="ok",
                summary=(
                    (
                        f"Depth grid searched {len(depth_result['depth_results'])} source depths; "
                        f"best depth={depth_result['best_depth_km']:.1f} km. "
                        if depth_result is not None
                        else ""
                    )
                    + f"Grid search evaluated {grid_result['evaluated_candidates']} double-couple solutions "
                    f"using {grid_result['waveform_count']} window traces at {grid_result['station_count']} stations. "
                    f"Best: strike={best['strike_deg']:.1f}, dip={best['dip_deg']:.1f}, "
                    f"rake={best['rake_deg']:.1f}, Mw={best['moment_magnitude']:.2f}, "
                    f"{fit_label}={best['variance_reduction'] * 100.0:.1f}%. {window_summary}"
                ),
                moment_tensor=best,
                output_file=inversion_dir / "results.json",
            )
            details = {"windowing": window_summary, "grid_search": grid_result}
            if depth_result is not None:
                details["grid_search_depth"] = depth_result
            if progress is not None:
                progress(GridSearchProgress("Saving inversion results"))
            self._write_result(result, inversion_dir, details)
            return result

        try:
            direct_result = self._run_direct_least_squares(req, inversion_dir)
        except GridSearchError as exc:
            result = InversionResult(
                status="error",
                summary=f"Direct least-squares inversion failed: {exc} {window_summary}",
                output_file=inversion_dir / "results.json",
            )
            self._write_result(result, inversion_dir, {"windowing": window_summary})
            return result

        solution = direct_result["solution"]
        result = InversionResult(
            status="ok",
            summary=(
                f"Direct full-MT least squares used {direct_result['waveform_count']} window traces "
                f"at {direct_result['station_count']} stations. Mw={solution['moment_magnitude']:.2f}, "
                f"VR={solution['variance_reduction'] * 100.0:.1f}%. {window_summary}"
            ),
            moment_tensor=solution,
            output_file=inversion_dir / "results.json",
        )
        self._write_result(result, inversion_dir, {"windowing": window_summary, "direct_least_squares": direct_result})
        return result

    def window_waveforms(self, req: InversionRequest) -> str:
        """Regenerate data windows without running an inversion.

        This is intentionally explicit. Normal GUI result loading reads existing
        artifacts and does not change waveform windows.
        """
        if error := self._phase_travel_time_error(req):
            return error
        inversion_dir = self._inversion_output_dir(req)
        inversion_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = self._staging_directory(inversion_dir)
        had_existing_windows = any(
            (inversion_dir / name).exists()
            for name in ("windows", "window_index.json", "window_qc.json")
        )
        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            summary = self._window_waveforms(req, staging_dir)
        except Exception as exc:
            failed_dir = self._retain_failed_stage(staging_dir, inversion_dir)
            return (
                f"Windowing failed before outputs could be finalized: {exc}."
                + self._failed_stage_message(failed_dir)
            )

        if not summary.startswith("Windowing complete") and had_existing_windows:
            failed_dir = self._retain_failed_stage(staging_dir, inversion_dir)
            return (
                f"{summary} Existing windows were preserved."
                + self._failed_stage_message(failed_dir)
            )

        try:
            archive_dir = self._promote_staged_artifacts(staging_dir, inversion_dir)
        except Exception as exc:
            failed_dir = self._retain_failed_stage(staging_dir, inversion_dir)
            return (
                f"Windowing completed but could not finalize its output: {exc}."
                + self._failed_stage_message(failed_dir)
            )
        if archive_dir is not None:
            return f"{summary} Replaced window artifacts were archived to {archive_dir}."
        return summary

    @staticmethod
    def _staging_directory(inversion_dir: Path) -> Path:
        return inversion_dir.with_name(
            f".{inversion_dir.name}.staging-{uuid4().hex}"
        )

    @staticmethod
    def _failed_stage_message(failed_dir: Path | None) -> str:
        if failed_dir is None:
            return ""
        return f" Diagnostic artifacts were retained at {failed_dir}."

    @staticmethod
    def _rewrite_result_output_file(result_path: Path | None) -> None:
        if result_path is None:
            return
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return
            payload["output_file"] = str(result_path)
            result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            # The in-memory result remains usable if a read-only filesystem
            # prevents this cosmetic path rewrite.
            return

    @staticmethod
    def _retain_failed_stage(staging_dir: Path, inversion_dir: Path) -> Path | None:
        if not staging_dir.exists():
            return None
        if not inversion_dir.exists():
            return staging_dir
        try:
            failed_root = inversion_dir / ".pyfocal-failed-runs"
            failed_root.mkdir(parents=True, exist_ok=True)
            destination = failed_root / staging_dir.name.lstrip(".")
            staging_dir.replace(destination)
            return destination
        except OSError:
            # Keep the sibling staging directory intact if the final output
            # directory is read-only or cannot accept diagnostic artifacts.
            return staging_dir

    @classmethod
    def _promote_staged_artifacts(
        cls,
        staging_dir: Path,
        inversion_dir: Path,
    ) -> Path | None:
        """Promote staged artifacts while retaining every replaced artifact.

        Existing user files not represented in the staging directory are left in
        place. Replaced files are moved into a versioned history directory,
        rather than deleted, so a successful rerun remains recoverable.
        """
        inversion_dir.mkdir(parents=True, exist_ok=True)
        history_root = inversion_dir / ".pyfocal-history"
        archive_dir = history_root / uuid4().hex
        archive_dir.mkdir(parents=True, exist_ok=False)
        moved_new: list[tuple[Path, Path]] = []
        archived_old: list[tuple[Path, Path]] = []
        try:
            index_path = staging_dir / "window_index.json"
            if index_path.is_file():
                index = json.loads(index_path.read_text(encoding="utf-8"))
                for entry in index.values():
                    if not isinstance(entry, dict):
                        continue
                    for phase in cls._WINDOW_COMPONENTS:
                        filename = entry.get(phase)
                        if not filename:
                            continue
                        source = Path(filename)
                        if not source.is_absolute():
                            source = staging_dir / source
                        try:
                            relative = source.relative_to(staging_dir)
                        except ValueError:
                            continue
                        entry[phase] = str(inversion_dir / relative)
                index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
            for staged in list(staging_dir.iterdir()):
                destination = inversion_dir / staged.name
                if destination.exists() or destination.is_symlink():
                    archived = archive_dir / staged.name
                    destination.replace(archived)
                    archived_old.append((destination, archived))
                staged.replace(destination)
                moved_new.append((staged, destination))
        except Exception:
            for staged, destination in reversed(moved_new):
                if destination.exists() or destination.is_symlink():
                    destination.replace(staged)
            for destination, archived in reversed(archived_old):
                if archived.exists() or archived.is_symlink():
                    archived.replace(destination)
            raise

        try:
            staging_dir.rmdir()
        except OSError:
            pass
        try:
            archive_dir.rmdir()
            history_root.rmdir()
            return None
        except OSError:
            return archive_dir

    def _inversion_output_dir(self, req: InversionRequest) -> Path:
        configured = str(
            req.extra_options.get("inversion_output_dir", "")
        ).strip()
        if configured:
            return Path(configured).expanduser().resolve()
        return (req.event_root / "inversion").resolve()

    @staticmethod
    def _window_path(
        inversion_dir: Path,
        station: str,
        phase: str,
        configured_path: Any,
    ) -> Path:
        # Prefer this bundle's windows, even if a copied bundle's old absolute
        # paths still exist. Never pair a moved result with another run's data.
        local = inversion_dir / "windows" / station / f"{phase}.sac"
        if local.is_file():
            return local
        path = Path(str(configured_path)).expanduser()
        return path if path.is_absolute() else inversion_dir / path

    def _write_config(self, req: InversionRequest, inversion_dir: Path) -> None:
        payload = asdict(req)
        payload["event"] = asdict(req.event)
        payload["event"]["origin_time"] = req.event.origin_time.isoformat()
        payload["event_root"] = str(req.event_root)
        processing_path = req.event_root / "waveforms" / "processing.json"
        try:
            processing = json.loads(processing_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            processing = None
        if isinstance(processing, dict):
            payload["waveform_processing"] = processing
        (inversion_dir / "config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _write_result(self, result: InversionResult, inversion_dir: Path, details: dict[str, Any]) -> None:
        payload = asdict(result)
        payload["output_file"] = str(result.output_file) if result.output_file else None
        payload.update(details)
        (inversion_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            save_project_for_inversion(inversion_dir)
        except Exception:
            # Inversion results remain valid even if a portable project manifest
            # cannot be written, for example on a read-only output directory.
            pass

    def _phase_travel_time_error(self, req: InversionRequest) -> str | None:
        source = str(req.extra_options.get("phase_travel_times", "taup")).strip().lower()
        if source == "taup":
            return None
        if self._windowing_mode(req) == "regional_full_waveform" and not (
            self._bool_opt(req, "regional_include_p", False) and self._bool_opt(req, "use_p", True)
        ):
            return None  # Regional group-velocity windows do not use phase travel times.
        return f"Unsupported phase travel-time source {source!r}. Select TauP for phase windows."

    def _window_waveforms(self, req: InversionRequest, inversion_dir: Path) -> str:
        if error := self._phase_travel_time_error(req):
            return error
        try:
            import numpy as np
            from obspy import read
            from obspy.geodetics import gps2dist_azimuth
        except Exception as exc:
            return f"Windowing skipped (NumPy/ObsPy unavailable: {exc})."

        processed_dir = req.event_root / "waveforms" / "processed"
        if not processed_dir.exists() or not list(processed_dir.glob("*.sac")):
            return "Windowing skipped (processed, response-corrected SAC data are required)."

        try:
            st = read(str(processed_dir / "*.sac"))
        except Exception as exc:
            return f"Windowing skipped (could not read processed SAC files: {exc})."

        source_units = read_waveform_unit_from_event_root(req.event_root)
        if source_units is None and (req.event_root / "waveforms" / "processing.json").exists():
            return "Windowing skipped (processing metadata must identify physical DISP, VEL, or ACC units)."
        source_units = source_units or "DISP"
        target_units = normalize_waveform_unit(req.extra_options.get("waveform_units", "DISP"))
        if source_units != target_units:
            try:
                st = convert_stream_units(st, source_units, target_units)
            except Exception as exc:
                return f"Windowing skipped (could not convert {source_units} data to {target_units}: {exc})."

        selected = self._selected_stations(req)
        selected_windows = self._selected_windows(req)
        origin = self._event_origin_utc(req)
        windowing_mode = self._windowing_mode(req)
        use_p = self._bool_opt(req, "use_p", True)
        use_s = self._bool_opt(req, "use_s", True)
        use_rayleigh = self._bool_opt(req, "use_rayleigh", True)
        use_love = self._bool_opt(req, "use_love", True)
        regional_include_p = (
            windowing_mode == "regional_full_waveform"
            and self._bool_opt(req, "regional_include_p", False)
            and use_p
        )
        taup_model = None
        if windowing_mode == "phase_windows" or regional_include_p:
            taup_name = (req.velocity_model or "ak135").strip() or "ak135"
            try:
                from obspy.taup import TauPyModel

                taup_model = TauPyModel(model=taup_name)
            except Exception as exc:
                return f"Windowing skipped (could not load TauP model '{taup_name}': {exc})."

        p_win = self._positive_float_opt(req, "p_window_s", 30.0)
        s_win = self._positive_float_opt(req, "s_window_s", 30.0)
        ray_win = self._positive_float_opt(req, "rayleigh_window_s", 120.0)
        love_win = self._positive_float_opt(req, "love_window_s", 120.0)
        rayleigh_reference_velocity = self._positive_float_opt(
            req, "phase_rayleigh_reference_velocity_km_s", DEFAULT_PHASE_RAYLEIGH_REFERENCE_VELOCITY,
        )
        body_wave_position_fraction = min(
            1.0,
            max(0.0, self._float_opt(req, "body_wave_position_fraction", 0.25)),
        )
        p_alignment_mode = self._p_alignment_mode(req)
        preferred_p_picks = (
            load_preferred_p_picks(req.event_root)
            if p_alignment_mode == "phase_pick_anchored"
            else {}
        )

        bands = {
            "P": self._period_range_to_band(req.extra_options.get("p_period_range_s", "10-30"), (10.0, 30.0)),
            "S": self._period_range_to_band(req.extra_options.get("s_period_range_s", "10-30"), (10.0, 30.0)),
            "Rayleigh": self._period_range_to_band(
                req.extra_options.get("rayleigh_period_range_s", "20-60"), (20.0, 60.0)
            ),
            "Love": self._period_range_to_band(req.extra_options.get("love_period_range_s", "20-60"), (20.0, 60.0)),
            "Regional": self._period_range_to_band(
                req.extra_options.get("regional_period_range_s", "14.3-33.3"),
                (14.2857142857, 33.3333333333),
            ),
        }
        legacy_regional_velocity = (
            self._positive_float_opt(
                req,
                "regional_reference_velocity_km_s",
                3.3,
            )
            if "regional_reference_velocity_km_s" in req.extra_options
            else None
        )
        regional_rayleigh_velocity = self._positive_float_opt(
            req,
            "regional_rayleigh_reference_velocity_km_s",
            legacy_regional_velocity or 3.3,
        )
        regional_love_velocity = self._positive_float_opt(
            req,
            "regional_love_reference_velocity_km_s",
            legacy_regional_velocity or 3.6,
        )
        regional_pre = max(0.0, self._float_opt(req, "regional_pre_window_s", 40.0))
        regional_post = max(0.0, self._float_opt(req, "regional_post_window_s", 50.0))
        regional_processing_style = self._regional_processing_style(req)
        minimum_distance_deg = max(0.0, self._float_opt(req, "minimum_inversion_distance_deg", 0.0))
        maximum_distance_deg = min(
            180.0,
            max(minimum_distance_deg, self._float_opt(req, "maximum_inversion_distance_deg", 180.0)),
        )
        minimum_coverage = min(
            1.0,
            max(0.0, self._float_opt(req, "minimum_window_coverage_fraction", 0.9)),
        )
        minimum_snr = max(0.0, self._float_opt(req, "minimum_window_snr", 0.0))
        noise_window_s = self._positive_float_opt(req, "noise_window_s", 60.0)

        by_station: dict[str, list[object]] = {}
        for tr in st:
            key = self._station_key(tr)
            if selected and key not in selected:
                continue
            by_station.setdefault(key, []).append(tr)

        windows_root = inversion_dir / "windows"
        if windows_root.exists():
            shutil.rmtree(windows_root)
        windows_root.mkdir(parents=True, exist_ok=True)

        index: dict[str, dict[str, Any]] = {}
        wrote = 0
        skipped: list[str] = []

        for station, traces in by_station.items():
            comps = self._station_components(traces)
            ref = comps.get("Z") or comps.get("R") or comps.get("T")
            if ref is None:
                skipped.append(f"{station}: no Z/R/T trace")
                continue

            dist_km, dist_deg = self._station_distance(ref, req, gps2dist_azimuth)
            if dist_km is None or dist_deg is None:
                skipped.append(f"{station}: missing source/station geometry")
                continue
            if not minimum_distance_deg <= dist_deg <= maximum_distance_deg:
                skipped.append(
                    f"{station}: distance {dist_deg:.2f} deg is outside "
                    f"{minimum_distance_deg:.2f}-{maximum_distance_deg:.2f} deg"
                )
                continue

            depth_km = self._event_depth_km(ref, req)
            p_tt = (
                self._first_arrival(taup_model, depth_km, dist_deg, ["P"])
                if taup_model is not None
                else None
            )
            s_tt = (
                self._first_arrival(taup_model, depth_km, dist_deg, ["S"])
                if taup_model is not None
                else None
            )
            preferred_p_pick = preferred_p_picks.get(station)
            observed_p_tt = p_tt
            observed_p_source = "taup"
            if preferred_p_pick is not None:
                try:
                    candidate_p_tt = float(
                        preferred_p_pick["time_relative_origin_s"]
                    )
                except (KeyError, TypeError, ValueError):
                    candidate_p_tt = float("nan")
                if math.isfinite(candidate_p_tt):
                    observed_p_tt = candidate_p_tt
                    observed_p_source = str(
                        preferred_p_pick.get("source", "unknown")
                    )
            p_anchor_shift_s = (
                float(observed_p_tt - p_tt)
                if observed_p_tt is not None and p_tt is not None
                else None
            )
            p_pick_metadata = {
                "observed_pick_time_s": observed_p_tt,
                "observed_pick_source": observed_p_source,
                "synthetic_pick_time_s": p_tt,
                "anchor_shift_s": p_anchor_shift_s,
                "anchor_reference_depth_km": depth_km,
            }
            azimuth = self._station_azimuth(ref, req, gps2dist_azimuth)
            station_latitude, station_longitude = self._station_coordinates(ref)

            station_dir = windows_root / station
            station_dir.mkdir(parents=True, exist_ok=True)
            index[station] = {
                "meta": {
                    "distance_deg": dist_deg,
                    "distance_km": dist_km,
                    "azimuth_deg": azimuth,
                    "station_latitude_deg": station_latitude,
                    "station_longitude_deg": station_longitude,
                    "source_depth_km": depth_km,
                    "waveform_units": target_units,
                    "windowing_mode": windowing_mode,
                    "regional_processing_style": regional_processing_style,
                    "regional_include_p": regional_include_p,
                    "regional_rayleigh_reference_velocity_km_s": (
                        regional_rayleigh_velocity
                    ),
                    "regional_love_reference_velocity_km_s": (
                        regional_love_velocity
                    ),
                }
            }

            def write_window(
                name: str,
                tr: object | None,
                start_rel_s: float | None,
                duration_s: float,
                band_hz: tuple[float, float],
                predicted_tt_s: float | None,
                phase_metadata: dict[str, Any] | None = None,
            ) -> None:
                nonlocal wrote
                if selected_windows and (station, name) not in selected_windows:
                    return
                if tr is None:
                    skipped.append(f"{station} {name}: component unavailable")
                    return
                if start_rel_s is None:
                    skipped.append(f"{station} {name}: predicted phase time unavailable")
                    return
                w = tr.copy()
                t0 = origin + float(start_rel_s)
                t1 = t0 + float(duration_s)
                noise_end = min(origin, t0) - float(tr.stats.delta)
                noise_start = noise_end - noise_window_s
                noise = tr.copy()
                noise.trim(starttime=noise_start, endtime=noise_end, pad=False)

                if (
                    windowing_mode == "regional_full_waveform"
                    and regional_processing_style == "slu_cps"
                    and name.startswith("Regional_")
                ):
                    # Match the SLU/CPS workflow: cut first, then detrend,
                    # taper, causal high-pass, and causal low-pass.
                    w.trim(starttime=t0, endtime=t1, pad=False)
                    try:
                        parts = w.split()
                        if len(parts) > 0:
                            w = max(parts, key=lambda item: item.stats.npts)
                    except Exception:
                        pass
                    try:
                        self._apply_slu_cps_filter(w, band_hz)
                        if noise.stats.npts > 1:
                            self._apply_slu_cps_filter(noise, band_hz)
                    except Exception as exc:
                        skipped.append(f"{station} {name}: filter failed ({exc})")
                        return
                else:
                    try:
                        # Default PyFocal processing filters the full trace
                        # before trimming to suppress phase-window transients.
                        w.taper(max_percentage=0.05, type="hann")
                        w.filter(
                            "bandpass",
                            freqmin=band_hz[0],
                            freqmax=band_hz[1],
                            corners=2,
                            zerophase=True,
                        )
                        if noise.stats.npts > 1:
                            noise.taper(max_percentage=0.05, type="hann")
                            noise.filter(
                                "bandpass",
                                freqmin=band_hz[0],
                                freqmax=band_hz[1],
                                corners=2,
                                zerophase=True,
                            )
                    except Exception as exc:
                        skipped.append(f"{station} {name}: filter failed ({exc})")
                        return
                    w.trim(starttime=t0, endtime=t1, pad=False)
                    try:
                        parts = w.split()
                        if len(parts) > 0:
                            w = max(parts, key=lambda item: item.stats.npts)
                    except Exception:
                        pass

                noise_rms: float | None = None
                if noise.stats.npts > 1:
                    noise_data = self._trace_array(noise, np)
                    if np.isfinite(noise_data).all() and len(noise_data):
                        value = float(np.sqrt(np.mean(noise_data * noise_data)))
                        if value > 0.0 and math.isfinite(value):
                            noise_rms = value

                if w.stats.npts <= 1:
                    skipped.append(f"{station} {name}: requested window is outside the trace")
                    return
                if w.stats.npts <= 1:
                    skipped.append(f"{station} {name}: no contiguous samples")
                    return

                expected_npts = max(2, int(round(float(duration_s) / float(w.stats.delta))) + 1)
                coverage = min(1.0, float(w.stats.npts) / float(expected_npts))
                if coverage < minimum_coverage:
                    skipped.append(
                        f"{station} {name}: coverage {coverage:.2f} is below {minimum_coverage:.2f}"
                    )
                    return
                data = self._trace_array(w, np)
                if not np.isfinite(data).all():
                    skipped.append(f"{station} {name}: non-finite or gapped samples")
                    return
                signal_rms = float(np.sqrt(np.mean(data * data)))
                if signal_rms <= 0.0 or not math.isfinite(signal_rms):
                    skipped.append(f"{station} {name}: zero signal energy")
                    return
                snr = signal_rms / noise_rms if noise_rms is not None else None
                if minimum_snr > 0.0 and (snr is None or snr < minimum_snr):
                    label = "unavailable" if snr is None else f"{snr:.2f}"
                    skipped.append(
                        f"{station} {name}: SNR {label} is below {minimum_snr:.2f}"
                    )
                    return
                out = station_dir / f"{name}.sac"
                try:
                    w.write(str(out), format="SAC")
                except Exception as exc:
                    skipped.append(f"{station} {name}: SAC write failed ({exc})")
                    return
                index[station][name] = str(out)
                window_metadata = {
                    "predicted_tt_s": predicted_tt_s,
                    "window_start_rel_s": float(start_rel_s),
                    "window_duration_s": float(duration_s),
                    "filter_band_hz": [band_hz[0], band_hz[1]],
                    "coverage_fraction": coverage,
                    "signal_rms": signal_rms,
                    "noise_rms": noise_rms,
                    "snr": snr,
                }
                if phase_metadata:
                    window_metadata.update(phase_metadata)
                index[station]["meta"][name] = window_metadata
                wrote += 1

            if windowing_mode == "regional_full_waveform":
                regional_duration = regional_pre + regional_post
                for name, component, wave_type, velocity in (
                    (
                        "Regional_z",
                        "Z",
                        "Rayleigh",
                        regional_rayleigh_velocity,
                    ),
                    (
                        "Regional_r",
                        "R",
                        "Rayleigh",
                        regional_rayleigh_velocity,
                    ),
                    (
                        "Regional_t",
                        "T",
                        "Love",
                        regional_love_velocity,
                    ),
                ):
                    reference_time = dist_km / velocity
                    write_window(
                        name,
                        comps.get(component),
                        reference_time - regional_pre,
                        regional_duration,
                        bands["Regional"],
                        reference_time,
                        {
                            "surface_wave_type": wave_type,
                            "reference_velocity_km_s": velocity,
                        },
                    )
                if regional_include_p:
                    p_start = (
                        None
                        if observed_p_tt is None
                        else observed_p_tt - body_wave_position_fraction * p_win
                    )
                    write_window(
                        "Pz",
                        comps.get("Z"),
                        p_start,
                        p_win,
                        bands["P"],
                        p_tt,
                        p_pick_metadata,
                    )
                    write_window(
                        "Pr",
                        comps.get("R"),
                        p_start,
                        p_win,
                        bands["P"],
                        p_tt,
                        p_pick_metadata,
                    )
            else:
                if use_p:
                    p_start = (
                        None
                        if observed_p_tt is None
                        else observed_p_tt - body_wave_position_fraction * p_win
                    )
                    write_window(
                        "Pz",
                        comps.get("Z"),
                        p_start,
                        p_win,
                        bands["P"],
                        p_tt,
                        p_pick_metadata,
                    )
                    write_window(
                        "Pr",
                        comps.get("R"),
                        p_start,
                        p_win,
                        bands["P"],
                        p_tt,
                        p_pick_metadata,
                    )
                if use_s:
                    s_start = None if s_tt is None else s_tt - body_wave_position_fraction * s_win
                    write_window("Sz", comps.get("Z"), s_start, s_win, bands["S"], s_tt)
                    write_window("Sr", comps.get("R"), s_start, s_win, bands["S"], s_tt)
                    write_window("St", comps.get("T"), s_start, s_win, bands["S"], s_tt)

                if use_rayleigh:
                    write_window(
                        "Rayleigh_z", comps.get("Z"), dist_km / rayleigh_reference_velocity,
                        ray_win, bands["Rayleigh"], None,
                        {"reference_velocity_km_s": rayleigh_reference_velocity},
                    )
                if use_love:
                    write_window(
                        "Love_t", comps.get("T"), dist_km / 5.0, love_win, bands["Love"], None,
                        {"reference_velocity_km_s": 5.0},
                    )

        empty_stations = [station for station, entry in index.items() if not any(name in entry for name in self._WINDOW_COMPONENTS)]
        for station in empty_stations:
            shutil.rmtree(windows_root / station, ignore_errors=True)
            index.pop(station)
        (inversion_dir / "window_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        qc_summary = {
            "windowing_mode": windowing_mode,
            "waveform_units": target_units,
            "distance_range_deg": [minimum_distance_deg, maximum_distance_deg],
            **({"phase_rayleigh_reference_velocity_km_s": rayleigh_reference_velocity}
               if windowing_mode == "phase_windows" and use_rayleigh else {}),
            "minimum_coverage_fraction": minimum_coverage,
            "minimum_snr": minimum_snr,
            "noise_window_s": noise_window_s,
            "selected_window_count": (
                len(selected_windows) if selected_windows else None
            ),
            "accepted_window_count": wrote,
            "accepted_station_count": len(index),
            "rejected_or_skipped": skipped,
        }
        (inversion_dir / "window_qc.json").write_text(
            json.dumps(qc_summary, indent=2),
            encoding="utf-8",
        )
        if wrote == 0:
            reason = f" First issue: {skipped[0]}." if skipped else ""
            return f"Windowing incomplete: no usable window traces were written.{reason}"
        return f"Windowing complete: {wrote} window traces across {len(index)} stations."

    def _open_forward_solver(self, req: InversionRequest, database=None):
        try:
            return open_forward_solver(req.extra_options, database=database)
        except ForwardModelError as exc:
            raise GridSearchError(str(exc)) from exc

    def _prepare_forward_solver(
        self,
        solver,
        index: dict[str, Any],
        req: InversionRequest,
        origin,
        kind: str,
        minimum_distance_deg: float,
        maximum_distance_deg: float,
    ) -> None:
        distances: list[float] = []
        receivers: list[dict[str, Any]] = []
        for station, entry in index.items():
            if not isinstance(entry, dict):
                continue
            meta = entry.get("meta", {})
            try:
                distance = float(meta.get("distance_deg"))
            except (TypeError, ValueError):
                continue
            if minimum_distance_deg <= distance <= maximum_distance_deg:
                distances.append(distance)
                try:
                    latitude = float(meta.get("station_latitude_deg"))
                    longitude = float(meta.get("station_longitude_deg"))
                except (TypeError, ValueError):
                    continue
                receivers.append(
                    {
                        "receiver_id": station,
                        "distance_deg": distance,
                        "latitude": latitude,
                        "longitude": longitude,
                    }
                )
        try:
            solver.prepare(
                distances,
                float(req.event.depth_km),
                origin,
                kind,
                receivers=receivers,
                source_latitude=float(req.event.latitude),
                source_longitude=float(req.event.longitude),
            )
        except ForwardModelError as exc:
            raise GridSearchError(str(exc)) from exc

    def _forward_design_matrix(
        self,
        solver,
        greens,
        phase: str,
        observed,
        origin,
        azimuth_deg: float,
        band_hz: tuple[float, float],
        kind: str,
        processing_style: str,
        *,
        require_coverage: bool = False,
    ):
        design_method = getattr(solver, "design_matrix", None)
        if callable(design_method):
            return design_method(
                greens,
                phase,
                observed,
                origin,
                azimuth_deg,
                band_hz,
                self._WINDOW_COMPONENTS[phase],
                kind,
                processing_style,
                **({"require_coverage": require_coverage} if isinstance(solver, PyFKForwardSolver) else {}),
            )
        return self._minson_design_matrix(
            greens,
            phase,
            observed,
            origin,
            azimuth_deg,
            band_hz,
            processing_style=processing_style,
            require_coverage=require_coverage,
        )

    def _prepare_extended_fit_window(
        self, solver, greens, req, phase, trace, origin, azimuth_deg, band, kind,
        fit_rate_hz, margin_samples, np,
    ):
        """Build the observation and a synthetic basis extended on the same fit grid."""
        observed = self._trace_array(trace, np)
        native_delta = float(trace.stats.delta)
        if len(observed) < 4 or native_delta <= 0.0:
            raise ForwardModelError("The observation window has fewer than four usable samples.")
        if not np.isfinite(observed).all():
            raise ForwardModelError("The observation window has non-finite or gapped samples.")

        delta = 1.0 / fit_rate_hz
        if math.isclose(native_delta, delta, rel_tol=1.0e-9):
            delta = native_delta
        count = int(math.floor((len(observed) - 1) * native_delta / delta + 1.0e-9)) + 1
        if count < 4:
            raise ForwardModelError("The observation window has fewer than four fit samples.")
        native_margin = int(math.ceil(margin_samples * delta / native_delta - 1.0e-9))
        target = trace
        if native_margin:
            target = trace.copy()
            target.stats.starttime -= native_margin * native_delta
            target.data = np.zeros(len(observed) + 2 * native_margin, dtype=float)
        design = self._forward_design_matrix(
            solver, greens, phase, target, origin, azimuth_deg, band, kind,
            self._regional_processing_style(req), require_coverage=True,
        )
        if (
            design is None
            or len(design) != target.stats.npts
            or not np.isfinite(design).all()
        ):
            raise ForwardModelError("The Green's-function window has missing or invalid samples.")
        if delta == native_delta:
            return design, observed, delta
        native_time = np.arange(len(observed), dtype=float) * native_delta
        target_time = np.arange(count, dtype=float) * delta
        observed = np.interp(target_time, native_time, observed)
        source_time = (np.arange(len(design), dtype=float) - native_margin) * native_delta
        target_time = np.arange(-margin_samples, count + margin_samples, dtype=float) * delta
        design = np.column_stack([
            np.interp(target_time, source_time, column) for column in design.T
        ])
        return design, observed, delta

    @staticmethod
    def _fit_margin_samples(seconds: float, fit_rate_hz: float) -> int:
        return max(0, math.ceil(seconds * fit_rate_hz - 1.0e-9))

    def _p_pick_margin(self, metadata, phase: str, max_s: float) -> float:
        try:
            value = abs(float(metadata.get(phase, {})["anchor_shift_s"]))
        except (KeyError, TypeError, ValueError):
            return 0.0
        return value if math.isfinite(value) and value <= max_s else 0.0

    def run_aligned_full_moment_tensor(
        self,
        req: InversionRequest,
        inversion_dir: Path,
        *,
        window_shifts: dict[tuple[str, str], float],
        selected_windows: set[tuple[str, str]],
        synthetic_margins: dict[tuple[str, str], int] | None = None,
        progress: Callable[[str], None] | None = None,
        forward_solver: Any | None = None,
    ) -> dict[str, Any]:
        """Solve a full MT using fixed appraisal shifts and channel selection."""
        return self._run_direct_least_squares(
            req,
            inversion_dir,
            fixed_window_shifts=window_shifts,
            selected_windows=selected_windows,
            synthetic_margins=synthetic_margins,
            progress=progress,
            forward_solver_override=forward_solver,
        )

    def _run_direct_least_squares(
        self,
        req: InversionRequest,
        inversion_dir: Path,
        *,
        fixed_window_shifts: (
            dict[tuple[str, str], float] | None
        ) = None,
        selected_windows: set[tuple[str, str]] | None = None,
        synthetic_margins: dict[tuple[str, str], int] | None = None,
        progress: Callable[[str], None] | None = None,
        forward_solver_override: Any | None = None,
    ) -> dict[str, Any]:
        """Solve a full six-component MT with computed or fixed alignment."""
        try:
            import numpy as np
            from obspy import read
            from scipy.signal import hilbert
        except Exception as exc:
            raise GridSearchError(f"NumPy, SciPy, and ObsPy are required ({exc}).") from exc

        forward_solver = (
            forward_solver_override
            if forward_solver_override is not None
            else self._open_forward_solver(req)
        )
        enable_full_mt = getattr(
            forward_solver,
            "enable_full_moment_tensor_basis",
            None,
        )
        if callable(enable_full_mt):
            enable_full_mt()
        fixed_alignment = fixed_window_shifts is not None
        fixed_window_shifts = dict(fixed_window_shifts or {})
        synthetic_margins = synthetic_margins or {}
        selected_windows = (
            set(selected_windows)
            if selected_windows is not None
            else None
        )

        try:
            index = json.loads((inversion_dir / "window_index.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise GridSearchError(f"Could not read window index: {exc}") from exc

        kind = waveform_unit_to_kind(req.extra_options.get("waveform_units", "DISP"))
        origin = self._event_origin_utc(req)
        source_depth_m = float(req.event.depth_km) * 1000.0
        fit_sample_rate_hz = self._grid_fit_sample_rate_hz(req)
        alignment_windows = self._alignment_windows_for_request(req)
        min_surface_period_s = min(
            (
                1.0 / self._band_for_window(req, phase)[1]
                for phase in alignment_windows
            ),
            default=20.0,
        )
        default_max_shift_s = 1.5 * min_surface_period_s
        max_shift_s = self._positive_float_opt(req, "direct_max_time_shift_s", default_max_shift_s)
        p_alignment_mode = self._p_alignment_mode(req)
        p_max_shift_s = self._positive_float_opt(
            req,
            "p_max_time_shift_s",
            30.0,
        )
        minimum_distance_deg, maximum_distance_deg = self._inversion_distance_limits(req)
        self._prepare_forward_solver(
            forward_solver,
            index,
            req,
            origin,
            kind,
            minimum_distance_deg,
            maximum_distance_deg,
        )
        initial_mt, initial_source = self._direct_initial_moment_tensor(
            inversion_dir,
            np,
            req.extra_options.get("direct_alignment_seed_results", ""),
        )

        design_rows: list[object] = []
        data_rows: list[object] = []
        used_stations: set[str] = set()
        used_windows: list[dict[str, Any]] = []
        station_shifts: list[dict[str, Any]] = []
        station_errors: list[str] = []
        weighting_details: list[dict[str, Any]] = []
        p_alignment_details: list[dict[str, Any]] = []
        fixed_shift_details: list[dict[str, Any]] = []

        station_entries = sorted(index.items())
        for station_number, (station, entry) in enumerate(
            station_entries,
            start=1,
        ):
            meta = entry.get("meta", {}) if isinstance(entry, dict) else {}
            try:
                distance_deg = float(meta["distance_deg"])
                azimuth_deg = float(meta["azimuth_deg"])
            except (KeyError, TypeError, ValueError):
                station_errors.append(f"{station}: missing distance or azimuth")
                continue
            if not minimum_distance_deg <= distance_deg <= maximum_distance_deg:
                continue
            if progress is not None:
                progress(
                    f"Building full-MT G matrix for {station} "
                    f"({station_number}/{len(station_entries)})"
                )

            traces: list[tuple[str, object]] = []
            for phase in self._WINDOW_COMPONENTS:
                if (
                    selected_windows is not None
                    and (station, phase) not in selected_windows
                ):
                    continue
                filename = entry.get(phase) if isinstance(entry, dict) else None
                if not filename:
                    continue
                try:
                    tr = read(str(self._window_path(inversion_dir, station, phase, filename)))[0]
                except Exception:
                    continue
                if tr.stats.npts > 1:
                    traces.append((phase, tr))
            if not traces:
                continue
            if (
                not fixed_alignment
                and p_alignment_mode == "shared_waveform_xcorr"
                and any(phase in {"Pz", "Pr"} for phase, _trace in traces)
            ):
                raise GridSearchError(
                    "Direct least-squares inversion does not support "
                    "p_time_alignment='shared_waveform_xcorr' for included P windows. "
                    "Use p_time_alignment='phase_pick_anchored' or 'none', "
                    "or use grid_search for shared P-wave cross-correlation."
                )

            try:
                greens = forward_solver.get_greens_function(
                    epicentral_distance_in_degree=distance_deg,
                    source_depth_in_m=source_depth_m,
                    origin_time=origin,
                    kind=kind,
                    return_obspy_stream=True,
                    receiver_id=station,
                )
            except Exception as exc:
                station_errors.append(f"{station}: Green's functions unavailable ({exc})")
                continue

            records: list[dict[str, Any]] = []
            for phase, tr in traces:
                key = (station, phase)
                if fixed_alignment:
                    margin_s = abs(fixed_window_shifts.get(key, 0.0))
                elif phase in self._ALIGNMENT_WINDOWS:
                    margin_s = max_shift_s
                elif p_alignment_mode == "phase_pick_anchored" and phase in {"Pz", "Pr"}:
                    margin_s = self._p_pick_margin(meta, phase, p_max_shift_s)
                else:
                    margin_s = 0.0
                margin = max(self._fit_margin_samples(margin_s, fit_sample_rate_hz),
                             synthetic_margins.get(key, 0))
                try:
                    design, observed, delta_s = self._prepare_extended_fit_window(
                        forward_solver, greens, req, phase, tr, origin, azimuth_deg,
                        self._band_for_window(req, phase), kind, fit_sample_rate_hz, margin, np,
                    )
                except ForwardModelError as exc:
                    station_errors.append(f"{station} {phase}: {exc}")
                    continue
                records.append({
                    "phase": phase, "design": design, "observed": observed, "delta_s": delta_s,
                    "margin_samples": margin, "synthetic_margin_samples": margin,
                })
            if not records:
                continue
            if (
                not fixed_alignment
                and p_alignment_mode == "phase_pick_anchored"
            ):
                records, details, errors = self._apply_phase_pick_anchors(
                    station,
                    records,
                    meta,
                    p_max_shift_s,
                    np,
                )
                p_alignment_details.extend(details)
                station_errors.extend(errors)
            if not records:
                continue
            weighting_details.append(
                self._apply_trace_weights(station, records, meta, req, np)
            )

            surface_records = [
                record for record in records if record["phase"] in self._ALIGNMENT_WINDOWS
            ]
            shift_s = 0.0
            correlation: float | None = None
            if surface_records and not fixed_alignment:
                shift_s, correlation = self._select_station_envelope_shift(
                    initial_mt, surface_records, max_shift_s, hilbert, np
                )
                station_shifts.append({"station": station, "shift_s": shift_s, "correlation": correlation})

            for record in records:
                design = record["design"]
                observed = record["observed"]
                key = (station, record["phase"])
                lag_s = 0.0
                if fixed_alignment:
                    fixed_shift_s = float(fixed_window_shifts.get(key, 0.0))
                    lag_s = fixed_shift_s
                    fixed_shift_details.append(
                        {
                            "station": station,
                            "window": record["phase"],
                            "shift_s": fixed_shift_s,
                        }
                    )
                elif record["phase"] in self._ALIGNMENT_WINDOWS:
                    lag_s = shift_s
                design = sample_lagged_window(
                    design, len(observed), record["margin_samples"], lag_s / record["delta_s"],
                )
                if len(observed) < 4:
                    continue
                design_rows.append(design)
                data_rows.append(observed)
                used_stations.add(station)
                used_windows.append(
                    {
                        "station": station,
                        "window": record["phase"],
                        "weight": float(record["weight"]),
                        "synthetic_margin_samples": record["synthetic_margin_samples"],
                    }
                )

        if not design_rows:
            detail = f" First issue: {station_errors[0]}" if station_errors else ""
            raise GridSearchError(f"No data/Green's-function windows could be paired.{detail}")

        design_matrix = np.vstack(design_rows)
        data_vector = np.concatenate(data_rows)
        column_scale = np.linalg.norm(design_matrix, axis=0)
        if np.any(~np.isfinite(column_scale)) or np.any(column_scale <= 0.0):
            raise GridSearchError("At least one MT Green's-function column has zero or non-finite norm.")
        scaled_design = design_matrix / column_scale
        scaled_moment, _residuals, rank, singular_values = np.linalg.lstsq(scaled_design, data_vector, rcond=None)
        moment = scaled_moment / column_scale
        synthetic = design_matrix @ moment
        residual = data_vector - synthetic
        data_energy = float(np.dot(data_vector, data_vector))
        sse = float(np.dot(residual, residual))
        if data_energy <= 0.0:
            raise GridSearchError("The selected windows contain no signal energy.")

        solution = self._moment_tensor_payload(moment, sse, data_energy, len(data_vector))
        source_type_decomposition = self._moment_tensor_decomposition(
            moment,
            np,
        )
        residual_dof = max(0, len(data_vector) - int(rank))
        component_order = ("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp")
        linearized_uncertainty: dict[str, Any] = {
            "assumption": (
                "Conditional iid least-squares covariance with fixed windows, "
                "fixed shifts, fixed Earth model, and fixed source depth. "
                "Band-limited waveform residuals violate iid assumptions, so "
                "these uncertainties are optimistic."
            ),
            "component_order": list(component_order),
            "residual_degrees_of_freedom": residual_dof,
        }
        if residual_dof > 0:
            residual_variance = sse / residual_dof
            scaled_covariance = residual_variance * np.linalg.pinv(
                scaled_design.T @ scaled_design
            )
            inverse_scale = np.diag(1.0 / column_scale)
            covariance = inverse_scale @ scaled_covariance @ inverse_scale
            standard_error = np.sqrt(
                np.maximum(0.0, np.diag(covariance))
            )
            denominator = np.outer(standard_error, standard_error)
            correlation = np.divide(
                covariance,
                denominator,
                out=np.zeros_like(covariance),
                where=denominator > 0.0,
            )
            linearized_uncertainty.update(
                {
                    "residual_variance": float(residual_variance),
                    "component_standard_error_nm": {
                        name: float(value)
                        for name, value in zip(
                            component_order,
                            standard_error,
                        )
                    },
                    "component_covariance_nm2": covariance.tolist(),
                    "component_correlation": correlation.tolist(),
                }
            )
        return {
            "forward_solver": forward_solver.name,
            "forward_model_path": str(forward_solver.path),
            "database_path": (
                str(forward_solver.path)
                if forward_solver.name == "instaseis"
                else None
            ),
            "synthetic_kind": kind,
            "moment_tensor_basis": (
                "pyfk_dc_plus_ep"
                if forward_solver.name == "pyfk"
                else "native_six_component"
            ),
            "source_depth_km": float(req.event.depth_km),
            "windowing_mode": self._windowing_mode(req),
            "synthetic_lag_support": "extended_green_functions",
            "station_count": len(used_stations),
            "waveform_count": len(used_windows),
            "sample_count": len(data_vector),
            "matrix_rank": int(rank),
            "condition_number": float(singular_values[0] / singular_values[-1]) if singular_values[-1] > 0.0 else float("inf"),
            "linearized_uncertainty": linearized_uncertainty,
            "source_type_decomposition": source_type_decomposition,
            "initial_alignment_mechanism": {"source": initial_source, **self._moment_components_payload(initial_mt)},
            "surface_envelope_alignment": {
                "mode": (
                    "fixed_appraisal_window_shifts"
                    if fixed_alignment
                    else "station_envelope_xcorr"
                ),
                "default_max_shift_s": default_max_shift_s,
                "effective_max_shift_s": (
                    max(
                        (
                            abs(float(item["shift_s"]))
                            for item in fixed_shift_details
                        ),
                        default=0.0,
                    )
                    if fixed_alignment
                    else max_shift_s
                ),
                "fit_sample_rate_hz": fit_sample_rate_hz,
                "shift_convention": "Positive values delay the Green's functions relative to observed data.",
                "station_shifts": (
                    fixed_shift_details
                    if fixed_alignment
                    else station_shifts
                ),
            },
            "p_time_alignment": {
                "mode": (
                    "fixed_appraisal_window_shifts"
                    if fixed_alignment
                    else "phase_pick_anchored"
                    if p_alignment_details
                    else "none"
                ),
                "requested_max_shift_s": (
                    p_max_shift_s if p_alignment_details else 0.0
                ),
                "reference": (
                    "Observed manual or STA/LTA P picks are aligned to TauP "
                    "synthetic onsets with one fixed shift shared by PZ and PR."
                    if p_alignment_details
                    else "No P-wave phase-pick alignment"
                ),
                "shift_convention": (
                    "Positive values delay only the synthetic Green's functions "
                    "relative to the observed waveform."
                ),
                "best_solution_shifts": p_alignment_details,
            },
            "trace_weighting": {
                "mode": self._trace_weight_mode(req),
                "stations": weighting_details,
            },
            "solution": solution,
            "used_windows": used_windows,
            "selected_window_count": (
                len(selected_windows)
                if selected_windows is not None
                else len(used_windows)
            ),
            "skipped_station_details": station_errors,
        }

    def _direct_initial_moment_tensor(self, inversion_dir: Path, np, seed_results: str = ""):
        """Use a saved solution as a reproducible envelope-alignment seed."""
        keys = ("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp")
        paths = [Path(seed_results).expanduser()] if seed_results.strip() else []
        paths.append(inversion_dir / "results.json")
        for path in paths:
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                grid = previous.get("grid_search", {})
                best = grid.get("best_solution", {})
                if all(key in best for key in keys):
                    return np.asarray([best[key] for key in keys], dtype=float), f"grid_search:{path}"
                direct = previous.get("direct_least_squares", {})
                solution = direct.get("solution", {})
                if all(key in solution for key in keys):
                    return np.asarray([solution[key] for key in keys], dtype=float), f"direct_solution:{path}"
            except Exception:
                continue
        return self._double_couple_coefficients(0.0, 45.0, 0.0), "deterministic_default_dc"

    def _select_station_envelope_shift(self, initial_mt, records: list[dict[str, Any]], max_shift_s: float, hilbert, np):
        """Find one envelope-correlation lag shared by a station's surface traces."""
        max_lag = min(
            min(
                int(round(max_shift_s / record["delta_s"])),
                record.get("margin_samples", len(record["observed"]) - 4),
            )
            for record in records
            if record["delta_s"] > 0.0
        )
        envelope_pairs = []
        for record in records:
            synthetic = record["design"] @ initial_mt
            margin = record.get("margin_samples")
            if margin is None:
                synthetic = np.abs(hilbert(synthetic))
            envelope_pairs.append((synthetic, np.abs(hilbert(record["observed"])), margin))
        best_lag = 0
        best_score = -np.inf
        for lag in range(-max_lag, max_lag + 1):
            scores: list[float] = []
            for syn_env, obs_env, margin in envelope_pairs:
                syn_env = (
                    self._shift_fixed_support(syn_env, lag, np) if margin is None else
                    np.abs(hilbert(sample_lagged_window(syn_env, len(obs_env), margin, lag)))
                )
                syn_env = syn_env - float(np.mean(syn_env))
                obs_env = obs_env - float(np.mean(obs_env))
                denominator = float(np.linalg.norm(syn_env) * np.linalg.norm(obs_env))
                if denominator > 0.0 and math.isfinite(denominator):
                    scores.append(float(np.dot(syn_env, obs_env) / denominator))
            if scores:
                score = float(np.mean(scores))
                if score > best_score:
                    best_lag = lag
                    best_score = score
        delta_s = float(records[0]["delta_s"])
        return best_lag * delta_s, (best_score if math.isfinite(best_score) else None)

    def _shift_fixed_support(self, values, lag: int, np):
        """Shift samples without wraparound while preserving the full support."""
        shifted = np.zeros_like(values)
        sample_count = len(values)
        if sample_count == 0 or abs(lag) >= sample_count:
            return shifted
        if lag > 0:
            shifted[lag:] = values[:-lag]
        elif lag < 0:
            shifted[:lag] = values[-lag:]
        else:
            shifted[...] = values
        return shifted

    def _shift_fixed_support_seconds(
        self,
        values,
        shift_s: float,
        delta_s: float,
        np,
    ):
        """Apply a fractional delay with zero fill and no circular wrapping."""
        if delta_s <= 0.0:
            return np.zeros_like(values)
        sample_count = len(values)
        if sample_count == 0:
            return np.zeros_like(values)
        sample_axis = np.arange(sample_count, dtype=float)
        source_axis = sample_axis - float(shift_s) / float(delta_s)
        array = np.asarray(values)
        if array.ndim == 1:
            return np.interp(
                source_axis,
                sample_axis,
                array,
                left=0.0,
                right=0.0,
            )
        shifted = np.empty_like(array, dtype=float)
        for column in range(array.shape[1]):
            shifted[:, column] = np.interp(
                source_axis,
                sample_axis,
                array[:, column],
                left=0.0,
                right=0.0,
            )
        return shifted

    def _lagged_overlap(self, synthetic, observed, lag: int):
        """Return a variable overlap for legacy callers and diagnostics only."""
        if lag > 0:
            return synthetic[: len(synthetic) - lag], observed[lag:]
        if lag < 0:
            return synthetic[-lag:], observed[: len(observed) + lag]
        return synthetic, observed

    def _moment_components_payload(self, moment) -> dict[str, float]:
        return {
            "m_tt": float(moment[0]),
            "m_pp": float(moment[1]),
            "m_rr": float(moment[2]),
            "m_tp": float(moment[3]),
            "m_rt": float(moment[4]),
            "m_rp": float(moment[5]),
        }

    def _moment_tensor_payload(self, moment, sse: float, data_energy: float, sample_count: int) -> dict[str, float]:
        components = self._moment_components_payload(moment)
        scalar_moment = math.sqrt(
            0.5 * (moment[0] ** 2 + moment[1] ** 2 + moment[2] ** 2 + 2.0 * sum(value ** 2 for value in moment[3:]))
        )
        return {
            **components,
            "scalar_moment_nm": float(scalar_moment),
            "moment_magnitude": (2.0 / 3.0) * (math.log10(scalar_moment) - 9.1) if scalar_moment > 0.0 else float("nan"),
            "variance_reduction": 1.0 - sse / data_energy,
            "normalized_rms": math.sqrt(sse / sample_count),
            "sum_squared_residual": float(sse),
        }

    def _moment_tensor_decomposition(self, moment, np) -> dict[str, Any]:
        """Return an ISO plus deviatoric DC/CLVD source-type decomposition."""
        tensor = np.asarray(
            [
                [moment[0], moment[3], moment[4]],
                [moment[3], moment[1], moment[5]],
                [moment[4], moment[5], moment[2]],
            ],
            dtype=float,
        )
        isotropic_amplitude = float(np.trace(tensor) / 3.0)
        deviatoric = tensor - np.eye(3) * isotropic_amplitude
        eigenvalues = np.linalg.eigvalsh(deviatoric)
        deviatoric_moment = float(
            max(abs(eigenvalues[0]), abs(eigenvalues[-1]))
        )
        denominator = abs(isotropic_amplitude) + deviatoric_moment
        signed_isotropic_fraction = (
            isotropic_amplitude / denominator
            if denominator > 0.0
            else 0.0
        )
        epsilon = (
            -float(eigenvalues[1]) / deviatoric_moment
            if deviatoric_moment > 0.0
            else 0.0
        )
        deviatoric_fraction = 1.0 - abs(signed_isotropic_fraction)
        clvd_fraction = deviatoric_fraction * min(
            1.0,
            2.0 * abs(epsilon),
        )
        double_couple_fraction = max(
            0.0,
            deviatoric_fraction - clvd_fraction,
        )
        return {
            "convention": (
                "Signed ISO fraction k=Miso/(abs(Miso)+M0dev), where "
                "Miso=trace(M)/3 and M0dev=max(abs(deviatoric eigenvalues)); "
                "the remaining deviatoric fraction is split using "
                "CLVD=2*abs(epsilon), epsilon=-lambda2/M0dev."
            ),
            "isotropic_amplitude_nm": isotropic_amplitude,
            "deviatoric_moment_nm": deviatoric_moment,
            "deviatoric_eigenvalues_nm": [
                float(value) for value in eigenvalues
            ],
            "epsilon": epsilon,
            "signed_isotropic_percent": (
                100.0 * signed_isotropic_fraction
            ),
            "double_couple_percent": 100.0 * double_couple_fraction,
            "clvd_percent": 100.0 * clvd_fraction,
        }

    def _run_instaseis_depth_grid_search(
        self,
        req: InversionRequest,
        inversion_dir: Path,
        *,
        progress: GridProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Evaluate the same double-couple grid independently at several depths."""
        minimum = self._positive_float_opt(req, "grid_depth_min_km", 3.0)
        maximum = self._positive_float_opt(req, "grid_depth_max_km", 30.0)
        step = self._positive_float_opt(req, "grid_depth_step_km", 3.0)
        if maximum < minimum:
            minimum, maximum = maximum, minimum
        depths = self._grid_values(minimum, maximum, step, endpoint=True)
        try:
            window_index = json.loads((inversion_dir / "window_index.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise GridSearchError(f"Could not prepare depth search: {exc}") from exc
        if progress is not None:
            progress(GridSearchProgress("Opening Green’s-function solver"))
        forward_solver = self._open_forward_solver(req)
        depth_results: list[dict[str, Any]] = []
        full_results: list[dict[str, Any]] = []

        def report_depth_progress(update: GridSearchProgress) -> None:
            if progress is not None:
                progress(replace(update, stage=f"{depth_label} · {update.stage}"))

        for depth_number, depth_km in enumerate(depths, start=1):
            depth_label = f"Depth {depth_number}/{len(depths)} ({depth_km:g} km)"
            depth_req = replace(req, event=replace(req.event, depth_km=float(depth_km)))
            result = self._run_instaseis_grid_search(
                depth_req,
                inversion_dir,
                database=forward_solver,
                window_index=window_index,
                progress=report_depth_progress if progress is not None else None,
            )
            best = result["best_solution"]
            depth_results.append(
                {
                    "depth_km": float(depth_km),
                    "variance_reduction": float(best["variance_reduction"]),
                    "moment_magnitude": float(best["moment_magnitude"]),
                    "strike_deg": float(best["strike_deg"]),
                    "dip_deg": float(best["dip_deg"]),
                    "rake_deg": float(best["rake_deg"]),
                    "sum_squared_residual": float(best["sum_squared_residual"]),
                }
            )
            full_results.append(result)
        if not full_results:
            raise GridSearchError("The depth grid contained no valid source depths.")
        best_index = max(
            range(len(full_results)),
            key=lambda index: full_results[index]["best_solution"]["variance_reduction"],
        )
        return {
            "depth_grid": {"minimum_km": minimum, "maximum_km": maximum, "step_km": step},
            "depth_results": depth_results,
            "best_depth_km": float(depths[best_index]),
            "best_grid_search": full_results[best_index],
        }

    def _run_instaseis_grid_search(
        self,
        req: InversionRequest,
        inversion_dir: Path,
        *,
        database=None,
        window_index: dict[str, Any] | None = None,
        progress: GridProgressCallback | None = None,
    ) -> dict[str, Any]:
        try:
            import numpy as np
            from obspy import read
            from scipy.signal import hilbert
        except Exception as exc:
            raise GridSearchError(f"NumPy, SciPy, and ObsPy are required ({exc}).") from exc

        if progress is not None:
            progress(GridSearchProgress("Preparing Green’s functions"))
        forward_solver = self._open_forward_solver(req, database)

        if window_index is None:
            index_path = inversion_dir / "window_index.json"
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise GridSearchError(f"Could not read window index: {exc}") from exc
        else:
            index = window_index

        kind = waveform_unit_to_kind(req.extra_options.get("waveform_units", "DISP"))
        origin = self._event_origin_utc(req)
        source_depth_m = float(req.event.depth_km) * 1000.0
        used_stations: set[str] = set()
        used_windows: list[dict[str, Any]] = []
        station_errors: list[str] = []
        normal_matrix = np.zeros((6, 6), dtype=float)
        data_projection = np.zeros(6, dtype=float)
        data_energy = 0.0
        sample_count = 0
        misfit_mode = self._grid_misfit_mode(req)
        waveform_weight, spectral_weight = self._grid_objective_weights(
            req, misfit_mode
        )
        if misfit_mode == "hybrid" and spectral_weight <= 0.0:
            misfit_mode, waveform_weight, spectral_weight = "waveform", 1.0, 0.0
        elif misfit_mode == "hybrid" and waveform_weight <= 0.0:
            misfit_mode, waveform_weight, spectral_weight = "amplitude_spectrum", 0.0, 1.0
        requested_alignment_mode = self._surface_alignment_mode(req)
        # A pure amplitude spectrum is invariant to a time translation.  Do
        # not waste grid-search time profiling waveform lags in that case.
        alignment_mode = (
            requested_alignment_mode if waveform_weight > 0.0 else "none"
        )
        requested_max_shift_s = self._positive_float_opt(
            req,
            "surface_max_time_shift_s",
            20.0,
        )
        p_alignment_mode = (
            self._p_alignment_mode(req) if waveform_weight > 0.0 else "none"
        )
        p_max_shift_s = self._positive_float_opt(req, "p_max_time_shift_s", 30.0)
        fit_sample_rate_hz = self._grid_fit_sample_rate_hz(req)
        # The requested limit is an inversion parameter.  Do not silently
        # reduce it based on the period band: users may deliberately test a
        # broader timing correction, such as the +/-40 s diagnostic run.
        effective_max_shift_s = requested_max_shift_s
        seed_max_shift_s = self._positive_float_opt(req, "surface_seed_max_shift_s", effective_max_shift_s)
        residual_max_shift_s = self._positive_float_opt(req, "surface_residual_max_shift_s", 5.0)
        residual_shift_penalty = max(0.0, self._float_opt(req, "surface_residual_shift_penalty", 0.05))
        minimum_distance_deg, maximum_distance_deg = self._inversion_distance_limits(req)
        self._prepare_forward_solver(
            forward_solver,
            index,
            req,
            origin,
            kind,
            minimum_distance_deg,
            maximum_distance_deg,
        )
        alignment_records: list[dict[str, Any]] = []
        seeded_station_alignment_records: list[dict[str, Any]] = []
        p_station_alignment_records: list[dict[str, Any]] = []
        p_fixed_alignment_details: list[dict[str, Any]] = []
        fixed_alignment_details: list[dict[str, Any]] = []
        weighting_details: list[dict[str, Any]] = []
        spectral_records: list[dict[str, Any]] = []

        stations = sorted(index.items())
        for station, entry in _track_grid_progress(stations, "Preparing stations", progress):
            meta = entry.get("meta", {}) if isinstance(entry, dict) else {}
            try:
                distance_deg = float(meta["distance_deg"])
                azimuth_deg = float(meta["azimuth_deg"])
            except (KeyError, TypeError, ValueError):
                station_errors.append(f"{station}: missing distance or azimuth")
                continue
            if not minimum_distance_deg <= distance_deg <= maximum_distance_deg:
                continue

            phase_traces: list[tuple[str, object]] = []
            for phase in self._WINDOW_COMPONENTS:
                filename = entry.get(phase) if isinstance(entry, dict) else None
                if not filename:
                    continue
                try:
                    tr = read(str(self._window_path(inversion_dir, station, phase, filename)))[0]
                except Exception:
                    continue
                if tr.stats.npts > 1:
                    phase_traces.append((phase, tr))
            if not phase_traces:
                continue

            try:
                greens = forward_solver.get_greens_function(
                    epicentral_distance_in_degree=distance_deg,
                    source_depth_in_m=source_depth_m,
                    origin_time=origin,
                    kind=kind,
                    return_obspy_stream=True,
                    receiver_id=station,
                )
            except Exception as exc:
                station_errors.append(f"{station}: Green's functions unavailable ({exc})")
                continue

            station_records: list[dict[str, Any]] = []
            for phase, tr in phase_traces:
                band = self._band_for_window(req, phase)
                margin_s = 0.0
                if phase in self._ALIGNMENT_WINDOWS:
                    if alignment_mode == "seeded_station_waveform_xcorr":
                        margin_s = seed_max_shift_s + residual_max_shift_s
                    elif alignment_mode != "none":
                        margin_s = effective_max_shift_s
                elif phase in {"Pz", "Pr"}:
                    if p_alignment_mode == "shared_waveform_xcorr":
                        margin_s = p_max_shift_s
                    elif p_alignment_mode == "phase_pick_anchored":
                        margin_s = self._p_pick_margin(meta, phase, p_max_shift_s)
                margin = self._fit_margin_samples(margin_s, fit_sample_rate_hz)
                if phase in self._ALIGNMENT_WINDOWS and alignment_mode == "seeded_station_waveform_xcorr":
                    margin = max(margin, round(seed_max_shift_s * fit_sample_rate_hz)
                                 + round(residual_max_shift_s * fit_sample_rate_hz))
                try:
                    design, observed, delta_s = self._prepare_extended_fit_window(
                        forward_solver, greens, req, phase, tr, origin, azimuth_deg,
                        band, kind, fit_sample_rate_hz, margin, np,
                    )
                except ForwardModelError as exc:
                    station_errors.append(f"{station} {phase}: {exc}")
                    continue
                station_records.append({
                    "phase": phase, "design": design, "observed": observed, "delta_s": delta_s,
                    "margin_samples": margin, "synthetic_margin_samples": margin, "band_hz": band,
                })

            if not station_records:
                continue
            if p_alignment_mode == "phase_pick_anchored":
                station_records, details, errors = self._apply_phase_pick_anchors(
                    station,
                    station_records,
                    meta,
                    p_max_shift_s,
                    np,
                )
                p_fixed_alignment_details.extend(details)
                station_errors.extend(errors)
            if not station_records:
                continue
            weighting_details.append(
                self._apply_trace_weights(station, station_records, meta, req, np)
            )
            if spectral_weight > 0.0:
                for record in station_records:
                    spectral_design = sample_lagged_window(
                        record["design"], len(record["observed"]), record["margin_samples"], 0,
                    )
                    spectrum = self._prepare_amplitude_spectrum_record(
                        spectral_design,
                        record["observed"],
                        record["delta_s"],
                        record["band_hz"],
                        self._spectral_taper_fraction(req),
                        self._spectral_frequency_weighting(req),
                        np,
                    )
                    if spectrum is not None:
                        spectral_records.append(spectrum)

            station_shift_s = 0.0
            station_correlation: float | None = None
            if alignment_mode == "isotropic_envelope":
                reference_record = self._alignment_reference_record(station_records)
                if reference_record is None:
                    station_errors.append(
                        f"{station}: isotropic envelope alignment skipped (vertical regional/surface window unavailable)"
                    )
                else:
                    isotropic = reference_record["design"] @ self._isotropic_coefficients(np)
                    station_shift_s, station_correlation = self._select_envelope_shift(
                        isotropic,
                        reference_record["observed"],
                        reference_record["delta_s"],
                        effective_max_shift_s,
                        hilbert,
                        np,
                        margin_samples=reference_record["margin_samples"],
                    )
                fixed_alignment_details.extend(
                    {
                        "station": station,
                        "window": phase,
                        "shift_s": station_shift_s,
                        "correlation": station_correlation,
                        "alignment_source": (
                            f"{reference_record['phase']} isotropic-envelope correlation"
                            if reference_record is not None
                            else "no vertical alignment reference"
                        ),
                    }
                    for phase in self._ALIGNMENT_WINDOWS
                    if any(record["phase"] == phase for record in station_records)
                )

            seeded_phase_names: set[str] = set()
            if alignment_mode == "seeded_station_waveform_xcorr":
                seeded_records: list[dict[str, Any]] = []
                reference_record = self._alignment_reference_record(station_records)
                if reference_record is None:
                    station_errors.append(
                        f"{station}: seeded alignment skipped (vertical regional/surface window unavailable)"
                    )
                else:
                    isotropic = reference_record["design"] @ self._isotropic_coefficients(np)
                    seed_shift_s, seed_correlation = self._select_envelope_shift(
                        isotropic,
                        reference_record["observed"],
                        reference_record["delta_s"],
                        seed_max_shift_s,
                        hilbert,
                        np,
                        margin_samples=reference_record["margin_samples"],
                    )
                for record in station_records:
                    phase = record["phase"]
                    if phase not in self._ALIGNMENT_WINDOWS or reference_record is None:
                        continue
                    seed_lag = int(round(seed_shift_s / record["delta_s"]))
                    terms = self._prepare_alignment_terms(
                        record["design"],
                        record["observed"],
                        record["delta_s"],
                        residual_max_shift_s,
                        np,
                        lag_offset_samples=seed_lag,
                        margin_samples=record["margin_samples"],
                    )
                    if terms is None:
                        station_errors.append(f"{station} {phase}: could not prepare seeded residual shifts")
                        continue
                    seeded_records.append(
                        {
                            "station": station,
                            "window": phase,
                            "delta_s": record["delta_s"],
                            "seed_shift_s": seed_shift_s,
                            "seed_correlation": seed_correlation,
                            "alignment_source": (
                                "phase basis-envelope seed plus shared station "
                                "waveform residual"
                            ),
                            "terms": terms,
                        }
                    )
                    seeded_phase_names.add(phase)
                if seeded_records:
                    seeded_station_alignment_records.append({"station": station, "records": seeded_records})

            p_phase_names: set[str] = set()
            if p_alignment_mode == "shared_waveform_xcorr":
                p_records: list[dict[str, Any]] = []
                for record in station_records:
                    phase = record["phase"]
                    if phase not in {"Pz", "Pr"}:
                        continue
                    terms = self._prepare_alignment_terms(
                        record["design"],
                        record["observed"],
                        record["delta_s"],
                        p_max_shift_s,
                        np,
                        margin_samples=record["margin_samples"],
                    )
                    if terms is None:
                        station_errors.append(
                            f"{station} {phase}: could not prepare shared P shifts"
                        )
                        continue
                    p_records.append(
                        {
                            "station": station,
                            "window": phase,
                            "delta_s": record["delta_s"],
                            "seed_shift_s": 0.0,
                            "seed_correlation": None,
                            "alignment_source": (
                                "shared candidate-specific PZ/PR waveform correlation"
                            ),
                            "terms": terms,
                        }
                    )
                    p_phase_names.add(phase)
                if p_records:
                    p_station_alignment_records.append(
                        {
                            "station": station,
                            "residual_penalty": 0.0,
                            "records": p_records,
                        }
                    )

            for record in station_records:
                phase = record["phase"]
                design = record["design"]
                observed = record["observed"]
                delta_s = record["delta_s"]

                if phase in seeded_phase_names or phase in p_phase_names:
                    used_stations.add(station)
                    used_windows.append(
                        {
                            "station": station,
                            "window": phase,
                            "weight": float(record["weight"]),
                            "synthetic_margin_samples": record["synthetic_margin_samples"],
                        }
                    )
                    continue

                if alignment_mode == "waveform_xcorr" and phase in self._ALIGNMENT_WINDOWS:
                    terms = self._prepare_alignment_terms(
                        design,
                        observed,
                        delta_s,
                        effective_max_shift_s,
                        np,
                        margin_samples=record["margin_samples"],
                    )
                    if terms is None:
                        station_errors.append(f"{station} {phase}: could not prepare time-shift terms")
                        continue
                    alignment_records.append(
                        {
                            "station": station,
                            "window": phase,
                            "delta_s": delta_s,
                            "terms": terms,
                        }
                    )
                else:
                    lag = station_shift_s / delta_s if (
                        alignment_mode == "isotropic_envelope" and phase in self._ALIGNMENT_WINDOWS
                    ) else 0.0
                    design = sample_lagged_window(design, len(observed), record["margin_samples"], lag)
                    if len(observed) < 4:
                        continue
                    normal_matrix += design.T @ design
                    data_projection += design.T @ observed
                    data_energy += float(np.dot(observed, observed))
                    sample_count += int(len(observed))
                used_stations.add(station)
                used_windows.append(
                    {
                        "station": station,
                        "window": phase,
                        "weight": float(record["weight"]),
                        "synthetic_margin_samples": record["synthetic_margin_samples"],
                    }
                )

        if not used_windows:
            detail = f" First issue: {station_errors[0]}" if station_errors else ""
            raise GridSearchError(f"No data/Green's-function windows could be paired.{detail}")
        if not np.isfinite(normal_matrix).all() or not np.isfinite(data_projection).all():
            raise GridSearchError("Non-finite samples remained after data/Green's-function preparation.")
        if (
            data_energy <= 0.0
            and not alignment_records
            and not seeded_station_alignment_records
            and not p_station_alignment_records
        ):
            raise GridSearchError("The selected windows contain no signal energy.")

        strike_step = self._bounded_step(req, "grid_strike_step_deg", 30.0, 1.0, 180.0)
        dip_step = self._bounded_step(req, "grid_dip_step_deg", 15.0, 1.0, 90.0)
        rake_step = self._bounded_step(req, "grid_rake_step_deg", 30.0, 1.0, 360.0)
        top_n = max(1, min(100, int(round(self._float_opt(req, "grid_top_n", 10.0)))))

        if progress is not None:
            progress(GridSearchProgress("Building mechanism grid"))
        grid_points: list[tuple[float, float, float]] = []
        for strike in self._grid_values(0.0, 360.0, strike_step, endpoint=False):
            for dip in self._grid_values(0.0, 90.0, dip_step, endpoint=True):
                # -180 and +180 are the same double couple, so avoid evaluating
                # the duplicate endpoint.
                for rake in self._grid_values(-180.0, 180.0, rake_step, endpoint=False):
                    grid_points.append((strike, dip, rake))
        reference_points = self._grid_reference_points(req)
        for point in reference_points:
            if point not in grid_points:
                grid_points.append(point)
        reference_indices = {
            index: point
            for index, point in enumerate(grid_points)
            if point in reference_points
        }

        coordinates = np.asarray(grid_points, dtype=float)
        coefficients = self._double_couple_coefficients(*coordinates.T).T
        candidates: list[dict[str, Any]] = []
        reference_solutions: list[dict[str, Any]] = []
        best_alignment: list[dict[str, Any]] = []
        shared_station_alignment_records = (
            seeded_station_alignment_records + p_station_alignment_records
        )
        shared_candidate_alignment_active = bool(shared_station_alignment_records)
        candidate_alignment_active = (
            bool(alignment_records) or shared_candidate_alignment_active
        )
        fixed_alignment_active = bool(fixed_alignment_details)
        alignment_active = candidate_alignment_active or fixed_alignment_active
        mechanisms = _track_grid_progress(grid_points, "Evaluating mechanisms", progress)
        if misfit_mode != "waveform":
            if not spectral_records:
                raise GridSearchError(
                    "No finite in-band frequency samples were available for the amplitude-spectrum objective."
                )
            if candidate_alignment_active:
                (
                    waveform_normals,
                    waveform_projections,
                    waveform_energies,
                    waveform_counts,
                ) = self._surface_aligned_quadratic_terms(
                    coefficients,
                    normal_matrix,
                    data_projection,
                    data_energy,
                    sample_count,
                    alignment_records,
                    np,
                    shared_station_records=shared_station_alignment_records,
                    shared_residual_penalty=residual_shift_penalty,
                    progress=progress,
                )
            else:
                waveform_normals = np.broadcast_to(
                    normal_matrix,
                    (len(coefficients), 6, 6),
                ).copy()
                waveform_projections = np.broadcast_to(
                    data_projection,
                    (len(coefficients), 6),
                ).copy()
                waveform_energies = np.full(
                    len(coefficients), data_energy, dtype=float
                )
                waveform_counts = np.full(
                    len(coefficients), sample_count, dtype=int
                )

            waveform_numerator = np.einsum(
                "ci,ci->c", coefficients, waveform_projections, optimize=True
            )
            waveform_denominator = np.einsum(
                "ci,cij,cj->c",
                coefficients,
                waveform_normals,
                coefficients,
                optimize=True,
            )
            (
                spectral_numerator,
                spectral_denominator,
                spectral_energy,
                spectral_sample_count,
            ) = self._spectral_amplitude_terms(
                coefficients, spectral_records, np, progress=progress
            )

            for idx, (strike, dip, rake) in enumerate(mechanisms):
                waveform_energy = float(waveform_energies[idx])
                waveform_q = float(waveform_denominator[idx])
                waveform_p = float(waveform_numerator[idx])
                spectral_q = float(spectral_denominator[idx])
                spectral_p = float(spectral_numerator[idx])
                if not math.isfinite(spectral_q) or spectral_q <= 0.0:
                    continue
                if spectral_energy <= 0.0 or not math.isfinite(spectral_energy):
                    continue
                if waveform_weight > 0.0 and (
                    waveform_energy <= 0.0
                    or not math.isfinite(waveform_energy)
                    or waveform_q <= 0.0
                    or not math.isfinite(waveform_q)
                ):
                    continue

                combined_p = spectral_weight * spectral_p / spectral_energy
                combined_q = spectral_weight * spectral_q / spectral_energy
                if waveform_weight > 0.0:
                    combined_p += waveform_weight * waveform_p / waveform_energy
                    combined_q += waveform_weight * waveform_q / waveform_energy
                if not math.isfinite(combined_q) or combined_q <= 0.0:
                    continue
                scalar_moment = combined_p / combined_q
                # The sign-reversed double couple is represented elsewhere in
                # the SDR grid.  Keeping a positive scalar moment makes the
                # reported mechanism convention unambiguous.
                if scalar_moment <= 0.0 or not math.isfinite(scalar_moment):
                    continue

                spectral_sse = max(
                    0.0,
                    spectral_energy
                    - 2.0 * scalar_moment * spectral_p
                    + scalar_moment * scalar_moment * spectral_q,
                )
                spectral_vr = 1.0 - spectral_sse / spectral_energy
                if waveform_energy > 0.0 and math.isfinite(waveform_energy):
                    waveform_sse = max(
                        0.0,
                        waveform_energy
                        - 2.0 * scalar_moment * waveform_p
                        + scalar_moment * scalar_moment * waveform_q,
                    )
                    waveform_vr = 1.0 - waveform_sse / waveform_energy
                else:
                    waveform_sse = float("nan")
                    waveform_vr = float("nan")
                objective_reduction = spectral_weight * spectral_vr
                if waveform_weight > 0.0:
                    objective_reduction += waveform_weight * waveform_vr
                if not math.isfinite(objective_reduction):
                    continue

                # Retain the time-domain residual fields for existing plot and
                # result consumers; the active ranking metric is explicit.
                payload_energy = waveform_energy if waveform_energy > 0.0 else spectral_energy
                payload_sse = waveform_sse if math.isfinite(waveform_sse) else spectral_sse
                payload_count = int(waveform_counts[idx]) or spectral_sample_count
                solution = self._solution_payload(
                    strike,
                    dip,
                    rake,
                    scalar_moment,
                    payload_sse,
                    payload_energy,
                    payload_count,
                    coefficient=coefficients[idx],
                )
                solution.update(
                    {
                        "objective_reduction": float(objective_reduction),
                        "waveform_variance_reduction": float(waveform_vr),
                        "spectral_variance_reduction": float(spectral_vr),
                        "spectral_sum_squared_residual": float(spectral_sse),
                        "spectral_data_energy": float(spectral_energy),
                        "spectral_sample_count": int(spectral_sample_count),
                        # Existing consumers sort/display this field. For a
                        # non-waveform objective it intentionally means the
                        # requested normalized objective reduction.
                        "variance_reduction": float(objective_reduction),
                    }
                )
                candidates.append(solution)
                if idx in reference_indices:
                    reference_solutions.append(
                        {
                            "requested_sdr_deg": list(reference_indices[idx]),
                            **solution,
                        }
                    )
        elif candidate_alignment_active:
            scalar_moments, sses, energies, counts = self._score_surface_aligned_grid(
                coefficients,
                normal_matrix,
                data_projection,
                data_energy,
                sample_count,
                alignment_records,
                np,
                shared_station_records=shared_station_alignment_records,
                shared_residual_penalty=residual_shift_penalty,
                progress=progress,
            )
            for idx, (strike, dip, rake) in enumerate(mechanisms):
                scalar_moment = float(scalar_moments[idx])
                sse = float(sses[idx])
                energy = float(energies[idx])
                if scalar_moment <= 0.0 or not math.isfinite(scalar_moment) or not math.isfinite(sse) or energy <= 0.0:
                    continue
                solution = self._solution_payload(
                    strike,
                    dip,
                    rake,
                    scalar_moment,
                    sse,
                    energy,
                    int(counts[idx]),
                    coefficient=coefficients[idx],
                )
                candidates.append(solution)
                if idx in reference_indices:
                    reference_solutions.append(
                        {
                            "requested_sdr_deg": list(reference_indices[idx]),
                            **solution,
                        }
                    )
        else:
            for idx, (strike, dip, rake) in enumerate(mechanisms):
                coefficient = coefficients[idx]
                denominator = float(coefficient @ normal_matrix @ coefficient)
                if denominator <= 0.0 or not math.isfinite(denominator):
                    continue
                scalar_moment = float(coefficient @ data_projection / denominator)
                if not math.isfinite(scalar_moment):
                    continue
                out_rake = rake
                if scalar_moment < 0.0:
                    scalar_moment = -scalar_moment
                    out_rake = self._wrap_rake(rake + 180.0)
                    coefficient = self._double_couple_coefficients(strike, dip, out_rake)
                    denominator = float(coefficient @ normal_matrix @ coefficient)
                sse = max(0.0, data_energy - (scalar_moment * scalar_moment * denominator))
                if not math.isfinite(sse):
                    continue
                solution = self._solution_payload(
                    strike,
                    dip,
                    out_rake,
                    scalar_moment,
                    sse,
                    data_energy,
                    sample_count,
                    coefficient=coefficient,
                )
                candidates.append(solution)
                if idx in reference_indices:
                    reference_solutions.append(
                        {
                            "requested_sdr_deg": list(reference_indices[idx]),
                            **solution,
                        }
                    )

        if not candidates:
            raise GridSearchError("No finite strike/dip/rake candidates were evaluated.")
        if progress is not None:
            progress(GridSearchProgress("Ranking mechanisms"))
        evaluated_candidate_count = len(candidates)
        candidates, polarity_constraints = self._constrain_grid_polarities(req, candidates)
        candidates.sort(
            key=lambda item: (
                -item.get("objective_reduction", item["variance_reduction"]),
                item["sum_squared_residual"],
            )
        )
        for reference in reference_solutions:
            reference["rank"] = next(
                (
                    index
                    for index, candidate in enumerate(candidates, start=1)
                    if candidate["strike_deg"] == reference["strike_deg"]
                    and candidate["dip_deg"] == reference["dip_deg"]
                    and candidate["rake_deg"] == reference["rake_deg"]
                ),
                None,
            )
        best = candidates[0]
        if candidate_alignment_active:
            best_coefficients = self._double_couple_coefficients(
                best["strike_deg"], best["dip_deg"], best["rake_deg"]
            )
            best_alignment = self._alignment_details_for_coefficients(
                best_coefficients, alignment_records, np
            )
            best_alignment.extend(
                self._seeded_station_alignment_details(
                    best_coefficients,
                    shared_station_alignment_records,
                    residual_shift_penalty,
                    np,
                )
            )
        elif fixed_alignment_active:
            best_alignment = fixed_alignment_details
        provenance_method = getattr(forward_solver, "provenance", None)
        forward_model_provenance = (
            provenance_method() if callable(provenance_method) else None
        )
        return {
            "forward_solver": forward_solver.name,
            "forward_model_path": str(forward_solver.path),
            "forward_model_provenance": forward_model_provenance,
            "database_path": (
                str(forward_solver.path)
                if forward_solver.name == "instaseis"
                else None
            ),
            "synthetic_kind": kind,
            "source_depth_km": float(req.event.depth_km),
            "windowing_mode": self._windowing_mode(req),
            "synthetic_lag_support": "extended_green_functions",
            "grid": {
                "strike_step_deg": strike_step,
                "dip_step_deg": dip_step,
                "rake_step_deg": rake_step,
            },
            "evaluated_candidates": evaluated_candidate_count,
            "polarity_constraints": polarity_constraints,
            "station_count": len(used_stations),
            "waveform_count": len(used_windows),
            "sample_count": int(best["sample_count"]),
            "best_solution": best,
            "top_solutions": candidates[:top_n],
            "reference_solutions": reference_solutions,
            "used_windows": used_windows,
            "skipped_station_details": station_errors,
            "trace_weighting": {
                "mode": self._trace_weight_mode(req),
                "stations": weighting_details,
            },
            "misfit_objective": {
                "mode": misfit_mode,
                "waveform_weight": waveform_weight,
                "spectral_weight": spectral_weight,
                "spectral_window_count": len(spectral_records),
                "spectral_taper_fraction": (
                    self._spectral_taper_fraction(req)
                    if spectral_weight > 0.0
                    else None
                ),
                "spectral_frequency_weighting": (
                    self._spectral_frequency_weighting(req)
                    if spectral_weight > 0.0
                    else None
                ),
                "metric": (
                    "time-domain variance reduction"
                    if misfit_mode == "waveform"
                    else "normalized weighted objective reduction"
                ),
            },
            "surface_time_alignment": {
                "mode": alignment_mode if alignment_active else "none",
                "requested_mode": requested_alignment_mode,
                "requested_max_shift_s": requested_max_shift_s,
                "effective_max_shift_s": effective_max_shift_s if alignment_active else 0.0,
                "fit_sample_rate_hz": fit_sample_rate_hz,
                "shift_convention": "Positive values delay the synthetic relative to the observed waveform.",
                "reference": (
                    "Station vertical regional/surface envelope aligned to an isotropic trial source; the same fixed shift is used for all regional/surface components."
                    if alignment_mode == "isotropic_envelope"
                    else (
                        "An isotropic vertical-envelope station seed is followed by one shared, candidate-specific waveform residual shift."
                        if alignment_mode == "seeded_station_waveform_xcorr"
                        else "Candidate waveform correlation" if alignment_mode == "waveform_xcorr" else "No surface alignment"
                    )
                ),
                "seed_max_shift_s": seed_max_shift_s if alignment_mode == "seeded_station_waveform_xcorr" else None,
                "residual_max_shift_s": residual_max_shift_s if alignment_mode == "seeded_station_waveform_xcorr" else None,
                "residual_shift_penalty": residual_shift_penalty if alignment_mode == "seeded_station_waveform_xcorr" else None,
                "best_solution_shifts": best_alignment,
            },
            "p_time_alignment": {
                "mode": (
                    p_alignment_mode
                    if p_station_alignment_records or p_fixed_alignment_details
                    else "none"
                ),
                "requested_max_shift_s": (
                    p_max_shift_s
                    if p_station_alignment_records or p_fixed_alignment_details
                    else 0.0
                ),
                "reference": (
                    "One candidate-specific waveform-correlation lag is "
                    "shared by PZ and PR at each station."
                    if p_station_alignment_records
                    else (
                        "Observed manual or STA/LTA P picks are aligned to TauP "
                        "synthetic onsets with one fixed shift shared by PZ and PR."
                        if p_fixed_alignment_details
                        else "No P-wave alignment"
                    )
                ),
                "shift_convention": (
                    "Positive values delay only the synthetic Green's functions "
                    "relative to the observed waveform."
                ),
                "best_solution_shifts": (
                    p_fixed_alignment_details
                    if p_fixed_alignment_details
                    else [
                        item
                        for item in best_alignment
                        if item.get("window") in {"Pz", "Pr"}
                    ]
                ),
            },
        }

    def _constrain_grid_polarities(self, req, candidates):
        path_text = str(req.extra_options.get("polarity_observations_path", "")).strip()
        if not path_text:
            return candidates, None
        if self._bool_opt(req, "grid_search_depth", False):
            raise GridSearchError("Polarity constraints require depth-specific takeoff angles; use a fixed-depth search.")
        from pyfocal.services.polarity import (
            PolarityInversionError, PolarityObservation, constrain_waveform_candidates,
            weight_waveform_polarity_candidates,
        )

        path = Path(path_text).expanduser()
        if not path.is_absolute():
            path = req.event_root / path
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError("Expected a JSON array of polarity observations.")
            observations = [PolarityObservation(**item) for item in payload]
            if req.extra_options.get("polarity_objective_mode", "hard") == "weighted":
                if self._grid_misfit_mode(req) != "waveform":
                    raise ValueError("The weighted polarity objective currently requires waveform grid misfit.")
                retained, details = weight_waveform_polarity_candidates(candidates, observations,
                    polarity_weight=float(req.extra_options.get("polarity_objective_weight", .5)))
            else:
                mismatches = float(req.extra_options.get("polarity_maximum_mismatches", 0))
                if not math.isfinite(mismatches) or not mismatches.is_integer():
                    raise ValueError("Maximum polarity mismatches must be an integer.")
                retained, details = constrain_waveform_candidates(
                    candidates, observations, maximum_mismatches=int(mismatches)
                )
        except (OSError, TypeError, ValueError, PolarityInversionError) as exc:
            raise GridSearchError(f"Invalid polarity constraints: {exc}") from exc
        details["observations_path"] = str(path.resolve())
        return retained, details

    def _minson_design_matrix(
        self,
        greens,
        phase: str,
        observed,
        origin,
        azimuth_deg: float,
        band_hz,
        processing_style: str = "pyfocal",
        *,
        require_coverage: bool = False,
    ):
        """Return six Minson-Dreger MT columns sampled on an observed window."""
        try:
            import numpy as np
        except Exception:
            return None

        component = self._WINDOW_COMPONENTS[phase]
        needed = {
            "Z": ("ZSS", "ZDS", "ZDD", "ZEP"),
            "R": ("RSS", "RDS", "RDD", "REP"),
            "T": ("TSS", "TDS"),
        }[component]
        gf_data: dict[str, object] = {}
        for channel in needed:
            selected = greens.select(channel=channel)
            if not selected:
                return None
            gf = selected[0].copy()
            gf_time = float(gf.stats.starttime - origin) + gf.times()
            obs_time = float(observed.stats.starttime - origin) + observed.times()
            if require_coverage:
                require_green_function_coverage(gf_time, obs_time)
            if processing_style == "slu_cps" and phase.startswith("Regional_"):
                processed = observed.copy()
                processed.data = np.asarray(
                    np.interp(
                        obs_time,
                        gf_time,
                        self._trace_array(gf, np),
                        left=float(gf.data[0]) if require_coverage else 0.0,
                        right=float(gf.data[-1]) if require_coverage else 0.0,
                    ),
                    dtype=np.float64,
                )
                try:
                    self._apply_slu_cps_filter(processed, band_hz)
                except Exception:
                    return None
                gf_data[channel] = self._trace_array(processed, np)
            else:
                try:
                    gf.taper(max_percentage=0.05, type="hann")
                    gf.filter(
                        "bandpass",
                        freqmin=band_hz[0],
                        freqmax=band_hz[1],
                        corners=2,
                        zerophase=True,
                    )
                except Exception:
                    return None
                gf_data[channel] = np.interp(
                    obs_time,
                    gf_time,
                    self._trace_array(gf, np),
                    left=float(gf.data[0]) if require_coverage else 0.0,
                    right=float(gf.data[-1]) if require_coverage else 0.0,
                )

        # Instaseis reciprocal Green's functions use the receiver-to-source
        # convention. SAC ``az`` and gps2dist_azimuth provide source-to-receiver
        # azimuth, so the Minson recombination angle requires this transform.
        gf_azimuth_deg = (180.0 - float(azimuth_deg)) % 360.0
        az = math.radians(gf_azimuth_deg)
        cos_az, sin_az = math.cos(az), math.sin(az)
        cos_2az, sin_2az = math.cos(2.0 * az), math.sin(2.0 * az)
        if component == "Z":
            ss, ds, dd, ep = (gf_data[name] for name in ("ZSS", "ZDS", "ZDD", "ZEP"))
            columns = (
                ss * 0.5 * cos_2az - dd / 6.0 + ep / 3.0,
                -ss * 0.5 * cos_2az - dd / 6.0 + ep / 3.0,
                dd / 3.0 + ep / 3.0,
                ss * sin_2az,
                ds * cos_az,
                ds * sin_az,
            )
        elif component == "R":
            ss, ds, dd, ep = (gf_data[name] for name in ("RSS", "RDS", "RDD", "REP"))
            columns = (
                ss * 0.5 * cos_2az - dd / 6.0 + ep / 3.0,
                -ss * 0.5 * cos_2az - dd / 6.0 + ep / 3.0,
                dd / 3.0 + ep / 3.0,
                ss * sin_2az,
                ds * cos_az,
                ds * sin_az,
            )
        else:
            ss, ds = (gf_data[name] for name in ("TSS", "TDS"))
            columns = (
                ss * 0.5 * sin_2az,
                -ss * 0.5 * sin_2az,
                np.zeros_like(ss),
                -ss * cos_2az,
                ds * sin_az,
                -ds * cos_az,
            )
        return np.column_stack(columns)

    def _surface_alignment_mode(self, req: InversionRequest) -> str:
        raw = str(req.extra_options.get("surface_time_alignment", "isotropic_envelope")).strip().lower()
        if raw in {"isotropic_envelope", "isotropic", "envelope", "isotropic_xcorr"}:
            return "isotropic_envelope"
        if raw in {"seeded_station_waveform_xcorr", "seeded_waveform_xcorr", "seeded_waveform", "profiled_surface"}:
            return "seeded_station_waveform_xcorr"
        if raw in {"waveform_xcorr", "waveform", "xcorr", "cross_correlation"}:
            return "waveform_xcorr"
        return "none"

    def _grid_misfit_mode(self, req: InversionRequest) -> str:
        """Return the requested grid-search objective with stable aliases."""
        raw = str(req.extra_options.get("grid_misfit_mode", "waveform")).strip().lower()
        aliases = {
            "time_domain": "waveform",
            "time": "waveform",
            "td": "waveform",
            "spectrum": "amplitude_spectrum",
            "spectral": "amplitude_spectrum",
            "frequency": "amplitude_spectrum",
            "fd": "amplitude_spectrum",
            "spectral_waveform": "hybrid",
            "waveform_spectrum": "hybrid",
            "tdfd": "hybrid",
        }
        mode = aliases.get(raw, raw)
        return mode if mode in {"waveform", "amplitude_spectrum", "hybrid"} else "waveform"

    def _grid_objective_weights(
        self,
        req: InversionRequest,
        mode: str,
    ) -> tuple[float, float]:
        """Return normalized waveform and amplitude-spectrum objective weights."""
        if mode == "waveform":
            return 1.0, 0.0
        if mode == "amplitude_spectrum":
            return 0.0, 1.0
        spectral = min(
            1.0,
            max(0.0, self._float_opt(req, "spectral_weight", 0.5)),
        )
        return 1.0 - spectral, spectral

    def _spectral_taper_fraction(self, req: InversionRequest) -> float:
        return min(
            0.5,
            max(0.0, self._float_opt(req, "spectral_taper_fraction", 0.05)),
        )

    def _spectral_frequency_weighting(self, req: InversionRequest) -> str:
        raw = str(req.extra_options.get("spectral_frequency_weighting", "log")).strip().lower()
        return "linear" if raw in {"linear", "uniform"} else "log"

    def _p_alignment_mode(self, req: InversionRequest) -> str:
        default = (
            "shared_waveform_xcorr"
            if self._windowing_mode(req) == "regional_full_waveform"
            and self._bool_opt(req, "regional_include_p", False)
            else "none"
        )
        raw = str(req.extra_options.get("p_time_alignment", default)).strip().lower()
        if raw in {
            "shared_waveform_xcorr",
            "shared",
            "waveform_xcorr",
            "station_shared",
        }:
            return "shared_waveform_xcorr"
        if raw in {
            "phase_pick_anchored",
            "pick_anchored",
            "phase_pick",
            "p_pick",
        }:
            return "phase_pick_anchored"
        return "none"

    def _apply_phase_pick_anchors(
        self,
        station: str,
        records: list[dict[str, Any]],
        station_meta: dict[str, Any],
        max_shift_s: float,
        np,
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[str],
    ]:
        """Apply one observed-minus-TauP correction to synthetic P records."""
        anchored: list[dict[str, Any]] = []
        details: list[dict[str, Any]] = []
        errors: list[str] = []
        for record in records:
            phase = str(record.get("phase", ""))
            if phase not in {"Pz", "Pr"}:
                anchored.append(record)
                continue
            phase_meta = station_meta.get(phase, {})
            if not isinstance(phase_meta, dict):
                phase_meta = {}
            try:
                shift_s = float(phase_meta["anchor_shift_s"])
            except (KeyError, TypeError, ValueError):
                errors.append(
                    f"{station} {phase}: preferred observed P pick or TauP "
                    "synthetic onset is unavailable"
                )
                continue
            if not math.isfinite(shift_s):
                errors.append(f"{station} {phase}: P-pick correction is non-finite")
                continue
            if abs(shift_s) > max_shift_s:
                errors.append(
                    f"{station} {phase}: P-pick correction {shift_s:+.2f} s "
                    f"exceeds the +/-{max_shift_s:.2f} s limit"
                )
                continue

            delta_s = float(record["delta_s"])
            shifted_record = dict(record)
            if "margin_samples" in record:
                shifted_record["design"] = sample_lagged_window(
                    record["design"], len(record["observed"]), record["margin_samples"], shift_s / delta_s,
                )
                shifted_record["margin_samples"] = 0
            else:
                shifted_record["design"] = self._shift_fixed_support_seconds(
                    record["design"], shift_s, delta_s, np,
                )
            anchored.append(shifted_record)
            details.append(
                {
                    "station": station,
                    "window": phase,
                    "shift_s": shift_s,
                    "applied_shift_s": shift_s,
                    "pick_source": phase_meta.get(
                        "observed_pick_source",
                        "unknown",
                    ),
                    "observed_pick_time_s": phase_meta.get(
                        "observed_pick_time_s"
                    ),
                    "synthetic_pick_time_s": phase_meta.get(
                        "synthetic_pick_time_s"
                    ),
                    "reference_depth_km": phase_meta.get(
                        "anchor_reference_depth_km"
                    ),
                    "alignment_source": (
                        "preferred observed P pick minus TauP synthetic onset"
                    ),
                }
            )
        return anchored, details, errors

    def _windowing_mode(self, req: InversionRequest) -> str:
        raw = str(req.extra_options.get("windowing_mode", "phase_windows")).strip().lower()
        if raw in {
            "regional_full_waveform",
            "regional",
            "mwr",
            "mwr_style",
            "full_waveform",
        }:
            return "regional_full_waveform"
        return "phase_windows"

    def _regional_processing_style(self, req: InversionRequest) -> str:
        raw = str(
            req.extra_options.get("regional_processing_style", "pyfocal")
        ).strip().lower()
        if raw in {"slu_cps", "slu", "cps", "wvfgrd96"}:
            return "slu_cps"
        return "pyfocal"

    def _apply_slu_cps_filter(self, tr, band_hz: tuple[float, float]) -> None:
        """Apply the cut-window processing used by SLU's CPS DOSTA script."""
        if tr.stats.npts <= 1:
            return
        tr.detrend("linear")
        tr.taper(max_percentage=0.10, type="hann")
        tr.filter("highpass", freq=band_hz[0], corners=3, zerophase=False)
        tr.filter("lowpass", freq=band_hz[1], corners=3, zerophase=False)

    def _alignment_windows_for_request(self, req: InversionRequest) -> tuple[str, ...]:
        if self._windowing_mode(req) == "regional_full_waveform":
            return ("Regional_z", "Regional_r", "Regional_t")
        return ("Rayleigh_z", "Love_t")

    def _alignment_reference_record(
        self,
        records: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        for phase in ("Regional_z", "Rayleigh_z"):
            match = next(
                (record for record in records if record["phase"] == phase),
                None,
            )
            if match is not None:
                return match
        return None

    def _inversion_distance_limits(self, req: InversionRequest) -> tuple[float, float]:
        minimum = min(
            180.0,
            max(0.0, self._float_opt(req, "minimum_inversion_distance_deg", 0.0)),
        )
        maximum = min(
            180.0,
            max(minimum, self._float_opt(req, "maximum_inversion_distance_deg", 180.0)),
        )
        return minimum, maximum

    def _trace_weight_mode(self, req: InversionRequest) -> str:
        default = (
            "station_balanced"
            if self._windowing_mode(req) == "regional_full_waveform"
            else "none"
        )
        raw = str(req.extra_options.get("trace_weight_mode", default)).strip().lower()
        aliases = {
            "station": "station_balanced",
            "station_normalized": "station_balanced",
            "trace": "component_balanced",
            "trace_balanced": "component_balanced",
            "component": "component_balanced",
            "inverse_noise": "noise",
            "noise_rms": "noise",
            "distance": "distance",
            "slu": "distance",
            "slu_distance": "distance",
            "cps_distance": "distance",
            "off": "none",
        }
        mode = aliases.get(raw, raw)
        return (
            mode
            if mode in {"none", "station_balanced", "component_balanced", "noise", "distance"}
            else default
        )

    def _apply_trace_weights(
        self,
        station: str,
        records: list[dict[str, Any]],
        metadata: dict[str, Any],
        req: InversionRequest,
        np,
    ) -> dict[str, Any]:
        """Scale data and Green's functions with one reproducible objective."""
        mode = self._trace_weight_mode(req)
        energies = np.asarray(
            [float(np.dot(record["observed"], record["observed"])) for record in records],
            dtype=float,
        )
        positive_total = float(np.sum(energies[np.isfinite(energies) & (energies > 0.0)]))
        station_factor = 1.0 / math.sqrt(positive_total) if positive_total > 0.0 else 1.0
        factors = np.ones(len(records), dtype=float)
        if mode == "station_balanced":
            factors[:] = station_factor
        elif mode == "component_balanced":
            factors = np.asarray(
                [1.0 / math.sqrt(value) if value > 0.0 and math.isfinite(value) else 1.0 for value in energies],
                dtype=float,
            )
        elif mode == "noise":
            for index, record in enumerate(records):
                window_meta = metadata.get(record["phase"], {})
                noise_rms = window_meta.get("noise_rms") if isinstance(window_meta, dict) else None
                try:
                    noise_rms = float(noise_rms)
                except (TypeError, ValueError):
                    noise_rms = float("nan")
                factors[index] = (
                    1.0 / noise_rms
                    if math.isfinite(noise_rms) and noise_rms > 0.0
                    else station_factor
                )
            finite_positive = factors[np.isfinite(factors) & (factors > 0.0)]
            if len(finite_positive):
                factors /= float(np.median(finite_positive))
        elif mode == "distance":
            reference_km = self._positive_float_opt(
                req, "trace_distance_reference_km", 100.0
            )
            try:
                distance_km = float(metadata.get("distance_km"))
            except (TypeError, ValueError):
                distance_km = float("nan")
            if math.isfinite(distance_km) and distance_km > 0.0:
                distance_factor = (
                    distance_km / reference_km
                    if distance_km < reference_km
                    else reference_km / distance_km
                )
                factors[:] = distance_factor

        windows: list[dict[str, Any]] = []
        for record, factor, raw_energy in zip(records, factors, energies):
            record["design"] = record["design"] * factor
            record["observed"] = record["observed"] * factor
            record["weight"] = float(factor)
            windows.append(
                {
                    "window": record["phase"],
                    "weight": float(factor),
                    "raw_data_energy": float(raw_energy),
                    "weighted_data_energy": float(raw_energy * factor * factor),
                }
            )
        return {"station": station, "mode": mode, "windows": windows}

    def _isotropic_coefficients(self, np):
        """Return a unit isotropic MT in the Minson/Instaseis component order."""
        return np.asarray((1.0, 1.0, 1.0, 0.0, 0.0, 0.0), dtype=float)

    def _select_envelope_shift(
        self, synthetic, observed, delta_s: float, max_shift_s: float, hilbert, np,
        *, margin_samples: int | None = None,
    ):
        """Align a synthetic/observed envelope without using source polarity.

        The result is a signed, non-wrapping lag.  Correlation is calculated
        after removing each overlap's mean envelope, preventing the positive
        envelope baseline from favoring an arbitrary edge lag.
        """
        if delta_s <= 0.0 or len(synthetic) < 4 or len(observed) < 4:
            return 0.0, None
        if margin_samples is not None:
            record = {
                "design": synthetic[:, None], "observed": observed,
                "delta_s": delta_s, "margin_samples": margin_samples,
            }
            return self._select_station_envelope_shift(np.ones(1), [record], max_shift_s, hilbert, np)
        return self._select_envelope_shift_from_envelopes(
            np.abs(hilbert(synthetic)), np.abs(hilbert(observed)), delta_s, max_shift_s, np,
        )

    def _select_envelope_shift_from_envelopes(
        self, synthetic_envelope, observed_envelope, delta_s: float, max_shift_s: float, np,
    ):
        """Align precomputed non-negative envelope proxies on fixed support."""
        sample_count = min(len(synthetic_envelope), len(observed_envelope))
        synthetic = synthetic_envelope[:sample_count]
        observed = observed_envelope[:sample_count]
        if delta_s <= 0.0 or sample_count < 4:
            return 0.0, None
        max_lag = min(int(round(max_shift_s / delta_s)), sample_count - 4)
        best_lag = 0
        best_correlation = -np.inf
        for lag in range(-max_lag, max_lag + 1):
            syn_env = self._shift_fixed_support(synthetic, lag, np)
            obs_env = observed
            syn_env = syn_env - float(np.mean(syn_env))
            obs_env = obs_env - float(np.mean(obs_env))
            denominator = float(np.linalg.norm(syn_env) * np.linalg.norm(obs_env))
            if denominator <= 0.0 or not math.isfinite(denominator):
                continue
            correlation = float(np.dot(syn_env, obs_env) / denominator)
            if math.isfinite(correlation) and correlation > best_correlation:
                best_lag = lag
                best_correlation = correlation
        return best_lag * delta_s, (best_correlation if math.isfinite(best_correlation) else None)

    def _grid_fit_sample_rate_hz(self, req: InversionRequest) -> float:
        """Return a safe common rate for the filtered grid-search waveforms."""
        requested = self._positive_float_opt(req, "grid_fit_sample_rate_hz", 1.0)
        phases = (
            ("Regional_z", "Pz")
            if self._windowing_mode(req) == "regional_full_waveform"
            and self._bool_opt(req, "regional_include_p", False)
            and self._bool_opt(req, "use_p", True)
            else ("Regional_z",)
            if self._windowing_mode(req) == "regional_full_waveform"
            else ("Pz", "Sz", "Rayleigh_z", "Love_t")
        )
        shortest_period = min(
            1.0 / self._band_for_window(req, phase)[1]
            for phase in phases
        )
        # Keep at least four samples per shortest retained period. The default
        # is 1 Hz, which provides ten samples per 10 s body-wave period.
        return max(requested, 4.0 / shortest_period)

    def _resample_grid_fit_data(self, design, observed, delta_s: float, target_rate_hz: float, np):
        """Resample already band-limited data to the common grid-search rate."""
        if delta_s <= 0.0 or len(observed) < 2:
            return design, observed, delta_s
        source_rate_hz = 1.0 / delta_s
        if math.isclose(source_rate_hz, target_rate_hz, rel_tol=1.0e-9):
            return design, observed, delta_s
        target_delta_s = 1.0 / target_rate_hz
        duration_s = (len(observed) - 1) * delta_s
        target_count = int(math.floor(duration_s / target_delta_s + 1.0e-9)) + 1
        target_time = np.arange(target_count, dtype=float) * target_delta_s
        source_time = np.arange(len(observed), dtype=float) * delta_s
        data = np.interp(target_time, source_time, observed)
        columns = [np.interp(target_time, source_time, design[:, column]) for column in range(design.shape[1])]
        return np.column_stack(columns), data, target_delta_s

    def _prepare_alignment_terms(
        self,
        design,
        observed,
        delta_s: float,
        max_shift_s: float,
        np,
        *,
        lag_offset_samples: int = 0,
        margin_samples: int | None = None,
    ):
        """Precompute fixed-support normal-equation terms for every allowed lag."""
        if delta_s <= 0.0 or len(observed) < 4:
            return None
        if margin_samples is None:
            npts = min(len(observed), len(design))
            design = np.asarray(design[:npts], dtype=float)
            available_lag = npts - 4
        else:
            npts = len(observed)
            design = np.asarray(design, dtype=float)
            available_lag = margin_samples
        observed = np.asarray(observed[:npts], dtype=float)
        max_shift_samples = min(int(round(max_shift_s / delta_s)), available_lag)
        lags = np.arange(-max_shift_samples, max_shift_samples + 1, dtype=int)
        total_lags = lags + int(lag_offset_samples)
        valid_lags = np.abs(total_lags) <= available_lag
        lags = lags[valid_lags]
        total_lags = total_lags[valid_lags]
        if len(lags) == 0:
            return None
        normals = np.empty((len(lags), 6, 6), dtype=float)
        projections = np.empty((len(lags), 6), dtype=float)
        energy = float(np.dot(observed, observed))
        energies = np.full(len(lags), energy, dtype=float)
        counts = np.full(len(lags), npts, dtype=int)
        support_start = np.empty(len(lags), dtype=int)
        support_stop = np.empty(len(lags), dtype=int)
        for index, total_lag in enumerate(total_lags):
            if margin_samples is None:
                shifted_design = self._shift_fixed_support(design, int(total_lag), np)
                support_start[index] = max(0, -int(total_lag))
                support_stop[index] = min(npts, npts - int(total_lag))
            else:
                start = margin_samples - int(total_lag)
                support_start[index] = start
                support_stop[index] = start + npts
                shifted_design = design[start:start + npts]
            normals[index] = shifted_design.T @ shifted_design
            projections[index] = shifted_design.T @ observed
        return {
            "lag_samples": lags,
            "total_lag_samples": total_lags,
            "normal_matrices": normals,
            "data_projections": projections,
            "data_energies": energies,
            "sample_counts": counts,
            "design": design,
            "synthetic_support_start": support_start,
            "synthetic_support_stop": support_stop,
        }

    def _select_alignment_terms(self, coefficients, terms: dict[str, Any], np):
        """Choose the exact normalized-correlation peak on fixed support."""
        projections = terms["data_projections"]
        energies = terms["data_energies"]
        raw = coefficients @ projections.T
        synthetic = coefficients @ terms["design"].T
        prefix_energy = np.concatenate(
            (
                np.zeros((len(coefficients), 1), dtype=float),
                np.cumsum(synthetic * synthetic, axis=1),
            ),
            axis=1,
        )
        starts = terms["synthetic_support_start"]
        stops = terms["synthetic_support_stop"]
        synthetic_energy = prefix_energy[:, stops] - prefix_energy[:, starts]
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = raw / np.sqrt(synthetic_energy * energies[None, :])
        correlation[~np.isfinite(correlation)] = -np.inf
        selected = np.argmax(correlation, axis=1)
        best_corr = correlation[np.arange(len(coefficients)), selected]
        undefined = ~np.isfinite(best_corr)
        selected[undefined] = int(np.argmin(np.abs(terms["lag_samples"])))
        return selected, best_corr

    def _score_surface_aligned_grid(
        self,
        coefficients,
        base_normal,
        base_projection,
        base_energy: float,
        base_count: int,
        alignment_records: list[dict[str, Any]],
        np,
        *,
        shared_station_records: list[dict[str, Any]] | None = None,
        shared_residual_penalty: float = 0.0,
        progress: GridProgressCallback | None = None,
    ):
        """Evaluate independent and station-shared candidate waveform shifts."""
        normal, projection, energy, counts = self._surface_aligned_quadratic_terms(
            coefficients,
            base_normal,
            base_projection,
            base_energy,
            base_count,
            alignment_records,
            np,
            shared_station_records=shared_station_records,
            shared_residual_penalty=shared_residual_penalty,
            progress=progress,
        )
        candidate_count = len(coefficients)
        numerator = np.einsum("ci,ci->c", coefficients, projection, optimize=True)
        denominator = np.einsum("ci,cij,cj->c", coefficients, normal, coefficients, optimize=True)
        scalar_moment = np.full(candidate_count, float("nan"), dtype=float)
        valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0.0)
        scalar_moment[valid] = numerator[valid] / denominator[valid]
        sse = np.full(candidate_count, float("nan"), dtype=float)
        sse[valid] = np.maximum(0.0, energy[valid] - numerator[valid] * scalar_moment[valid])
        return scalar_moment, sse, energy, counts

    def _surface_aligned_quadratic_terms(
        self,
        coefficients,
        base_normal,
        base_projection,
        base_energy: float,
        base_count: int,
        alignment_records: list[dict[str, Any]],
        np,
        *,
        shared_station_records: list[dict[str, Any]] | None = None,
        shared_residual_penalty: float = 0.0,
        progress: GridProgressCallback | None = None,
    ):
        """Return the waveform normal equations after candidate-specific shifts."""
        candidate_count = len(coefficients)
        normal = np.broadcast_to(base_normal, (candidate_count, 6, 6)).copy()
        projection = np.broadcast_to(base_projection, (candidate_count, 6)).copy()
        energy = np.full(candidate_count, base_energy, dtype=float)
        counts = np.full(candidate_count, base_count, dtype=int)

        for record in _track_grid_progress(alignment_records, "Searching window shifts", progress):
            terms = record["terms"]
            selected, _correlation = self._select_alignment_terms(coefficients, terms, np)
            normal += terms["normal_matrices"][selected]
            projection += terms["data_projections"][selected]
            energy += terms["data_energies"][selected]
            counts += terms["sample_counts"][selected]

        for station_record in _track_grid_progress(
            shared_station_records or [], "Searching station shifts", progress
        ):
            penalty = float(
                station_record.get(
                    "residual_penalty",
                    shared_residual_penalty,
                )
            )
            selected, lags, _scores = self._station_alignment_selection(
                coefficients,
                station_record,
                penalty,
                np,
            )
            if len(lags) == 0:
                continue
            for record in station_record["records"]:
                terms = record["terms"]
                indices = np.searchsorted(
                    terms["lag_samples"],
                    lags[selected],
                )
                normal += terms["normal_matrices"][indices]
                projection += terms["data_projections"][indices]
                energy += terms["data_energies"][indices]
                counts += terms["sample_counts"][indices]
        return normal, projection, energy, counts

    def _prepare_amplitude_spectrum_record(
        self,
        design,
        observed,
        delta_s: float,
        band_hz: tuple[float, float],
        taper_fraction: float,
        frequency_weighting: str,
        np,
    ) -> dict[str, Any] | None:
        """Build a weighted amplitude-spectrum record from one time window.

        The trace has already received the requested physical processing and
        trace weight.  This extra mean removal and taper only affect the copy
        used by the spectral objective, so no data used for plotting or a
        waveform objective are modified.
        """
        npts = min(len(observed), len(design))
        if delta_s <= 0.0 or npts < 8:
            return None
        low, high = band_hz
        if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low < high):
            return None
        data = np.asarray(observed[:npts], dtype=float)
        basis = np.asarray(design[:npts], dtype=float)
        if not np.isfinite(data).all() or not np.isfinite(basis).all():
            return None
        data = data - float(np.mean(data))
        basis = basis - np.mean(basis, axis=0, keepdims=True)
        fraction = min(0.5, max(0.0, float(taper_fraction)))
        edge = int(round(fraction * npts))
        taper = np.ones(npts, dtype=float)
        if edge > 0:
            edge = min(edge, npts // 2)
            phase = np.linspace(0.0, math.pi, edge, endpoint=False)
            values = 0.5 * (1.0 - np.cos(phase))
            taper[:edge] = values
            taper[-edge:] = values[::-1]
        data_fft = np.fft.rfft(data * taper)
        basis_fft = np.fft.rfft(basis * taper[:, None], axis=0)
        frequencies = np.fft.rfftfreq(npts, d=delta_s)
        mask = (
            (frequencies >= low)
            & (frequencies <= high)
            & (frequencies > 0.0)
        )
        if int(np.sum(mask)) < 2:
            return None
        if frequency_weighting == "log":
            frequency_weights = 1.0 / frequencies[mask]
            frequency_weights /= float(np.mean(frequency_weights))
        else:
            frequency_weights = np.ones(int(np.sum(mask)), dtype=float)
        root_weight = np.sqrt(frequency_weights)
        observed_amplitude = np.abs(data_fft[mask]) * root_weight
        design_spectrum = basis_fft[mask, :] * root_weight[:, None]
        energy = float(np.dot(observed_amplitude, observed_amplitude))
        if not math.isfinite(energy) or energy <= 0.0:
            return None
        return {
            "design_spectrum": design_spectrum,
            "observed_amplitude": observed_amplitude,
            "data_energy": energy,
            "sample_count": int(len(observed_amplitude)),
        }

    def _spectral_amplitude_terms(
        self, coefficients, records, np, *, progress: GridProgressCallback | None = None
    ):
        """Profile amplitude-spectrum normal terms for each DC candidate."""
        candidate_count = len(coefficients)
        numerator = np.zeros(candidate_count, dtype=float)
        denominator = np.zeros(candidate_count, dtype=float)
        energy = 0.0
        sample_count = 0
        # Small batches avoid forming an unnecessarily large
        # frequency-by-candidate array for a fine SDR grid.
        chunk_size = 256
        for record in _track_grid_progress(records, "Comparing amplitude spectra", progress):
            design = record["design_spectrum"]
            observed = record["observed_amplitude"]
            energy += float(record["data_energy"])
            sample_count += int(record["sample_count"])
            for start in range(0, candidate_count, chunk_size):
                stop = min(candidate_count, start + chunk_size)
                synthetic = np.abs(design @ coefficients[start:stop].T)
                numerator[start:stop] += observed @ synthetic
                denominator[start:stop] += np.einsum(
                    "fc,fc->c", synthetic, synthetic, optimize=True
                )
        return numerator, denominator, energy, sample_count

    def _station_alignment_selection(self, coefficients, station_record: dict[str, Any], residual_penalty: float, np):
        """Select one residual lag shared by all surface phases at a station."""
        records = station_record["records"]
        common_lags = records[0]["terms"]["lag_samples"]
        for record in records[1:]:
            common_lags = np.intersect1d(common_lags, record["terms"]["lag_samples"])
        if len(common_lags) == 0:
            return np.zeros(len(coefficients), dtype=int), common_lags, np.full(len(coefficients), -np.inf)

        score_sum = np.zeros((len(coefficients), len(common_lags)), dtype=float)
        score_count = np.zeros((len(coefficients), len(common_lags)), dtype=float)
        for record in records:
            terms = record["terms"]
            indices = np.searchsorted(terms["lag_samples"], common_lags)
            projections = terms["data_projections"][indices]
            normals = terms["normal_matrices"][indices]
            energies = terms["data_energies"][indices]
            numerator = coefficients @ projections.T
            synthetic_energy = np.einsum("ci,lij,cj->cl", coefficients, normals, coefficients, optimize=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                correlation = numerator / np.sqrt(synthetic_energy * energies[None, :])
            valid = np.isfinite(correlation)
            score_sum[valid] += correlation[valid]
            score_count[valid] += 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            score = score_sum / score_count
        residual_seconds = common_lags.astype(float) * float(records[0]["delta_s"])
        scale = max(float(np.max(np.abs(residual_seconds))), 1.0)
        score -= residual_penalty * (residual_seconds[None, :] / scale) ** 2
        score[score_count <= 0.0] = -np.inf
        selected = np.argmax(score, axis=1)
        return selected, common_lags, score[np.arange(len(coefficients)), selected]

    def _seeded_station_alignment_details(self, coefficients, station_records, residual_penalty: float, np):
        """Expand the best station residual lag into phase-specific total shifts."""
        details: list[dict[str, Any]] = []
        for station_record in station_records:
            penalty = float(
                station_record.get("residual_penalty", residual_penalty)
            )
            selected, lags, scores = self._station_alignment_selection(
                coefficients[None, :], station_record, penalty, np
            )
            if len(lags) == 0:
                continue
            residual_lag = int(lags[int(selected[0])])
            for record in station_record["records"]:
                residual_shift_s = residual_lag * float(record["delta_s"])
                details.append(
                    {
                        "station": record["station"],
                        "window": record["window"],
                        "shift_s": float(
                            record.get("seed_shift_s", 0.0) + residual_shift_s
                        ),
                        "seed_shift_s": float(record.get("seed_shift_s", 0.0)),
                        "residual_shift_s": float(residual_shift_s),
                        "seed_correlation": record.get("seed_correlation"),
                        "station_residual_score": float(scores[0]) if math.isfinite(float(scores[0])) else None,
                        "alignment_source": record.get(
                            "alignment_source",
                            "shared station waveform correlation",
                        ),
                    }
                )
        return details

    def _alignment_details_for_coefficients(self, coefficients, alignment_records: list[dict[str, Any]], np):
        details: list[dict[str, Any]] = []
        for record in alignment_records:
            selected, correlations = self._select_alignment_terms(coefficients[None, :], record["terms"], np)
            lag_index = int(selected[0])
            details.append(
                {
                    "station": record["station"],
                    "window": record["window"],
                    "shift_s": float(record["terms"]["lag_samples"][lag_index] * record["delta_s"]),
                    "correlation": float(correlations[0]) if math.isfinite(float(correlations[0])) else None,
                }
            )
        return details

    def _band_for_window(self, req: InversionRequest, phase: str) -> tuple[float, float]:
        if phase.startswith("P"):
            return self._period_range_to_band(req.extra_options.get("p_period_range_s", "10-30"), (10.0, 30.0))
        if phase.startswith("S"):
            return self._period_range_to_band(req.extra_options.get("s_period_range_s", "10-30"), (10.0, 30.0))
        if phase.startswith("Rayleigh"):
            return self._period_range_to_band(req.extra_options.get("rayleigh_period_range_s", "20-60"), (20.0, 60.0))
        if phase.startswith("Regional"):
            return self._period_range_to_band(
                req.extra_options.get("regional_period_range_s", "14.3-33.3"),
                (14.2857142857, 33.3333333333),
            )
        return self._period_range_to_band(req.extra_options.get("love_period_range_s", "20-60"), (20.0, 60.0))

    def _trace_array(self, tr, np):
        data = tr.data
        if np.ma.isMaskedArray(data):
            data = data.filled(float("nan"))
        return np.asarray(data, dtype=float)

    def _double_couple_coefficients(self, strike_deg: float, dip_deg: float, rake_deg: float):
        """Return [Mtt, Mpp, Mrr, Mtp, Mrt, Mrp] for unit scalar moment.

        These are the same strike/dip/rake equations used by Instaseis.  The
        spherical component ordering matches the Minson-Dreger recombination.
        """
        try:
            import numpy as np
        except Exception as exc:  # pragma: no cover - caught before grid search
            raise GridSearchError(f"NumPy is required ({exc}).") from exc

        strike = np.deg2rad(strike_deg)
        dip = np.deg2rad(dip_deg)
        rake = np.deg2rad(rake_deg)
        mtt = -np.sin(dip) * np.cos(rake) * np.sin(2.0 * strike) - np.sin(2.0 * dip) * np.sin(strike) ** 2 * np.sin(rake)
        mpp = np.sin(dip) * np.cos(rake) * np.sin(2.0 * strike) - np.sin(2.0 * dip) * np.cos(strike) ** 2 * np.sin(rake)
        mrr = np.sin(2.0 * dip) * np.sin(rake)
        mrp = -np.cos(strike) * np.sin(rake) * np.cos(2.0 * dip) + np.cos(dip) * np.cos(rake) * np.sin(strike)
        mrt = -np.sin(rake) * np.sin(strike) * np.cos(2.0 * dip) - np.cos(dip) * np.cos(rake) * np.cos(strike)
        mtp = -np.sin(dip) * np.cos(rake) * np.cos(2.0 * strike) - np.sin(2.0 * dip) * np.sin(2.0 * strike) * np.sin(rake) / 2.0
        return np.asarray((mtt, mpp, mrr, mtp, mrt, mrp), dtype=float)

    def _solution_payload(
        self,
        strike: float,
        dip: float,
        rake: float,
        scalar_moment: float,
        sse: float,
        data_energy: float,
        sample_count: int,
        *,
        coefficient=None,
    ) -> dict[str, float]:
        coeff = self._double_couple_coefficients(strike, dip, rake) if coefficient is None else coefficient
        mw = (2.0 / 3.0) * (math.log10(scalar_moment) - 9.1) if scalar_moment > 0.0 else float("nan")
        return {
            "strike_deg": float(strike),
            "dip_deg": float(dip),
            "rake_deg": float(rake),
            "scalar_moment_nm": scalar_moment,
            "moment_magnitude": mw,
            "variance_reduction": 1.0 - sse / data_energy,
            "normalized_rms": math.sqrt(sse / sample_count),
            "sum_squared_residual": sse,
            "data_energy": float(data_energy),
            "sample_count": int(sample_count),
            "m_tt": float(coeff[0] * scalar_moment),
            "m_pp": float(coeff[1] * scalar_moment),
            "m_rr": float(coeff[2] * scalar_moment),
            "m_tp": float(coeff[3] * scalar_moment),
            "m_rt": float(coeff[4] * scalar_moment),
            "m_rp": float(coeff[5] * scalar_moment),
        }

    def _grid_reference_points(
        self, req: InversionRequest
    ) -> list[tuple[float, float, float]]:
        raw = str(req.extra_options.get("grid_reference_sdr", "")).strip()
        points: list[tuple[float, float, float]] = []
        for item in raw.split(";"):
            if not item.strip():
                continue
            try:
                strike, dip, rake = (
                    float(value.strip()) for value in item.split(",")
                )
            except (TypeError, ValueError):
                continue
            if not 0.0 <= dip <= 90.0:
                continue
            point = (
                strike % 360.0,
                dip,
                self._wrap_rake(rake),
            )
            if point not in points:
                points.append(point)
        return points

    def _grid_values(self, start: float, stop: float, step: float, *, endpoint: bool) -> list[float]:
        values: list[float] = []
        current = start
        limit = stop + 1.0e-8 if endpoint else stop - 1.0e-8
        while current <= limit:
            values.append(round(current, 8))
            current += step
        if endpoint and values[-1] < stop - 1.0e-8:
            values.append(stop)
        return values

    def _wrap_rake(self, rake: float) -> float:
        wrapped = (rake + 180.0) % 360.0 - 180.0
        return 180.0 if math.isclose(wrapped, -180.0) and rake > 0.0 else wrapped

    def _selected_stations(self, req: InversionRequest) -> set[str]:
        raw = req.extra_options.get("selected_stations", "").strip()
        return {item.strip() for item in raw.split(",") if item.strip()} if raw else set()

    def _selected_windows(
        self,
        req: InversionRequest,
    ) -> set[tuple[str, str]]:
        raw = str(req.extra_options.get("selected_windows", "")).strip()
        selected: set[tuple[str, str]] = set()
        for item in raw.split(","):
            station, separator, window = item.strip().rpartition(":")
            if separator and station and window in self._WINDOW_COMPONENTS:
                selected.add((station, window))
        return selected

    def _bool_opt(self, req: InversionRequest, key: str, default: bool) -> bool:
        raw = req.extra_options.get(key)
        return default if raw is None else str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

    def _float_opt(self, req: InversionRequest, key: str, default: float) -> float:
        try:
            return float(req.extra_options.get(key, default))
        except (TypeError, ValueError):
            return default

    def _positive_float_opt(self, req: InversionRequest, key: str, default: float) -> float:
        value = self._float_opt(req, key, default)
        return value if value > 0.0 else default

    def _bounded_step(self, req: InversionRequest, key: str, default: float, minimum: float, maximum: float) -> float:
        return min(maximum, max(minimum, self._positive_float_opt(req, key, default)))

    def _event_origin_utc(self, req: InversionRequest):
        from obspy import UTCDateTime

        dt = req.event.origin_time
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return UTCDateTime(dt)

    def _event_depth_km(self, tr, req: InversionRequest) -> float:
        value = self._sac_value(tr, "evdp")
        return value if value is not None and value >= 0.0 else float(req.event.depth_km)

    def _station_distance(self, tr, req: InversionRequest, gps2dist_azimuth):
        gcarc = self._sac_value(tr, "gcarc")
        if gcarc is not None and 0.0 <= gcarc <= 180.0:
            return gcarc * 111.19, gcarc
        distance = self._sac_value(tr, "dist")
        if distance is not None and distance >= 0.0:
            return distance, distance / 111.19
        sac = getattr(tr.stats, "sac", None)
        if sac is not None:
            values = [self._sac_value(tr, key) for key in ("evla", "evlo", "stla", "stlo")]
            if all(value is not None for value in values):
                try:
                    dist_m, _az, _baz = gps2dist_azimuth(*values)
                    dist_km = dist_m / 1000.0
                    return dist_km, dist_km / 111.19
                except Exception:
                    pass
        try:
            dist_m, _az, _baz = gps2dist_azimuth(
                float(req.event.latitude),
                float(req.event.longitude),
                float(getattr(tr.stats, "latitude")),
                float(getattr(tr.stats, "longitude")),
            )
            dist_km = dist_m / 1000.0
            return dist_km, dist_km / 111.19
        except Exception:
            return None, None

    def _station_azimuth(self, tr, req: InversionRequest, gps2dist_azimuth) -> float | None:
        azimuth = self._sac_value(tr, "az")
        if azimuth is not None and 0.0 <= azimuth <= 360.0:
            return azimuth
        sac = getattr(tr.stats, "sac", None)
        if sac is not None:
            stla, stlo = self._sac_value(tr, "stla"), self._sac_value(tr, "stlo")
            if stla is not None and stlo is not None:
                try:
                    _dist, azimuth, _baz = gps2dist_azimuth(req.event.latitude, req.event.longitude, stla, stlo)
                    return float(azimuth)
                except Exception:
                    pass
        return None

    def _station_coordinates(self, tr) -> tuple[float | None, float | None]:
        latitude = self._sac_value(tr, "stla")
        longitude = self._sac_value(tr, "stlo")
        if latitude is not None and longitude is not None:
            return latitude, longitude
        try:
            latitude = float(getattr(tr.stats, "latitude"))
            longitude = float(getattr(tr.stats, "longitude"))
        except (AttributeError, TypeError, ValueError):
            return None, None
        if not math.isfinite(latitude) or not math.isfinite(longitude):
            return None, None
        return latitude, longitude

    def _sac_value(self, tr, key: str) -> float | None:
        sac = getattr(tr.stats, "sac", None)
        value = getattr(sac, key, None) if sac is not None else None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and value > -12344.5 else None

    def _first_arrival(self, taup_model, depth_km: float, dist_deg: float, phase_list: list[str]) -> float | None:
        try:
            arrivals = taup_model.get_travel_times(
                source_depth_in_km=float(depth_km),
                distance_in_degree=float(dist_deg),
                phase_list=phase_list,
            )
            return float(arrivals[0].time) if arrivals else None
        except Exception:
            return None

    def _period_range_to_band(self, text: str, default_period_s: tuple[float, float]) -> tuple[float, float]:
        cleaned = str(text).strip().replace(" ", "")
        min_period, max_period = default_period_s
        if "-" in cleaned:
            try:
                min_period, max_period = (float(item) for item in cleaned.split("-", 1))
            except (TypeError, ValueError):
                min_period, max_period = default_period_s
        if min_period <= 0.0 or max_period <= 0.0:
            min_period, max_period = default_period_s
        if min_period > max_period:
            min_period, max_period = max_period, min_period
        return 1.0 / max_period, 1.0 / min_period

    def _station_key(self, tr) -> str:
        loc = tr.stats.location if tr.stats.location else "--"
        return f"{tr.stats.network}.{tr.stats.station}.{loc}"

    def _station_components(self, traces) -> dict[str, object]:
        comps: dict[str, object] = {}
        horizontal: dict[str, object] = {}
        for tr in traces:
            channel = str(tr.stats.channel)
            if not channel:
                continue
            component = channel[-1]
            if component in {"N", "E"}:
                previous = horizontal.get(component)
                if previous is None or tr.stats.npts > previous.stats.npts:
                    horizontal[component] = tr
                continue
            if component not in {"Z", "R", "T"}:
                continue
            previous = comps.get(component)
            if previous is None or tr.stats.npts > previous.stats.npts:
                comps[component] = tr

        if ("R" not in comps or "T" not in comps) and {"N", "E"} <= horizontal.keys():
            north = horizontal["N"]
            east = horizontal["E"]
            same_grid = (
                north.stats.starttime == east.stats.starttime
                and math.isclose(
                    float(north.stats.delta),
                    float(east.stats.delta),
                    rel_tol=0.0,
                    abs_tol=1.0e-9,
                )
            )
            sac = getattr(north.stats, "sac", None)
            back_azimuth = getattr(sac, "baz", None) if sac is not None else None
            if same_grid and back_azimuth is not None:
                try:
                    from obspy.signal.rotate import rotate_ne_rt

                    npts = min(int(north.stats.npts), int(east.stats.npts))
                    radial_data, transverse_data = rotate_ne_rt(
                        north.data[:npts],
                        east.data[:npts],
                        float(back_azimuth),
                    )
                    radial = north.copy()
                    transverse = east.copy()
                    radial.data = radial_data
                    transverse.data = transverse_data
                    radial.stats.channel = f"{str(radial.stats.channel)[:-1]}R"
                    transverse.stats.channel = f"{str(transverse.stats.channel)[:-1]}T"
                    comps.setdefault("R", radial)
                    comps.setdefault("T", transverse)
                except Exception:
                    pass
        return {"Z": comps.get("Z"), "R": comps.get("R"), "T": comps.get("T")}
