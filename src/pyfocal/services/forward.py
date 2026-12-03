from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pyfocal.paths import default_cache_root
from pyfocal.services.path_models import (
    Crust1PathModelProvider,
    PathModelError,
    discover_crust1_directory,
)
from pyfocal.services.tomography_models import EusDgrPathModelProvider, discover_eus_dgr_model


class ForwardModelError(RuntimeError):
    """Raised when a configured forward solver cannot be prepared."""


def require_green_function_coverage(source_time, target_time) -> None:
    """Reject a synthetic interval that extends beyond the computed Green's function."""
    tolerance = 1.0e-7  # UTCDateTime arithmetic can round sub-sample timestamps.
    if (
        not len(source_time)
        or target_time[0] < source_time[0] - tolerance
        or target_time[-1] > source_time[-1] + tolerance
    ):
        raise ForwardModelError(
            "Green's functions do not span the observation window and required lag margins."
        )


def _float_option(options: dict[str, str], key: str, default: float) -> float:
    try:
        return float(options.get(key, default))
    except (TypeError, ValueError):
        return default


def _int_option(options: dict[str, str], key: str, default: int) -> int:
    try:
        return int(round(float(options.get(key, default))))
    except (TypeError, ValueError):
        return default


def _bool_option(options: dict[str, str], key: str, default: bool) -> bool:
    raw = str(options.get(key, default)).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def load_pyfk_model(
    path: Path,
    *,
    maximum_depth_km: float = 800.0,
):
    """Load native FK layers or convert a TauP-style depth model."""
    try:
        import numpy as np
    except Exception as exc:
        raise ForwardModelError(f"NumPy is required to read PyFK models ({exc}).") from exc

    try:
        values = np.loadtxt(path, comments="#", ndmin=2)
    except Exception as exc:
        raise ForwardModelError(f"Could not read PyFK model '{path}': {exc}") from exc
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 3:
        raise ForwardModelError(
            "PyFK model must contain at least two rows and three numeric columns."
        )
    if path.suffix.lower() != ".nd":
        return values
    if maximum_depth_km <= 0.0:
        raise ForwardModelError("PyFK ND maximum depth must be positive.")
    if any(float(values[index + 1, 0]) < float(values[index, 0]) for index in range(len(values) - 1)):
        raise ForwardModelError("PyFK ND model depths must be nondecreasing.")

    # ND columns are depth, Vp, Vs, rho, Qkappa, Qmu. PyFK columns are
    # thickness, Vs, Vp, rho, Qs, Qp. Regional FK models terminate in a
    # half-space rather than extending to Earth's center.
    layers: list[list[float]] = []
    for index in range(len(values) - 1):
        depth = float(values[index, 0])
        next_depth = float(values[index + 1, 0])
        if depth >= maximum_depth_km:
            break
        thickness = min(next_depth, maximum_depth_km) - depth
        if thickness <= 1.0e-9:
            continue
        row = values[index]
        layer = [thickness, float(row[2]), float(row[1])]
        if values.shape[1] >= 4:
            layer.append(float(row[3]))
        if values.shape[1] >= 6:
            vp = float(row[1])
            vs = float(row[2])
            qkappa = float(row[4])
            qmu = float(row[5])
            shear_fraction = (4.0 / 3.0) * (vs / vp) ** 2 if vp > 0.0 else 0.0
            inv_qp = (
                (1.0 - shear_fraction) / qkappa if qkappa > 0.0 else 0.0
            )
            if shear_fraction > 0.0 and qmu > 0.0:
                inv_qp += shear_fraction / qmu
            qp = 1.0 / inv_qp if inv_qp > 0.0 else max(qkappa, 1.0)
            layer.extend((qmu if qmu > 0.0 else 500.0, qp))
        layers.append(layer)
        if next_depth >= maximum_depth_km:
            break

    if not layers:
        raise ForwardModelError(
            "PyFK ND model contains no finite layer above the configured maximum depth."
        )
    layers.append([0.0, *layers[-1][1:]])
    return np.asarray(layers, dtype=float)


class InstaseisForwardSolver:
    name = "instaseis"

    def __init__(self, database, path: Path):
        self.database = database
        self.path = path

    def prepare(
        self,
        distances_deg: list[float],
        source_depth_km: float,
        origin,
        kind: str,
        *,
        receivers: list[dict[str, Any]] | None = None,
        source_latitude: float | None = None,
        source_longitude: float | None = None,
    ) -> None:
        return None

    def get_greens_function(
        self,
        *,
        epicentral_distance_in_degree: float,
        source_depth_in_m: float,
        origin_time,
        kind: str,
        return_obspy_stream: bool = True,
        receiver_id: str | None = None,
    ):
        request = dict(
            epicentral_distance_in_degree=epicentral_distance_in_degree,
            source_depth_in_m=source_depth_in_m,
            origin_time=origin_time,
            kind=kind,
            return_obspy_stream=return_obspy_stream,
        )
        try:
            return self.database.get_greens_function(**request)
        except ReferenceError as exc:
            if str(exc) != "underlying object has vanished":
                raise
            # Numba can fail to serialize a weak dispatcher reference during
            # first-call cache persistence. The compiled kernel is usable on
            # retry; this read-only request is safe to repeat exactly once.
            return self.database.get_greens_function(**request)


@dataclass
class _PyFKGreens:
    stream: Any
    config: Any
    distance_deg: float
    source_depth_km: float
    receiver_id: str | None = None
    model_path: Path | None = None
    explosion_stream: Any | None = None
    explosion_config: Any | None = None
    basis_cache: dict[tuple[float, str, float, bool], list[Any]] = field(
        default_factory=dict
    )


class PyFKForwardSolver:
    """On-demand layered-Earth FK Green's functions with a six-MT basis."""

    name = "pyfk"
    _SI_SCALE = 1.0e-15  # cm per 1e20 dyn-cm -> m per N m.

    def __init__(
        self,
        model_path: Path,
        options: dict[str, str],
        *,
        path_model_provider: Crust1PathModelProvider | None = None,
    ):
        if not model_path.is_file():
            raise ForwardModelError(
                f"Set PyFK model path to a readable model file: '{model_path}'."
            )
        try:
            import pyfk
        except Exception as exc:
            detail = str(exc)
            if "signal only works in main thread" in detail:
                raise ForwardModelError(
                    "PyFK was first imported from a background thread. Import "
                    "PyFK on the main interpreter thread before starting "
                    "background forward modeling."
                ) from exc
            raise ForwardModelError(
                "PyFK could not be imported in this Python environment. "
                "Install a compatible PyFK build before selecting the backend. "
                f"Import error: {exc}"
            ) from exc
        self.pyfk = pyfk
        self.path = model_path
        self.options = options
        self.path_model_provider = path_model_provider
        self.nd_max_depth_km = _float_option(
            options, "pyfk_nd_max_depth_km", 800.0
        )
        self.model_values = load_pyfk_model(
            model_path,
            maximum_depth_km=self.nd_max_depth_km,
        )
        self.dt = _float_option(options, "pyfk_dt_s", 0.5)
        self.npt = _int_option(options, "pyfk_npt", 2048)
        self.dk = _float_option(options, "pyfk_dk", 0.3)
        self.taper = _float_option(options, "pyfk_taper", 0.3)
        self.smth = _float_option(options, "pyfk_smth", 1.0)
        self.pmin = _float_option(options, "pyfk_pmin", 0.0)
        self.pmax = _float_option(options, "pyfk_pmax", 1.0)
        self.kmax = _float_option(options, "pyfk_kmax", 15.0)
        self.samples_before = _int_option(
            options, "pyfk_samples_before_first_arrival", 100
        )
        self.suppression_sigma = _float_option(
            options, "pyfk_suppression_sigma", 2.0
        )
        self.flattening = _bool_option(options, "pyfk_flattening", True)
        self.cuda = _bool_option(options, "pyfk_cuda", False)
        if self.dt <= 0.0:
            raise ForwardModelError("PyFK sample interval must be positive.")
        if self.npt < 4 or self.npt & (self.npt - 1):
            raise ForwardModelError("PyFK npt must be a power of two and at least 4.")
        self._greens: dict[tuple[float, str, float], _PyFKGreens] = {}
        self._full_moment_tensor_basis = False

    def enable_full_moment_tensor_basis(self) -> None:
        """Add explosion Green's functions when a six-component MT is needed."""
        if self._full_moment_tensor_basis:
            return
        self._full_moment_tensor_basis = True
        for greens in self._greens.values():
            greens.basis_cache.clear()

    def _greens_key(
        self,
        source_depth_km: float,
        distance_deg: float,
        receiver_id: str | None,
    ) -> tuple[float, str, float]:
        receiver_key = (
            str(receiver_id)
            if self.path_model_provider is not None
            else "__fixed_model__"
        )
        if self.path_model_provider is not None and not receiver_id:
            raise ForwardModelError(
                "CRUST1.0 path-specific PyFK models require a receiver identifier."
            )
        return (
            round(float(source_depth_km), 8),
            receiver_key,
            round(float(distance_deg), 8),
        )

    def _calculate_greens(
        self,
        distances: list[float],
        source_depth_km: float,
        model_values,
        *,
        source_type: str = "dc",
    ) -> tuple[Any, list[Any]]:
        try:
            import numpy as np
        except Exception as exc:
            raise ForwardModelError(f"NumPy is required by PyFK ({exc}).") from exc
        try:
            model = self.pyfk.SeisModel(
                model=np.asarray(model_values, dtype=float),
                flattening=self.flattening,
            )
            source = self.pyfk.SourceModel(
                sdep=float(source_depth_km),
                srcType=source_type,
            )
            config = self.pyfk.Config(
                model=model,
                source=source,
                receiver_distance=np.asarray(distances, dtype=float),
                degrees=True,
                taper=self.taper,
                npt=self.npt,
                dt=self.dt,
                dk=self.dk,
                smth=self.smth,
                pmin=self.pmin,
                pmax=self.pmax,
                kmax=self.kmax,
                samples_before_first_arrival=self.samples_before,
                suppression_sigma=self.suppression_sigma,
                cuda=self.cuda,
            )
            streams = self.pyfk.calculate_gf(config)
        except Exception as exc:
            raise ForwardModelError(
                f"PyFK Green's-function calculation failed: {exc}"
            ) from exc
        if len(streams) != len(distances):
            raise ForwardModelError(
                "PyFK returned a different number of Green's functions than distances."
            )
        return config, streams

    def _model_values_for_greens(self, greens: _PyFKGreens):
        if self.path_model_provider is None:
            return self.model_values
        if greens.model_path is None:
            raise ForwardModelError(
                "Path-specific PyFK Green's functions have no saved model path."
            )
        return load_pyfk_model(
            greens.model_path,
            maximum_depth_km=self.nd_max_depth_km,
        )

    def _ensure_explosion_greens(self, greens: _PyFKGreens) -> None:
        if (
            greens.explosion_stream is not None
            and greens.explosion_config is not None
        ):
            return
        config, streams = self._calculate_greens(
            [greens.distance_deg],
            greens.source_depth_km,
            self._model_values_for_greens(greens),
            source_type="ep",
        )
        greens.explosion_config = config
        greens.explosion_stream = streams[0]
        greens.basis_cache.clear()

    def prepare(
        self,
        distances_deg: list[float],
        source_depth_km: float,
        origin,
        kind: str,
        *,
        receivers: list[dict[str, Any]] | None = None,
        source_latitude: float | None = None,
        source_longitude: float | None = None,
    ) -> None:
        distances = sorted(
            {round(float(distance), 8) for distance in distances_deg if distance > 0.0}
        )
        if not distances:
            raise ForwardModelError("PyFK requires at least one positive receiver distance.")
        depth_key = round(float(source_depth_km), 8)

        if self.path_model_provider is not None:
            if source_latitude is None or source_longitude is None:
                raise ForwardModelError(
                    "CRUST1.0 path-specific PyFK models require source coordinates."
                )
            if not receivers:
                raise ForwardModelError(
                    "CRUST1.0 path-specific PyFK models require receiver coordinates."
                )
            for receiver in receivers:
                try:
                    receiver_id = str(receiver["receiver_id"])
                    distance = round(float(receiver["distance_deg"]), 8)
                    receiver_latitude = float(receiver["latitude"])
                    receiver_longitude = float(receiver["longitude"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ForwardModelError(
                        "Each path-specific receiver needs receiver_id, distance_deg, "
                        "latitude, and longitude."
                    ) from exc
                if distance <= 0.0:
                    continue
                key = self._greens_key(depth_key, distance, receiver_id)
                greens = self._greens.get(key)
                if (
                    greens is not None
                    and (
                        not self._full_moment_tensor_basis
                        or greens.explosion_stream is not None
                    )
                ):
                    continue
                if greens is None:
                    try:
                        path_model = self.path_model_provider.model_for_path(
                            source_latitude=float(source_latitude),
                            source_longitude=float(source_longitude),
                            receiver_latitude=receiver_latitude,
                            receiver_longitude=receiver_longitude,
                            receiver_id=receiver_id,
                        )
                    except PathModelError as exc:
                        raise ForwardModelError(str(exc)) from exc
                    model_values = load_pyfk_model(
                        path_model.path,
                        maximum_depth_km=self.nd_max_depth_km,
                    )
                    config, streams = self._calculate_greens(
                        [distance],
                        source_depth_km,
                        model_values,
                    )
                    greens = _PyFKGreens(
                        stream=streams[0],
                        config=config,
                        distance_deg=distance,
                        source_depth_km=float(source_depth_km),
                        receiver_id=receiver_id,
                        model_path=path_model.path,
                    )
                    self._greens[key] = greens
                if self._full_moment_tensor_basis:
                    self._ensure_explosion_greens(greens)
            return

        missing_dc = [
            distance
            for distance in distances
            if self._greens_key(depth_key, distance, None)
            not in self._greens
        ]
        if missing_dc:
            config, streams = self._calculate_greens(
                missing_dc,
                source_depth_km,
                self.model_values,
            )
        else:
            config, streams = None, []
        for distance, stream in zip(missing_dc, streams):
            key = self._greens_key(depth_key, distance, None)
            self._greens[key] = _PyFKGreens(
                stream=stream,
                config=config,
                distance_deg=distance,
                source_depth_km=float(source_depth_km),
                model_path=self.path,
            )
        if self._full_moment_tensor_basis:
            missing_ep = [
                distance
                for distance in distances
                if self._greens[
                    self._greens_key(depth_key, distance, None)
                ].explosion_stream
                is None
            ]
            if missing_ep:
                ep_config, ep_streams = self._calculate_greens(
                    missing_ep,
                    source_depth_km,
                    self.model_values,
                    source_type="ep",
                )
                for distance, stream in zip(missing_ep, ep_streams):
                    greens = self._greens[
                        self._greens_key(depth_key, distance, None)
                    ]
                    greens.explosion_config = ep_config
                    greens.explosion_stream = stream
                    greens.basis_cache.clear()

    def get_greens_function(
        self,
        *,
        epicentral_distance_in_degree: float,
        source_depth_in_m: float,
        origin_time,
        kind: str,
        return_obspy_stream: bool = True,
        receiver_id: str | None = None,
    ) -> _PyFKGreens:
        distance_key = round(float(epicentral_distance_in_degree), 8)
        depth_km = float(source_depth_in_m) / 1000.0
        key = self._greens_key(depth_km, distance_key, receiver_id)
        if key not in self._greens and self.path_model_provider is not None:
            raise ForwardModelError(
                f"Path-specific Green's functions for receiver '{receiver_id}' "
                "were not prepared with source and receiver coordinates."
            )
        if key not in self._greens:
            self.prepare([distance_key], depth_km, origin_time, kind)
        greens = self._greens[key]
        if self._full_moment_tensor_basis:
            self._ensure_explosion_greens(greens)
        return greens

    def provenance(self) -> dict[str, Any]:
        if self.path_model_provider is None:
            return {
                "mode": "fixed",
                "model_path": str(self.path),
            }
        return {
            "mode": self.path_model_provider.name,
            **self.path_model_provider.provenance(),
        }

    def design_matrix(
        self,
        greens: _PyFKGreens,
        phase: str,
        observed,
        origin,
        azimuth_deg: float,
        band_hz: tuple[float, float],
        component: str,
        kind: str,
        processing_style: str = "pyfocal",
        *,
        require_coverage: bool = False,
    ):
        try:
            import numpy as np
        except Exception:
            return None
        basis = self._basis_traces(greens, azimuth_deg, origin, kind)
        component_index = {"Z": 0, "R": 1, "T": 2}[component]
        obs_time = float(observed.stats.starttime - origin) + observed.times()
        columns: list[Any] = []
        for mechanism_basis in basis:
            trace = mechanism_basis[component_index].copy()
            gf_time = float(trace.stats.starttime - origin) + trace.times()
            if require_coverage:
                require_green_function_coverage(gf_time, obs_time)
            low_fill = float(trace.data[0]) if require_coverage else 0.0
            high_fill = float(trace.data[-1]) if require_coverage else 0.0
            if processing_style == "slu_cps" and phase.startswith("Regional_"):
                processed = observed.copy()
                processed.data = np.asarray(
                    np.interp(
                        obs_time,
                        gf_time,
                        trace.data,
                        left=low_fill,
                        right=high_fill,
                    ),
                    dtype=np.float64,
                )
                try:
                    processed.detrend("linear")
                    processed.taper(max_percentage=0.10, type="hann")
                    processed.filter(
                        "highpass",
                        freq=band_hz[0],
                        corners=3,
                        zerophase=False,
                    )
                    processed.filter(
                        "lowpass",
                        freq=band_hz[1],
                        corners=3,
                        zerophase=False,
                    )
                except Exception:
                    return None
                columns.append(np.asarray(processed.data, dtype=float))
            else:
                try:
                    trace.taper(max_percentage=0.05, type="hann")
                    trace.filter(
                        "bandpass",
                        freqmin=band_hz[0],
                        freqmax=band_hz[1],
                        corners=2,
                        zerophase=True,
                    )
                except Exception:
                    return None
                columns.append(
                    np.interp(
                        obs_time,
                        gf_time,
                        np.asarray(trace.data, dtype=float),
                        left=float(trace.data[0]) if require_coverage else 0.0,
                        right=float(trace.data[-1]) if require_coverage else 0.0,
                    )
                )
        return np.column_stack(columns)

    def _basis_traces(
        self,
        greens: _PyFKGreens,
        azimuth_deg: float,
        origin,
        kind: str,
    ) -> list[Any]:
        try:
            import numpy as np
            from obspy import Trace, UTCDateTime
        except Exception as exc:
            raise ForwardModelError(f"ObsPy and NumPy are required by PyFK ({exc}).") from exc
        origin_timestamp = float(origin)
        key = (
            round(float(azimuth_deg), 8),
            kind,
            round(origin_timestamp, 6),
            self._full_moment_tensor_basis,
        )
        cached = greens.basis_cache.get(key)
        if cached is not None:
            return cached

        # PyFK's seven-value MT uses [M0, Mxx, Mxy, Mxz, Myy, Myz, Mzz]
        # in NED. PyFocal columns are [Mtt, Mpp, Mrr, Mtp, Mrt, Mrp] in
        # RTP, with Mxy=-Mtp and Myz=-Mrp.
        mechanisms = (
            [1.0e20, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0e20, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0e20, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [1.0e20, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0e20, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0e20, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        )
        impulse = Trace(data=np.asarray([1.0], dtype=float))
        impulse.stats.delta = float(greens.stream[0].stats.delta)
        explosion_basis = None
        if self._full_moment_tensor_basis:
            self._ensure_explosion_greens(greens)
            if (
                greens.explosion_stream is None
                or greens.explosion_config is None
            ):
                raise ForwardModelError(
                    "PyFK explosion Green's functions were not prepared."
                )
            greens.explosion_config.source.update_source_mechanism([1.0e20])
            explosion_basis = self.pyfk.calculate_sync(
                greens.explosion_stream,
                greens.explosion_config,
                float(azimuth_deg),
                impulse,
            )[0]
        basis: list[Any] = []
        for mechanism in mechanisms:
            greens.config.source.update_source_mechanism(mechanism)
            result = self.pyfk.calculate_sync(
                greens.stream,
                greens.config,
                float(azimuth_deg),
                impulse,
            )[0]
            component_stream = result.copy()
            if explosion_basis is not None:
                isotropic_weight = (
                    mechanism[1] + mechanism[4] + mechanism[6]
                ) / 3.0
                if isotropic_weight:
                    for trace, explosion_trace in zip(
                        component_stream,
                        explosion_basis,
                    ):
                        trace.data = np.asarray(
                            trace.data,
                            dtype=float,
                        ) + isotropic_weight * np.asarray(
                            explosion_trace.data,
                            dtype=float,
                        )
            for index, trace in enumerate(component_stream):
                relative_start = float(trace.stats.starttime - UTCDateTime(0))
                trace.stats.starttime = origin + relative_start
                trace.stats.channel = ("Z", "R", "T")[index]
                trace.data = np.asarray(trace.data, dtype=float) * self._SI_SCALE
                # With the impulsive STF used above, PyFK's native series
                # matches the velocity convention returned by Instaseis.
                # Convert derivative order here so PyFocal's requested ground
                # motion units remain consistent across forward solvers.
                if kind == "displacement":
                    native = np.asarray(trace.data, dtype=float)
                    integrated = np.zeros_like(native)
                    integrated[1:] = np.cumsum(
                        0.5
                        * (native[:-1] + native[1:])
                        * float(trace.stats.delta)
                    )
                    trace.data = integrated
                elif kind == "acceleration":
                    trace.differentiate(method="gradient")
                elif kind != "velocity":
                    raise ForwardModelError(
                        f"Unsupported PyFK ground-motion kind '{kind}'."
                    )
            basis.append(component_stream)
        greens.basis_cache[key] = basis
        return basis


def open_forward_solver(
    options: dict[str, str],
    *,
    database=None,
):
    backend = str(options.get("forward_solver", "instaseis")).strip().lower()
    if isinstance(database, (InstaseisForwardSolver, PyFKForwardSolver)):
        return database
    if backend == "pyfk":
        model_text = str(options.get("pyfk_model_path", "")).strip()
        if not model_text:
            raise ForwardModelError("Set PyFK model path before running the inversion.")
        model_path = Path(model_text).expanduser()
        model_mode = str(options.get("pyfk_model_mode", "fixed")).strip().lower()
        path_model_provider = None
        cache_setting = str(options.get("pyfk_path_cache_dir", "")).strip()
        cache_path = Path(cache_setting).expanduser() if cache_setting else default_cache_root() / "path_models"
        if model_mode == "crust1_path_average":
            try:
                crust1_directory = discover_crust1_directory(
                    str(options.get("crust1_data_path", "")).strip() or None
                )
                path_model_provider = Crust1PathModelProvider(
                    crust1_directory,
                    model_path,
                    cache_path,
                    sample_step_km=_float_option(
                        options, "pyfk_path_sample_step_km", 50.0
                    ),
                    mantle_splice_depth_km=_float_option(
                        options, "pyfk_path_mantle_splice_depth_km", 60.0
                    ),
                )
            except PathModelError as exc:
                raise ForwardModelError(str(exc)) from exc
        elif model_mode == "eus_dgr_2022_path_average":
            try:
                path_model_provider = EusDgrPathModelProvider(
                    discover_eus_dgr_model(str(options.get("eus_dgr_data_path", "")).strip() or None),
                    model_path,
                    cache_path,
                    sample_step_km=_float_option(options, "pyfk_path_sample_step_km", 50.0),
                    mantle_splice_depth_km=_float_option(options, "pyfk_path_mantle_splice_depth_km", 60.0),
                )
            except PathModelError as exc:
                raise ForwardModelError(str(exc)) from exc
        elif model_mode != "fixed":
            raise ForwardModelError(
                f"Unknown PyFK model mode '{model_mode}'. Choose fixed or "
                "crust1_path_average or eus_dgr_2022_path_average."
            )
        return PyFKForwardSolver(
            model_path,
            options,
            path_model_provider=path_model_provider,
        )
    if backend != "instaseis":
        raise ForwardModelError(
            f"Unknown forward solver '{backend}'. Choose instaseis or pyfk."
        )

    path_text = str(options.get("instaseis_db_path", "")).strip()
    path = Path(path_text).expanduser()
    if database is None:
        if not path_text or not path.is_dir():
            raise ForwardModelError(
                "Set Instaseis DB path to a readable database directory."
            )
        try:
            import instaseis

            database = instaseis.open_db(str(path))
        except Exception as exc:
            raise ForwardModelError(
                f"Could not open Instaseis database '{path}': {exc}"
            ) from exc
    return InstaseisForwardSolver(database, path)
