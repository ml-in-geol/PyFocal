#!/usr/bin/env python3
"""Marine IGUANA path-specific CRUST1.0 + ocean PyFK forward modeling.

The columns are great-circle path averages, not a three-dimensional solver.
Depth zero is sea level. Receivers sit just below the modeled mean seafloor;
actual OBS depth is retained separately because it differs from the average.
CRUST1.0 contains no Q: solid-layer Qkappa=1456, Qmu=600 are assumptions.
The global ak135-f continuation is used only below 60 km.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from obspy import Trace, Stream, UTCDateTime
from scipy.signal import butter, sosfiltfilt

from pyfocal.services.forward import (
    ForwardModelError, PyFKForwardSolver, _PyFKGreens, load_pyfk_model,
)
from pyfocal.services.path_models import (
    Crust1PathModelProvider, PathModel, PathModelError, _atomic_write_text,
    discover_crust1_directory,
)

ALGORITHM_VERSION = 1


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _global_continuation(output: Path) -> Path:
    import obspy.taup
    original = Path(obspy.taup.__file__).parent / "data" / "ak135f_no_mud.nd"
    rows = []
    for line in original.read_text().splitlines():
        fields = line.split()
        try:
            row = [float(value) for value in fields[:6]]
        except ValueError:
            continue
        if len(row) == 6:
            rows.append(row)
    if len(rows) < 10:
        raise ForwardModelError(f"Cannot load ak135-f continuation: {original}")
    result = output / "path_models" / "ak135f_continuation.nd"
    result.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(result, "# Global ak135-f; crust is replaced by CRUST1.0 above 60 km.\n"
                       + "\n".join(" ".join(f"{x:.8f}" for x in row) for row in rows) + "\n",
                       encoding="ascii")
    return result


class MarineCrust1Provider(Crust1PathModelProvider):
    """Named-layer path average retaining the CRUST1.0 water column."""
    name = "marine_crust1_path_average_ocean"

    def _cache_key(self, source_latitude, source_longitude, receiver_latitude, receiver_longitude):
        return _digest({"version": ALGORITHM_VERSION, "provider": self.name,
                        "crust1": self.dataset.fingerprint,
                        "continuation": self._continuation_fingerprint,
                        "source": [source_latitude, source_longitude],
                        "receiver": [receiver_latitude, receiver_longitude],
                        "step_km": self.sample_step_km, "splice_km": self.mantle_splice_depth_km,
                        "solid_Q": [self.crust_qkappa, self.crust_qmu],
                        "mantle_Q": [self.mantle_qkappa, self.mantle_qmu],
                        "water_Q": 1e6})

    def model_for_path(self, *, source_latitude, source_longitude,
                       receiver_latitude, receiver_longitude, receiver_id):
        key = self._cache_key(source_latitude, source_longitude, receiver_latitude, receiver_longitude)
        if key in self._generated:
            return self._generated[key]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", receiver_id)
        path = self.cache_directory / f"{safe}_{key[:16]}.nd"
        sidecar = path.with_suffix(".json")
        if path.is_file() and sidecar.is_file():
            result = PathModel(path, sidecar, key, json.loads(sidecar.read_text()))
            self._generated[key] = result
            return result
        distance, cells = self._sample_cells(source_latitude, source_longitude,
                                             receiver_latitude, receiver_longitude)
        # Native CRUST1 boundaries are elevations in km relative to sea level.
        # All selected Galapagos paths have sea-surface elevation zero and no ice.
        water_thickness = water_vp = water_rho = mean_top_elevation = ice_thickness = 0.0
        for cell in cells:
            profile = self.dataset.profile(int(cell["latitude_index"]), int(cell["longitude_index"]))
            fraction = float(cell["path_fraction"])
            boundaries = profile["boundaries"]
            thickness = max(0.0, float(boundaries[0] - boundaries[1]))
            water_thickness += fraction * thickness
            water_vp += fraction * thickness * float(profile["vp"][0])
            water_rho += fraction * thickness * float(profile["rho"][0])
            mean_top_elevation += fraction * float(boundaries[0])
            ice_thickness += fraction * max(0.0, float(boundaries[1] - boundaries[2]))
        if ice_thickness > 1e-6 or abs(mean_top_elevation) > 1e-6:
            raise PathModelError("Marine workflow requires ice-free paths with sea-level model top.")
        if water_thickness <= 0:
            raise PathModelError("Selected marine path unexpectedly has no CRUST1.0 water layer.")
        layers = [{"name": "water", "thickness_km": water_thickness,
                   "vp_km_s": water_vp / water_thickness, "vs_km_s": 0.0,
                   "density_g_cm3": water_rho / water_thickness,
                   "qkappa": 1e6, "qmu": 1e6}, *self._average_layers(cells)]
        moho = sum(float(layer["thickness_km"]) for layer in layers)
        splice = max(self.mantle_splice_depth_km, moho + 1)
        continuation = self._continuation_rows(splice)
        rows = []
        depth = 0.0
        for layer in layers:
            values = [float(layer[x]) for x in ("vp_km_s", "vs_km_s", "density_g_cm3", "qkappa", "qmu")]
            rows.append([depth, *values])
            if layer["name"] != "uppermost_mantle":
                depth += float(layer["thickness_km"])
                rows.append([depth, *values])
        rows.append([splice, *rows[-1][1:]])
        rows.extend(continuation)
        metadata = {"provider": self.name, "algorithm_version": ALGORITHM_VERSION,
                    "description": "Path-length mean named CRUST1.0 layers, including water. Solid properties thickness-weighted; global ak135-f below splice.",
                    "cache_key": key, "receiver_id": receiver_id,
                    "source": {"latitude_deg": source_latitude, "longitude_deg": source_longitude},
                    "receiver": {"latitude_deg": receiver_latitude, "longitude_deg": receiver_longitude},
                    "great_circle_distance_km": distance,
                    "sample_step_km": self.sample_step_km,
                    "sample_count": sum(int(cell["sample_count"]) for cell in cells),
                    "sampled_cells": cells, "layers": layers,
                    "modeled_seafloor_depth_bsl_km": water_thickness,
                    "mean_moho_depth_bsl_km": moho,
                    "mantle_splice_depth_bsl_km": splice,
                    "depth_datum": "sea level", "water_and_ice": "water included; ice absent",
                    "Q_assumptions": "CRUST1.0 provides no Q: solid Qkappa=1456,Qmu=600; water Qkappa=Qmu=1e6; ak135-f Q below60km",
                    "crust1_directory": str(self.dataset.directory),
                    "crust1_sha256": self.dataset.fingerprint,
                    "continuation_model": str(self.continuation_model),
                    "continuation_sha256": self._continuation_fingerprint,
                    "model_path": str(path),
                    "limitations": ["One layered column per source-receiver path; no lateral wave propagation or true bathymetry.",
                                    "Receiver placed at mean modeled seafloor, not actual station depth.",
                                    "CRUST1.0 native1degree cells do not resolve Fernandina volcanic edifice."]}
        self.cache_directory.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(path, "# CRUST1.0 marine path average; depth_km Vp Vs rho Qkappa Qmu\n"
                           + "\n".join(" ".join(f"{v:.10f}" for v in row) for row in rows) + "\n", encoding="ascii")
        _atomic_write_text(sidecar, json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        result = PathModel(path, sidecar, key, metadata)
        self._generated[key] = result
        return result

    def provenance(self):
        result = super().provenance()
        result["water_and_ice"] = "water included; no ice"
        result["depth_datum"] = "sea level"
        return result


class MarineIguanaForwardSolver(PyFKForwardSolver):
    """PyFocal MT basis with ocean receiver and persistent per-path DC GFs."""

    def __init__(self, model_path, options, *, path_model_provider, output, station_rows=None):
        super().__init__(model_path, options, path_model_provider=path_model_provider)
        self.output = Path(output)
        self.station_rows = {str(r.get("station", r.get("receiver_id", ""))).split(".")[-1]: r
                             for r in (station_rows or [])}
        self._receiver_depth_km = 0.0
        self._active_model_key = ""
        self._active_receiver = ""
        self.gf_audit = []
        self._filtered_basis_cache = {}

    def _make_config(self, distances, source_depth_km, model_values, *, source_type="dc"):
        model = self.pyfk.SeisModel(model=np.asarray(model_values, dtype=float), flattening=self.flattening)
        return self.pyfk.Config(model=model,
            source=self.pyfk.SourceModel(sdep=float(source_depth_km), srcType=source_type),
            rdep=float(self._receiver_depth_km), receiver_distance=np.asarray(distances, dtype=float),
            degrees=True, taper=self.taper, npt=self.npt, dt=self.dt, dk=self.dk,
            smth=self.smth, pmin=self.pmin, pmax=self.pmax, kmax=self.kmax,
            filter=(.002, .4), samples_before_first_arrival=self.samples_before,
            suppression_sigma=self.suppression_sigma, cuda=self.cuda)

    def _calculate_greens(self, distances, source_depth_km, model_values, *, source_type="dc"):
        config = self._make_config(distances, source_depth_km, model_values, source_type=source_type)
        import pyfk.gf.gf
        code_paths = [Path(__file__), Path(pyfk.gf.gf.__file__), Path(self.pyfk.__file__).parent / "gf" / "waveform_integration.pyx"]
        code_hashes = {str(path.name): hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths}
        definition = {"algorithm_version": ALGORITHM_VERSION, "model_key": self._active_model_key,
                      "receiver_id": self._active_receiver, "depth_bsl_km": source_depth_km,
                      "rdep_bsl_km": self._receiver_depth_km, "distances_deg": distances,
                      "source_type": source_type, "options": self.options,
                      "code_hashes": code_hashes, "pyfk_file": str(self.pyfk.__file__),
                      "native_gf_units": "PyFK native impulse series, PyFocal velocity convention"}
        cache_key = _digest(definition)
        directory = self.output / "greens_cache"
        directory.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", self._active_receiver)
        filename = directory / f"{safe}_{cache_key[:16]}.npz"
        sidecar = filename.with_suffix(".json")
        started = time.monotonic()
        hit = filename.is_file() and sidecar.is_file()
        if hit:
            meta = json.loads(sidecar.read_text())
            with np.load(filename) as data:
                streams = []
                for i, headers in enumerate(meta["headers"]):
                    stream = Stream()
                    for j, header in enumerate(headers):
                        trace = Trace(data=np.asarray(data[f"g{i}_{j}"], dtype=float),
                                      header={"delta": header["delta"], "sac": header["sac"]})
                        trace.stats.starttime = UTCDateTime(header["starttime_epoch_s"])
                        stream += trace
                    streams.append(stream)
        else:
            streams = self.pyfk.calculate_gf(config)
            if not all(np.isfinite(tr.data).all() for st in streams for tr in st):
                raise ForwardModelError(f"Nonfinite ocean GFs: {self._active_receiver}")
            arrays, headers = {}, []
            for i, stream in enumerate(streams):
                stream_headers = []
                for j, trace in enumerate(stream):
                    arrays[f"g{i}_{j}"] = np.asarray(trace.data, dtype=np.float64)
                    stream_headers.append({"delta": float(trace.stats.delta),
                                           "starttime_epoch_s": float(trace.stats.starttime),
                                           "sac": dict(trace.stats.sac)})
                headers.append(stream_headers)
            np.savez_compressed(filename, **arrays)
            _atomic_write_text(sidecar, json.dumps({"definition": definition, "headers": headers}, indent=2) + "\n", encoding="utf-8")
            saved = streams[0].copy()
            for i, tr in enumerate(saved):
                tr.stats.network = "GF"
                tr.stats.station = self._active_receiver.split(".")[-1]
                tr.stats.channel = f"G{i:02d}"
            saved.write(str(filename.with_suffix(".mseed")), format="MSEED", encoding="FLOAT64")
        self.gf_audit.append({"receiver_id": self._active_receiver, "source_depth_bsl_km": source_depth_km,
                              "receiver_depth_bsl_km": self._receiver_depth_km,
                              "cache_key": cache_key, "cache_file": str(filename), "cache_hit": hit,
                              "elapsed_s": time.monotonic() - started})
        return config, streams

    def prepare(self, distances_deg, source_depth_km, origin, kind, *, receivers=None,
                source_latitude=None, source_longitude=None):
        if receivers is None or source_latitude is None or source_longitude is None:
            raise ForwardModelError("Marine path GFs require source and receiver coordinates.")
        for receiver in receivers:
            receiver_id = str(receiver["receiver_id"])
            distance = round(float(receiver["distance_deg"]), 8)
            key = self._greens_key(source_depth_km, distance, receiver_id)
            if key in self._greens:
                continue
            model = self.path_model_provider.model_for_path(
                source_latitude=float(source_latitude), source_longitude=float(source_longitude),
                receiver_latitude=float(receiver["latitude"]), receiver_longitude=float(receiver["longitude"]),
                receiver_id=receiver_id)
            mean_floor = float(model.metadata["modeled_seafloor_depth_bsl_km"])
            self._receiver_depth_km = mean_floor + float(self.options.get("marine_receiver_solid_offset_km", 1e-6))
            self._active_receiver, self._active_model_key = receiver_id, model.cache_key
            model_values = load_pyfk_model(model.path, maximum_depth_km=self.nd_max_depth_km)
            config, streams = self._calculate_greens([distance], source_depth_km, model_values)
            self._greens[key] = _PyFKGreens(stream=streams[0], config=config, distance_deg=distance,
                                          source_depth_km=float(source_depth_km), receiver_id=receiver_id,
                                          model_path=model.path)
            row = self.station_rows.get(receiver_id.split(".")[-1], {})
            actual = -float(row["elevation_m"]) / 1000 if "elevation_m" in row else None
            self.gf_audit[-1].update({"modeled_mean_seafloor_bsl_km": mean_floor,
                                     "actual_station_depth_bsl_km": actual,
                                     "station_minus_mean_seafloor_km": actual - mean_floor if actual is not None else None,
                                     "model_path": str(model.path), "model_metadata": str(model.metadata_path)})
            print(f"GF {receiver_id}: ocean{mean_floor:.3f}km, source{source_depth_km:.3f}km bsl, "
                  f"{self.gf_audit[-1]['elapsed_s']:.2f}s cache={self.gf_audit[-1]['cache_hit']}", flush=True)
        _atomic_write_text(self.output / "greens_cache" / "audit.json", json.dumps(self.gf_audit, indent=2) + "\n", encoding="utf-8")

    def design_matrix(self, greens, phase, observed, origin, azimuth_deg, band_hz, component,
                      kind, processing_style="pyfocal"):
        # Filter once on the full synthetic context before sampling a phase window.
        key = (id(greens), round(float(azimuth_deg), 8), float(origin), kind, tuple(band_hz), component)
        cached = self._filtered_basis_cache.get(key)
        if cached is None:
            basis = self._basis_traces(greens, azimuth_deg, origin, kind)
            index = {"Z": 0, "R": 1, "T": 2}[component]
            columns = []
            for mechanism_basis in basis:
                trace = mechanism_basis[index]
                sos = butter(4, band_hz, btype="bandpass", fs=trace.stats.sampling_rate, output="sos")
                columns.append(sosfiltfilt(sos, np.asarray(trace.data, dtype=float)))
            trace = basis[0][index]
            cached = (float(trace.stats.starttime - origin) + trace.times(), np.column_stack(columns))
            self._filtered_basis_cache[key] = cached
        gf_time, values = cached
        obs_time = float(observed.stats.starttime - origin) + observed.times()
        return np.column_stack([np.interp(obs_time, gf_time, values[:, i], left=0.0, right=0.0)
                                for i in range(values.shape[1])])


def make_solver(output: Path, station_rows: list[dict] | None = None,
                options: dict[str, str] | None = None) -> MarineIguanaForwardSolver:
    output = Path(output)
    continuation = _global_continuation(output)
    settings = {"pyfk_dt_s": "1", "pyfk_npt": "512", "pyfk_dk": "0.0375", "pyfk_taper": "0.2",
                "pyfk_samples_before_first_arrival": "120", "pyfk_nd_max_depth_km": "200",
                "pyfk_flattening": "true", "pyfk_pmin": "0", "pyfk_pmax": "1",
                "pyfk_kmax": "15", "pyfk_suppression_sigma": "2",
                "marine_receiver_solid_offset_km": "0.000001"}
    settings.update(options or {})
    provider = MarineCrust1Provider(discover_crust1_directory(settings.get("crust1_data_path")),
        continuation, output / "path_models", sample_step_km=float(settings.get("pyfk_path_sample_step_km", 2)),
        mantle_splice_depth_km=60, crust_qkappa=1456, crust_qmu=600,
        mantle_qkappa=1446, mantle_qmu=600)
    return MarineIguanaForwardSolver(continuation, settings, path_model_provider=provider,
                                    output=output, station_rows=station_rows)
