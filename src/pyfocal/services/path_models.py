from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from pyfocal.paths import default_cache_root


CRUST1_FILENAMES = (
    "crust1.bnds",
    "crust1.vp",
    "crust1.vs",
    "crust1.rho",
)
CRUST1_LAYER_NAMES = (
    "water",
    "ice",
    "upper_sediment",
    "middle_sediment",
    "lower_sediment",
    "upper_crust",
    "middle_crust",
    "lower_crust",
    "uppermost_mantle",
)


class PathModelError(RuntimeError):
    """Raised when a station-specific one-dimensional model cannot be built."""


def _atomic_write_text(path: Path, text: str, *, encoding: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding=encoding)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class PathModel:
    path: Path
    metadata_path: Path
    cache_key: str
    metadata: dict[str, Any]


def discover_crust1_directory(configured_path: str | Path | None = None) -> Path:
    """Locate an unpacked CRUST1.0 directory without bundling the grid."""
    configured = configured_path or os.environ.get("PYFOCAL_CRUST1_DATA", "").strip()
    if configured:
        directory = Path(configured).expanduser()
        missing = [name for name in CRUST1_FILENAMES if not (directory / name).is_file()]
        if missing:
            raise PathModelError(f"Incomplete CRUST1.0 directory {directory}. Missing: {', '.join(missing)}")
        return directory.resolve()

    home = Path.home()
    candidates = (
        default_cache_root() / "crust1.0",
        home
        / "Tools"
        / "AxiSEM3D"
        / "examples"
        / "02_3d_crust_S362ANI_regional"
        / "crust1.0_raw_data",
        home / "Tools" / "specfem3d_globe" / "DATA" / "crust1.0",
    )
    for candidate in candidates:
        if all((candidate / filename).is_file() for filename in CRUST1_FILENAMES):
            return candidate.resolve()
    checked = ", ".join(str(path) for path in candidates)
    raise PathModelError(
        "Could not locate the four CRUST1.0 files "
        f"({', '.join(CRUST1_FILENAMES)}). Set the CRUST1 data directory "
        f"in PyFocal or PYFOCAL_CRUST1_DATA. Checked: {checked}"
    )


class Crust1Dataset:
    """Lazy reader for the native 1-degree CRUST1.0 text grids."""

    def __init__(self, directory: Path):
        self.directory = discover_crust1_directory(directory)
        self._arrays: dict[str, Any] | None = None
        self._fingerprint: str | None = None

    @property
    def fingerprint(self) -> str:
        if self._fingerprint is None:
            digest = hashlib.sha256()
            for filename in CRUST1_FILENAMES:
                path = self.directory / filename
                digest.update(filename.encode("ascii"))
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
            self._fingerprint = digest.hexdigest()
        return self._fingerprint

    def _load(self) -> dict[str, Any]:
        if self._arrays is not None:
            return self._arrays
        try:
            import numpy as np
        except Exception as exc:
            raise PathModelError(f"NumPy is required for CRUST1.0 models ({exc}).") from exc

        arrays: dict[str, Any] = {}
        for filename, key in (
            ("crust1.bnds", "boundaries"),
            ("crust1.vp", "vp"),
            ("crust1.vs", "vs"),
            ("crust1.rho", "rho"),
        ):
            try:
                values = np.loadtxt(self.directory / filename)
            except Exception as exc:
                raise PathModelError(
                    f"Could not read CRUST1.0 file '{self.directory / filename}': {exc}"
                ) from exc
            if values.shape != (180 * 360, 9):
                raise PathModelError(
                    f"Unexpected CRUST1.0 shape for {filename}: {values.shape}; "
                    "expected (64800, 9)."
                )
            arrays[key] = values.reshape(180, 360, 9)
        self._arrays = arrays
        return arrays

    @staticmethod
    def cell_index(latitude: float, longitude: float) -> tuple[int, int]:
        latitude = min(89.999999, max(-89.999999, float(latitude)))
        longitude = ((float(longitude) + 180.0) % 360.0) - 180.0
        latitude_index = min(179, max(0, int(math.floor(90.0 - latitude))))
        longitude_index = min(359, max(0, int(math.floor(longitude + 180.0))))
        return latitude_index, longitude_index

    @staticmethod
    def cell_center(latitude_index: int, longitude_index: int) -> tuple[float, float]:
        return 89.5 - float(latitude_index), -179.5 + float(longitude_index)

    def profile(self, latitude_index: int, longitude_index: int) -> dict[str, Any]:
        arrays = self._load()
        return {
            key: values[latitude_index, longitude_index, :]
            for key, values in arrays.items()
        }


class Crust1PathModelProvider:
    """Generate path-averaged 1-D PyFK models from CRUST1.0."""

    name = "crust1_path_average"

    def __init__(
        self,
        crust1_directory: Path,
        continuation_model: Path,
        cache_directory: Path,
        *,
        sample_step_km: float = 50.0,
        mantle_splice_depth_km: float = 60.0,
        crust_qkappa: float = 1456.0,
        crust_qmu: float = 600.0,
        mantle_qkappa: float = 1446.0,
        mantle_qmu: float = 600.0,
    ):
        if sample_step_km <= 0.0:
            raise PathModelError("CRUST1.0 path sample spacing must be positive.")
        if mantle_splice_depth_km <= 0.0:
            raise PathModelError("CRUST1.0 mantle splice depth must be positive.")
        self.dataset = Crust1Dataset(crust1_directory)
        self.continuation_model = Path(continuation_model).expanduser().resolve()
        if not self.continuation_model.is_file():
            raise PathModelError(
                f"CRUST1.0 path models require a readable deep continuation .nd file: "
                f"'{self.continuation_model}'."
            )
        self.cache_directory = Path(cache_directory).expanduser().resolve()
        self.sample_step_km = float(sample_step_km)
        self.mantle_splice_depth_km = float(mantle_splice_depth_km)
        self.crust_qkappa = float(crust_qkappa)
        self.crust_qmu = float(crust_qmu)
        self.mantle_qkappa = float(mantle_qkappa)
        self.mantle_qmu = float(mantle_qmu)
        self._continuation_fingerprint = self._hash_file(self.continuation_model)
        self._generated: dict[str, PathModel] = {}

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _unit_vector(latitude: float, longitude: float) -> tuple[float, float, float]:
        latitude_rad = math.radians(latitude)
        longitude_rad = math.radians(longitude)
        cos_latitude = math.cos(latitude_rad)
        return (
            cos_latitude * math.cos(longitude_rad),
            cos_latitude * math.sin(longitude_rad),
            math.sin(latitude_rad),
        )

    @classmethod
    def _great_circle_points(
        cls,
        source_latitude: float,
        source_longitude: float,
        receiver_latitude: float,
        receiver_longitude: float,
        segment_count: int,
    ) -> list[tuple[float, float]]:
        start = cls._unit_vector(source_latitude, source_longitude)
        end = cls._unit_vector(receiver_latitude, receiver_longitude)
        dot = min(1.0, max(-1.0, sum(a * b for a, b in zip(start, end))))
        angle = math.acos(dot)
        points: list[tuple[float, float]] = []
        for index in range(segment_count):
            fraction = (float(index) + 0.5) / float(segment_count)
            if angle < 1.0e-12:
                vector = start
            else:
                denominator = math.sin(angle)
                start_weight = math.sin((1.0 - fraction) * angle) / denominator
                end_weight = math.sin(fraction * angle) / denominator
                vector = tuple(
                    start_weight * a + end_weight * b for a, b in zip(start, end)
                )
            norm = math.sqrt(sum(value * value for value in vector))
            x, y, z = (value / norm for value in vector)
            latitude = math.degrees(math.asin(min(1.0, max(-1.0, z))))
            longitude = math.degrees(math.atan2(y, x))
            points.append((latitude, longitude))
        return points

    @staticmethod
    def _angular_distance_rad(
        source_latitude: float,
        source_longitude: float,
        receiver_latitude: float,
        receiver_longitude: float,
    ) -> float:
        start = Crust1PathModelProvider._unit_vector(source_latitude, source_longitude)
        end = Crust1PathModelProvider._unit_vector(receiver_latitude, receiver_longitude)
        dot = min(1.0, max(-1.0, sum(a * b for a, b in zip(start, end))))
        return math.acos(dot)

    def _sample_cells(
        self,
        source_latitude: float,
        source_longitude: float,
        receiver_latitude: float,
        receiver_longitude: float,
    ) -> tuple[float, list[dict[str, Any]]]:
        distance_km = (
            self._angular_distance_rad(
                source_latitude,
                source_longitude,
                receiver_latitude,
                receiver_longitude,
            )
            * 6371.0
        )
        segment_count = max(1, int(math.ceil(distance_km / self.sample_step_km)))
        counts: dict[tuple[int, int], int] = {}
        for latitude, longitude in self._great_circle_points(
            source_latitude,
            source_longitude,
            receiver_latitude,
            receiver_longitude,
            segment_count,
        ):
            cell = self.dataset.cell_index(latitude, longitude)
            counts[cell] = counts.get(cell, 0) + 1

        cells: list[dict[str, Any]] = []
        for (latitude_index, longitude_index), count in sorted(counts.items()):
            latitude, longitude = self.dataset.cell_center(
                latitude_index, longitude_index
            )
            cells.append(
                {
                    "latitude_index": latitude_index,
                    "longitude_index": longitude_index,
                    "latitude_center_deg": latitude,
                    "longitude_center_deg": longitude,
                    "sample_count": count,
                    "path_fraction": float(count) / float(segment_count),
                }
            )
        return distance_km, cells

    def _average_layers(self, cells: list[dict[str, Any]]) -> list[dict[str, float | str | int]]:
        layers: list[dict[str, float | str | int]] = []
        for layer_index in range(2, 8):
            average_thickness = 0.0
            property_weight = 0.0
            weighted_vp = 0.0
            weighted_vs = 0.0
            weighted_rho = 0.0
            present_samples = 0
            for cell in cells:
                profile = self.dataset.profile(
                    int(cell["latitude_index"]),
                    int(cell["longitude_index"]),
                )
                path_fraction = float(cell["path_fraction"])
                thickness = max(
                    0.0,
                    float(profile["boundaries"][layer_index])
                    - float(profile["boundaries"][layer_index + 1]),
                )
                average_thickness += path_fraction * thickness
                if thickness <= 1.0e-9:
                    continue
                weight = path_fraction * thickness
                property_weight += weight
                weighted_vp += weight * float(profile["vp"][layer_index])
                weighted_vs += weight * float(profile["vs"][layer_index])
                weighted_rho += weight * float(profile["rho"][layer_index])
                present_samples += int(cell["sample_count"])
            if average_thickness <= 1.0e-6 or property_weight <= 0.0:
                continue
            layers.append(
                {
                    "name": CRUST1_LAYER_NAMES[layer_index],
                    "thickness_km": average_thickness,
                    "vp_km_s": weighted_vp / property_weight,
                    "vs_km_s": weighted_vs / property_weight,
                    "density_g_cm3": weighted_rho / property_weight,
                    "qkappa": self.crust_qkappa,
                    "qmu": self.crust_qmu,
                    "present_sample_count": present_samples,
                }
            )

        mantle_weight = 0.0
        mantle_vp = 0.0
        mantle_vs = 0.0
        mantle_rho = 0.0
        for cell in cells:
            profile = self.dataset.profile(
                int(cell["latitude_index"]),
                int(cell["longitude_index"]),
            )
            weight = float(cell["path_fraction"])
            mantle_weight += weight
            mantle_vp += weight * float(profile["vp"][8])
            mantle_vs += weight * float(profile["vs"][8])
            mantle_rho += weight * float(profile["rho"][8])
        layers.append(
            {
                "name": "uppermost_mantle",
                "thickness_km": 0.0,
                "vp_km_s": mantle_vp / mantle_weight,
                "vs_km_s": mantle_vs / mantle_weight,
                "density_g_cm3": mantle_rho / mantle_weight,
                "qkappa": self.mantle_qkappa,
                "qmu": self.mantle_qmu,
                "present_sample_count": sum(int(cell["sample_count"]) for cell in cells),
            }
        )
        return layers

    def _continuation_rows(self, splice_depth_km: float) -> list[list[float]]:
        try:
            import numpy as np

            values = np.loadtxt(
                self.continuation_model,
                comments="#",
                ndmin=2,
            )
        except Exception as exc:
            raise PathModelError(
                f"Could not read continuation model '{self.continuation_model}': {exc}"
            ) from exc
        if values.shape[1] < 6 or values.shape[0] < 2:
            raise PathModelError(
                "The CRUST1.0 continuation model must have depth, Vp, Vs, "
                "density, Qkappa, and Qmu columns."
            )

        exact = [
            [float(value) for value in row[:6]]
            for row in values
            if abs(float(row[0]) - splice_depth_km) <= 1.0e-8
        ]
        if exact:
            first = exact[-1]
        else:
            lower = None
            upper = None
            for row in values:
                depth = float(row[0])
                if depth < splice_depth_km:
                    lower = row
                elif depth > splice_depth_km:
                    upper = row
                    break
            if lower is None or upper is None:
                raise PathModelError(
                    f"Continuation model does not bracket {splice_depth_km:g} km."
                )
            fraction = (splice_depth_km - float(lower[0])) / (
                float(upper[0]) - float(lower[0])
            )
            first = [splice_depth_km] + [
                float(lower[index])
                + fraction * (float(upper[index]) - float(lower[index]))
                for index in range(1, 6)
            ]
        rows = [first]
        rows.extend(
            [float(value) for value in row[:6]]
            for row in values
            if float(row[0]) > splice_depth_km + 1.0e-8
        )
        return rows

    def _cache_key(
        self,
        source_latitude: float,
        source_longitude: float,
        receiver_latitude: float,
        receiver_longitude: float,
    ) -> str:
        definition = {
            "provider": self.name,
            "algorithm_version": 1,
            "crust1_fingerprint": self.dataset.fingerprint,
            "continuation_fingerprint": self._continuation_fingerprint,
            "source": [round(source_latitude, 7), round(source_longitude, 7)],
            "receiver": [round(receiver_latitude, 7), round(receiver_longitude, 7)],
            "sample_step_km": self.sample_step_km,
            "mantle_splice_depth_km": self.mantle_splice_depth_km,
            "crust_q": [self.crust_qkappa, self.crust_qmu],
            "mantle_q": [self.mantle_qkappa, self.mantle_qmu],
            "water_and_ice": "excluded",
        }
        encoded = json.dumps(definition, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def model_for_path(
        self,
        *,
        source_latitude: float,
        source_longitude: float,
        receiver_latitude: float,
        receiver_longitude: float,
        receiver_id: str,
    ) -> PathModel:
        cache_key = self._cache_key(
            source_latitude,
            source_longitude,
            receiver_latitude,
            receiver_longitude,
        )
        cached = self._generated.get(cache_key)
        if cached is not None:
            return cached

        safe_receiver = re.sub(r"[^A-Za-z0-9_.-]+", "_", receiver_id).strip("_")
        safe_receiver = safe_receiver or "receiver"
        stem = f"{safe_receiver}_{cache_key[:16]}"
        model_path = self.cache_directory / f"{stem}.nd"
        metadata_path = self.cache_directory / f"{stem}.json"
        if model_path.is_file() and model_path.stat().st_size > 0 and metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                result = PathModel(model_path, metadata_path, cache_key, metadata)
                self._generated[cache_key] = result
                return result
            except Exception:
                pass

        distance_km, cells = self._sample_cells(
            source_latitude,
            source_longitude,
            receiver_latitude,
            receiver_longitude,
        )
        layers = self._average_layers(cells)
        moho_depth_km = sum(
            float(layer["thickness_km"])
            for layer in layers
            if layer["name"] != "uppermost_mantle"
        )
        splice_depth_km = max(self.mantle_splice_depth_km, moho_depth_km + 1.0)
        continuation = self._continuation_rows(splice_depth_km)

        rows: list[list[float]] = []
        depth = 0.0
        for layer in layers:
            if layer["name"] == "uppermost_mantle":
                rows.append(
                    [
                        depth,
                        float(layer["vp_km_s"]),
                        float(layer["vs_km_s"]),
                        float(layer["density_g_cm3"]),
                        float(layer["qkappa"]),
                        float(layer["qmu"]),
                    ]
                )
                break
            properties = [
                float(layer["vp_km_s"]),
                float(layer["vs_km_s"]),
                float(layer["density_g_cm3"]),
                float(layer["qkappa"]),
                float(layer["qmu"]),
            ]
            rows.append([depth, *properties])
            depth += float(layer["thickness_km"])
            rows.append([depth, *properties])
        rows.extend(continuation)

        metadata = {
            "provider": self.name,
            "algorithm_version": 1,
            "description": (
                "Path-length average of named CRUST1.0 solid layers. Layer "
                "thickness includes zero thickness where absent; Vp, Vs, and "
                "density are thickness-weighted where present. Water and ice "
                "are excluded. CRUST1 uppermost mantle is used to the deep-model splice."
            ),
            "cache_key": cache_key,
            "receiver_id": receiver_id,
            "source": {
                "latitude_deg": float(source_latitude),
                "longitude_deg": float(source_longitude),
            },
            "receiver": {
                "latitude_deg": float(receiver_latitude),
                "longitude_deg": float(receiver_longitude),
            },
            "great_circle_distance_km": distance_km,
            "sample_step_km": self.sample_step_km,
            "sample_count": sum(int(cell["sample_count"]) for cell in cells),
            "sampled_cells": cells,
            "layers": layers,
            "mean_moho_depth_km": moho_depth_km,
            "mantle_splice_depth_km": splice_depth_km,
            "crust1_directory": str(self.dataset.directory),
            "crust1_sha256": self.dataset.fingerprint,
            "continuation_model": str(self.continuation_model),
            "continuation_sha256": self._continuation_fingerprint,
            "model_path": str(model_path),
        }
        self.cache_directory.mkdir(parents=True, exist_ok=True)
        model_text = [
            "# PyFocal CRUST1.0 great-circle path average",
            f"# receiver={receiver_id} cache_key={cache_key}",
            "# depth_km vp_km_s vs_km_s density_g_cm3 qkappa qmu",
        ]
        model_text.extend(
            " ".join(
                (
                    f"{row[0]:10.4f}",
                    f"{row[1]:10.5f}",
                    f"{row[2]:10.5f}",
                    f"{row[3]:10.5f}",
                    f"{row[4]:10.1f}",
                    f"{row[5]:10.1f}",
                )
            )
            for row in rows
        )
        # Concurrent depth workers must never see a partially written model.
        _atomic_write_text(model_path, "\n".join(model_text) + "\n", encoding="ascii")
        _atomic_write_text(
            metadata_path,
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        result = PathModel(model_path, metadata_path, cache_key, metadata)
        self._generated[cache_key] = result
        return result

    def provenance(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "crust1_directory": str(self.dataset.directory),
            "crust1_sha256": self.dataset.fingerprint,
            "continuation_model": str(self.continuation_model),
            "continuation_sha256": self._continuation_fingerprint,
            "cache_directory": str(self.cache_directory),
            "sample_step_km": self.sample_step_km,
            "mantle_splice_depth_km": self.mantle_splice_depth_km,
            "water_and_ice": "excluded",
            "generated_models": [
                {
                    "cache_key": model.cache_key,
                    "model_path": str(model.path),
                    "metadata_path": str(model.metadata_path),
                    "receiver_id": model.metadata.get("receiver_id"),
                }
                for model in sorted(
                    self._generated.values(),
                    key=lambda item: str(item.metadata.get("receiver_id", "")),
                )
            ],
        }
