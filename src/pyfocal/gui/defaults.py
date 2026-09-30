from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from pyfocal.paths import default_cache_root, default_runs_root
from pyfocal.services.path_models import discover_crust1_directory


def _first_directory(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        expanded = candidate.expanduser()
        if expanded.is_dir():
            return expanded.resolve()
    return None


def _installed_pyfk_model() -> Path | None:
    configured = os.environ.get("PYFOCAL_PYFK_MODEL", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path.resolve()

    try:
        packaged = Path(
            str(resources.files("pyfocal").joinpath("data/velocity/crust1_cus_mean.nd"))
        )
        if packaged.is_file():
            return packaged.resolve()
    except Exception:
        pass

    source_checkout = Path(__file__).resolve().parents[3]
    candidate = source_checkout / "models" / "velocity" / "crust1_cus_mean.nd"
    return candidate.resolve() if candidate.is_file() else None


def _default_runs_root() -> Path:
    return default_runs_root()


def _default_instaseis_database() -> Path | None:
    configured = os.environ.get("PYFOCAL_INSTASEIS_DB", "").strip()
    candidates = [Path(configured)] if configured else []
    candidates.extend(
        [
            Path.home()
            / "Documents"
            / "instaseis_databases"
            / "cus_mean_1d_2s_database",
            Path.home() / ".cache" / "pyfocal" / "instaseis",
        ]
    )
    return _first_directory(candidates)


def _default_crust1_directory() -> Path | None:
    try:
        return discover_crust1_directory()
    except Exception:
        return None


@dataclass(frozen=True)
class GUIPathDefaults:
    runs_root: Path
    instaseis_database: Path | None
    pyfk_model: Path | None
    crust1_directory: Path | None
    path_model_cache: Path


def discover_gui_path_defaults() -> GUIPathDefaults:
    """Resolve optional local resources without making them startup requirements."""
    return GUIPathDefaults(
        runs_root=_default_runs_root(),
        instaseis_database=_default_instaseis_database(),
        pyfk_model=_installed_pyfk_model(),
        crust1_directory=_default_crust1_directory(),
        path_model_cache=default_cache_root() / "path_models",
    )
