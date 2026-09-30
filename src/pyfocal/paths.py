from __future__ import annotations

import os
from pathlib import Path


def default_runs_root(source_checkout: Path | None = None) -> Path:
    """Return the single canonical PyFocal run root."""
    configured = os.environ.get("PYFOCAL_RUNS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()

    checkout = (
        Path(source_checkout).expanduser().resolve()
        if source_checkout is not None
        else Path(__file__).resolve().parents[2]
    )
    if (checkout / "pyproject.toml").is_file():
        return (checkout / "pyfocal_runs").resolve()
    return (Path.home() / "PyFocalRuns").resolve()


def default_cache_root() -> Path:
    """Return the canonical cache directory used by optional GUI resources."""
    configured = os.environ.get("PYFOCAL_CACHE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.home() / ".cache" / "pyfocal").resolve()
