from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .event import SeismicEvent


@dataclass(slots=True)
class InversionRequest:
    event: SeismicEvent
    event_root: Path
    method: str
    velocity_model: str = "ak135"
    frequency_band: str = "0.02-0.08"
    extra_options: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class InversionResult:
    status: str
    summary: str
    moment_tensor: dict[str, float] | None = None
    output_file: Path | None = None
