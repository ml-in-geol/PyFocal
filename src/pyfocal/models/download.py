from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pyfocal.paths import default_runs_root

from .event import SeismicEvent


@dataclass(slots=True)
class DownloadRequest:
    event: SeismicEvent
    provider: str
    network: str = "*"
    station: str = "*"
    location: str = "*"
    channel: str = "BH*"
    before_origin_s: int = 120
    after_origin_s: int = 900
    min_epicentral_distance_deg: float = 0.0
    max_epicentral_distance_deg: float = 180.0
    output_root: Path = field(default_factory=default_runs_root)
