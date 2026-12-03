from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class EventQuery:
    start_time: datetime
    end_time: datetime
    min_magnitude: float = 0.0
    max_magnitude: float = 10.0
    min_depth_km: float = 0.0
    max_depth_km: float = 700.0
    min_latitude: float = -90.0
    max_latitude: float = 90.0
    min_longitude: float = -180.0
    max_longitude: float = 180.0
    limit: int = 100


@dataclass(slots=True)
class SeismicEvent:
    event_id: str
    origin_time: datetime
    latitude: float
    longitude: float
    depth_km: float
    magnitude: float
    place: str
    catalog_search: dict[str, object] | None = None

    @property
    def event_key(self) -> str:
        return f"{self.origin_time.strftime('%Y%m%dT%H%M%S')}_{self.event_id}"
