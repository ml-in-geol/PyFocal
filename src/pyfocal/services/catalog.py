from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone

import requests

from pyfocal.models import EventQuery, SeismicEvent


class CatalogClient(ABC):
    @abstractmethod
    def search_events(self, query: EventQuery) -> list[SeismicEvent]:
        raise NotImplementedError


class USGSCatalogClient(CatalogClient):
    BASE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

    def __init__(self, timeout_s: int = 20) -> None:
        self.timeout_s = timeout_s

    def search_events(self, query: EventQuery) -> list[SeismicEvent]:
        params = {
            "format": "geojson",
            "starttime": self._format_fdsn_time(query.start_time),
            "endtime": self._format_fdsn_time(query.end_time),
            "minmagnitude": query.min_magnitude,
            "maxmagnitude": query.max_magnitude,
            "mindepth": query.min_depth_km,
            "maxdepth": query.max_depth_km,
            "minlatitude": query.min_latitude,
            "maxlatitude": query.max_latitude,
            "minlongitude": query.min_longitude,
            "maxlongitude": query.max_longitude,
            "limit": query.limit,
            "orderby": "time",
        }

        resp = requests.get(self.BASE_URL, params=params, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()

        events: list[SeismicEvent] = []
        for feature in data.get("features", []):
            props = feature.get("properties", {})
            coords = feature.get("geometry", {}).get("coordinates", [0.0, 0.0, 0.0])
            timestamp_ms = props.get("time", 0)
            origin_time = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).replace(
                tzinfo=None
            )
            events.append(
                SeismicEvent(
                    event_id=str(feature.get("id", "unknown")),
                    origin_time=origin_time,
                    latitude=float(coords[1]),
                    longitude=float(coords[0]),
                    depth_km=float(coords[2]),
                    magnitude=float(props.get("mag", 0.0) or 0.0),
                    place=str(props.get("place", "Unknown")),
                )
            )

        return events

    @staticmethod
    def _format_fdsn_time(value: datetime) -> str:
        """Serialize an instant for FDSN without discarding its time of day."""
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value.isoformat(timespec="seconds")
