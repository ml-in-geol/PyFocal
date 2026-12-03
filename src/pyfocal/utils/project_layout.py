from __future__ import annotations

import json
from datetime import datetime
from dataclasses import asdict
from pathlib import Path

from pyfocal.models import SeismicEvent


def ensure_event_layout(output_root: Path, event: SeismicEvent) -> Path:
    event_root = output_root / "events" / event.event_key
    for subdir in [
        "metadata",
        "waveforms/raw",
        "waveforms/processed",
        "inversion/logs",
    ]:
        (event_root / subdir).mkdir(parents=True, exist_ok=True)
    return event_root


def write_event_metadata(event_root: Path, event: SeismicEvent) -> None:
    metadata_path = event_root / "metadata" / "event.json"
    payload = asdict(event)
    payload["origin_time"] = event.origin_time.isoformat()
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_event_metadata(event_root: Path) -> SeismicEvent | None:
    metadata_path = event_root / "metadata" / "event.json"
    if not metadata_path.is_file():
        return None
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        criteria = payload.get("catalog_search")
        return SeismicEvent(
            event_id=str(payload["event_id"]),
            origin_time=datetime.fromisoformat(str(payload["origin_time"])),
            latitude=float(payload["latitude"]),
            longitude=float(payload["longitude"]),
            depth_km=float(payload["depth_km"]),
            magnitude=float(payload["magnitude"]),
            place=str(payload.get("place", "Unknown")),
            catalog_search=criteria if isinstance(criteria, dict) else None,
        )
    except Exception:
        return None
