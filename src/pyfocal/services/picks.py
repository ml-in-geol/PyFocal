from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyfocal.models import SeismicEvent


P_PICK_SCHEMA_VERSION = 1
P_PICK_FILENAME = "p_picks.json"


@dataclass(frozen=True)
class AutomaticPPick:
    time_relative_origin_s: float
    characteristic_value: float
    threshold_on: float
    threshold_off: float
    sta_window_s: float
    lta_window_s: float
    frequency_band_hz: tuple[float, float]
    search_window_s: tuple[float, float]
    method: str = "recursive_sta_lta"


def _utc_text(origin_time: datetime, relative_time_s: float) -> str:
    from datetime import timedelta

    origin = origin_time
    if origin.tzinfo is None:
        origin = origin.replace(tzinfo=timezone.utc)
    else:
        origin = origin.astimezone(timezone.utc)
    return (origin + timedelta(seconds=float(relative_time_s))).isoformat()


class PPickStore:
    """Persist reviewed P picks and reproducible automatic suggestions."""

    def __init__(self, event_root: Path, event: SeismicEvent) -> None:
        self.event_root = Path(event_root).expanduser().resolve()
        self.event = event
        self.path = self.event_root / "picks" / P_PICK_FILENAME
        self.payload = self._load()

    def _empty_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P_PICK_SCHEMA_VERSION,
            "event_id": self.event.event_id,
            "origin_time": self.event.origin_time.isoformat(),
            "updated_utc": None,
            "stations": {},
        }

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return self._empty_payload()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return self._empty_payload()
        if not isinstance(payload, dict) or not isinstance(
            payload.get("stations"), dict
        ):
            return self._empty_payload()
        payload.setdefault("schema_version", P_PICK_SCHEMA_VERSION)
        payload.setdefault("event_id", self.event.event_id)
        payload.setdefault("origin_time", self.event.origin_time.isoformat())
        return payload

    def station(self, station: str) -> dict[str, Any]:
        stations = self.payload.setdefault("stations", {})
        entry = stations.setdefault(
            station,
            {
                "preferred_source": "taup",
                "taup": None,
                "automatic": None,
                "manual": None,
            },
        )
        return entry

    def set_suggestions(
        self,
        station: str,
        *,
        taup_time_s: float | None,
        automatic: AutomaticPPick | None,
    ) -> None:
        entry = self.station(station)
        entry["taup"] = self._pick_value(taup_time_s, method="taup")
        entry["automatic"] = (
            {
                **asdict(automatic),
                "time_utc": _utc_text(
                    self.event.origin_time,
                    automatic.time_relative_origin_s,
                ),
            }
            if automatic is not None
            else None
        )
        self.save()

    def set_manual(self, station: str, time_relative_origin_s: float) -> None:
        entry = self.station(station)
        entry["manual"] = self._pick_value(
            time_relative_origin_s,
            method="manual",
        )
        entry["preferred_source"] = "manual"
        self.save()

    def set_preferred_source(self, station: str, source: str) -> None:
        source = source.strip().lower()
        if source not in {"manual", "automatic", "taup"}:
            raise ValueError(f"Unsupported P-pick source: {source}")
        entry = self.station(station)
        if not isinstance(entry.get(source), dict):
            raise ValueError(f"No {source} P pick is available for {station}.")
        entry["preferred_source"] = source
        self.save()

    def clear_manual(self, station: str) -> None:
        entry = self.station(station)
        entry["manual"] = None
        entry["preferred_source"] = (
            "taup" if isinstance(entry.get("taup"), dict) else "automatic"
        )
        self.save()

    def preferred(self, station: str) -> tuple[float, str] | None:
        entry = self.payload.get("stations", {}).get(station)
        if not isinstance(entry, dict):
            return None
        source = str(entry.get("preferred_source", "taup")).strip().lower()
        value = entry.get(source)
        if not isinstance(value, dict):
            return None
        time_s = value.get("time_relative_origin_s")
        try:
            time_s = float(time_s)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(time_s):
            return None
        return time_s, source

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.payload, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def _pick_value(
        self,
        time_relative_origin_s: float | None,
        *,
        method: str,
    ) -> dict[str, Any] | None:
        if time_relative_origin_s is None:
            return None
        value = float(time_relative_origin_s)
        if not math.isfinite(value):
            return None
        return {
            "time_relative_origin_s": value,
            "time_utc": _utc_text(self.event.origin_time, value),
            "method": method,
        }


def load_preferred_p_picks(
    event_root: Path,
) -> dict[str, dict[str, Any]]:
    """Read preferred picks without requiring a GUI-side event object."""
    path = Path(event_root) / "picks" / P_PICK_FILENAME
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    stations = payload.get("stations", {}) if isinstance(payload, dict) else {}
    preferred: dict[str, dict[str, Any]] = {}
    if not isinstance(stations, dict):
        return preferred
    for station, entry in stations.items():
        if not isinstance(entry, dict):
            continue
        source = str(entry.get("preferred_source", "taup")).strip().lower()
        value = entry.get(source)
        if not isinstance(value, dict):
            continue
        try:
            time_s = float(value["time_relative_origin_s"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(time_s):
            preferred[str(station)] = {
                "time_relative_origin_s": time_s,
                "source": source,
                "time_utc": value.get("time_utc"),
            }
    return preferred


def suggest_p_pick_sta_lta(
    trace: object,
    origin_time: object,
    predicted_time_s: float,
    *,
    search_before_s: float = 20.0,
    search_after_s: float = 20.0,
    freqmin_hz: float = 0.5,
    freqmax_hz: float = 8.0,
    sta_window_s: float = 0.5,
    lta_window_s: float = 5.0,
    threshold_on: float = 3.5,
    threshold_off: float = 1.0,
) -> AutomaticPPick | None:
    """Suggest an observed P onset on a velocity trace near a TauP prediction."""
    try:
        import numpy as np
        from obspy.signal.trigger import recursive_sta_lta, trigger_onset
    except Exception:
        return None

    work = trace.copy()
    try:
        delta = float(work.stats.delta)
        npts = int(work.stats.npts)
    except Exception:
        return None
    if delta <= 0.0 or npts < 16:
        return None

    nyquist = 0.5 / delta
    upper = min(float(freqmax_hz), 0.8 * nyquist)
    lower = min(float(freqmin_hz), 0.5 * upper)
    if lower <= 0.0 or upper <= lower:
        return None
    try:
        work.detrend("demean")
        work.detrend("linear")
        work.taper(max_percentage=0.05, type="hann")
        work.filter(
            "bandpass",
            freqmin=lower,
            freqmax=upper,
            corners=2,
            zerophase=True,
        )
    except Exception:
        return None

    data = np.asarray(work.data, dtype=float)
    if not np.isfinite(data).all():
        return None
    nsta = max(1, int(round(float(sta_window_s) / delta)))
    nlta = max(nsta + 1, int(round(float(lta_window_s) / delta)))
    if nlta >= len(data):
        return None
    characteristic = recursive_sta_lta(data, nsta, nlta)
    triggers = trigger_onset(
        characteristic,
        float(threshold_on),
        float(threshold_off),
    )
    start_offset = float(work.stats.starttime - origin_time)
    minimum = float(predicted_time_s) - max(0.0, float(search_before_s))
    maximum = float(predicted_time_s) + max(0.0, float(search_after_s))
    candidates: list[tuple[float, int]] = []
    for onset_index, _offset_index in triggers:
        onset_index = int(onset_index)
        time_s = start_offset + onset_index * delta
        if minimum <= time_s <= maximum:
            candidates.append((time_s, onset_index))
    if not candidates:
        return None
    time_s, onset_index = min(
        candidates,
        key=lambda item: (abs(item[0] - float(predicted_time_s)), item[0]),
    )
    return AutomaticPPick(
        time_relative_origin_s=float(time_s),
        characteristic_value=float(characteristic[onset_index]),
        threshold_on=float(threshold_on),
        threshold_off=float(threshold_off),
        sta_window_s=float(sta_window_s),
        lta_window_s=float(lta_window_s),
        frequency_band_hz=(float(lower), float(upper)),
        search_window_s=(float(minimum), float(maximum)),
    )
