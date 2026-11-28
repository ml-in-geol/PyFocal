from __future__ import annotations

import json
from pathlib import Path


def normalize_waveform_unit(text: str | None) -> str:
    raw = (text or "").strip().upper()
    if raw in {"DISP", "DISPLACEMENT"}:
        return "DISP"
    if raw in {"VEL", "VELOCITY"}:
        return "VEL"
    if raw in {"ACC", "ACCELERATION"}:
        return "ACC"
    return "DISP"


def waveform_unit_to_kind(text: str | None) -> str:
    return {
        "DISP": "displacement",
        "VEL": "velocity",
        "ACC": "acceleration",
    }[normalize_waveform_unit(text)]


def read_waveform_unit_from_event_root(event_root: Path) -> str | None:
    meta = event_root / "waveforms" / "processing.json"
    if not meta.exists():
        return None
    try:
        payload = json.loads(meta.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    unit = payload.get("response_output")
    if not isinstance(unit, str):
        return None
    raw = unit.strip().upper()
    if raw not in {
        "DISP",
        "DISPLACEMENT",
        "VEL",
        "VELOCITY",
        "ACC",
        "ACCELERATION",
    }:
        return None
    return normalize_waveform_unit(raw)


def convert_trace_units(tr, from_unit: str, to_unit: str):
    src = normalize_waveform_unit(from_unit)
    dst = normalize_waveform_unit(to_unit)
    if src == dst:
        return tr.copy()

    w = tr.copy()
    derivative_order = {"DISP": 0, "VEL": 1, "ACC": 2}
    order_delta = derivative_order[dst] - derivative_order[src]
    for _ in range(max(order_delta, 0)):
        w.differentiate(method="gradient")
    for _ in range(max(-order_delta, 0)):
        w.integrate(method="cumtrapz")
    if getattr(w.stats, "sac", None) is not None:
        w.stats.sac.kuser0 = dst
    return w


def convert_stream_units(st, from_unit: str, to_unit: str):
    src = normalize_waveform_unit(from_unit)
    dst = normalize_waveform_unit(to_unit)
    if src == dst:
        return st.copy()
    from obspy import Stream

    out = Stream()
    for tr in st:
        try:
            out.append(convert_trace_units(tr, src, dst))
        except Exception as exc:
            raise ValueError(f"Could not convert {tr.id} from {src} to {dst}: {exc}") from exc
    return out
