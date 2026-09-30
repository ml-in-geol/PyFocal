#!/usr/bin/env python3
"""Run a full MT inversion from a saved grid search and its fixed shifts."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services import InversionEngine


def _request_from_config(config: dict[str, object]) -> InversionRequest:
    event_data = config["event"]
    event = SeismicEvent(
        event_id=str(event_data["event_id"]),
        origin_time=datetime.fromisoformat(str(event_data["origin_time"])),
        latitude=float(event_data["latitude"]),
        longitude=float(event_data["longitude"]),
        depth_km=float(event_data["depth_km"]),
        magnitude=float(event_data["magnitude"]),
        place=str(event_data["place"]),
    )
    return InversionRequest(
        event=event,
        event_root=Path(str(config["event_root"])).expanduser().resolve(),
        method=str(config.get("method", "grid_search")),
        velocity_model=str(config.get("velocity_model", "ak135")),
        frequency_band=str(config.get("frequency_band", "")),
        extra_options=dict(config.get("extra_options", {})),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inversion_dir",
        type=Path,
        help="Directory containing config.json, results.json, and window_index.json.",
    )
    args = parser.parse_args()
    inversion_dir = args.inversion_dir.expanduser().resolve()
    config_path = inversion_dir / "config.json"
    results_path = inversion_dir / "results.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    grid = payload.get("grid_search", payload)
    alignment = grid.get("surface_time_alignment", {})
    shifts = {
        (str(item["station"]), str(item["window"])): float(item["shift_s"])
        for item in alignment.get("best_solution_shifts", [])
        if isinstance(item, dict)
        and item.get("station")
        and item.get("window")
    }
    selected = {
        (str(item["station"]), str(item["window"]))
        for item in grid.get("used_windows", [])
        if isinstance(item, dict)
        and item.get("station")
        and item.get("window")
    }
    if not selected:
        raise RuntimeError("The saved grid result contains no selected windows.")
    if set(shifts) != selected:
        missing = sorted(selected - set(shifts))
        raise RuntimeError(
            "The saved grid result does not contain fixed shifts for every "
            f"selected window: {missing}"
        )

    engine = InversionEngine()
    result = engine.run_aligned_full_moment_tensor(
        _request_from_config(config),
        inversion_dir,
        window_shifts=shifts,
        selected_windows=selected,
        progress=print,
    )
    result["channel_selection"] = {
        "correlation_threshold": None,
        "selected_channel_count": len(selected),
        "removed_channel_count": 0,
        "removed_channels": [],
        "alignment_source": (
            "Saved best-DC per-channel waveform-correlation shifts; only "
            "synthetic Green's functions are shifted."
        ),
    }
    payload["appraisal_full_moment_tensor"] = result
    temporary = results_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(results_path)
    print(json.dumps(result, indent=2))
    print(results_path)


if __name__ == "__main__":
    main()
