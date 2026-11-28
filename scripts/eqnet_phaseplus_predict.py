#!/usr/bin/env python3
"""Run the official EQNet PhaseNet+ checkpoint on staged miniSEED files.

This adapter intentionally has no PyFocal imports so it can run in a separate
Python environment containing PyTorch.  It uses EQNet's model, preprocessing,
peak detector, and polarity extraction directly.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import sys
from argparse import Namespace
from pathlib import Path


def _device_name(requested, torch):
    if requested != "auto":
        return requested
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_checkpoint(path, torch):
    safe_globals = getattr(getattr(torch, "serialization", None), "safe_globals", None)
    if not callable(safe_globals) or "weights_only" not in inspect.signature(torch.load).parameters:
        raise RuntimeError(
            "Upgrade PyTorch in the EQNet environment to a version supporting "
            "torch.serialization.safe_globals and torch.load(weights_only=True)."
        )
    with safe_globals([Namespace]):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def _predict(args, device_name):
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    from eqnet.data import SeismicTraceIterableDataset
    from eqnet.models.phasenet_plus import build_model
    from eqnet.utils import detect_peaks, extract_picks

    dataset = SeismicTraceIterableDataset(
        data_path="./",
        data_list=str(args.data_list),
        format="mseed",
        dataset="seismic_trace",
        training=False,
        sampling_rate=float(args.sampling_rate),
        highpass_filter=float(args.highpass_hz),
        min_nt=1024,
        min_nx=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=0,
        drop_last=False,
    )

    device = torch.device(device_name)
    model = build_model(backbone="unet", in_channels=1, out_channels=3)
    checkpoint = _load_checkpoint(args.checkpoint, torch)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()

    rows = []
    with torch.inference_mode():
        for meta in loader:
            output = model(meta)
            nt = int(meta["nt"][0].item())
            nx = int(meta["nx"][0].item())
            phase_scores = torch.softmax(
                output["phase"][:, :, :nt, :nx],
                dim=1,
            )
            polarity_scores = torch.softmax(
                output["polarity"][:, :, :nt, :nx],
                dim=1,
            )
            dt = meta.get("dt_s", torch.tensor([1.0 / args.sampling_rate]))
            top_scores, top_indices = detect_peaks(
                phase_scores,
                vmin=float(args.min_phase_probability),
                kernel=128,
                dt=float(dt.min().item()),
            )
            picks = extract_picks(
                top_indices,
                top_scores,
                file_name=meta["file_name"],
                station_id=meta["station_id"],
                begin_time=meta.get("begin_time"),
                begin_time_index=meta.get("begin_time_index"),
                dt=dt,
                vmin=float(args.min_phase_probability),
                phases=["P", "S"],
                polarity_score=polarity_scores,
                waveform=None,
            )
            source_file = str(meta["file_name"][0])
            for item in picks[0]:
                item["source_file"] = source_file
                rows.append(item)

    columns = [
        "station_id",
        "phase_index",
        "phase_time",
        "phase_score",
        "phase_type",
        "dt_s",
        "phase_polarity",
        "source_file",
    ]
    table = pd.DataFrame(rows)
    if table.empty:
        table = pd.DataFrame(columns=columns)
    else:
        table.sort_values(
            ["station_id", "phase_time", "phase_type"],
            inplace=True,
        )
        for column in columns:
            if column not in table:
                table[column] = None
        table = table[columns]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = {
        "model": "EQNet PhaseNet+",
        "checkpoint_sha256": digest.hexdigest(),
        "checkpoint": str(args.checkpoint.resolve()),
        "eqnet_root": str(args.eqnet_root) if args.eqnet_root else None,
        "device": str(device),
        "sampling_rate_hz": float(args.sampling_rate),
        "highpass_hz": float(args.highpass_hz),
        "minimum_phase_probability": float(args.min_phase_probability),
        "pick_count": int(len(table)),
        "input_file_count": int(len(dataset.data_list)),
        "polarity_score_definition": "P(up)-P(down)",
    }
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eqnet-root", type=Path,
        help="Optional EQNet source checkout. Uses the installed eqnet package by default.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
    parser.add_argument("--sampling-rate", type=float, default=100.0)
    parser.add_argument("--highpass-hz", type=float, default=0.0)
    parser.add_argument("--min-phase-probability", type=float, default=0.1)
    args = parser.parse_args()

    if args.eqnet_root is not None:
        args.eqnet_root = args.eqnet_root.expanduser().resolve()
        if not (args.eqnet_root / "eqnet").is_dir():
            parser.error(f"--eqnet-root must contain the eqnet package: {args.eqnet_root}")
        sys.path.insert(0, str(args.eqnet_root))
    if importlib.util.find_spec("eqnet") is None:
        parser.error(
            "EQNet is unavailable in this interpreter. Install EQNet or specify its "
            "checkout with --eqnet-root (PYFOCAL_EQNET_ROOT in PyFocal workflows)."
        )
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        parser.error(
            "PyTorch is required in the EQNet interpreter. Set PYFOCAL_EQNET_PYTHON "
            "to the Python executable in your EQNet environment."
        )

    device = _device_name(args.device, torch)
    try:
        metadata = _predict(args, device)
    except Exception:
        if device == "cpu":
            raise
        print(
            f"EQNet prediction failed on {device}; retrying on CPU.",
            file=sys.stderr,
        )
        metadata = _predict(args, "cpu")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
