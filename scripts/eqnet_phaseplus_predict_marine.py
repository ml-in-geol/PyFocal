#!/usr/bin/env python3
"""Run the official EQNet PhaseNet+ checkpoint on staged miniSEED files.

This adapter intentionally has no PyFocal imports so it can run in a separate
Python environment containing PyTorch.  It uses EQNet's model, preprocessing,
peak detector, and polarity extraction directly.
"""

from __future__ import annotations

import argparse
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


def _predict(args, device_name):
    sys.path.insert(0, str(args.eqnet_root))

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
    try:
        with torch.serialization.safe_globals([Namespace]):
            checkpoint = torch.load(
                str(args.checkpoint),
                map_location="cpu",
                weights_only=True,
            )
    except TypeError:
        checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()

    rows = []
    probability_output_dir = args.output.parent / (args.output.stem + "_probabilities")
    probability_output_dir.mkdir(parents=True, exist_ok=True)
    import numpy as np
    torch.set_num_threads(2)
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
            station = str(meta["station_id"][0][0])
            np.savez_compressed(probability_output_dir / (station + ".npz"),
                phase_probabilities=phase_scores[0, :, :, 0].cpu().numpy(),
                polarity_probabilities=polarity_scores[0, :, :, 0].cpu().numpy(),
                begin_time=str(meta["begin_time"][0]), dt_s=float(dt[0]),
                phase_order=np.array(["noise", "P", "S"]), polarity_order=np.array(["unknown", "up", "down"]))
            for item in picks[0]:
                item["source_file"] = source_file
                index = int(item["phase_index"])
                lo, hi = max(0, index-3), min(nt, index+3)
                delta = polarity_scores[0, 1, lo:hi, 0] - polarity_scores[0, 2, lo:hi, 0]
                selected = lo + int(torch.argmax(torch.abs(delta)).item())
                item["polarity_sample_index"] = selected
                for channel, label in enumerate(["unknown", "up", "down"]):
                    item["polarity_probability_" + label] = float(polarity_scores[0, channel, selected, 0])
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
        "polarity_sample_index", "polarity_probability_unknown", "polarity_probability_up", "polarity_probability_down",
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
    metadata = {
        "model": "EQNet PhaseNet+",
        "checkpoint": str(args.checkpoint.resolve()),
        "eqnet_root": str(args.eqnet_root.resolve()),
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
    parser.add_argument("--eqnet-root", type=Path, required=True)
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

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch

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
