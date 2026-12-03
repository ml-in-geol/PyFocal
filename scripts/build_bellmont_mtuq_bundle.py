#!/usr/bin/env python3
"""Export the original native MTUQ Bellmont benchmark as a standalone ZIP.

Runtime inputs/results stay out of Git. This builder only reads the original
benchmark and copies its frozen inputs; it never reruns or alters that project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def seal(bundle, archive):
    files = sorted(p for p in bundle.rglob("*") if p.is_file()
                   and "__pycache__" not in p.parts and p.name != "SHA256SUMS")
    (bundle / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bundle).as_posix()}\n"
        for p in files), encoding="utf-8")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in files + [bundle / "SHA256SUMS"]:
            handle.write(path, arcname=(Path(bundle.name) / path.relative_to(bundle)).as_posix())
    print(f"Bundle: {bundle}\nZIP: {archive}\nFiles: {len(files) + 1}; bytes: {archive.stat().st_size}")


def build(benchmark, destination, figures=None):
    bundle = destination / "bellmont2012_mtuq"
    if bundle.exists():
        raise FileExistsError(f"Refusing to replace existing bundle: {bundle}")
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "bellmont2012_mtuq.zip"
    if archive.exists():
        raise FileExistsError(f"Refusing to replace existing archive: {archive}")
    shutil.copytree(ROOT / "examples/bellmont_mtuq", bundle,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    comparison = load(benchmark / "comparison.json")
    index = load(benchmark / "pyfocal/window_index.json")
    manifest = load(benchmark / "shared_channels.json")
    lookup = {(c["station"], c["phase"]): c for c in manifest}
    phases = ("Regional_z", "Regional_r", "Regional_t")
    stations = []
    for key, entry in sorted(index.items()):
        meta = entry["meta"]
        channels = []
        for phase in phases:
            relative = Path("data/windows") / key / f"{phase}.sac"
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            source = benchmark / "pyfocal/windows" / key / f"{phase}.sac"
            shutil.copyfile(source, target)
            channel = lookup[key, phase]
            channels.append({k: v for k, v in channel.items()
                             if k not in {"station", "distance_deg", "distance_km", "azimuth_deg", "weight", "objective_weight"}}
                            | {"path": relative.as_posix()})
        weights = [lookup[key, p]["weight"] for p in phases]
        if not all(w == weights[0] for w in weights):
            raise ValueError(f"Not station-balanced: {key}")
        stations.append(dict(station=key, latitude=meta["station_latitude_deg"],
                             longitude=meta["station_longitude_deg"], distance_deg=meta["distance_deg"],
                             distance_km=meta["distance_km"], azimuth_deg=meta["azimuth_deg"],
                             amplitude_weight=weights[0], channels=channels))
    dump(bundle / "stations.json", stations)
    event = load(ROOT / "pyfocal_runs/events/20121120T232822_nm609594/metadata/event.json")
    dump(bundle / "event.json", event)
    keys = ("event_id", "station_count", "channel_count", "depth_km", "units", "period_range_s",
            "frequency_range_hz", "fit_sample_rate_hz", "rayleigh_reference_velocity_km_s",
            "love_reference_velocity_km_s", "window_before_reference_s", "window_after_reference_s",
            "processing", "trace_weighting")
    settings = {k: comparison[k] for k in keys}
    settings.update(grid_step_deg=5, low_cc_pruning=False, polarities=False,
                    alignment="native per-component raw signed waveform CC",
                    maximum_shift_s=10, padding="zero outside unshifted window",
                    scalar_moment="analytically profiled positive global M0 per DC",
                    moment_tensor_order="Mrr,Mtt,Mpp,Mrt,Mrp,Mtp (up-south-east)")
    dump(bundle / "settings.json", settings)
    dump(bundle / "reference/expected.json", {
        "reference_created_utc": comparison["created_utc"], "solution": comparison["mtuq"],
        "mtuq_commit": comparison["mtuq_commit"],
        "versions": {k: v for k, v in comparison["versions"].items() if k != "pyfocal"},
        "provenance": "Frozen observations and native MTUQ reference from the original matched Bellmont 2012 comparison.",
        "validation": "Reproduction checks objective, source and all 120 channel shifts/CC/VR; not a ground-truth mechanism."})
    shutil.copyfile(benchmark / "mtuq_channel_fits.json", bundle / "reference/channel_fits.json")
    (bundle / "patches").mkdir()
    shutil.copyfile(benchmark / "mtuq_level2_support_fix.patch", bundle / "patches/mtuq_level2_support_fix.patch")
    if figures:
        rerun = load(figures / "results.json")
        for key in ("strike_deg", "dip_deg", "rake_deg"):
            if rerun["solution"][key] != comparison["mtuq"][key]:
                raise ValueError("Reference figures do not show the original source.")
        if (rerun["station_count"], rerun["channel_count"]) != (40, 120):
            raise ValueError("Reference figures use different observations.")
        dump(bundle / "reference/reproduction_check.json", {
            "created_utc": rerun["created_utc"], "versions": rerun["versions"],
            "solution": rerun["solution"], "checks": rerun["checks"],
            "description": "Standalone native MTUQ rerun; source and all 120 channel shifts, CC and VR checked against the original reference."})
        for name in ("mechanism.png", *(f"waveform_fits_{i}.png" for i in range(1, 5))):
            shutil.copyfile(figures / name, bundle / "reference" / name)
    seal(bundle, archive)
    return bundle, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "pyfocal_runs/validation/bellmont_mtuq_20260930")
    parser.add_argument("--destination", type=Path, required=True, help="New export parent directory")
    parser.add_argument("--figures", type=Path, help="Verified standalone rerun figure directory")
    args = parser.parse_args()
    build(args.benchmark.resolve(), args.destination.resolve(), args.figures.resolve() if args.figures else None)


if __name__ == "__main__":
    main()
