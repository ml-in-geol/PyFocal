#!/usr/bin/env python3
"""Download, validate and compare OBS noise corrections; never run an inversion.

This is a custom linear spectral pilot, not an implementation of ATaCR. All
corrected exports remain exploratory. Run --help for cached/offline operation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def cached_request(output, label, url, offline=False):
    """URL-keyed raw cache; a failed response never replaces a usable file."""
    digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    path = output / f"{label}_{digest}"
    if path.is_file() and path.stat().st_size:
        return path
    if offline:
        raise FileNotFoundError(f"Offline cache miss: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {url}")
                with temporary.open("wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
            if temporary.stat().st_size == 0:
                raise RuntimeError(f"Empty download: {url}")
            temporary.replace(path)
            return path
        except Exception:
            if temporary.exists():
                temporary.unlink()
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError("Unreachable")


def resolve_windows(config):
    from obspy import UTCDateTime
    origin = UTCDateTime(config["event"]["origin_time"])
    windows = {
        "training": tuple(UTCDateTime(v) for v in config["training"]),
        "validation": tuple(UTCDateTime(v) for v in config["validation"]),
        "event": tuple(origin + float(v) for v in config["event_context_seconds"]),
    }
    if not windows["training"][0] < windows["training"][1] < windows["validation"][0] < windows["validation"][1] < windows["event"][0] < origin < windows["event"][1]:
        raise ValueError("Require disjoint ordered training, validation and event-context windows")
    fs = float(config["sample_rate"])
    lo, hi = config["spectral"]["frequency_bounds"]
    if not 0 < lo < hi < fs / 2:
        raise ValueError("Spectral frequency bounds must lie strictly below Nyquist")
    corners = config["response_prefilter_hz"]
    if len(corners) != 4 or not 0 < corners[0] < corners[1] < corners[2] < corners[3] < fs / 2:
        raise ValueError("Response prefilter must have four increasing corners below Nyquist")
    if any(not 0 < 1 / b < 1 / a < fs / 2 for a, b in config["period_bands_s"]):
        raise ValueError("Period bands must have ascending periods and fit below Nyquist")
    return origin, windows


def download_station(config, output, station, offline=False):
    origin, windows = resolve_windows(config)
    cache = output / "raw" / station
    query = dict(net=config["network"], sta=station, loc=config.get("location", "--"), cha=",".join(config["channels"].values()))
    provider = config["provider"].rstrip("/")
    inventory_query = dict(query, starttime=str(windows["training"][0]), endtime=str(windows["event"][1]), level="response", format="xml")
    inv_url = provider + "/fdsnws/station/1/query?" + urllib.parse.urlencode(inventory_query)
    paths = {"inventory": str(cached_request(cache, "stations.xml", inv_url, offline))}
    urls = {"inventory": inv_url}
    for label, (start, end) in windows.items():
        url = provider + "/fdsnws/dataselect/1/query?" + urllib.parse.urlencode(dict(query, starttime=str(start), endtime=str(end)))
        paths[label] = str(cached_request(cache, label + ".mseed", url, offline))
        urls[label] = url
        print(f"  {station} {label}: {Path(paths[label]).stat().st_size:,} bytes", flush=True)
    write_json(cache / "sources.json", {"urls": urls, "files": paths, "sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in paths.items()}})
    return paths


def discover_stations(config, output, offline=False):
    """Resolve all stations exposing the requested four channels at event time."""
    from obspy import read_inventory
    origin, windows = resolve_windows(config)
    params = dict(net=config["network"], sta="*", loc=config.get("location", "--"), cha=",".join(config["channels"].values()), starttime=str(origin), endtime=str(origin+1), level="channel", format="xml")
    url = config["provider"].rstrip("/") + "/fdsnws/station/1/query?" + urllib.parse.urlencode(params)
    path = cached_request(output/"raw"/"discovery", "channels.xml", url, offline)
    inventory = read_inventory(str(path))
    wanted = set(config["channels"].values())
    stations = sorted({station.code for network in inventory for station in network if wanted.issubset({channel.code for channel in station})})
    if not stations:
        raise ValueError("No stations expose all requested reference channels")
    return stations


def calibrate_window(path, inventory, config):
    """Reject gaps; deconvolve each reference to VEL or Pa; align common UTC grid."""
    import numpy as np
    from obspy import read, UTCDateTime
    stream = read(path)
    gaps = stream.get_gaps()
    if gaps:
        raise ValueError(f"Gaps/overlaps in {path}: {gaps}")
    stream.merge(method=0, fill_value=None)
    fs = float(config["sample_rate"])
    calibrated = {}
    records = []
    for key, channel in config["channels"].items():
        selected = stream.select(channel=channel)
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one {channel}, found {len(selected)} in {path}")
        trace = selected[0].copy()
        if np.ma.isMaskedArray(trace.data) and np.ma.count_masked(trace.data):
            raise ValueError(f"Masked/gapped channel {trace.id}")
        if abs(trace.stats.sampling_rate - fs) > 1e-8:
            raise ValueError(f"{trace.id}: configured sample rate {fs} != native {trace.stats.sampling_rate}; select matching channels")
        response = inventory.get_response(trace.id, trace.stats.starttime)
        if inventory.get_response(trace.id, trace.stats.endtime) is not response:
            raise ValueError(f"{trace.id}: instrument-response epoch changes within a data window")
        units = response.instrument_sensitivity.input_units.upper().replace(" ", "")
        if key == "P" and units not in {"PA", "PASCAL", "PASCALS"}:
            raise ValueError(f"Pressure channel {trace.id} metadata units are {units}, expected Pa")
        trace.detrend("linear")
        trace.remove_response(inventory=inventory, output="DEF" if key == "P" else "VEL", pre_filt=tuple(config["response_prefilter_hz"]), water_level=None, zero_mean=True, taper=True, taper_fraction=.01)
        if not np.all(np.isfinite(trace.data)):
            raise ValueError(f"Nonfinite response-corrected data in {trace.id}")
        channel_metadata = inventory.select(network=trace.stats.network, station=trace.stats.station, location=trace.stats.location, channel=trace.stats.channel, time=trace.stats.starttime)[0][0][0]
        if key == "Z" and abs(float(channel_metadata.dip) + 90.) > .5:
            raise ValueError(f"{trace.id}: vertical dip {channel_metadata.dip} is not verified positive-up")
        records.append(dict(key=key, id=trace.id, azimuth_deg=float(channel_metadata.azimuth), dip_deg=float(channel_metadata.dip), original_start=str(trace.stats.starttime), original_end=str(trace.stats.endtime), native_sample_rate=fs, output_units="Pa" if key == "P" else "m/s"))
        calibrated[key] = trace
    start = UTCDateTime(math.ceil(max(t.stats.starttime.timestamp for t in calibrated.values()) * fs) / fs)
    end = min(t.stats.endtime for t in calibrated.values())
    npts = int(math.floor((end - start) * fs)) + 1
    if npts <= 4:
        raise ValueError("No shared reference interval")
    arrays = {}
    for key, trace in calibrated.items():
        trace.interpolate(fs, method="lanczos", starttime=start, npts=npts, a=20)
        arrays[key] = np.asarray(trace.data, dtype=float)
    return arrays, start, records


def filter_band(data, sample_rate, periods):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [1 / periods[1], 1 / periods[0]], btype="bandpass", fs=sample_rate, output="sos")
    return sosfiltfilt(sos, data)


def rms(data):
    import numpy as np
    return float(np.sqrt(np.mean(np.square(data))))


def correlation(a, b):
    import numpy as np
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None


def export_variant(config, output, station, variant, data, start, coordinates, provenance):
    """Separate calibrated SAC event roots, never promoted to a default inversion."""
    import numpy as np
    from obspy import Trace, UTCDateTime
    from obspy.core import AttribDict
    from obspy.io.sac.util import get_sac_reftime, obspy_to_sac_header
    from obspy.geodetics import gps2dist_azimuth
    root = output / "candidate_events" / variant
    processed = root / "waveforms" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    event = dict(config["event"])
    event["origin_time"] = UTCDateTime(event["origin_time"]).datetime.replace(tzinfo=timezone.utc).isoformat()
    trace = Trace(np.asarray(data, dtype=np.float32))
    trace.stats.network = config["network"]
    trace.stats.station = station
    trace.stats.location = "" if config.get("location", "--") == "--" else config["location"]
    trace.stats.channel = config["channels"]["Z"]
    trace.stats.sampling_rate = config["sample_rate"]
    trace.stats.starttime = start
    trace.stats.sac = AttribDict(obspy_to_sac_header(trace.stats, keep_sac_header=False))
    distance, az, baz = gps2dist_azimuth(event["latitude"], event["longitude"], coordinates["latitude"], coordinates["longitude"])
    trace.stats.sac.update(dict(o=float(UTCDateTime(event["origin_time"]) - get_sac_reftime(trace.stats.sac)), evla=event["latitude"], evlo=event["longitude"], evdp=event["depth_km"], stla=coordinates["latitude"], stlo=coordinates["longitude"], stel=coordinates["elevation"], dist=distance/1000, az=az, baz=baz, gcarc=distance/(6371000*np.pi/180), kuser0="VEL"))
    trace.write(str(processed / f"{trace.stats.network}.{station}.--.{trace.stats.channel}.sac"), format="SAC")
    write_json(root / "metadata" / "event.json", event)
    processing_path = root / "waveforms" / "processing.json"
    previous = json.loads(processing_path.read_text()) if processing_path.exists() else {}
    station_provenance = previous.get("station_provenance", {})
    station_provenance[station] = provenance
    write_json(processing_path, {"station_provenance": station_provenance, "response_output": "VEL", "noise_correction_variant": variant, "status": "exploratory_requires_signal_transfer_review", "original_data_preserved": True, "provenance": provenance, "inversion_caution": "Noise subtraction may alter earthquake amplitude, phase or polarity. Corrected observations may require identically processed synthetic H/P/Z. Water layer and seafloor receiver response are not validated by this workflow."})


def injection_tests(model, sample_rate, npts, origin_index, periods, vertical_noise_rms, reference_noise_rms):
    """Stress tests, not an estimate of the unknown real event transfer function."""
    import numpy as np
    x = (np.arange(npts) - origin_index) / sample_rate
    results = []
    for short, long in periods:
        period = math.sqrt(short * long)
        packet = np.cos(2*np.pi*x/period) * np.exp(-.5*((x-150)/(2*period))**2)
        vertical = packet * max(vertical_noise_rms, 1e-20) * 5
        for leakage in (0., .5, 1., 2.):
            references = {}
            for i, name in enumerate(model.reference_names):
                # Phase and amplitude are illustrative, in units of local background RMS.
                shifted = np.cos(2*np.pi*x/period + (np.pi/2 if name == "P" else i*np.pi/4)) * np.exp(-.5*((x-150)/(2*period))**2)
                references[name] = shifted * reference_noise_rms[name] * 5 * leakage
            corrected = model.apply(vertical, references).corrected
            keep = np.abs(x-150) < 4*period
            results.append(dict(period_min_s=short, period_max_s=long, reference_leakage_in_noise_rms_units=leakage, corrected_to_injected_rms=rms(corrected[keep])/rms(vertical[keep]), correlation=correlation(corrected[keep], vertical[keep])))
    return results


def run_station(config, output, station, paths):
    import numpy as np
    from obspy import read_inventory
    from obspy.geodetics import gps2dist_azimuth
    from pyfocal.services.obs_noise import fit_noise_model
    from obs_noise_reporting import plot_station_diagnostics
    origin, windows = resolve_windows(config)
    inventory = read_inventory(paths["inventory"])
    arrays = {}; starts = {}; calibration = {}
    for label in ("training", "validation", "event"):
        arrays[label], starts[label], calibration[label] = calibrate_window(paths[label], inventory, config)
    fs = config["sample_rate"]
    z_id = next(r["id"] for r in calibration["event"] if r["key"] == "Z")
    coordinates = inventory.get_coordinates(z_id, origin)
    distance = gps2dist_azimuth(config["event"]["latitude"], config["event"]["longitude"], coordinates["latitude"], coordinates["longitude"])[0] / 1000
    depth = max(0., -coordinates["elevation"])
    model_options = dict(config["spectral"])
    extended_max = model_options.pop("pressure_max_frequency")
    model_options["frequency_bounds"] = tuple(model_options["frequency_bounds"])
    model_options["water_depth_m"] = depth
    variant_modes = {"tilt": ("tilt", False), "compliance": ("pressure", False), "combined": ("combined", False), "pressure_extended": ("pressure", True), "combined_extended": ("combined", True)}
    response_edge = max(int(config["spectral"]["segment_seconds"]*fs/2), int(300*fs))
    train = {k:v[response_edge:-response_edge] for k,v in arrays["training"].items()}
    valid = arrays["validation"]; event = arrays["event"]
    refs = lambda a: {key: value for key, value in a.items() if key != "Z"}
    models = {}; validation_variants = {"baseline": valid["Z"]}; event_variants = {"baseline": event["Z"]}; sensitivity = {}; injections = {}
    station_dir = output / "stations" / station
    station_dir.mkdir(parents=True, exist_ok=True)
    for variant, (mode, extended) in variant_modes.items():
        options = dict(model_options, mode=mode, exploratory_pressure=extended, pressure_max_frequency=extended_max if extended else None)
        model = fit_noise_model(train["Z"], refs(train), fs, **options)
        models[variant] = model
        model.save(station_dir / (variant + ".npz"))
        validation_variants[variant] = model.apply(valid["Z"], refs(valid)).corrected
        event_variants[variant] = model.apply(event["Z"], refs(event)).corrected
        half = len(train["Z"]) // 2
        split_outputs = []
        for sl in (slice(0, half), slice(half, None)):
            split = fit_noise_model(train["Z"][sl], {k:v[sl] for k,v in refs(train).items()}, fs, **options)
            split_outputs.append(split.apply(event["Z"], refs(event)).corrected)
        sensitivity[variant] = split_outputs
        injections[variant] = injection_tests(model, fs, len(event["Z"]), float(origin-starts["event"])*fs, config["period_bands_s"], rms(train["Z"]), {k:rms(v) for k,v in refs(train).items()})
        print(f"  {station} fitted {variant}", flush=True)
    # Both deconvolution and learned convolution edges are excluded from metrics/exports.
    edge = max(int(config["spectral"]["segment_seconds"]*fs/2), int(300*fs))
    if len(valid["Z"]) <= 2*edge:
        raise ValueError("Held-out noise window too short for correction edge guards")
    inner = slice(edge, -edge)
    times = np.arange(len(event["Z"]))/fs + float(starts["event"] - origin)
    display = (times >= config["display_seconds"][0]) & (times <= config["display_seconds"][1])
    valid_event = (np.arange(len(times)) >= edge) & (np.arange(len(times)) < len(times)-edge)
    if not np.all(valid_event[display]):
        raise ValueError("Event context too short: display includes correction boundaries")
    band_metrics = []
    for periods in config["period_bands_s"]:
        signal_window = [max(0., distance/8-10), min(600., max(distance/2.5+60, 4*periods[1]))]
        signal = (times >= signal_window[0]) & (times <= signal_window[1])
        b0 = filter_band(valid["Z"], fs, periods)[inner]
        e0 = filter_band(event["Z"], fs, periods)[signal]
        for variant in event_variants:
            vb = filter_band(validation_variants[variant], fs, periods)[inner]
            eb = filter_band(event_variants[variant], fs, periods)[signal]
            row = dict(signal_window_seconds=signal_window, station=station, period_min_s=periods[0], period_max_s=periods[1], variant=variant, holdout_reduction_db=20*math.log10(rms(b0)/max(rms(vb),1e-30)), holdout_rms_before=rms(b0), holdout_rms_after=rms(vb), event_rms_before=rms(e0), event_rms_after=rms(eb), event_rms_ratio=rms(eb)/max(rms(e0),1e-30), event_correlation=correlation(e0,eb), apparent_event_to_holdout_rms=rms(eb)/max(rms(vb),1e-30))
            if variant in sensitivity:
                a,b=(filter_band(v,fs,periods)[signal] for v in sensitivity[variant]); row.update(training_split_difference_fraction=rms(a-b)/max(rms(e0),1e-30),training_split_correlation=correlation(a,b))
            flags = []
            if row["holdout_reduction_db"] < -0.1: flags.append("heldout_noise_increased")
            if row["holdout_reduction_db"] < 3: flags.append("less_than_3db_noise_reduction")
            if row.get("training_split_difference_fraction",0) > .2: flags.append("sensitive_to_training_interval")
            if row["event_correlation"] is None or row["event_correlation"] < .9 or not .8 <= row["event_rms_ratio"] <= 1.2: flags.append("event_waveform_changed_review_signal_transfer")
            row["flags"] = flags
            row["noise_validation_status"] = "candidate_noise_reduction_only" if row["holdout_reduction_db"] >= 3 and row.get("training_split_difference_fraction",0) <= .2 else "not_supported_for_this_station_band"
            row["inversion_approved"] = False
            band_metrics.append(row)
    provenance = dict(config=str(output/"config.json"),report=str(station_dir/"report.json"),raw_sources=str(output/"raw"/station/"sources.json"),vertical_units="m/s",pressure_units="Pa",alignment="native 1-Hz channels interpolated on shared integer UTC-second grid with Lanczos a=20",edge_guard_samples=edge, fit_training_interval_utc=[str(starts["training"]+response_edge/fs), str(starts["training"]+(len(arrays["training"]["Z"])-response_edge-1)/fs)], export_interval_seconds=[float(times[valid_event][0]),float(times[valid_event][-1])])
    report = dict(station=station,distance_km=distance,water_depth_m=depth,status="exploratory_no_automatic_inversion_acceptance",calibration=calibration,windows={k:[str(a),str(b)] for k,(a,b) in windows.items()},model_diagnostics={k:v.diagnostics() for k,v in models.items()},band_metrics=band_metrics,injection_stress_tests=injections,injection_note="Z-only injection preservation is automatic for fixed-reference subtraction. Shared H/P scenarios are illustrative stress tests in background-RMS units, not a physical source model or proof of real-event retention.",event_signal_window_note="Arrival window extends to at least four longest-period cycles in each band; see band_metrics.signal_window_seconds",provenance=provenance)
    write_json(station_dir/"report.json", report)
    np.savez_compressed(station_dir/"event_variants.npz",time_s=times,valid_event=valid_event,**event_variants)
    for variant,data in event_variants.items():
        export_variant(config,output,station,variant,data[valid_event],starts["event"]+np.flatnonzero(valid_event)[0]/fs,coordinates,provenance)
    plot_station_diagnostics(station_dir, station, times, event_variants, band_metrics, models)
    return dict(station=station,distance_km=distance,time_s=times,variants=event_variants,band_metrics=band_metrics,report=str(station_dir/"report.json"))


def snapshot_run(output, config):
    """Save exact workflow sources and library versions beside cached inputs."""
    import importlib.metadata
    import platform
    import shutil
    snapshot = output / "source_snapshot"
    relative_paths = ["scripts/run_obs_noise_workflow.py", "scripts/obs_noise_reporting.py", "src/pyfocal/services/obs_noise.py"]
    hashes = {}
    for relative in relative_paths:
        source = ROOT / relative
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        hashes[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    for relative in ("src/pyfocal/__init__.py", "src/pyfocal/services/__init__.py"):
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("", encoding="utf-8")
    write_json(snapshot / "examples/marine_iguana/fernandina_obs.json", config)
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "obspy", "matplotlib"):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = "unavailable"
    write_json(output / "run_manifest.json", dict(code_sha256=hashes, versions=versions, configuration_sha256=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(), source_snapshot=str(snapshot), generated_utc=datetime.now(timezone.utc).isoformat()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"examples/marine_iguana/fernandina_obs.json")
    parser.add_argument("--output",type=Path,default=ROOT/"downloads/MarineIGUANA/us7000m3wt/obs_workflow")
    parser.add_argument("--stations",help="Override station list with comma-separated codes, or all for network discovery")
    parser.add_argument("--offline",action="store_true",help="Require URL-keyed raw cache; no network requests")
    parser.add_argument("--download-only",action="store_true")
    args=parser.parse_args(argv)
    config=json.loads(args.config.read_text()); output=args.output.expanduser().resolve()
    if args.stations and args.stations.lower() != "all": config["stations"]=[v.strip() for v in args.stations.split(",") if v.strip()]
    resolve_windows(config); output.mkdir(parents=True,exist_ok=True)
    if not config["stations"]: raise ValueError("At least one station must be selected")
    if args.stations and args.stations.lower() == "all": config["stations"] = discover_stations(config, output, args.offline)
    if (output/"config.json").exists():
        old=json.loads((output/"config.json").read_text())
        if old!=config: raise ValueError("Output contains a different configuration; use a new --output directory")
    write_json(output/"config.json",config)
    snapshot_run(output,config)
    write_json(output/"run_status.json",dict(status="running",started_utc=datetime.now(timezone.utc).isoformat()))
    records=[]; failures={}; raw={}
    for station in config["stations"]:
        print(f"Station {station}",flush=True)
        try:
            paths=download_station(config,output,station,args.offline); raw[station]=paths
            if not args.download_only: records.append(run_station(config,output,station,paths))
        except Exception as exc:
            import traceback
            failures[station]=f"{type(exc).__name__}: {exc}"; traceback.print_exc()
    if records:
        from obs_noise_reporting import plot_network_sections
        plot_network_sections(output,records)
    summary=dict(status="partial_failure" if failures else "downloaded" if args.download_only else "completed_exploratory",stations_succeeded=list(raw) if args.download_only else [r["station"] for r in records],failures=failures,reports=[r["report"] for r in records],generated_utc=datetime.now(timezone.utc).isoformat(),interpretation="Held-out noise reduction is not proof of recovered earthquake signal. All variants are research candidates; none is automatically accepted for inversion.")
    write_json(output/"run_status.json",summary)
    write_json(output/"summary.json",dict(summary,band_metrics=[m for r in records for m in r["band_metrics"]]))
    print(json.dumps(summary,indent=2),flush=True)
    return 1 if failures else 0


if __name__=="__main__":
    raise SystemExit(main())
