#!/usr/bin/env python3
"""Cache new, isolated broadband inputs for the nine original IL candidates."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import requests
from obspy import Stream, UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from pyfocal.models import DownloadRequest, SeismicEvent
from pyfocal.services.download import WaveformDownloader
from pyfocal.utils.project_layout import ensure_event_layout, write_event_metadata
import run_wabash_20141008_polarity as picking


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT/"pyfocal_runs/validation/illinois_candidates_20261020"
EVENTS = [
    ("nm609594", "2012 Bellmont"), ("nm60114087", "2016 New Grand Chain"),
    ("nm606701", "2008 May Bellmont"), ("us6000lnhy", "2023 Standard"),
    ("nm60179177", "2017 Bellmont"), ("nm60562761", "2023 Waltonville"),
    ("nm60606081", "2025 Lerna"), ("usb000ksfx", "2013 Lyons"),
    ("nm606744", "2008 July Bellmont"),
]


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def fetch_event(event_id, cache):
    if cache.exists():
        payload = json.loads(cache.read_text())
    else:
        response = requests.get("https://earthquake.usgs.gov/fdsnws/event/1/query",
                                params={"eventid": event_id, "format": "geojson"}, timeout=45)
        response.raise_for_status()
        payload = response.json()
        write_json(cache, payload)
    lon, lat, depth = payload["geometry"]["coordinates"]
    prop = payload["properties"]
    event = SeismicEvent(event_id, datetime.fromtimestamp(prop["time"]/1000., timezone.utc),
                         lat, lon, depth, prop["mag"], prop["place"])
    return event, payload


def preferred_channels(inventory, event, radius_km):
    sites = {}
    for net in inventory:
        for sta in net:
            distance = gps2dist_azimuth(event.latitude, event.longitude, sta.latitude, sta.longitude)[0]/1000.
            if distance >= radius_km:
                continue
            groups = {}
            for channel in sta:
                if channel.code[:2] in {"BH", "HH"}:
                    groups.setdefault((channel.location_code, channel.code[:2]), set()).add(channel.code[-1])
            for (location, family), components in groups.items():
                if not ("Z" in components and ({"N", "E"} <= components or {"1", "2"} <= components)):
                    continue
                item = dict(network=net.code, station=sta.code, location=location, family=family,
                            distance_km=distance, latitude=sta.latitude, longitude=sta.longitude)
                key = (0 if family == "BH" else 1, {"00": 0, "": 1, "10": 2}.get(location, 3), location)
                sites.setdefault((net.code, sta.code), []).append((key, item))
    return sorted([min(options, key=lambda item: item[0])[1] for options in sites.values()],
                  key=lambda item: item["distance_km"])


def build_taup(output):
    from obspy.taup.taup_create import build_taup_model
    import numpy as np

    source = ROOT/"models/velocity/crust1_cus_mean.nd"
    destination = output/"cus_mean_1d.nd"
    model_path = destination.with_suffix(".npz")
    if model_path.exists():
        return model_path
    values = np.loadtxt(source)
    lines = []
    for index, row in enumerate(values):
        if index and row[0] == values[index-1, 0]:
            previous = values[index-1]
            if abs(row[0]-41.6257) < .001:
                lines.append("mantle")
            elif previous[2] > 0 and row[2] == 0:
                lines.append("outer-core")
            elif previous[2] == 0 and row[2] > 0:
                lines.append("inner-core")
        lines.append(" ".join(f"{value:.8g}" for value in row))
    destination.write_text("\n".join(lines)+"\n")
    build_taup_model(str(destination), output_folder=str(output), verbose=False)
    return model_path


def stage_event(event, output, radius_km, client):
    root = ensure_event_layout(output/"data", event)
    write_event_metadata(root, event)
    ready = root/"staging_complete.json"
    if ready.exists():
        cached = json.loads(ready.read_text())
        if cached["maximum_distance_km"] != radius_km:
            raise RuntimeError("Cached station radius differs; use a new output directory.")
        return root, cached
    origin = UTCDateTime(event.origin_time)
    start, end = origin-120., origin+300.
    metadata_path = root/"metadata/broadband_query.xml"
    if metadata_path.exists():
        inventory = read_inventory(str(metadata_path))
    else:
        inventory = client.get_stations(latitude=event.latitude, longitude=event.longitude,
            maxradius=kilometers2degrees(radius_km), channel="BH?,HH?", starttime=start, endtime=end, level="channel")
        inventory.write(str(metadata_path), format="STATIONXML")
    selected = preferred_channels(inventory, event, radius_km)
    write_json(root/"metadata/selected_broadbands.json", selected)
    merged = Stream()
    combined_inventory = None
    outcomes = []
    downloader = WaveformDownloader()
    req = DownloadRequest(event=event, provider="https://service.earthscope.org", before_origin_s=120,
                          after_origin_s=300, output_root=output/"data")
    for number, item in enumerate(selected, 1):
        net, sta, loc, family = (item[key] for key in ("network", "station", "location", "family"))
        label = f"{net}.{sta}.{loc or '--'}.{family}"
        cache = root/"waveforms/raw/stations"/label
        cache.mkdir(parents=True, exist_ok=True)
        waveform, stationxml = cache/"waveforms.mseed", cache/"response.xml"
        try:
            if waveform.exists() and stationxml.exists():
                stream = read(str(waveform)); response = read_inventory(str(stationxml))
            else:
                stream = client.get_waveforms(net, sta, loc, family+"?", start, end)
                response = client.get_stations(network=net, station=sta, location=loc, channel=family+"?",
                    starttime=start, endtime=end, level="response")
                stream.write(str(waveform), format="MSEED")
                response.write(str(stationxml), format="STATIONXML")
            stream.merge(method=0, fill_value=None)
            if any(hasattr(trace.data, "mask") and trace.data.mask.any() for trace in stream):
                raise ValueError("Telemetry gaps/conflicting overlaps; no gap filling allowed")
            if len(stream) != 3:
                raise ValueError(f"Expected one complete triplet, found {len(stream)} traces")
            if any(trace.stats.starttime > origin-100 or trace.stats.endtime < origin+150 for trace in stream):
                raise ValueError("Insufficient continuous time coverage")
            count = downloader._process_and_write_sac(stream, response, req, root/"waveforms/processed")
            if count != 3:
                raise ValueError(f"Only {count}/3 response-corrected components were saved")
            merged += stream
            combined_inventory = response if combined_inventory is None else combined_inventory+response
            outcome = item | {"status": "ok", "processed_count": count}
        except Exception as exc:
            outcome = item | {"status": "failed", "error": str(exc)}
        outcomes.append(outcome)
        print(f"{event.event_id} [{number}/{len(selected)}] {label}: {outcome['status']}", flush=True)
        write_json(root/"download_qc.json", outcomes)
    if not merged:
        raise RuntimeError("No complete broadband data could be downloaded and processed")
    merged.write(str(root/"waveforms/raw/waveforms.mseed"), format="MSEED")
    combined_inventory.write(str(root/"waveforms/raw/stations.xml"), format="STATIONXML")
    # Each station call writes metadata separately. Preserve an event-wide rejection log.
    summary = dict(event_id=event.event_id, event_root=str(root), queried_sites=len(selected),
                   available_sites=sum(row["status"] == "ok" for row in outcomes), maximum_distance_km=radius_km,
                   response_output="DISP", before_origin_s=120, after_origin_s=300)
    write_json(ready, summary)
    return root, summary


def pick_event(root, taup_model, checkpoint):
    destination = root/"polarity"
    if (destination/"picking_complete.json").exists():
        return json.loads((destination/"picking_complete.json").read_text())
    data_list, manifest = picking.stage_eqnet_inputs(root, before_origin_s=20, after_origin_s=110)
    picks_path = root/"polarity/eqnet/all_picks.csv"
    picking.run_eqnet(eqnet_python=picking.EQNET_PYTHON, eqnet_root=picking.EQNET_ROOT,
                     checkpoint=checkpoint, data_list=data_list, output=picks_path,
                     highpass_hz=0., device="cpu", force=False)
    observations, qc = picking.select_polarities(root, manifest, picks_path,
        taup_model_name=str(taup_model), maximum_pick_residual_s=5., minimum_phase_probability=.3,
        minimum_polarity_confidence=.5, minimum_snr=2.)
    # The requested threshold is strict, rather than >= 0.5.
    observations = [item for item in observations if abs(item.polarity_score) > .5 and item.distance_km < 250.]
    accepted = {item.station for item in observations}
    for row in qc:
        if row["station"] not in accepted and row.get("accepted"):
            row.update(accepted=False, rejection_reason="strict polarity-score/radius threshold")
    write_json(destination/"accepted_polarities.json", [asdict(item) for item in observations])
    write_json(destination/"polarity_qc.json", qc)
    picking.plot_pick_qc(qc, destination/"polarity_pick_qc.png")
    summary = dict(accepted_count=len(observations), station_count=len(manifest), taup_model=str(taup_model),
                   maximum_pick_residual_s=5., minimum_phase_probability=.3, minimum_onset_snr=2.,
                   absolute_polarity_score_strictly_greater_than=.5, maximum_distance_km=250.,
                   inputs="Original raw counts; metadata vertical sign correction; no instrument deconvolution")
    write_json(destination/"picking_complete.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--events", default="", help="Optional comma-separated subset")
    parser.add_argument("--radius-km", type=float, default=250.)
    parser.add_argument("--skip-polarities", action="store_true")
    args = parser.parse_args()
    output = args.output.expanduser().resolve(); output.mkdir(parents=True, exist_ok=True)
    client = Client("https://service.earthscope.org", timeout=25)
    taup_model = build_taup(output)
    checkpoint = ROOT/"pyfocal_runs/cache/eqnet/PhaseNet-Plus-v1-model_99.pth"
    selected = set(args.events.split(",")) if args.events else None
    statuses = []
    for event_id, label in EVENTS:
        if selected and event_id not in selected:
            continue
        try:
            event, detail = fetch_event(event_id, output/"catalog"/f"{event_id}.geojson")
            print(f"\nStaging {label}: {event.origin_time.isoformat()}, depth {event.depth_km:g} km", flush=True)
            root, status = stage_event(event, output, args.radius_km, client)
            if not args.skip_polarities:
                status["polarity"] = pick_event(root, taup_model, checkpoint)
            status.update(status="ready", label=label,
                          catalog_has_mechanism=any(key in detail["properties"].get("products", {})
                                                   for key in ("moment-tensor", "focal-mechanism")))
        except Exception as exc:
            status = dict(event_id=event_id, label=label, status="failed", error=str(exc))
            print(f"Staging failed: {event_id}: {exc}", flush=True)
        statuses.append(status)
        write_json(output/"staging_status.json", statuses)


if __name__ == "__main__":
    main()
