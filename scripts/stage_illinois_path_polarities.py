#!/usr/bin/env python3
"""Audit old signs and rerun PhaseNet+ on BB and unused short-period records."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time

import numpy as np
from obspy import Stream, UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from pyfocal.services.forward import load_pyfk_model
from pyfocal.services.path_models import Crust1PathModelProvider, discover_crust1_directory
from pyfocal.services.path_rays import first_p_ray
from pyfocal.services.polarity import PolarityObservation
from pyfocal.services.polarity_inputs import canonical_polarity_stream, vertical_polarity_sign
from pyfocal.utils.project_layout import ensure_event_layout, read_event_metadata, write_event_metadata
from stage_illinois_candidates import DEFAULT_OUTPUT as PREVIOUS, EVENTS, ROOT, write_json
import run_wabash_20141008_polarity as picking

DEFAULT_OUTPUT = ROOT/'pyfocal_runs/validation/illinois_crust1_polarity_20261020'


def provider(output):
    return Crust1PathModelProvider(discover_crust1_directory(), ROOT/'models/velocity/crust1_cus_mean.nd',
                                  output/'path_models', sample_step_km=10., mantle_splice_depth_km=60.)


def path_ray(models, event, latitude, longitude, station, depth=None):
    distance, azimuth, _ = gps2dist_azimuth(event.latitude, event.longitude, latitude, longitude)
    path = models.model_for_path(source_latitude=event.latitude, source_longitude=event.longitude,
        receiver_latitude=latitude, receiver_longitude=longitude, receiver_id=station)
    ray = first_p_ray(load_pyfk_model(path.path), event.depth_km if depth is None else depth,
                      kilometers2degrees(distance/1000.))
    return ray | dict(distance_km=distance/1000., distance_deg=kilometers2degrees(distance/1000.),
                      azimuth_deg=azimuth, model_path=str(path.path), latitude=latitude, longitude=longitude)


def response_inventory(client, event, directory):
    path = directory/'response.xml'
    if path.exists():
        return read_inventory(str(path))
    origin = UTCDateTime(event.origin_time)
    for attempt in range(3):
        try:
            inventory = client.get_stations(latitude=event.latitude, longitude=event.longitude,
                maxradius=kilometers2degrees(250.), channel='EH?,SH?,EL?,SL?,EP?,SP?,DH?,DL?,GH?,GL?',
                starttime=origin-20., endtime=origin+100., level='response')
            inventory.write(str(path), format='STATIONXML')
            return inventory
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.)


def old_sign_audit(old, inventory, origin):
    raw = read(str(old/'waveforms/raw/waveforms.mseed'))
    accepted = {row['station'] for row in json.loads((old/'polarity/accepted_polarities.json').read_text())}
    rows = []
    for row in json.loads((old/'polarity/eqnet/input_manifest.json').read_text()):
        seed = f"{row['network']}.{row['station_code']}.{row['location']}.{row['vertical_channel']}"
        audit = dict(station=row['station'], seed_id=seed, previously_accepted=row['station'] in accepted)
        try:
            dip = float(inventory.get_orientation(seed, origin)['dip'])
            response = inventory.get_response(seed, origin)
            gain = float(response.instrument_sensitivity.value)
            expected = vertical_polarity_sign(dip, gain)
            recorded = (-1 if row.get('vertical_sign_flipped_to_positive_up') else 1)*(-1 if row.get('vertical_response_sign_flipped') else 1)
            original = raw.select(id=seed).copy(); original.merge(method=0, fill_value=None)
            staged = read(row['input_file']).select(channel=row['vertical_channel'])[0]
            source = original[0]
            start, end = max(source.stats.starttime, staged.stats.starttime), min(source.stats.endtime, staged.stats.endtime)
            before, after = source.slice(start, end), staged.slice(start, end)
            count = min(before.stats.npts, after.stats.npts)
            x, y = np.asarray(before.data[:count], float), np.asarray(after.data[:count], float)
            x -= x.mean(); y -= y.mean()
            denominator = float(np.linalg.norm(x)*np.linalg.norm(y))
            correlation = float(x@y/denominator) if denominator > 0. else None
            audit.update(dip_deg=dip, sensitivity=gain, expected_sign=expected, recorded_sign=recorded,
                original_vs_staged_correlation=correlation,
                sign_mismatch=recorded != expected or (correlation is not None and expected*correlation < .999),
                waveform_sign_verifiable=correlation is not None,
                response_stage_gains=[stage.stage_gain for stage in response.response_stages])
        except Exception as exc:
            audit.update(sign_mismatch=None, error=str(exc))
        rows.append(audit)
    return rows


def prepare_candidate(stream, inventory, vertical_id, event, models, destination, source_type):
    origin = UTCDateTime(event.origin_time)
    network, station, location, channel = vertical_id.split('.')
    key = f'{network}.{station}.{location or "--"}'
    coordinates = inventory.get_coordinates(vertical_id, origin)
    geometry = path_ray(models, event, coordinates['latitude'], coordinates['longitude'], key)
    if geometry['distance_km'] >= 250.:
        raise ValueError('Outside 250 km.')
    predicted = origin+geometry['time_s']
    verticals = stream.select(id=vertical_id).copy()
    verticals.merge(method=0, fill_value=None)
    pieces = verticals.split()
    usable = [tr for tr in pieces if tr.stats.starttime <= predicted-10. and tr.stats.endtime >= predicted+5.]
    if not usable:
        raise ValueError('No gap-free vertical segment covering predicted P -10/+5 s.')
    vertical = max(usable, key=lambda tr: tr.stats.npts).copy()
    vertical.trim(max(origin-20., vertical.stats.starttime), min(origin+100., vertical.stats.endtime))
    if not np.isfinite(vertical.data).all() or np.ptp(vertical.data) == 0.:
        raise ValueError('Invalid or constant vertical samples.')
    family_stream = stream.select(network=network, station=station, location=location, channel=channel[:2]+'?').copy()
    family_stream.merge(method=0, fill_value=None)
    candidates = Stream([vertical])
    for trace in family_stream:
        if trace.id == vertical_id:
            continue
        part = trace.slice(vertical.stats.starttime, vertical.stats.endtime)
        if part.stats.npts == vertical.stats.npts and not np.ma.getmaskarray(part.data).any():
            candidates.append(part)
    canonical, info = canonical_polarity_stream(candidates, inventory, origin, vertical_id)
    canonical_vertical = canonical.select(channel=channel[:2]+'Z')[0]
    # Verify the actual staged array, not merely bookkeeping flags.
    x = np.asarray(vertical.data, float); x = x-x.mean()
    y = canonical_vertical.data-canonical_vertical.data.mean()
    agreement = float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))*info['raw_to_positive_up_sign']
    if agreement < .995:
        raise ValueError(f'Canonical vertical differs from the declared raw vertical: signed CC={agreement}.')
    path = destination/f'{key}.{channel[:2]}.{source_type}.mseed'
    canonical.write(str(path), format='MSEED')
    return dict(station=key, network=network, station_code=station, location=location,
        channel_family=channel[:2], vertical_channel=channel[:2]+'Z', original_channel=channel,
        eqnet_station_id=f'{network}.{station}.{location}.{channel[:2]}', input_file=str(path), source_type=source_type,
        elevation_m=float(coordinates.get('elevation', 0.)), **geometry, **info,
        staged_vertical_signed_correlation=agreement, predicted_p_time_utc=str(predicted))


def deduplicate(rows):
    accepted = [row for row in rows if row.get('accepted')]
    groups = []
    for row in sorted(accepted, key=lambda item: -abs(item['polarity_score'])*item['phase_probability']):
        matches = [group for group in groups if any(
            '.'.join(other['station'].split('.')[:2]) == '.'.join(row['station'].split('.')[:2]) or
            gps2dist_azimuth(row['latitude'], row['longitude'], other['latitude'], other['longitude'])[0] < 100.
            for other in group)]
        if not matches:
            groups.append([row])
        else:
            merged = [row]
            for group in matches:
                merged.extend(group)
                groups.remove(group)
            groups.append(sorted(merged, key=lambda item: -abs(item['polarity_score'])*item['phase_probability']))
    retained = []
    for group in groups:
        signs = {row['polarity_score'] > 0. for row in group}
        if len(signs) > 1:
            for row in group:
                row.update(accepted=False, rejection_reason='Conflicting confident polarities at a colocated site; manual review required.')
        else:
            retained.append(group[0])
            for row in group[1:]:
                row.update(accepted=False, rejection_reason='Duplicate colocated polarity; retained the highest confidence*P probability.')
    return retained


def stage_event(event_id, label, output, models, clients):
    old = next((PREVIOUS/'data/events').glob(f'*_{event_id}'))
    event = read_event_metadata(old)
    root = ensure_event_layout(output/'data', event)
    write_event_metadata(root, event)
    for name in ('waveforms.mseed', 'stations.xml'):
        destination = root/'waveforms/raw'/name
        if not destination.exists():
            shutil.copy2(old/'waveforms/raw'/name, destination)
    directory = output/'polarities'/event_id; directory.mkdir(parents=True, exist_ok=True)
    if (directory/'complete.json').exists():
        return json.loads((directory/'complete.json').read_text())
    for path in (old/'waveforms/processed').glob('*.sac'):
        target = root/'waveforms/processed'/path.name
        if not target.exists():
            shutil.copy2(path, target)
    shutil.copy2(old/'waveforms/processing.json', root/'waveforms/processing.json')
    destination = directory/'input'; destination.mkdir(exist_ok=True)
    original_inventory = read_inventory(str(old/'waveforms/raw/stations.xml'))
    audit = old_sign_audit(old, original_inventory, UTCDateTime(event.origin_time))
    write_json(directory/'previous_sign_audit.json', audit)
    manifest, failures, seen = [], [], set()
    sources = [(read(str(old/'waveforms/raw/waveforms.mseed')), original_inventory, 'broadband')]
    audit_root = PREVIOUS/'short_period_audit'
    for source_type, base, client in [('short_period', audit_root, clients[0]),
                                      ('raspberryshake', audit_root/'raspberryshake', clients[1])]:
        raw = base/event_id/'raw_verticals.mseed'
        if not raw.exists():
            continue
        response_dir = directory/source_type; response_dir.mkdir(exist_ok=True)
        inventory = response_inventory(client, event, response_dir)
        sources.append((read(str(raw)), inventory, source_type))
    for stream, inventory, source_type in sources:
        for seed in sorted({trace.id for trace in stream if str(trace.stats.channel)[-1] in {'Z', '3'}}):
            if seed in seen:
                continue
            seen.add(seed)
            try:
                manifest.append(prepare_candidate(stream, inventory, seed, event, models, destination, source_type))
            except Exception as exc:
                failures.append(dict(seed_id=seed, source_type=source_type, error=str(exc)))
    write_json(directory/'input_manifest.json', manifest)
    write_json(directory/'staging_rejections.json', failures)
    data_list = directory/'input_files.txt'
    data_list.write_text('\n'.join(row['input_file'] for row in manifest)+'\n')
    checkpoint = ROOT/'pyfocal_runs/cache/eqnet/PhaseNet-Plus-v1-model_99.pth'
    picks = directory/'all_picks.csv'
    picking.run_eqnet(eqnet_python=picking.EQNET_PYTHON, eqnet_root=picking.EQNET_ROOT, checkpoint=checkpoint,
                      data_list=data_list, output=picks, highpass_hz=0., device='cpu', force=False)
    import csv
    with picks.open() as handle:
        all_picks = list(csv.DictReader(handle))
    qc = []
    origin = UTCDateTime(event.origin_time)
    for row in manifest:
        choices = []
        for pick in all_picks:
            if pick['station_id'] != row['eqnet_station_id'] or pick['phase_type'] != 'P':
                continue
            residual = float(UTCDateTime(pick['phase_time'])-origin)-row['time_s']
            probability, score = float(pick['phase_score']), float(pick['phase_polarity'])
            choices.append((not (abs(residual) <= 5. and probability >= .3 and abs(score) > .5),
                            abs(residual), -probability, pick, residual, probability, score))
        entry = dict(row, accepted=False, rejection_reason='No P pick.')
        if choices:
            _, _, _, pick, residual, probability, score = min(choices, key=lambda item: item[:3])
            snr = picking._trace_snr(Path(row['input_file']), UTCDateTime(pick['phase_time']))
            reasons = []
            if abs(residual) > 5.: reasons.append('P residual >5 s')
            if probability < .3: reasons.append('P probability <0.3')
            if abs(score) <= .5: reasons.append('abs(polarity score) <=0.5')
            if snr is None or snr < 2.: reasons.append('Onset RMS SNR <2')
            entry.update(accepted=not reasons, rejection_reason='; '.join(reasons), pick_time_utc=pick['phase_time'],
                pick_residual_s=residual, phase_probability=probability, polarity_score=score,
                polarity='U' if score > 0 else 'D', snr=snr)
        qc.append(entry)
    retained = deduplicate(qc)
    observations = [PolarityObservation(station=row['station'], azimuth_deg=row['azimuth_deg'],
        takeoff_angle_deg=row['takeoff_angle_deg'], polarity_score=row['polarity_score'], phase_probability=row['phase_probability'],
        pick_time_utc=row['pick_time_utc'], predicted_p_time_utc=row['predicted_p_time_utc'], pick_residual_s=row['pick_residual_s'],
        distance_km=row['distance_km'], distance_deg=row['distance_deg'], snr=row['snr'], channel=row['vertical_channel']) for row in retained]
    write_json(directory/'accepted_polarities.json', [asdict(item) for item in observations])
    write_json(directory/'polarity_qc.json', qc)
    picking.plot_pick_qc(qc, directory/'polarity_pick_qc.png')
    old_picks = json.loads((old/'polarity/accepted_polarities.json').read_text())
    old_lookup = {'.'.join(item['station'].split('.')[:2]): item for item in old_picks}
    comparisons = []
    for row in retained:
        previous = old_lookup.get('.'.join(row['station'].split('.')[:2]))
        if previous:
            comparisons.append(dict(station=row['station'], old_station=previous['station'],
                old_score=previous['polarity_score'], new_score=row['polarity_score'],
                same_sign=np.sign(previous['polarity_score']) == np.sign(row['polarity_score']),
                pick_difference_s=float(UTCDateTime(row['pick_time_utc'])-UTCDateTime(previous['pick_time_utc']))))
    for row in comparisons: row['same_sign'] = bool(row['same_sign'])
    write_json(directory/'previous_pick_comparison.json', comparisons)
    summary = dict(event_id=event_id, label=label, event_root=str(root), staged_count=len(manifest),
        accepted_count=len(observations), old_accepted_count=len(old_picks),
        accepted_by_source={source: sum(row['source_type'] == source for row in retained) for source in ('broadband', 'short_period', 'raspberryshake')},
        previous_orientation_mismatches=sum(row.get('sign_mismatch') is True for row in audit),
        previous_unverifiable_count=sum(row.get('sign_mismatch') is None for row in audit),
        changed_retained_signs=sum(not row['same_sign'] for row in comparisons),
        checkpoint_sha256=picking.pick_checkpoint_sha256(picks),
        takeoff_model='Station-specific CRUST1.0 path-average / PyFK flattened first-arrival ray')
    write_json(directory/'complete.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--events', default='')
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    models = provider(output)
    clients = Client('https://service.earthscope.org', timeout=45), Client('https://data.raspberryshake.org', timeout=45)
    rows = []
    for event_id, label in EVENTS:
        if args.events and event_id not in args.events.split(','): continue
        rows.append(stage_event(event_id, label, output, models, clients))
        write_json(output/'polarity_summary.json', rows)


if __name__ == '__main__':
    main()
