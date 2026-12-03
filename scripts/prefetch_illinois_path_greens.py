#!/usr/bin/env python3
"""Bounded, numerically identical GF prefetch for the IL path-model runs."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import argparse
import json
from pathlib import Path
import time

from obspy import UTCDateTime

from stage_illinois_candidates import EVENTS
from stage_illinois_path_polarities import DEFAULT_OUTPUT
from run_illinois_crust1_joint import DEPTHS, request_for, solver_for

SOLVERS = {}


def compute(arguments):
    output, event_id, depth, station = arguments
    directory = output/'inversions'/event_id
    if (directory/'summary.json').exists() or (directory/'failure.json').exists(): return
    if event_id not in SOLVERS:
        stage = json.loads((output/'polarities'/event_id/'complete.json').read_text())
        req = request_for(Path(stage['event_root']), directory)
        index = json.loads((directory/'all_windows/window_index.json').read_text())
        SOLVERS[event_id] = req, solver_for(req.extra_options), index
    req, solver, index = SOLVERS[event_id]
    meta = index[station]['meta']
    receiver = dict(receiver_id=station, distance_deg=meta['distance_deg'], latitude=meta['station_latitude_deg'], longitude=meta['station_longitude_deg'])
    solver.prepare([receiver['distance_deg']], float(req.event.depth_km if depth is None else depth), UTCDateTime(req.event.origin_time), 'velocity', receivers=[receiver],
                   source_latitude=req.event.latitude, source_longitude=req.event.longitude)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--catalog-only', action='store_true', help='Prefetch pending catalog-depth seed calculations, then exit.')
    parser.add_argument('--depths', default='', help='Optional comma-separated subset of the 2:2:30 km search.')
    args = parser.parse_args(); output = args.output.resolve()
    depths = tuple(int(value) for value in args.depths.split(',')) if args.depths else DEPTHS
    if not depths or not set(depths).issubset(DEPTHS):
        parser.error('--depths must select depths in 2,4,...,30 km.')
    completed, pending = set(), {}
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.catalog_only:
            jobs = []
            for event_id, _ in EVENTS:
                directory = output/'inversions'/event_id
                index_path = directory/'all_windows/window_index.json'
                if not index_path.exists() or any((directory/name).exists() for name in ('catalog_seed.json', 'summary.json', 'failure.json')):
                    continue
                index = json.loads(index_path.read_text())
                jobs.extend((output, event_id, None, station) for station in sorted(index))
            for count, _ in enumerate(pool.map(compute, jobs), 1):
                print(f'Prefetched catalog input {count}/{len(jobs)}', flush=True)
            return
        while True:
            active = []
            finished_events = 0
            for event_id, _ in EVENTS:
                directory = output/'inversions'/event_id
                if (directory/'summary.json').exists() or (directory/'failure.json').exists():
                    finished_events += 1; continue
                seed = directory/'catalog_seed.json'
                if seed.exists():
                    stations = sorted({row[0] for row in json.loads(seed.read_text())['selected_windows']})
                    active.append((event_id, stations))
            for depth in depths:
                for event_id, stations in active:
                    for station in stations:
                        key = event_id, depth, station
                        if key in completed or key in pending.values() or len(pending) >= 2*args.workers: continue
                        pending[pool.submit(compute, (output, *key))] = key
            if pending:
                done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    key = pending.pop(future)
                    future.result()
                    completed.add(key)
                    if len(completed) % 25 == 0:
                        print(f'Prefetched {len(completed)} depth/station inputs in {time.monotonic()-started:.1f} s', flush=True)
            elif finished_events == len(EVENTS):
                break
            else:
                time.sleep(10.)
    print('Prefetch complete:', len(completed), flush=True)


if __name__ == '__main__': main()
