#!/usr/bin/env python3
"""Six-component Marine IGUANA basis with isolated DC/EP caches.

This workflow-local extension preserves the corrected DC cache definitions and
adds the otherwise missing isotropic response using PyFK explosion GFs.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
from obspy import UTCDateTime

from marine_iguana_strict_forward import StrictMarineSolver, make_solver
from pyfocal.services.forward import ForwardModelError
from pyfocal.services.path_models import _atomic_write_text


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, json.dumps(value, indent=2) + '\n', encoding='utf-8')


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FullMarineSolver(StrictMarineSolver):
    """Corrected strict-filter solver with the missing isotropic basis enabled."""

    def enable_full_moment_tensor_basis(self):
        super().enable_full_moment_tensor_basis()
        # StrictMarineSolver's filtered cache key predates the full-MT switch.
        self._filtered_basis_cache.clear()

    @staticmethod
    def _check_native_grids(greens):
        if greens.explosion_stream is None or greens.explosion_config is None:
            raise ForwardModelError('Missing explosion Green\'s functions')
        if len(greens.stream) != 9 or len(greens.explosion_stream) != 3:
            raise ForwardModelError('Full MT requires nine DC plus three EP traces')
        reference = greens.stream[0]
        for label, stream in [('DC', greens.stream), ('EP', greens.explosion_stream)]:
            for j, trace in enumerate(stream):
                if (trace.stats.npts != reference.stats.npts
                        or abs(trace.stats.delta - reference.stats.delta) > 1e-12
                        or abs(trace.stats.starttime - reference.stats.starttime) > 1e-8):
                    raise ForwardModelError(f'{label}[{j}] UTC/delta/npts do not match DC grid')
        if abs(greens.explosion_config.rdep - greens.config.rdep) > 1e-10:
            raise ForwardModelError('Explosion and DC receiver depths differ')

    def _ensure_explosion_greens(self, greens):
        if greens.explosion_stream is not None and greens.explosion_config is not None:
            self._check_native_grids(greens)
            return
        # Marine prepare() leaves these mutable attributes at its last station.
        # Reset every one before constructing the requested receiver's EP config.
        if greens.model_path is None:
            raise ForwardModelError('Marine full MT requires a path model sidecar')
        sidecar = Path(greens.model_path).with_suffix('.json')
        metadata = json.loads(sidecar.read_text())
        self._active_receiver = str(greens.receiver_id)
        if self._active_receiver != str(metadata['receiver_id']):
            raise ForwardModelError('Receiver ID does not match its path-model metadata')
        self._active_model_key = str(metadata['cache_key'])
        self._receiver_depth_km = float(metadata['modeled_seafloor_depth_bsl_km']) + float(
            self.options.get('marine_receiver_solid_offset_km', 1e-6))
        expected_config_depth = self._receiver_depth_km
        if greens.config.model.flattening:
            expected_config_depth = greens.config._flattening_func(expected_config_depth)
        if abs(expected_config_depth - greens.config.rdep) > 1e-10:
            raise ForwardModelError('Path metadata and prepared DC receiver depth differ')
        config, streams = self._calculate_greens(
            [greens.distance_deg], greens.source_depth_km,
            self._model_values_for_greens(greens), source_type='ep')
        greens.explosion_config, greens.explosion_stream = config, streams[0]
        self._check_native_grids(greens)
        greens.basis_cache.clear()
        self._filtered_basis_cache.clear()
        self.gf_audit[-1].update(source_type='ep', native_grid_matches_dc=True,
            model_path=str(greens.model_path), model_metadata=str(sidecar))

    def provenance(self):
        result = super().provenance()
        result['full_moment_tensor'] = dict(
            basis='Nine deviatoric DC Green\'s functions plus three explosion Green\'s functions',
            coefficient_order=['m_tt', 'm_pp', 'm_rr', 'm_tp', 'm_rt', 'm_rp'],
            coefficient_units='N m',
            isotropic_assembly='One third EP response added to each diagonal basis column',
            receiver_state='Restored from each requested path-model sidecar before EP generation',
            native_grid_check='DC and EP UTC start, delta, npts and receiver depth must match',
            helper_sha256=_sha256(__file__))
        return result


def make_full_solver(output, station_rows=None, options=None):
    """Fresh full basis with precisely the same raw cache options as strict DC."""
    original = make_solver(Path(output), station_rows, options)
    solver = FullMarineSolver(original.path, original.options,
        path_model_provider=original.path_model_provider,
        output=Path(output), station_rows=station_rows)
    solver.enable_full_moment_tensor_basis()
    return solver


def copy_dc_caches(parent, output, stations, depth, options=None):
    """Copy compatible exact DC cache triplets, never writing into parent."""
    parent, output = Path(parent).resolve(), Path(output).resolve()
    if parent == output:
        raise ValueError('Full MT output must differ from corrected DC parent')
    stations = {str(station) for station in stations}
    solver = make_full_solver(output, options=options)
    import pyfk.gf.gf
    import marine_iguana_forward
    paths = [Path(marine_iguana_forward.__file__), Path(pyfk.gf.gf.__file__),
        Path(solver.pyfk.__file__).parent / 'gf/waveform_integration.pyx']
    code_hashes = {path.name: _sha256(path) for path in paths}
    candidates = {}
    for sidecar in sorted((parent / 'greens_cache').glob('*.json')):
        payload = json.loads(sidecar.read_text())
        definition = payload.get('definition') if isinstance(payload, dict) else None
        if not definition:
            continue
        station = definition.get('receiver_id')
        if (station not in stations or definition.get('source_type') != 'dc'
                or abs(float(definition['depth_bsl_km']) - float(depth)) > 1e-8
                or definition.get('options') != solver.options
                or definition.get('code_hashes') != code_hashes
                or definition.get('pyfk_file') != str(solver.pyfk.__file__)):
            continue
        if station in candidates:
            raise ValueError(f'Multiple compatible DC caches for {station} at depth {depth}')
        digest = hashlib.sha256(json.dumps(definition, sort_keys=True,
            separators=(',', ':')).encode()).hexdigest()
        if sidecar.stem != f'{station}_{digest[:16]}':
            raise ValueError(f'DC sidecar cache key mismatch: {sidecar}')
        candidates[station] = sidecar
    missing = stations - set(candidates)
    if missing:
        raise FileNotFoundError(f'Missing exact corrected DC caches at {depth:g} km: {sorted(missing)}')
    records = []
    target = output / 'greens_cache'
    target.mkdir(parents=True, exist_ok=True)
    for station, sidecar in sorted(candidates.items()):
        files = []
        for suffix in ('.npz', '.json', '.mseed'):
            source = sidecar.with_suffix(suffix)
            destination = target / source.name
            if not source.is_file():
                raise FileNotFoundError(source)
            expected_hash = _sha256(source)
            if destination.exists():
                if _sha256(destination) != expected_hash:
                    raise ValueError(f'Existing copied cache differs: {destination}')
            else:
                shutil.copy2(source, destination)
            if _sha256(destination) != expected_hash:
                raise ValueError(f'Cache copy failed hash verification: {destination}')
            files.append(dict(source=str(source), destination=str(destination), sha256=expected_hash))
        records.append(dict(station=station, files=files))
    manifest = dict(parent=str(parent), output=str(output), depth_bsl_km=float(depth),
        stations=sorted(stations), exact_options=solver.options, records=records,
        parent_modified=False)
    _write_json(output / 'prefetch' / f'copied_dc_depth_{depth:g}.json', manifest)
    return manifest


def _prefetch_station(task):
    output, row, event, depth, options = task
    solver = make_full_solver(output, [row], options)
    receiver = dict(receiver_id=row['station'], distance_deg=row['distance_km']/111.19492664455873,
        latitude=row['latitude'], longitude=row['longitude'])
    origin = UTCDateTime(event['origin_utc'])
    solver.prepare([receiver['distance_deg']], float(depth), origin, 'velocity', receivers=[receiver],
        source_latitude=event['latitude'], source_longitude=event['longitude'])
    greens = solver.get_greens_function(epicentral_distance_in_degree=receiver['distance_deg'],
        source_depth_in_m=float(depth)*1000., origin_time=origin, kind='velocity',
        return_obspy_stream=True, receiver_id=row['station'])
    solver._check_native_grids(greens)
    if not solver.gf_audit[0]['cache_hit']:
        raise ValueError(f'Expected exact copied DC cache hit for {row["station"]}')
    return dict(station=row['station'], native_grid_matches_dc=True, audit=solver.gf_audit)


def prefetch_depth(parent, output, selection, index, depth, workers=3, options=None):
    """Prefetch each station's EP with a fresh solver and isolated copied DCs."""
    output = Path(output)
    copied = copy_dc_caches(parent, output, index, depth, options)
    by_station = {row['station']: row for row in selection['stations']}
    tasks = [(str(output), by_station[station], selection['event'], float(depth), options)
        for station in sorted(index)]
    records, started = [], time.monotonic()
    print(f'FULL-MT PREFETCH {depth:g} km: {len(tasks)} stations, {workers} workers', flush=True)
    if workers == 1:
        records = [_prefetch_station(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=int(workers),
                mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_prefetch_station, task) for task in tasks]
            for future in as_completed(futures):
                records.append(future.result())
                print(f'FULL-MT PREFETCH {len(records)}/{len(tasks)}: '
                    f'{records[-1]["station"]}, {time.monotonic()-started:.0f} s', flush=True)
    manifest = dict(depth_bsl_km=float(depth), elapsed_s=time.monotonic()-started,
        station_count=len(tasks), copied_dc_manifest=str(output/'prefetch'/f'copied_dc_depth_{depth:g}.json'),
        records=sorted(records, key=lambda record: record['station']))
    _write_json(output / 'prefetch' / f'depth_{depth:g}.json', manifest)
    return manifest
