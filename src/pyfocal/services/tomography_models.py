"""Optional EUS-DGR-2022 NetCDF reader and path-averaged FK models."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from pyfocal.paths import default_cache_root
from pyfocal.services.path_models import (
    Crust1PathModelProvider, PathModel, PathModelError, _atomic_write_text,
)


EUS_DGR_FILENAME = 'EUS-DGR-2022.r0.0-n4c.nc'
EUS_DGR_URL = 'https://data.earthscope.org/archive/seismology/products/emc/netcdf/'+EUS_DGR_FILENAME


def discover_eus_dgr_model(configured_path: str | Path | None = None) -> Path:
    explicit = configured_path or os.environ.get('PYFOCAL_EUS_DGR_DATA', '').strip()
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path.resolve()
        raise PathModelError(f'EUS-DGR-2022 NetCDF file does not exist: {path}')
    candidates = [default_cache_root()/'eus_dgr_2022'/EUS_DGR_FILENAME,
                  Path(__file__).resolve().parents[3]/'models/tomography/eus_dgr_2022'/EUS_DGR_FILENAME]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise PathModelError('Set the EUS-DGR-2022 NetCDF file or PYFOCAL_EUS_DGR_DATA. '
                         'This optional model is not bundled with PyFocal.')


def _text(value) -> str:
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


class EusDgrDataset:
    """Read the published NETCDF4_CLASSIC file with optional h5py, no pickle."""

    def __init__(self, path: Path):
        self.path = discover_eus_dgr_model(path)
        self.fingerprint = Crust1PathModelProvider._hash_file(self.path)
        self._arrays = None

    def _load(self):
        if self._arrays is not None:
            return self._arrays
        try:
            import h5py
            import numpy as np
        except ImportError as exc:
            raise PathModelError('EUS-DGR NetCDF support requires h5py: install pyfocal[tomography].') from exc
        try:
            with h5py.File(self.path, 'r') as handle:
                if _text(handle.attrs.get('model', handle.attrs.get('id', ''))) != 'EUS-DGR-2022':
                    raise PathModelError('This reader requires the published EUS-DGR-2022 model.')
                expected = {'depth': 'km', 'latitude': 'degrees_north', 'longitude': 'degrees_east',
                            'vp': 'km.s-1', 'vs': 'km.s-1', 'rho': 'kg.m-3'}
                arrays = {}
                for name, unit in expected.items():
                    dataset = handle[name]
                    if _text(dataset.attrs.get('units', '')) != unit:
                        raise PathModelError(f'Unexpected {name} units; expected {unit}.')
                    values = np.asarray(dataset[:], dtype=float)
                    for attribute in ('_FillValue', 'missing_value'):
                        if attribute in dataset.attrs:
                            values[values == float(dataset.attrs[attribute])] = np.nan
                    arrays[name] = values/1000. if name == 'rho' else values
                for name in ('vp', 'vs', 'rho'):
                    dims = [_text(next(iter(handle[name].dims[i].values())).name).rsplit('/', 1)[-1]
                            for i in range(3)]
                    if dims != ['depth', 'latitude', 'longitude']:
                        raise PathModelError(f'Unexpected {name} dimension order: {dims}')
        except PathModelError:
            raise
        except Exception as exc:
            raise PathModelError(f'Cannot read EUS-DGR-2022 model {self.path}: {exc}') from exc
        for name in ('depth', 'latitude', 'longitude'):
            axis = arrays[name]
            if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or not (np.diff(axis) > 0.).all():
                raise PathModelError(f'EUS-DGR {name} coordinates must be finite and increasing.')
        shape = tuple(len(arrays[name]) for name in ('depth', 'latitude', 'longitude'))
        if any(arrays[name].shape != shape for name in ('vp', 'vs', 'rho')):
            raise PathModelError('EUS-DGR property shapes do not match the coordinate grid.')
        self._arrays = arrays
        return arrays

    def profile(self, latitude: float, longitude: float):
        """Bilinear horizontal interpolation; never extrapolate outside the grid."""
        import numpy as np
        arrays = self._load()
        latitude, longitude = float(latitude), ((float(longitude)+180.) % 360.)-180.
        indices = []
        for value, name in ((latitude, 'latitude'), (longitude, 'longitude')):
            axis = arrays[name]
            if not math.isfinite(value) or not axis[0] <= value <= axis[-1]:
                raise PathModelError(f'Path leaves EUS-DGR {name} coverage: {value}')
            lower = int(np.clip(np.searchsorted(axis, value, side='right')-1, 0, len(axis)-2))
            fraction = float((value-axis[lower])/(axis[lower+1]-axis[lower]))
            indices.append((lower, fraction))
        (i, fy), (j, fx) = indices
        result = {'depth': arrays['depth'].copy()}
        for name in ('vp', 'vs', 'rho'):
            values = np.zeros(len(arrays['depth']))
            for di, dj, weight in ((0, 0, (1.-fy)*(1.-fx)), (1, 0, fy*(1.-fx)),
                                   (0, 1, (1.-fy)*fx), (1, 1, fy*fx)):
                if weight <= 1.e-14:
                    continue
                column = arrays[name][:, i+di, j+dj]
                column = np.where(column > 0., column, np.nan)
                values += weight*column
            result[name] = values
        return result


class EusDgrPathModelProvider(Crust1PathModelProvider):
    """Simple fixed-depth property averaging, not full 3-D wave propagation."""

    name = 'eus_dgr_2022_path_average'

    def __init__(self, model_path: Path, continuation_model: Path, cache_directory: Path, *,
                 sample_step_km: float = 10., mantle_splice_depth_km: float = 60.,
                 qkappa: float = 1456., qmu: float = 600.):
        for name, value in dict(sample_step_km=sample_step_km, mantle_splice_depth_km=mantle_splice_depth_km,
                                qkappa=qkappa, qmu=qmu).items():
            if not math.isfinite(float(value)) or float(value) <= 0.:
                raise PathModelError(f'EUS-DGR {name} must be finite and positive.')
        self.dataset = EusDgrDataset(model_path)
        self.continuation_model = Path(continuation_model).expanduser().resolve()
        if not self.continuation_model.is_file():
            raise PathModelError(f'Missing deep continuation ND file: {self.continuation_model}')
        self.cache_directory = Path(cache_directory).expanduser().resolve()
        self.sample_step_km = float(sample_step_km)
        self.mantle_splice_depth_km = float(mantle_splice_depth_km)
        self.qkappa, self.qmu = float(qkappa), float(qmu)
        self._continuation_fingerprint = self._hash_file(self.continuation_model)
        self._generated: dict[str, PathModel] = {}

    def model_for_path(self, *, source_latitude: float, source_longitude: float,
                       receiver_latitude: float, receiver_longitude: float, receiver_id: str) -> PathModel:
        import numpy as np
        coordinates = [float(v) for v in (source_latitude, source_longitude, receiver_latitude, receiver_longitude)]
        if not all(math.isfinite(v) for v in coordinates):
            raise PathModelError('Path endpoints must be finite.')
        # Validate endpoints too: midpoint-only quadrature must not hide an out-of-domain source.
        self.dataset.profile(*coordinates[:2])
        self.dataset.profile(*coordinates[2:])
        definition = dict(provider=self.name, algorithm_version=1, model_sha256=self.dataset.fingerprint,
            continuation_sha256=self._continuation_fingerprint, coordinates=coordinates,
            sample_step_km=self.sample_step_km, splice_depth_km=self.mantle_splice_depth_km,
            qkappa=self.qkappa, qmu=self.qmu, near_surface='constant 1-km value extended to surface',
            interpolation='bilinear horizontal; linear vertical; arithmetic equal-length path average')
        key = hashlib.sha256(json.dumps(definition, sort_keys=True).encode('ascii')).hexdigest()
        if key in self._generated:
            return self._generated[key]
        stem = (re.sub(r'[^A-Za-z0-9_.-]+', '_', receiver_id).strip('_') or 'receiver')+'_'+key[:16]
        path, metadata_path = self.cache_directory/f'{stem}.nd', self.cache_directory/f'{stem}.json'
        if path.is_file() and path.stat().st_size and metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text())
                if metadata['cache_key'] == key:
                    result = PathModel(path, metadata_path, key, metadata)
                    self._generated[key] = result
                    return result
            except (ValueError, KeyError, OSError):
                pass
        distance = self._angular_distance_rad(*coordinates)*6371.
        points = self._great_circle_points(*coordinates, max(1, int(math.ceil(distance/self.sample_step_km))))
        profiles = [self.dataset.profile(*point) for point in points]
        depths = profiles[0]['depth']
        splice = self.mantle_splice_depth_km
        if splice < depths[0] or splice > depths[-1]:
            raise PathModelError('EUS-DGR splice is outside the supplied depth coverage.')
        boundaries = np.r_[0., depths[depths < splice], splice]
        midpoints = .5*(boundaries[:-1]+boundaries[1:])
        values = {name: np.mean([np.interp(midpoints, depths, profile[name]) for profile in profiles], axis=0)
                  for name in ('vp', 'vs', 'rho')}
        if (any(not np.isfinite(v).all() or np.any(v <= 0.) for v in values.values())
                or np.any(values['vp']**2 <= 4./3.*values['vs']**2)):
            raise PathModelError('Sampled EUS-DGR path contains fluid, missing or nonphysical solid properties.')
        rows = []
        for i, (top, bottom) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            properties = [values[n][i] for n in ('vp', 'vs', 'rho')]+[self.qkappa, self.qmu]
            rows.extend([[float(top), *properties], [float(bottom), *properties]])
        rows.extend(self._continuation_rows(splice))
        metadata = dict(definition, cache_key=key, receiver_id=receiver_id,
            model_path=str(path), model_file=str(self.dataset.path),
            source=dict(latitude_deg=coordinates[0], longitude_deg=coordinates[1]),
            receiver=dict(latitude_deg=coordinates[2], longitude_deg=coordinates[3]),
            great_circle_distance_km=distance, sample_count=len(points),
            sampled_points=[dict(latitude_deg=p[0], longitude_deg=p[1], path_fraction=1./len(points)) for p in points],
            layers=[dict(top_km=float(a), bottom_km=float(b), vp_km_s=float(values['vp'][i]),
                vs_km_s=float(values['vs'][i]), density_g_cm3=float(values['rho'][i]))
                for i, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:]))],
            limitations=['EUS Vp/Vs fixed during tomography; density coupled empirically.',
                'Native horizontal grid is 1 degree; 2 s is below shortest dispersion observations.',
                'No local shallow structure above first 1-km sample; no full 3D propagation.'])
        self.cache_directory.mkdir(parents=True, exist_ok=True)
        text = ['# PyFocal EUS-DGR-2022 great-circle path average',
                '# depth_km vp_km_s vs_km_s density_g_cm3 qkappa qmu']
        text.extend(' '.join(f'{float(value):.8g}' for value in row) for row in rows)
        _atomic_write_text(path, '\n'.join(text)+'\n', encoding='ascii')
        _atomic_write_text(metadata_path, json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
        result = PathModel(path, metadata_path, key, metadata)
        self._generated[key] = result
        return result

    def provenance(self) -> dict[str, Any]:
        return dict(provider=self.name, model_file=str(self.dataset.path), model_sha256=self.dataset.fingerprint,
            model_doi='10.17611/dp/emc.2023.eusdgr2022.1', reference_doi='10.1029/2021GC010233',
            continuation_model=str(self.continuation_model), continuation_sha256=self._continuation_fingerprint,
            cache_directory=str(self.cache_directory), sample_step_km=self.sample_step_km,
            mantle_splice_depth_km=self.mantle_splice_depth_km, qkappa=self.qkappa, qmu=self.qmu,
            generated_models=[dict(cache_key=p.cache_key, model_path=str(p.path), metadata_path=str(p.metadata_path),
                receiver_id=p.metadata['receiver_id']) for p in self._generated.values()])
