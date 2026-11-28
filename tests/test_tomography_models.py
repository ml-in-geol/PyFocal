"""Unit, coordinate and path-averaging controls for EUS-DGR imports."""
import json

import numpy as np
import pytest

from pyfocal.services.path_models import PathModelError
from pyfocal.services.tomography_models import EusDgrDataset, EusDgrPathModelProvider


@pytest.fixture
def model(tmp_path):
    h5py = pytest.importorskip('h5py')
    path = tmp_path/'model.nc'
    with h5py.File(path, 'w') as h:
        h.attrs['model'] = np.bytes_('EUS-DGR-2022')
        axes = []
        for name, data, unit in [('depth', [1., 2., 6., 60., 80.], 'km'),
                                ('latitude', [38., 40.], 'degrees_north'),
                                ('longitude', [-90., -88.], 'degrees_east')]:
            a = h.create_dataset(name, data=data)
            a.make_scale(name)
            a.attrs['units'] = np.bytes_(unit)
            axes.append(a)
        for name, base, unit in [('vp', 6., 'km.s-1'), ('vs', 3.4, 'km.s-1'), ('rho', 2700., 'kg.m-3')]:
            data = np.full((5, 2, 2), base)
            data[:, 1, :] += 100. if name == 'rho' else .1
            a = h.create_dataset(name, data=data)
            a.attrs['units'] = np.bytes_(unit)
            for i, axis in enumerate(axes):
                a.dims[i].attach_scale(axis)
    return path


@pytest.fixture
def continuation(tmp_path):
    path = tmp_path/'deep.nd'
    path.write_text('0 6 3.4 2.7 1456 600\n60 8 4.5 3.3 1446 600\n80 8.1 4.6 3.4 195 80\n800 11 6 4 500 200\n')
    return path


def test_density_units_and_bilinear_interpolation(model):
    p = EusDgrDataset(model).profile(39., -89.)
    np.testing.assert_allclose(p['rho'], 2.75)
    np.testing.assert_allclose(p['vp'], 6.05)
    np.testing.assert_allclose(p['vs'], 3.45)


def test_no_geographic_extrapolation(model):
    with pytest.raises(PathModelError, match='coverage'):
        EusDgrDataset(model).profile(41., -89.)


def test_reader_rejects_wrong_units(model):
    import h5py
    with h5py.File(model, 'a') as h:
        h['rho'].attrs['units'] = np.bytes_('g.cm-3')
    with pytest.raises(PathModelError, match='rho units'):
        EusDgrDataset(model).profile(39., -89.)


def test_model_extends_first_sample_and_splices_with_constant_q(model, continuation, tmp_path):
    from pyfocal.services.forward import load_pyfk_model
    p = EusDgrPathModelProvider(model, continuation, tmp_path/'cache')
    args = dict(source_latitude=39., source_longitude=-89.5,
                receiver_latitude=39., receiver_longitude=-88.5, receiver_id='XX.A.00')
    result = p.model_for_path(**args)
    rows = np.loadtxt(result.path)
    assert rows[0, 0] == 0.
    # A great circle between equal-latitude endpoints bows slightly northward.
    assert rows[0, 3] == pytest.approx(2.75, abs=1.e-4)
    assert rows[0, 4:].tolist() == [1456., 600.]
    assert rows[-1, 0] == 800.
    assert load_pyfk_model(result.path).shape[1] == 6
    assert p.model_for_path(**args) == result
    assert json.loads(result.metadata_path.read_text())['model_sha256'] == p.dataset.fingerprint


def test_path_average_is_reciprocal_and_cache_depends_on_parameters(model, continuation, tmp_path):
    p = EusDgrPathModelProvider(model, continuation, tmp_path/'cache')
    a = p.model_for_path(source_latitude=38.2, source_longitude=-89.8,
        receiver_latitude=39.8, receiver_longitude=-88.2, receiver_id='A')
    b = p.model_for_path(source_latitude=39.8, source_longitude=-88.2,
        receiver_latitude=38.2, receiver_longitude=-89.8, receiver_id='B')
    np.testing.assert_allclose(np.loadtxt(a.path), np.loadtxt(b.path), rtol=1.e-6)
    changed = EusDgrPathModelProvider(model, continuation, tmp_path/'cache', qmu=500.)
    c = changed.model_for_path(source_latitude=38.2, source_longitude=-89.8,
        receiver_latitude=39.8, receiver_longitude=-88.2, receiver_id='C')
    assert c.cache_key != a.cache_key


def test_fluid_corner_is_not_hidden_by_averaging(model, continuation, tmp_path):
    import h5py
    with h5py.File(model, 'a') as h:
        h['vs'][0, 0, 0] = 0.
    p = EusDgrPathModelProvider(model, continuation, tmp_path/'cache')
    with pytest.raises(PathModelError, match='fluid'):
        p.model_for_path(source_latitude=39., source_longitude=-89.,
            receiver_latitude=39., receiver_longitude=-89., receiver_id='A')


def test_explicit_bad_model_path_never_falls_back(tmp_path):
    from pyfocal.services.tomography_models import discover_eus_dgr_model
    with pytest.raises(PathModelError, match='does not exist'):
        discover_eus_dgr_model(tmp_path/'missing.nc')


def test_forward_factory_selects_eus_without_requiring_crust1(model, continuation, tmp_path, monkeypatch):
    from pyfocal.services import forward

    class FakeSolver:
        def __init__(self, path, options, *, path_model_provider):
            self.provider = path_model_provider

    monkeypatch.setattr(forward, 'PyFKForwardSolver', FakeSolver)
    solver = forward.open_forward_solver(dict(forward_solver='pyfk',
        pyfk_model_mode='eus_dgr_2022_path_average', pyfk_model_path=str(continuation),
        eus_dgr_data_path=str(model), pyfk_path_cache_dir=str(tmp_path/'cache'),
        crust1_data_path='/definitely/not/installed'))
    assert isinstance(solver.provider, EusDgrPathModelProvider)
    assert solver.provider.dataset.path == model
