import numpy as np
import pytest


def test_flat_homogeneous_ray_has_analytic_upgoing_angle_and_time():
    pytest.importorskip('pyfk')
    from pyfocal.services.path_rays import first_p_ray
    model = np.asarray([[10., 3.5, 6., 2.7, 600., 1000.], [0., 3.5, 6., 2.7, 600., 1000.]])
    result = first_p_ray(model, 5., .2, flattening=False)
    distance = .2*np.pi/180.*6371.
    assert result['time_s'] == pytest.approx(np.hypot(distance, 5.)/6., rel=1.e-5)
    assert result['takeoff_angle_deg'] == pytest.approx(180.-np.degrees(np.arctan2(distance, 5.)), abs=1.e-4)
    assert result['branch'] == 'upgoing_direct'


@pytest.mark.parametrize('lower_vp', [6.8, 8.])
def test_head_wave_is_downgoing_at_source(lower_vp):
    pytest.importorskip('pyfk')
    from pyfocal.services.path_rays import first_p_ray
    model = np.asarray([[10., 3.5, 6., 2.7, 600., 1000.], [0., 3.9, lower_vp, 3.3, 600., 1000.]])
    result = first_p_ray(model, 5., 2., flattening=False)
    assert result['branch'] == 'downgoing_refracted'
    assert result['takeoff_angle_deg'] == pytest.approx(np.degrees(np.arcsin(6./lower_vp)), abs=.01)


def test_new_cc_threshold_includes_exact_half(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_illinois_crust1_joint import passing_keys, DEPTHS
    assert passing_keys([dict(station='A', window='Z', correlation=.5), dict(station='B', window='R', correlation=.4999)]) == {('A', 'Z')}
    assert DEPTHS == tuple(range(2, 31, 2))


def test_greens_cache_normalizes_integer_and_float_depths(monkeypatch):
    import json
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_illinois_crust1_joint import CachedPyFK
    solver = CachedPyFK.__new__(CachedPyFK)
    for name, value in dict(dt=.25, npt=2048, dk=.3, taper=.3, smth=1., pmin=0., pmax=1.,
                            kmax=15., samples_before=100, suppression_sigma=2., flattening=True, cuda=False).items():
        setattr(solver, name, value)
    assert json.dumps(solver._cache_definition([1], 2), sort_keys=True) == json.dumps(solver._cache_definition([1.], 2.), sort_keys=True)


@pytest.mark.parametrize('depth', [2., 4., 6., 8.])
def test_eus_like_shallow_interfaces_have_finite_critical_rays(depth):
    pytest.importorskip('pyfk')
    from pyfocal.services.path_rays import first_p_ray
    # Published EUS-like steps; the 2-km case formerly produced a NaN direct ray.
    model = np.asarray([
        [1., 1.8592725, 4.3439897, 2.4604042, 600., 1000.],
        [1., 2.2892443, 4.5867343, 2.4978146, 600., 1000.],
        [2., 2.9428, 5.2266136, 2.5934682, 600., 1000.],
        [2., 3.3281561, 5.8272351, 2.6883352, 600., 1000.],
        [2., 3.5316036, 6.1027929, 2.7400654, 600., 1000.],
        [3., 3.5860059, 6.1968584, 2.7601409, 600., 1000.],
        [20., 3.5668018, 6.1636463, 2.7529536, 600., 1000.],
        [0., 4.5, 8., 3.3, 600., 1000.],
    ])
    result = first_p_ray(model, depth, 1.0920241096177739)
    assert np.isfinite([result['time_s'], result['direct_time_s'], result['takeoff_angle_deg']]).all()
    assert 15. < result['time_s'] < 30.
    assert 0. <= result['takeoff_angle_deg'] <= 180.
