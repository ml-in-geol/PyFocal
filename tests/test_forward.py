from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from pyfocal.services.forward import (
    ForwardModelError,
    InstaseisForwardSolver,
    PyFKForwardSolver,
    load_pyfk_model,
)
from pyfocal.services.path_models import PathModel


class _FakeSource:
    def __init__(self, sdep: float, srcType: str) -> None:
        self.sdep = sdep
        self.srcType = srcType
        self.mechanism: list[float] | None = None

    def update_source_mechanism(self, mechanism: list[float]) -> None:
        self.mechanism = list(mechanism)


class _FakeConfig:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


class ForwardModelTests(unittest.TestCase):
    def test_instaseis_retries_only_the_known_numba_cache_error(self) -> None:
        database = mock.Mock()
        expected = object()
        database.get_greens_function.side_effect = [
            ReferenceError("underlying object has vanished"), expected,
        ]
        solver = InstaseisForwardSolver(database, Path("database"))
        result = solver.get_greens_function(
            epicentral_distance_in_degree=.3, source_depth_in_m=18600,
            origin_time=UTCDateTime(0), kind="velocity")
        self.assertIs(result, expected)
        self.assertEqual(database.get_greens_function.call_count, 2)
        self.assertEqual(*database.get_greens_function.call_args_list)

    def test_instaseis_does_not_hide_other_reference_errors(self) -> None:
        database = mock.Mock()
        database.get_greens_function.side_effect = ReferenceError("closed database")
        solver = InstaseisForwardSolver(database, Path("database"))
        with self.assertRaisesRegex(ReferenceError, "closed database"):
            solver.get_greens_function(epicentral_distance_in_degree=.3,
                                      source_depth_in_m=18600,
                                      origin_time=UTCDateTime(0), kind="velocity")
        self.assertEqual(database.get_greens_function.call_count, 1)

    def test_instaseis_cache_retry_is_bounded(self) -> None:
        database = mock.Mock()
        database.get_greens_function.side_effect = ReferenceError("underlying object has vanished")
        solver = InstaseisForwardSolver(database, Path("database"))
        with self.assertRaisesRegex(ReferenceError, "underlying object has vanished"):
            solver.get_greens_function(epicentral_distance_in_degree=.3,
                                      source_depth_in_m=18600,
                                      origin_time=UTCDateTime(0), kind="velocity")
        self.assertEqual(database.get_greens_function.call_count, 2)

    def test_pyfk_background_import_error_is_actionable(self) -> None:
        real_import = __import__

        def failing_import(name, *args, **kwargs):
            if name == "pyfk":
                raise ValueError(
                    "signal only works in main thread of the main interpreter"
                )
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.nd"
            model_path.write_text(
                "0 6.0 3.5 2.7 1000 500\n",
                encoding="ascii",
            )
            with mock.patch(
                "builtins.__import__",
                side_effect=failing_import,
            ):
                with self.assertRaisesRegex(
                    ForwardModelError,
                    "main interpreter thread",
                ):
                    PyFKForwardSolver(model_path, {})

    def test_nd_model_converts_depths_q_and_bottom_halfspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.nd"
            path.write_text(
                "\n".join(
                    [
                        "0 6.0 3.5 2.7 1000 500",
                        "10 6.0 3.5 2.7 1000 500",
                        "10 8.0 4.5 3.3 1200 600",
                        "30 8.2 4.6 3.4 1200 600",
                        "100 8.3 4.7 3.5 1200 600",
                    ]
                ),
                encoding="ascii",
            )

            model = load_pyfk_model(path, maximum_depth_km=30.0)

        self.assertEqual(model.shape, (3, 6))
        np.testing.assert_allclose(model[:, 0], [10.0, 20.0, 0.0])
        np.testing.assert_allclose(model[0, 1:4], [3.5, 6.0, 2.7])
        np.testing.assert_allclose(model[1, 1:4], [4.5, 8.0, 3.3])
        self.assertEqual(model[0, 4], 500.0)
        shear_fraction = (4.0 / 3.0) * (3.5 / 6.0) ** 2
        expected_qp = 1.0 / (
            (1.0 - shear_fraction) / 1000.0 + shear_fraction / 500.0
        )
        self.assertAlmostEqual(model[0, 5], expected_qp)
        np.testing.assert_allclose(model[-1, 1:], model[-2, 1:])

    def test_pyfk_batches_distances_and_builds_rtp_basis_in_si_units(self) -> None:
        calls: list[object] = []

        def calculate_gf(config: _FakeConfig) -> list[Stream]:
            calls.append(config)
            result: list[Stream] = []
            for _distance in config.receiver_distance:
                stream = Stream()
                for index in range(9):
                    trace = Trace(data=np.ones(128, dtype=np.float64) * (index + 1))
                    trace.stats.delta = 1.0
                    trace.stats.starttime = UTCDateTime(-20)
                    stream.append(trace)
                result.append(stream)
            return result

        def calculate_sync(
            greens: Stream,
            config: _FakeConfig,
            azimuth: float,
            source_time_function: Trace,
        ) -> list[Stream]:
            del azimuth, source_time_function
            mechanism = config.source.mechanism
            assert mechanism is not None
            _m0, mxx, mxy, mxz, myy, myz, mzz = mechanism
            coefficients = (
                mxx + 2.0 * myy + 3.0 * mzz + 4.0 * mxy + 5.0 * mxz + 6.0 * myz,
                2.0 * mxx + myy - mzz + mxy - mxz + myz,
                -mxx + myy + 2.0 * mzz - mxy + mxz - myz,
            )
            stream = Stream()
            for coefficient in coefficients:
                trace = Trace(
                    data=np.ones(128, dtype=np.float64) * coefficient
                )
                trace.stats.delta = greens[0].stats.delta
                trace.stats.starttime = greens[0].stats.starttime
                stream.append(trace)
            return [stream]

        fake_pyfk = types.SimpleNamespace(
            SeisModel=lambda model, flattening: types.SimpleNamespace(
                model=model,
                flattening=flattening,
            ),
            SourceModel=_FakeSource,
            Config=_FakeConfig,
            calculate_gf=calculate_gf,
            calculate_sync=calculate_sync,
        )

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.fk"
            model_path.write_text(
                "10 3.5 6.0 2.7 500 1000\n0 4.5 8.0 3.3 600 1200\n",
                encoding="ascii",
            )
            with mock.patch.dict(sys.modules, {"pyfk": fake_pyfk}):
                solver = PyFKForwardSolver(
                    model_path,
                    {
                        "pyfk_dt_s": "1",
                        "pyfk_npt": "128",
                        "pyfk_flattening": "false",
                    },
                )
                origin = UTCDateTime("2024-01-01T00:00:00")
                solver.prepare([2.0, 1.0, 2.0], 9.0, origin, "displacement")
                greens = solver.get_greens_function(
                    epicentral_distance_in_degree=1.0,
                    source_depth_in_m=9000.0,
                    origin_time=origin,
                    kind="displacement",
                )
                basis = solver._basis_traces(
                    greens,
                    azimuth_deg=35.0,
                    origin=origin,
                    kind="displacement",
                )
                acceleration_basis = solver._basis_traces(
                    greens,
                    azimuth_deg=35.0,
                    origin=origin,
                    kind="acceleration",
                )
                observed = Trace(data=np.zeros(64, dtype=np.float64))
                observed.stats.delta = 1.0
                observed.stats.starttime = origin
                with (
                    mock.patch.object(Trace, "taper", return_value=None),
                    mock.patch.object(Trace, "filter", return_value=None),
                ):
                    design = solver.design_matrix(
                        greens,
                        phase="Rayleigh_z",
                        observed=observed,
                        origin=origin,
                        azimuth_deg=35.0,
                        band_hz=(0.02, 0.1),
                        component="Z",
                        kind="displacement",
                    )

        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(calls[0].receiver_distance, [1.0, 2.0])
        self.assertEqual(len(basis), 6)
        self.assertTrue(all(len(stream) == 3 for stream in basis))
        self.assertTrue(
            all(
                np.allclose(trace.data, 0.0)
                for stream in acceleration_basis
                for trace in stream
            )
        )
        self.assertEqual([trace.stats.channel for trace in basis[0]], ["Z", "R", "T"])
        expected_z = np.asarray([1.0, 2.0, 3.0, -4.0, 5.0, -6.0]) * 1.0e-15
        np.testing.assert_allclose(
            [float(stream[0].data[0]) for stream in basis],
            np.zeros(6),
        )
        np.testing.assert_allclose(
            [float(stream[0].data[1]) for stream in basis],
            expected_z,
        )
        self.assertEqual(basis[0][0].stats.starttime, origin - 20.0)
        self.assertEqual(design.shape, (64, 6))
        for index, coefficient in enumerate([1.0, 2.0, 3.0, -4.0, 5.0, -6.0]):
            np.testing.assert_allclose(
                design[:, index],
                design[:, 0] * coefficient,
                atol=1.0e-30,
            )

    def test_pyfk_explosion_basis_is_lazy_and_restores_isotropic_rank(self) -> None:
        calls: list[_FakeConfig] = []

        def calculate_gf(config: _FakeConfig) -> list[Stream]:
            calls.append(config)
            trace_count = 3 if config.source.srcType == "ep" else 9
            result: list[Stream] = []
            for _distance in config.receiver_distance:
                stream = Stream()
                for index in range(trace_count):
                    trace = Trace(
                        data=np.ones(32, dtype=np.float64) * (index + 1)
                    )
                    trace.stats.delta = 1.0
                    trace.stats.starttime = UTCDateTime(-5)
                    stream.append(trace)
                result.append(stream)
            return result

        def calculate_sync(
            greens: Stream,
            config: _FakeConfig,
            azimuth: float,
            source_time_function: Trace,
        ) -> list[Stream]:
            del azimuth, source_time_function
            mechanism = config.source.mechanism
            assert mechanism is not None
            if config.source.srcType == "ep":
                amplitude = mechanism[0] / 1.0e20
                coefficients = (
                    3.0 * amplitude,
                    2.0 * amplitude,
                    0.0,
                )
            else:
                _m0, mxx, mxy, mxz, myy, myz, mzz = mechanism
                mean = (mxx + myy + mzz) / 3.0
                dxx, dyy, dzz = mxx - mean, myy - mean, mzz - mean
                coefficients = (
                    dxx + 2.0 * dyy + 4.0 * mxy + 5.0 * mxz,
                    2.0 * dxx - dzz + mxy - mxz + myz,
                    -dxx + dyy + 2.0 * mxy + mxz - myz,
                )
            stream = Stream()
            for coefficient in coefficients:
                trace = Trace(
                    data=np.ones(32, dtype=np.float64) * coefficient
                )
                trace.stats.delta = greens[0].stats.delta
                trace.stats.starttime = greens[0].stats.starttime
                stream.append(trace)
            return [stream]

        fake_pyfk = types.SimpleNamespace(
            SeisModel=lambda model, flattening: types.SimpleNamespace(
                model=model,
                flattening=flattening,
            ),
            SourceModel=_FakeSource,
            Config=_FakeConfig,
            calculate_gf=calculate_gf,
            calculate_sync=calculate_sync,
        )

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.fk"
            model_path.write_text(
                "10 3.5 6.0 2.7 500 1000\n"
                "0 4.5 8.0 3.3 600 1200\n",
                encoding="ascii",
            )
            with mock.patch.dict(sys.modules, {"pyfk": fake_pyfk}):
                solver = PyFKForwardSolver(
                    model_path,
                    {"pyfk_npt": "32"},
                )
                origin = UTCDateTime("2024-01-01")
                solver.prepare([1.0, 2.0], 9.0, origin, "velocity")
                greens = solver.get_greens_function(
                    epicentral_distance_in_degree=1.0,
                    source_depth_in_m=9000.0,
                    origin_time=origin,
                    kind="velocity",
                )
                deviatoric_basis = solver._basis_traces(
                    greens,
                    azimuth_deg=35.0,
                    origin=origin,
                    kind="velocity",
                )

                self.assertEqual(
                    [call.source.srcType for call in calls],
                    ["dc"],
                )
                deviatoric_isotropic_sum = sum(
                    basis[0].data for basis in deviatoric_basis[:3]
                )
                np.testing.assert_allclose(
                    deviatoric_isotropic_sum,
                    0.0,
                    atol=1.0e-30,
                )

                solver.enable_full_moment_tensor_basis()
                solver.prepare([1.0, 2.0], 9.0, origin, "velocity")
                full_basis = solver._basis_traces(
                    greens,
                    azimuth_deg=35.0,
                    origin=origin,
                    kind="velocity",
                )

        self.assertEqual(
            [call.source.srcType for call in calls],
            ["dc", "ep"],
        )
        np.testing.assert_allclose(
            calls[1].receiver_distance,
            [1.0, 2.0],
        )
        full_isotropic_sum = sum(
            basis[0].data for basis in full_basis[:3]
        )
        np.testing.assert_allclose(
            full_isotropic_sum,
            np.full(32, 3.0e-15),
            atol=1.0e-30,
        )
        for index in range(3, 6):
            np.testing.assert_allclose(
                full_basis[index][0].data,
                deviatoric_basis[index][0].data,
                atol=1.0e-30,
            )

    def test_pyfk_path_models_keep_same_distance_receivers_separate(self) -> None:
        calls: list[object] = []

        def calculate_gf(config: _FakeConfig) -> list[Stream]:
            calls.append(config)
            stream = Stream()
            for _index in range(9):
                trace = Trace(data=np.ones(32, dtype=np.float64))
                trace.stats.delta = 1.0
                trace.stats.starttime = UTCDateTime(-5)
                stream.append(trace)
            return [stream]

        fake_pyfk = types.SimpleNamespace(
            SeisModel=lambda model, flattening: types.SimpleNamespace(
                model=model,
                flattening=flattening,
            ),
            SourceModel=_FakeSource,
            Config=_FakeConfig,
            calculate_gf=calculate_gf,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "model.fk"
            model_path.write_text(
                "10 3.5 6.0 2.7 500 1000\n0 4.5 8.0 3.3 600 1200\n",
                encoding="ascii",
            )

            class _Provider:
                name = "test_paths"

                def __init__(self) -> None:
                    self.receivers: list[str] = []

                def model_for_path(self, **kwargs: object) -> PathModel:
                    receiver_id = str(kwargs["receiver_id"])
                    self.receivers.append(receiver_id)
                    return PathModel(
                        model_path,
                        root / f"{receiver_id}.json",
                        receiver_id,
                        {"receiver_id": receiver_id},
                    )

                def provenance(self) -> dict[str, object]:
                    return {"provider": self.name, "receivers": self.receivers}

            provider = _Provider()
            with mock.patch.dict(sys.modules, {"pyfk": fake_pyfk}):
                solver = PyFKForwardSolver(
                    model_path,
                    {"pyfk_npt": "32"},
                    path_model_provider=provider,
                )
                origin = UTCDateTime("2024-01-01")
                solver.prepare(
                    [2.0, 2.0],
                    9.0,
                    origin,
                    "velocity",
                    source_latitude=1.0,
                    source_longitude=2.0,
                    receivers=[
                        {
                            "receiver_id": "XX.A.00",
                            "distance_deg": 2.0,
                            "latitude": 3.0,
                            "longitude": 4.0,
                        },
                        {
                            "receiver_id": "XX.B.00",
                            "distance_deg": 2.0,
                            "latitude": 3.5,
                            "longitude": 4.5,
                        },
                    ],
                )
                first = solver.get_greens_function(
                    epicentral_distance_in_degree=2.0,
                    source_depth_in_m=9000.0,
                    origin_time=origin,
                    kind="velocity",
                    receiver_id="XX.A.00",
                )
                second = solver.get_greens_function(
                    epicentral_distance_in_degree=2.0,
                    source_depth_in_m=9000.0,
                    origin_time=origin,
                    kind="velocity",
                    receiver_id="XX.B.00",
                )
                solver.enable_full_moment_tensor_basis()
                solver.prepare(
                    [2.0, 2.0],
                    9.0,
                    origin,
                    "velocity",
                    source_latitude=1.0,
                    source_longitude=2.0,
                    receivers=[
                        {
                            "receiver_id": "XX.A.00",
                            "distance_deg": 2.0,
                            "latitude": 3.0,
                            "longitude": 4.0,
                        },
                        {
                            "receiver_id": "XX.B.00",
                            "distance_deg": 2.0,
                            "latitude": 3.5,
                            "longitude": 4.5,
                        },
                    ],
                )

        self.assertEqual(len(calls), 4)
        self.assertEqual(
            [call.source.srcType for call in calls],
            ["dc", "dc", "ep", "ep"],
        )
        self.assertEqual(provider.receivers, ["XX.A.00", "XX.B.00"])
        self.assertEqual(first.receiver_id, "XX.A.00")
        self.assertEqual(second.receiver_id, "XX.B.00")
        self.assertIsNot(first, second)


if __name__ == "__main__":
    unittest.main()
