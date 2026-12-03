from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.appraisal import (
    WaveformAppraiser,
    WaveformFitRecord,
    load_appraisal_shifts,
    save_appraisal_shifts,
    shift_synthetic_fixed_support,
    waveform_correlation,
    waveform_variance_reduction,
)
from pyfocal.services.inversion import InversionEngine


class _FakeForwardSolver:
    name = "fake"

    def __init__(self, origin: UTCDateTime, path: Path) -> None:
        self.origin = origin
        self.path = path
        self.prepared = False

    def prepare(self, *_: object, **__: object) -> None:
        self.prepared = True

    def get_greens_function(self, **_: object) -> Stream:
        time = np.arange(420, dtype=float) - 40.0
        functions = {
            "ZSS": np.sin(0.062 * time),
            "ZDS": np.cos(0.049 * time),
            "ZDD": np.sin(0.075 * time + 0.4),
            "ZEP": np.cos(0.038 * time + 0.2),
            "RSS": np.cos(0.057 * time + 0.3),
            "RDS": np.sin(0.044 * time + 0.7),
            "RDD": np.cos(0.071 * time + 0.5),
            "REP": np.sin(0.033 * time + 0.1),
            "TSS": np.sin(0.066 * time + 0.9),
            "TDS": np.cos(0.052 * time + 0.6),
        }
        stream = Stream()
        for channel, data in functions.items():
            trace = Trace(data=data.astype(np.float64))
            trace.stats.channel = channel
            trace.stats.delta = 1.0
            trace.stats.starttime = self.origin - 40.0
            stream.append(trace)
        return stream


class AppraisalTests(unittest.TestCase):
    def test_waveform_correlation_shifts_only_synthetic_without_wrap(self) -> None:
        time_s = np.arange(8, dtype=float)
        synthetic = np.asarray(
            [0.0, 1.0, -0.5, 0.25, 0.0, 0.0, 0.0, 0.0],
            dtype=float,
        )
        observed = np.asarray(
            [0.0, 0.0, 1.0, -0.5, 0.25, 0.0, 0.0, 0.0],
            dtype=float,
        )
        record = WaveformFitRecord(
            station="XX.TEST.00",
            phase="Rayleigh_z",
            distance_deg=1.0,
            azimuth_deg=0.0,
            time_s=time_s,
            observed=observed,
            synthetic=synthetic,
            initial_shift_s=0.0,
            delta_s=1.0,
        )

        self.assertGreater(waveform_correlation(record, 1.0), 0.999999)
        self.assertLess(waveform_correlation(record, 0.0), 0.0)

    def test_top_level_benchmark_solution_is_supported(self) -> None:
        solution = {
            "strike_deg": 10.0,
            "dip_deg": 45.0,
            "rake_deg": 90.0,
        }
        kind, loaded, details = WaveformAppraiser()._saved_solution(
            {
                "best_solution": solution,
                "source_depth_km": 8.0,
            }
        )
        self.assertEqual(kind, "grid_search")
        self.assertIs(loaded, solution)
        self.assertEqual(details["source_depth_km"], 8.0)

    def test_direct_appraisal_preserves_channel_specific_saved_shifts(self) -> None:
        appraiser = WaveformAppraiser()
        shifts = appraiser._initial_shifts(
            "direct_least_squares",
            {
                "surface_envelope_alignment": {
                    "station_shifts": [
                        {
                            "station": "XX.TEST.00",
                            "window": "Pz",
                            "shift_s": 1.25,
                        },
                        {
                            "station": "XX.TEST.00",
                            "window": "Regional_z",
                            "shift_s": -2.5,
                        },
                        {
                            "station": "XX.TEST.00",
                            "window": "Regional_t",
                            "shift_s": 3.5,
                        },
                    ]
                }
            },
        )

        self.assertEqual(shifts[("XX.TEST.00", "Pz")], 1.25)
        self.assertEqual(shifts[("XX.TEST.00", "Regional_z")], -2.5)
        self.assertEqual(shifts[("XX.TEST.00", "Regional_t")], 3.5)
        self.assertNotIn(("XX.TEST.00", "Regional_r"), shifts)

    def test_saved_solution_builds_fits_and_persists_manual_shifts(self) -> None:
        engine = InversionEngine()
        event_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(event_time)
        event = SeismicEvent(
            event_id="appraisal-test",
            origin_time=event_time,
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=5.0,
            place="synthetic",
        )

        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir) / "event"
            inversion_dir = event_root / "inversion" / "named"
            windows_dir = inversion_dir / "windows" / "XX.TEST.00"
            windows_dir.mkdir(parents=True)
            solver = _FakeForwardSolver(origin, Path(tempdir) / "fake")
            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                extra_options={
                    "waveform_units": "DISP",
                    "rayleigh_period_range_s": "20-60",
                    "minimum_inversion_distance_deg": "0",
                    "maximum_inversion_distance_deg": "180",
                },
            )
            trace = Trace(data=np.zeros(120, dtype=np.float64))
            trace.stats.network = "XX"
            trace.stats.station = "TEST"
            trace.stats.location = "00"
            trace.stats.channel = "BHZ"
            trace.stats.delta = 1.0
            trace.stats.starttime = origin + 40.0
            moment = np.asarray(
                [1.5e17, -0.8e17, 0.5e17, 1.1e17, -0.6e17, 0.9e17],
                dtype=float,
            )
            design = engine._minson_design_matrix(
                solver.get_greens_function(),
                "Rayleigh_z",
                trace,
                origin,
                35.0,
                (1.0 / 60.0, 1.0 / 20.0),
            )
            self.assertIsNotNone(design)
            synthetic = design @ moment
            trace.data = engine._shift_fixed_support_seconds(
                synthetic,
                shift_s=3.0,
                delta_s=1.0,
                np=np,
            )
            window_path = windows_dir / "Rayleigh_z.sac"
            trace.write(str(window_path), format="SAC")

            config = {
                "event": {
                    "event_id": event.event_id,
                    "origin_time": event.origin_time.isoformat(),
                    "latitude": event.latitude,
                    "longitude": event.longitude,
                    "depth_km": event.depth_km,
                    "magnitude": event.magnitude,
                    "place": event.place,
                },
                "event_root": str(event_root),
                "method": "grid_search",
                "velocity_model": "ak135",
                "frequency_band": "phase_specific_period_ranges",
                "extra_options": request.extra_options,
            }
            (inversion_dir / "config.json").write_text(
                json.dumps(config),
                encoding="utf-8",
            )
            index = {
                "XX.TEST.00": {
                    "meta": {
                        "distance_deg": 20.0,
                        "azimuth_deg": 35.0,
                        "station_latitude_deg": 1.0,
                        "station_longitude_deg": 2.0,
                    },
                    "Rayleigh_z": str(window_path),
                }
            }
            (inversion_dir / "window_index.json").write_text(
                json.dumps(index),
                encoding="utf-8",
            )
            solution = {
                **{
                    key: float(value)
                    for key, value in zip(
                        ("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp"),
                        moment,
                    )
                },
                "strike_deg": 10.0,
                "dip_deg": 45.0,
                "rake_deg": 90.0,
                "moment_magnitude": 5.0,
            }
            results = {
                "grid_search": {
                    "source_depth_km": 10.0,
                    "best_solution": solution,
                    "used_windows": [
                        {
                            "station": "XX.TEST.00",
                            "window": "Rayleigh_z",
                        }
                    ],
                    "surface_time_alignment": {
                        "mode": "waveform_xcorr",
                        "best_solution_shifts": [
                            {
                                "station": "XX.TEST.00",
                                "window": "Rayleigh_z",
                                "shift_s": 3.0,
                            }
                        ],
                    },
                }
            }
            (inversion_dir / "results.json").write_text(
                json.dumps(results),
                encoding="utf-8",
            )

            dataset = WaveformAppraiser(engine).build(
                event_root,
                inversion_dir=inversion_dir,
                forward_solver=solver,
            )
            self.assertTrue(solver.prepared)
            self.assertIs(dataset.forward_solver_instance, solver)
            self.assertEqual(dataset.phases, ["Rayleigh_z"])
            self.assertEqual(len(dataset.records), 1)
            record = dataset.records[0]
            self.assertAlmostEqual(record.initial_shift_s, 3.0)
            self.assertGreater(
                waveform_variance_reduction(dataset.records, {}),
                0.999999,
            )
            self.assertLess(
                waveform_variance_reduction(
                    dataset.records,
                    {("XX.TEST.00", "Rayleigh_z"): 2.0},
                ),
                0.99,
            )

            shift_path = save_appraisal_shifts(
                inversion_dir,
                {("XX.TEST.00", "Rayleigh_z"): -1.25},
            )
            loaded = load_appraisal_shifts(inversion_dir)

        self.assertEqual(
            loaded,
            {("XX.TEST.00", "Rayleigh_z"): -1.25},
        )
        self.assertEqual(
            shift_path.name,
            "waveform_appraisal_shifts.json",
        )


if __name__ == "__main__":
    unittest.main()


def test_report_station_coordinates_include_processed_stations_outside_the_fit(tmp_path: Path) -> None:
    from obspy.io.sac import SACTrace

    processed = tmp_path / "waveforms" / "processed"
    processed.mkdir(parents=True)
    SACTrace(
        data=np.ones(8, dtype=np.float32), knetwk="XX", kstnm="OTHER",
        khole="00", stla=39.0, stlo=-91.0,
    ).write(str(processed / "other.sac"))
    index = {
        "XX.USED.--": {"meta": {"station_latitude_deg": 38.0, "station_longitude_deg": -90.0}},
        "XX.INVALID.--": {"meta": {"station_latitude_deg": 900.0, "station_longitude_deg": -90.0}},
    }
    assert WaveformAppraiser()._station_locations(tmp_path, index) == {
        "XX.USED.--": (38.0, -90.0),
        "XX.OTHER.00": (39.0, -91.0),
    }


def test_extended_fit_fractional_lags_use_actual_samples_on_both_edges() -> None:
    import pytest

    extended = np.square(np.arange(12.0) + 1)
    central = extended[3:-3]
    record = WaveformFitRecord(
        station="XX.TEST.00", phase="Love_t", distance_deg=5.0, azimuth_deg=0.0,
        time_s=np.arange(6.0), observed=central, synthetic=central,
        initial_shift_s=0.0, delta_s=1.0,
        extended_synthetic=extended, synthetic_margin_samples=3,
    )
    np.testing.assert_allclose(
        shift_synthetic_fixed_support(record, +2.5), (extended[:6] + extended[1:7]) / 2,
    )
    np.testing.assert_allclose(
        shift_synthetic_fixed_support(record, -2.5), (extended[5:11] + extended[6:12]) / 2,
    )
    with pytest.raises(ValueError, match="available synthetic samples"):
        shift_synthetic_fixed_support(record, 4.0)
    assert record.limit_shift(-4.0) == -3.0


def test_extended_fit_rejects_a_green_function_that_ends_inside_the_lag_margin() -> None:
    import pytest

    from pyfocal.services.forward import ForwardModelError

    engine = InversionEngine()
    origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    origin = UTCDateTime(origin_dt)
    request = InversionRequest(
        event=SeismicEvent("coverage", origin_dt, 0.0, 0.0, 10.0, 4.0, "test"),
        event_root=Path("/tmp"),
        method="grid_search",
    )
    solver = _FakeForwardSolver(origin, Path("fake"))
    trace = Trace(data=np.ones(120))
    trace.stats.starttime = origin + 250.0
    trace.stats.delta = 1.0

    # The original window ends at t=369 s inside the computed trace (t=379 s).
    # A 20-second lag margin needs real samples through t=389 s.
    with pytest.raises(ForwardModelError, match="required lag margins"):
        engine._prepare_extended_fit_window(
            solver, solver.get_greens_function(), request, "Rayleigh_z", trace, origin,
            35.0, (1 / 60, 1 / 20), "displacement", 1.0, 20, np,
        )
