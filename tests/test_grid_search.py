from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from pyfocal.models import InversionRequest, SeismicEvent
from pyfocal.services.forward import InstaseisForwardSolver
from pyfocal.services.inversion import GridSearchProgress, InversionEngine
from pyfocal.services.picks import PPickStore


class _FakeInstaseisDB:
    def __init__(self, origin: UTCDateTime) -> None:
        self.origin = origin

    def get_greens_function(self, **_: object) -> Stream:
        time = np.arange(420, dtype=float) - 40.0
        # Distinct but smooth basis traces make all six MT columns observable.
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


def _window_trace(origin: UTCDateTime, channel: str) -> Trace:
    trace = Trace(data=np.zeros(120, dtype=np.float64))
    trace.stats.network = "XX"
    trace.stats.station = "TEST"
    trace.stats.location = "00"
    trace.stats.channel = channel
    trace.stats.delta = 1.0
    trace.stats.starttime = origin + 40.0
    return trace


def _independent_minson_synthetic(
    greens: Stream,
    phase: str,
    observed: Trace,
    origin: UTCDateTime,
    geographic_azimuth_deg: float,
    band_hz: tuple[float, float],
    moment: np.ndarray,
) -> np.ndarray:
    """Synthesize independently of InversionEngine's design-matrix method."""
    component = {"Pz": "Z", "Pr": "R", "St": "T"}[phase]
    needed = {
        "Z": ("ZSS", "ZDS", "ZDD", "ZEP"),
        "R": ("RSS", "RDS", "RDD", "REP"),
        "T": ("TSS", "TDS"),
    }[component]
    functions: dict[str, np.ndarray] = {}
    observed_time = float(observed.stats.starttime - origin) + observed.times()
    for channel in needed:
        trace = greens.select(channel=channel)[0].copy()
        trace.taper(max_percentage=0.05, type="hann")
        trace.filter(
            "bandpass",
            freqmin=band_hz[0],
            freqmax=band_hz[1],
            corners=2,
            zerophase=True,
        )
        gf_time = float(trace.stats.starttime - origin) + trace.times()
        functions[channel] = np.interp(
            observed_time,
            gf_time,
            np.asarray(trace.data, dtype=float),
            left=0.0,
            right=0.0,
        )

    azimuth = math.radians((180.0 - geographic_azimuth_deg) % 360.0)
    mtt, mpp, mrr, mtp, mrt, mrp = moment
    ss_coefficient = (
        0.5 * math.cos(2.0 * azimuth) * (mtt - mpp)
        + math.sin(2.0 * azimuth) * mtp
    )
    dd_coefficient = (-mtt - mpp + 2.0 * mrr) / 6.0
    ep_coefficient = (mtt + mpp + mrr) / 3.0
    ds_coefficient = math.cos(azimuth) * mrt + math.sin(azimuth) * mrp
    if component == "Z":
        return (
            functions["ZSS"] * ss_coefficient
            + functions["ZDS"] * ds_coefficient
            + functions["ZDD"] * dd_coefficient
            + functions["ZEP"] * ep_coefficient
        )
    if component == "R":
        return (
            functions["RSS"] * ss_coefficient
            + functions["RDS"] * ds_coefficient
            + functions["RDD"] * dd_coefficient
            + functions["REP"] * ep_coefficient
        )
    transverse_ss = (
        0.5 * math.sin(2.0 * azimuth) * (mtt - mpp)
        - math.cos(2.0 * azimuth) * mtp
    )
    transverse_ds = math.sin(azimuth) * mrt - math.cos(azimuth) * mrp
    return functions["TSS"] * transverse_ss + functions["TDS"] * transverse_ds


class GridSearchTests(unittest.TestCase):
    def test_selected_windows_parses_station_phase_pairs(self) -> None:
        event = SeismicEvent(
            event_id="test",
            origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            latitude=0.0,
            longitude=0.0,
            depth_km=5.0,
            magnitude=3.0,
            place="Test",
        )
        request = InversionRequest(
            event=event,
            event_root=Path("/tmp/test"),
            method="grid_search",
            extra_options={
                "selected_windows": (
                    "XX.AAA.00:Regional_z,XX.AAA.00:Regional_t,"
                    "XX.BBB.--:not_a_window"
                ),
            },
        )

        self.assertEqual(
            InversionEngine()._selected_windows(request),
            {
                ("XX.AAA.00", "Regional_z"),
                ("XX.AAA.00", "Regional_t"),
            },
        )

    def test_minson_recombination_uses_instaseis_reciprocal_azimuth(self) -> None:
        engine = InversionEngine()
        origin = UTCDateTime(2024, 1, 1)
        greens = _FakeInstaseisDB(origin).get_greens_function()
        moment = np.asarray((1.3, -0.8, 0.4, 0.7, -1.1, 0.6), dtype=float)
        band = (1.0 / 30.0, 1.0 / 10.0)

        for geographic_azimuth in (17.0, 83.0, 146.0, 251.0):
            for phase, channel in (("Pz", "BHZ"), ("Pr", "BHR"), ("St", "BHT")):
                observed = _window_trace(origin, channel)
                design = engine._minson_design_matrix(
                    greens,
                    phase,
                    observed,
                    origin,
                    geographic_azimuth,
                    band,
                )
                expected = _independent_minson_synthetic(
                    greens,
                    phase,
                    observed,
                    origin,
                    geographic_azimuth,
                    band,
                    moment,
                )
                np.testing.assert_allclose(design @ moment, expected, rtol=1.0e-12, atol=1.0e-12)

    @unittest.skipUnless(
        os.environ.get("PYFOCAL_TEST_INSTASEIS_DB"),
        "Set PYFOCAL_TEST_INSTASEIS_DB for the real-database regression.",
    )
    def test_minson_recombination_matches_instaseis_get_seismograms(self) -> None:
        import instaseis
        from obspy.geodetics import gps2dist_azimuth, locations2degrees

        database = instaseis.open_db(os.environ["PYFOCAL_TEST_INSTASEIS_DB"])
        engine = InversionEngine()
        origin = UTCDateTime(2024, 1, 1)
        source_latitude, source_longitude = 38.0, -77.0
        receiver_latitude, receiver_longitude = 43.0, -72.0
        source_depth_m = 11_000.0
        distance_deg = locations2degrees(
            source_latitude,
            source_longitude,
            receiver_latitude,
            receiver_longitude,
        )
        _distance_m, azimuth_deg, _back_azimuth_deg = gps2dist_azimuth(
            source_latitude,
            source_longitude,
            receiver_latitude,
            receiver_longitude,
        )
        moment = engine._double_couple_coefficients(35.0, 50.0, 110.0) * 2.0e17
        source = instaseis.Source(
            latitude=source_latitude,
            longitude=source_longitude,
            depth_in_m=source_depth_m,
            m_tt=moment[0],
            m_pp=moment[1],
            m_rr=moment[2],
            m_tp=moment[3],
            m_rt=moment[4],
            m_rp=moment[5],
            origin_time=origin,
        )
        receiver = instaseis.Receiver(
            latitude=receiver_latitude,
            longitude=receiver_longitude,
            network="XX",
            station="TEST",
        )
        direct = database.get_seismograms(
            source=source,
            receiver=receiver,
            components="ZRT",
            kind="displacement",
        )
        greens = database.get_greens_function(
            epicentral_distance_in_degree=distance_deg,
            source_depth_in_m=source_depth_m,
            origin_time=origin,
            kind="displacement",
            return_obspy_stream=True,
        )
        band = (1.0 / 50.0, 1.0 / 8.0)
        for phase, component in (
            ("Regional_z", "Z"),
            ("Regional_r", "R"),
            ("Regional_t", "T"),
        ):
            observed = direct.select(component=component)[0]
            design = engine._minson_design_matrix(
                greens,
                phase,
                observed,
                origin,
                azimuth_deg,
                band,
            )
            expected = observed.copy()
            expected.taper(max_percentage=0.05, type="hann")
            expected.filter(
                "bandpass",
                freqmin=band[0],
                freqmax=band[1],
                corners=2,
                zerophase=True,
            )
            synthetic = design @ moment
            correlation = float(np.corrcoef(synthetic, expected.data)[0, 1])
            norm_ratio = float(np.linalg.norm(synthetic) / np.linalg.norm(expected.data))
            self.assertGreater(correlation, 0.999)
            self.assertGreater(norm_ratio, 0.98)
            self.assertLess(norm_ratio, 1.02)

    def test_alignment_uses_exact_normalized_correlation_on_fixed_support(self) -> None:
        engine = InversionEngine()
        random = np.random.default_rng(42)
        design = random.normal(size=(96, 6))
        coefficients = np.asarray((0.4, -0.7, 0.2, 1.1, -0.3, 0.8))
        synthetic = design @ coefficients
        observed = np.zeros_like(synthetic)
        observed[9:] = synthetic[:-9]

        terms = engine._prepare_alignment_terms(
            design,
            observed,
            delta_s=1.0,
            max_shift_s=15.0,
            np=np,
        )
        self.assertIsNotNone(terms)
        self.assertTrue(np.all(terms["sample_counts"] == len(observed)))
        np.testing.assert_allclose(
            terms["data_energies"],
            np.full(len(terms["lag_samples"]), np.dot(observed, observed)),
        )
        selected, correlations = engine._select_alignment_terms(
            coefficients[None, :],
            terms,
            np,
        )
        self.assertEqual(int(terms["lag_samples"][selected[0]]), 9)
        self.assertGreater(float(correlations[0]), 0.999999)

    def test_fractional_pick_shift_has_zero_fill_and_no_wrap(self) -> None:
        engine = InversionEngine()
        values = np.zeros((8, 2), dtype=float)
        values[2, :] = (2.0, 4.0)

        shifted = engine._shift_fixed_support_seconds(
            values,
            shift_s=1.5,
            delta_s=1.0,
            np=np,
        )

        np.testing.assert_allclose(shifted[3], (1.0, 2.0))
        np.testing.assert_allclose(shifted[4], (1.0, 2.0))
        np.testing.assert_allclose(shifted[:3], 0.0)
        np.testing.assert_allclose(shifted[5:], 0.0)

    def test_phase_rayleigh_reference_velocity_defaults_to_4p5_and_accepts_override(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent("phase-window", origin_dt, 0.0, 0.0, 8.0, 4.0, "test")
        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir)
            processed = event_root / "waveforms" / "processed"
            processed.mkdir(parents=True)
            for channel in ("BHZ", "BHT"):
                trace = Trace(data=np.sin(np.arange(701) * 2 * np.pi / 30))
                trace.stats.network, trace.stats.station = "XX", "TEST"
                trace.stats.location, trace.stats.channel = "00", channel
                trace.stats.starttime = origin - 120
                trace.stats.sac = {
                    "gcarc": 450.0 / 111.19, "dist": 450.0, "az": 35.0,
                    "evdp": 8.0, "evla": 0.0, "evlo": 0.0, "stla": 2.0, "stlo": 2.0,
                }
                trace.write(str(processed / f"{channel}.sac"), format="SAC")

            for name, velocity, options in (
                ("default", 4.5, {}),
                ("override", 4.0, {"phase_rayleigh_reference_velocity_km_s": "4.0"}),
            ):
                with self.subTest(name=name):
                    request = InversionRequest(
                        event, event_root, "grid_search",
                        extra_options={"use_p": "false", "use_s": "false", **options},
                    )
                    run = event_root / name
                    run.mkdir()
                    summary = engine._window_waveforms(request, run)
                    self.assertTrue(summary.startswith("Windowing complete"), summary)
                    index = json.loads((run / "window_index.json").read_text())
                    meta = index["XX.TEST.00"]["meta"]
                    distance_km = meta["distance_km"]
                    self.assertAlmostEqual(meta["Rayleigh_z"]["window_start_rel_s"], distance_km / velocity)
                    self.assertEqual(meta["Rayleigh_z"]["reference_velocity_km_s"], velocity)
                    self.assertAlmostEqual(meta["Love_t"]["window_start_rel_s"], distance_km / 5.0)

    def test_regional_full_waveform_windows_all_three_components_without_taup(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent(
            event_id="regional-window",
            origin_time=origin_dt,
            latitude=0.0,
            longitude=0.0,
            depth_km=8.0,
            magnitude=5.0,
            place="synthetic",
        )

        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir) / "event"
            processed = event_root / "waveforms" / "processed"
            processed.mkdir(parents=True)
            time = np.arange(601, dtype=float)
            for index, channel in enumerate(("BHZ", "BHR", "BHT")):
                trace = Trace(
                    data=(
                        np.sin(2.0 * np.pi * time / 20.0 + index * 0.4)
                        + 0.2 * np.sin(2.0 * np.pi * time / 28.0)
                    ).astype(np.float64)
                )
                trace.stats.network = "XX"
                trace.stats.station = "TEST"
                trace.stats.location = "00"
                trace.stats.channel = channel
                trace.stats.delta = 1.0
                trace.stats.starttime = origin - 120.0
                trace.stats.sac = {
                    "gcarc": 330.0 / 111.19,
                    "dist": 330.0,
                    "az": 35.0,
                    "evdp": 8.0,
                    "evla": 0.0,
                    "evlo": 0.0,
                    "stla": 2.0,
                    "stlo": 2.0,
                }
                trace.write(str(processed / f"XX.TEST.00.{channel}.sac"), format="SAC")

            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                extra_options={
                    "windowing_mode": "regional_full_waveform",
                    "phase_travel_times": "user provided",
                    "regional_period_range_s": "10-30",
                    "regional_rayleigh_reference_velocity_km_s": "3.3",
                    "regional_love_reference_velocity_km_s": "3.6",
                    "regional_pre_window_s": "40",
                    "regional_post_window_s": "50",
                    "minimum_window_coverage_fraction": "0.99",
                    "maximum_inversion_distance_deg": "10",
                },
            )
            inversion_dir = event_root / "inversion"
            inversion_dir.mkdir()
            summary = engine._window_waveforms(request, inversion_dir)
            index = json.loads((inversion_dir / "window_index.json").read_text(encoding="utf-8"))
            qc_summary = json.loads((inversion_dir / "window_qc.json").read_text(encoding="utf-8"))

            request_with_p = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                velocity_model="ak135",
                extra_options={
                    "windowing_mode": "regional_full_waveform",
                    "regional_include_p": "true",
                    "phase_travel_times": "taup",
                    "p_window_s": "30",
                    "p_period_range_s": "4-12",
                    "body_wave_position_fraction": "0.25",
                    "regional_period_range_s": "10-30",
                    "regional_rayleigh_reference_velocity_km_s": "3.3",
                    "regional_love_reference_velocity_km_s": "3.6",
                    "regional_pre_window_s": "40",
                    "regional_post_window_s": "50",
                    "minimum_window_coverage_fraction": "0.99",
                    "maximum_inversion_distance_deg": "10",
                },
            )
            inversion_p_dir = event_root / "inversion_with_p"
            inversion_p_dir.mkdir()
            p_summary = engine._window_waveforms(request_with_p, inversion_p_dir)
            p_index = json.loads(
                (inversion_p_dir / "window_index.json").read_text(encoding="utf-8")
            )
            p_qc_summary = json.loads(
                (inversion_p_dir / "window_qc.json").read_text(encoding="utf-8")
            )
            pick_store = PPickStore(event_root, event)
            pick_store.set_manual("XX.TEST.00", 80.0)
            anchored_request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                velocity_model="ak135",
                extra_options={
                    **request_with_p.extra_options,
                    "p_time_alignment": "phase_pick_anchored",
                },
            )
            anchored_dir = event_root / "inversion_with_p_pick"
            anchored_dir.mkdir()
            anchored_summary = engine._window_waveforms(
                anchored_request,
                anchored_dir,
            )
            anchored_index = json.loads(
                (anchored_dir / "window_index.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertTrue(summary.startswith("Windowing complete"), summary)
        self.assertEqual(qc_summary["accepted_window_count"], 3)
        self.assertEqual(qc_summary["windowing_mode"], "regional_full_waveform")
        station = index["XX.TEST.00"]
        self.assertEqual(station["meta"]["windowing_mode"], "regional_full_waveform")
        self.assertEqual(
            {name for name in station if name.startswith("Regional_")},
            {"Regional_z", "Regional_r", "Regional_t"},
        )
        for phase in ("Regional_z", "Regional_r"):
            metadata = station["meta"][phase]
            self.assertAlmostEqual(metadata["window_start_rel_s"], 60.0, places=5)
            self.assertAlmostEqual(metadata["reference_velocity_km_s"], 3.3)
            self.assertAlmostEqual(metadata["window_duration_s"], 90.0, places=5)
            self.assertGreaterEqual(metadata["coverage_fraction"], 0.99)
        transverse_metadata = station["meta"]["Regional_t"]
        self.assertAlmostEqual(
            transverse_metadata["window_start_rel_s"],
            330.0 / 3.6 - 40.0,
            places=5,
        )
        self.assertAlmostEqual(
            transverse_metadata["reference_velocity_km_s"],
            3.6,
        )
        self.assertEqual(
            transverse_metadata["surface_wave_type"],
            "Love",
        )
        self.assertAlmostEqual(
            transverse_metadata["window_duration_s"],
            90.0,
            places=5,
        )
        self.assertGreaterEqual(
            transverse_metadata["coverage_fraction"],
            0.99,
        )
        self.assertTrue(p_summary.startswith("Windowing complete"), p_summary)
        self.assertEqual(p_qc_summary["accepted_window_count"], 5)
        p_station = p_index["XX.TEST.00"]
        self.assertTrue(p_station["meta"]["regional_include_p"])
        self.assertIn("Pz", p_station)
        self.assertIn("Pr", p_station)
        self.assertAlmostEqual(p_station["meta"]["Pz"]["window_duration_s"], 30.0)
        self.assertAlmostEqual(
            p_station["meta"]["Pz"]["predicted_tt_s"]
            - p_station["meta"]["Pz"]["window_start_rel_s"],
            7.5,
            places=5,
        )
        self.assertTrue(
            anchored_summary.startswith("Windowing complete"),
            anchored_summary,
        )
        anchored_p = anchored_index["XX.TEST.00"]["meta"]["Pz"]
        self.assertAlmostEqual(anchored_p["window_start_rel_s"], 72.5)
        self.assertEqual(anchored_p["observed_pick_source"], "manual")
        self.assertAlmostEqual(anchored_p["observed_pick_time_s"], 80.0)
        self.assertAlmostEqual(
            anchored_p["anchor_shift_s"],
            80.0 - anchored_p["synthetic_pick_time_s"],
        )

    def test_station_balanced_weighting_gives_each_station_unit_energy(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        request = InversionRequest(
            event=SeismicEvent(
                event_id="weights",
                origin_time=origin_dt,
                latitude=0.0,
                longitude=0.0,
                depth_km=5.0,
                magnitude=4.0,
                place="synthetic",
            ),
            event_root=Path("."),
            method="grid_search",
            extra_options={
                "windowing_mode": "regional_full_waveform",
                "trace_weight_mode": "station_balanced",
            },
        )
        records = [
            {
                "phase": "Regional_z",
                "design": np.ones((8, 6)),
                "observed": np.arange(1.0, 9.0),
            },
            {
                "phase": "Regional_t",
                "design": np.ones((5, 6)) * 2.0,
                "observed": np.arange(1.0, 6.0) * 3.0,
            },
        ]
        engine._apply_trace_weights("XX.TEST.00", records, {}, request, np)
        weighted_energy = sum(float(np.dot(item["observed"], item["observed"])) for item in records)
        self.assertAlmostEqual(weighted_energy, 1.0, places=12)

    def test_distance_weighting_matches_cps_reference_distance_rule(self) -> None:
        engine = InversionEngine()
        request = InversionRequest(
            event=SeismicEvent(
                event_id="weights",
                origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                latitude=0.0,
                longitude=0.0,
                depth_km=5.0,
                magnitude=4.0,
                place="synthetic",
            ),
            event_root=Path("."),
            method="grid_search",
            extra_options={
                "windowing_mode": "regional_full_waveform",
                "trace_weight_mode": "distance",
                "trace_distance_reference_km": "100",
            },
        )
        records = [
            {
                "phase": "Regional_z",
                "design": np.ones((4, 6)),
                "observed": np.ones(4),
            }
        ]
        details = engine._apply_trace_weights(
            "XX.TEST.00",
            records,
            {"distance_km": 400.0},
            request,
            np,
        )
        self.assertEqual(details["mode"], "distance")
        self.assertAlmostEqual(records[0]["weight"], 0.25)
        np.testing.assert_allclose(records[0]["observed"], 0.25)

    def test_slu_regional_window_uses_cut_then_causal_filter(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent(
            event_id="slu-processing",
            origin_time=origin_dt,
            latitude=0.0,
            longitude=0.0,
            depth_km=8.0,
            magnitude=4.0,
            place="synthetic",
        )
        with tempfile.TemporaryDirectory() as tempdir:
            event_root = Path(tempdir)
            processed = event_root / "waveforms" / "processed"
            processed.mkdir(parents=True)
            time = np.arange(601, dtype=float)
            trace = Trace(
                data=(
                    np.sin(2.0 * np.pi * time / 20.0)
                    + 0.2 * np.sin(2.0 * np.pi * time / 8.0)
                ).astype(np.float64)
            )
            trace.stats.network = "XX"
            trace.stats.station = "TEST"
            trace.stats.location = "00"
            trace.stats.channel = "BHZ"
            trace.stats.delta = 1.0
            trace.stats.starttime = origin
            trace.stats.sac = {
                "gcarc": 330.0 / 111.19,
                "dist": 330.0,
                "az": 35.0,
                "evdp": 8.0,
                "evla": 0.0,
                "evlo": 0.0,
                "stla": 2.0,
                "stlo": 2.0,
            }
            trace.write(str(processed / "XX.TEST.00.BHZ.sac"), format="SAC")
            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                extra_options={
                    "windowing_mode": "regional_full_waveform",
                    "regional_processing_style": "slu_cps",
                    "regional_period_range_s": "14.285714-33.333333",
                    "regional_reference_velocity_km_s": "3.3",
                    "regional_pre_window_s": "40",
                    "regional_post_window_s": "50",
                    "minimum_window_coverage_fraction": "0.99",
                },
            )
            inversion_dir = event_root / "inversion"
            inversion_dir.mkdir()
            summary = engine._window_waveforms(request, inversion_dir)
            index = json.loads(
                (inversion_dir / "window_index.json").read_text(encoding="utf-8")
            )

        self.assertTrue(summary.startswith("Windowing complete"), summary)
        metadata = index["XX.TEST.00"]["meta"]
        self.assertEqual(metadata["regional_processing_style"], "slu_cps")
        self.assertAlmostEqual(
            metadata["Regional_z"]["window_start_rel_s"], 60.0, places=5
        )

    def test_station_components_rotates_compatible_ne_pair(self) -> None:
        engine = InversionEngine()
        north = Trace(data=np.arange(20.0))
        east = Trace(data=np.arange(20.0) * 2.0)
        for trace, channel in ((north, "BHN"), (east, "BHE")):
            trace.stats.channel = channel
            trace.stats.delta = 1.0
            trace.stats.starttime = UTCDateTime(0)
            trace.stats.sac = {"baz": 45.0}
        components = engine._station_components([north, east])
        self.assertEqual(components["R"].stats.channel, "BHR")
        self.assertEqual(components["T"].stats.channel, "BHT")
        self.assertEqual(components["R"].stats.npts, 20)
        self.assertEqual(components["T"].stats.npts, 20)

    def test_grid_reference_points_parses_and_normalizes_sdr(self) -> None:
        engine = InversionEngine()
        request = InversionRequest(
            event=SeismicEvent(
                event_id="reference",
                origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                latitude=0.0,
                longitude=0.0,
                depth_km=5.0,
                magnitude=4.0,
                place="synthetic",
            ),
            event_root=Path("."),
            method="grid_search",
            extra_options={
                "grid_reference_sdr": "515,55,385; bad; 20,95,10"
            },
        )
        self.assertEqual(
            engine._grid_reference_points(request),
            [(155.0, 55.0, 25.0)],
        )

    def test_instaseis_grid_search_recovers_synthetic_solution(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent(
            event_id="synthetic",
            origin_time=origin_dt,
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=5.0,
            place="synthetic",
        )

        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            event_root = root / "event"
            inversion_dir = event_root / "inversion"
            windows_dir = inversion_dir / "windows" / "XX.TEST.00"
            windows_dir.mkdir(parents=True)
            db_path = root / "fake_instaseis_db"
            db_path.mkdir()

            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                extra_options={
                    "instaseis_db_path": str(db_path),
                    "waveform_units": "DISP",
                    "p_period_range_s": "10-30",
                    "s_period_range_s": "10-30",
                    "grid_strike_step_deg": "30",
                    "grid_dip_step_deg": "15",
                    "grid_rake_step_deg": "30",
                },
            )
            fake_db = _FakeInstaseisDB(origin)

            true_coefficients = engine._double_couple_coefficients(60.0, 30.0, 0.0)
            scalar_moment = 2.0e17
            paths: dict[str, str] = {}
            for phase, channel in (("Pz", "BHZ"), ("Pr", "BHR"), ("St", "BHT")):
                trace = _window_trace(origin, channel)
                design = engine._minson_design_matrix(
                    fake_db.get_greens_function(), phase, trace, origin, 35.0, (1.0 / 30.0, 1.0 / 10.0)
                )
                self.assertIsNotNone(design)
                trace.data = design @ true_coefficients * scalar_moment
                path = windows_dir / f"{phase}.sac"
                trace.write(str(path), format="SAC")
                paths[phase] = str(path)

            index = {
                "XX.TEST.00": {
                    "meta": {"distance_deg": 20.0, "azimuth_deg": 35.0},
                    **paths,
                }
            }
            (inversion_dir / "window_index.json").write_text(json.dumps(index), encoding="utf-8")

            fake_module = types.SimpleNamespace(open_db=lambda _: fake_db)
            with mock.patch.dict(sys.modules, {"instaseis": fake_module}):
                result = engine._run_instaseis_grid_search(request, inversion_dir)
                spectrum_request = InversionRequest(
                    event=event,
                    event_root=event_root,
                    method="grid_search",
                    extra_options={
                        **request.extra_options,
                        "grid_misfit_mode": "amplitude_spectrum",
                        "spectral_taper_fraction": "0.05",
                        "spectral_frequency_weighting": "log",
                    },
                )
                spectrum_result = engine._run_instaseis_grid_search(
                    spectrum_request, inversion_dir
                )
                progress = []
                depth_request = replace(
                    spectrum_request,
                    extra_options={
                        **spectrum_request.extra_options,
                        "grid_depth_min_km": "10",
                        "grid_depth_max_km": "13",
                        "grid_depth_step_km": "3",
                    },
                )
                engine._run_instaseis_depth_grid_search(depth_request, inversion_dir, progress=progress.append)

        for depth_label in ("Depth 1/2 (10 km)", "Depth 2/2 (13 km)"):
            stage = f"{depth_label} · Evaluating mechanisms"
            counts = [update.completed for update in progress if update.stage == stage]
            self.assertEqual(counts[0], 0)
            self.assertEqual(counts[-1], 1008)
            self.assertEqual(counts, sorted(set(counts)))
            self.assertIn(GridSearchProgress(f"{depth_label} · Comparing amplitude spectra", 3, 3), progress)

        best = result["best_solution"]
        self.assertEqual(result["waveform_count"], 3)
        self.assertGreater(result["evaluated_candidates"], 0)
        self.assertGreater(best["variance_reduction"], 0.999999)
        self.assertAlmostEqual(best["scalar_moment_nm"], scalar_moment, delta=scalar_moment * 1.0e-6)
        self.assertEqual(
            spectrum_result["misfit_objective"]["mode"],
            "amplitude_spectrum",
        )
        self.assertEqual(
            spectrum_result["surface_time_alignment"]["mode"], "none"
        )
        self.assertGreater(
            spectrum_result["best_solution"]["spectral_variance_reduction"],
            0.999,
        )

    def test_inversion_uses_only_rotated_horizontal_components(self) -> None:
        engine = InversionEngine()
        traces = []
        for channel in ("BHZ", "BHN", "BHE", "BHR", "BHT"):
            trace = Trace(data=np.ones(8))
            trace.stats.channel = channel
            traces.append(trace)

        components = engine._station_components(traces)

        self.assertEqual(components["Z"].stats.channel, "BHZ")
        self.assertEqual(components["R"].stats.channel, "BHR")
        self.assertEqual(components["T"].stats.channel, "BHT")

    def test_surface_waveform_alignment_recovers_delayed_synthetics(self) -> None:
        """Positive saved shifts delay the synthetic relative to observed data."""
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent(
            event_id="synthetic-shifted",
            origin_time=origin_dt,
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=5.0,
            place="synthetic",
        )

        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            event_root = root / "event"
            inversion_dir = event_root / "inversion"
            windows_dir = inversion_dir / "windows" / "XX.TEST.00"
            windows_dir.mkdir(parents=True)
            db_path = root / "fake_instaseis_db"
            db_path.mkdir()
            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                extra_options={
                    "instaseis_db_path": str(db_path),
                    "waveform_units": "DISP",
                    "rayleigh_period_range_s": "20-60",
                    "love_period_range_s": "20-60",
                    "grid_strike_step_deg": "30",
                    "grid_dip_step_deg": "15",
                    "grid_rake_step_deg": "30",
                    "surface_time_alignment": "waveform_xcorr",
                    "surface_max_time_shift_s": "10",
                },
            )
            fake_db = _FakeInstaseisDB(origin)
            true_coefficients = engine._double_couple_coefficients(60.0, 30.0, 0.0)
            scalar_moment = 2.0e17
            delayed_by_samples = 7
            paths: dict[str, str] = {}
            for phase, channel in (("Rayleigh_z", "BHZ"), ("Love_t", "BHT")):
                trace = _window_trace(origin, channel)
                shifted_grid = trace.copy()
                shift = delayed_by_samples if phase == "Rayleigh_z" else -delayed_by_samples
                shifted_grid.stats.starttime -= shift * float(trace.stats.delta)
                design = engine._minson_design_matrix(
                    fake_db.get_greens_function(), phase, shifted_grid, origin, 35.0, (1.0 / 60.0, 1.0 / 20.0)
                )
                self.assertIsNotNone(design)
                trace.data = design @ true_coefficients * scalar_moment
                self.assertTrue(np.all(trace.data[[0, -1]] != 0.0))
                path = windows_dir / f"{phase}.sac"
                trace.write(str(path), format="SAC")
                paths[phase] = str(path)

            index = {
                "XX.TEST.00": {
                    "meta": {"distance_deg": 20.0, "azimuth_deg": 35.0},
                    **paths,
                }
            }
            (inversion_dir / "window_index.json").write_text(json.dumps(index), encoding="utf-8")

            fake_module = types.SimpleNamespace(open_db=lambda _: fake_db)
            with mock.patch.dict(sys.modules, {"instaseis": fake_module}):
                result = engine._run_instaseis_grid_search(request, inversion_dir)

        alignment = result["surface_time_alignment"]
        self.assertEqual(alignment["mode"], "waveform_xcorr")
        self.assertEqual(len(alignment["best_solution_shifts"]), 2)
        for item in alignment["best_solution_shifts"]:
            expected = delayed_by_samples if item["window"] == "Rayleigh_z" else -delayed_by_samples
            self.assertAlmostEqual(item["shift_s"], expected, places=6)
            self.assertGreater(item["correlation"], 0.999)
        self.assertGreater(result["best_solution"]["variance_reduction"], 0.999999)

    def test_shared_p_alignment_recovers_one_station_lag_for_pz_pr(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent(
            event_id="synthetic-p-shifted",
            origin_time=origin_dt,
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=5.0,
            place="synthetic",
        )

        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            event_root = root / "event"
            inversion_dir = event_root / "inversion"
            windows_dir = inversion_dir / "windows" / "XX.TEST.00"
            windows_dir.mkdir(parents=True)
            db_path = root / "fake_instaseis_db"
            db_path.mkdir()
            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                extra_options={
                    "instaseis_db_path": str(db_path),
                    "waveform_units": "DISP",
                    "windowing_mode": "regional_full_waveform",
                    "regional_include_p": "true",
                    "p_time_alignment": "shared_waveform_xcorr",
                    "p_max_time_shift_s": "10",
                    "p_period_range_s": "10-30",
                    "grid_strike_step_deg": "30",
                    "grid_dip_step_deg": "15",
                    "grid_rake_step_deg": "30",
                },
            )
            fake_db = _FakeInstaseisDB(origin)
            true_coefficients = engine._double_couple_coefficients(
                60.0, 30.0, 0.0
            )
            scalar_moment = 2.0e17
            delayed_by_samples = 5
            paths: dict[str, str] = {}
            for phase, channel in (("Pz", "BHZ"), ("Pr", "BHR")):
                trace = _window_trace(origin, channel)
                shifted_grid = trace.copy()
                shifted_grid.stats.starttime -= delayed_by_samples * float(trace.stats.delta)
                design = engine._minson_design_matrix(
                    fake_db.get_greens_function(),
                    phase,
                    shifted_grid,
                    origin,
                    35.0,
                    (1.0 / 30.0, 1.0 / 10.0),
                )
                self.assertIsNotNone(design)
                trace.data = design @ true_coefficients * scalar_moment
                self.assertTrue(np.all(trace.data[[0, -1]] != 0.0))
                path = windows_dir / f"{phase}.sac"
                trace.write(str(path), format="SAC")
                paths[phase] = str(path)

            index = {
                "XX.TEST.00": {
                    "meta": {"distance_deg": 20.0, "azimuth_deg": 35.0},
                    **paths,
                }
            }
            (inversion_dir / "window_index.json").write_text(
                json.dumps(index),
                encoding="utf-8",
            )

            fake_module = types.SimpleNamespace(open_db=lambda _: fake_db)
            with mock.patch.dict(sys.modules, {"instaseis": fake_module}):
                result = engine._run_instaseis_grid_search(
                    request,
                    inversion_dir,
                )

        alignment = result["p_time_alignment"]
        self.assertEqual(alignment["mode"], "shared_waveform_xcorr")
        self.assertEqual(len(alignment["best_solution_shifts"]), 2)
        self.assertEqual(
            {item["window"] for item in alignment["best_solution_shifts"]},
            {"Pz", "Pr"},
        )
        for item in alignment["best_solution_shifts"]:
            self.assertAlmostEqual(item["shift_s"], delayed_by_samples)
        self.assertGreater(result["best_solution"]["variance_reduction"], 0.999999)

    def test_phase_pick_anchor_shifts_only_p_synthetics(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent(
            event_id="synthetic-p-picked",
            origin_time=origin_dt,
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=5.0,
            place="synthetic",
        )

        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            event_root = root / "event"
            inversion_dir = event_root / "inversion"
            windows_dir = inversion_dir / "windows" / "XX.TEST.00"
            windows_dir.mkdir(parents=True)
            db_path = root / "fake_instaseis_db"
            db_path.mkdir()
            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="grid_search",
                extra_options={
                    "instaseis_db_path": str(db_path),
                    "waveform_units": "DISP",
                    "windowing_mode": "regional_full_waveform",
                    "regional_include_p": "true",
                    "p_time_alignment": "phase_pick_anchored",
                    "p_max_time_shift_s": "10",
                    "p_period_range_s": "10-30",
                    "grid_strike_step_deg": "30",
                    "grid_dip_step_deg": "15",
                    "grid_rake_step_deg": "30",
                },
            )
            fake_db = _FakeInstaseisDB(origin)
            true_coefficients = engine._double_couple_coefficients(
                60.0,
                30.0,
                0.0,
            )
            scalar_moment = 2.0e17
            delayed_by_samples = 5
            paths: dict[str, str] = {}
            phase_meta: dict[str, dict[str, object]] = {}
            for phase, channel in (("Pz", "BHZ"), ("Pr", "BHR")):
                trace = _window_trace(origin, channel)
                shifted_grid = trace.copy()
                shifted_grid.stats.starttime -= delayed_by_samples * float(trace.stats.delta)
                design = engine._minson_design_matrix(
                    fake_db.get_greens_function(),
                    phase,
                    shifted_grid,
                    origin,
                    35.0,
                    (1.0 / 30.0, 1.0 / 10.0),
                )
                self.assertIsNotNone(design)
                trace.data = design @ true_coefficients * scalar_moment
                self.assertTrue(np.all(trace.data[[0, -1]] != 0.0))
                path = windows_dir / f"{phase}.sac"
                trace.write(str(path), format="SAC")
                paths[phase] = str(path)
                phase_meta[phase] = {
                    "anchor_shift_s": float(delayed_by_samples),
                    "observed_pick_source": "manual",
                    "observed_pick_time_s": 45.0,
                    "synthetic_pick_time_s": 40.0,
                    "anchor_reference_depth_km": 10.0,
                }

            index = {
                "XX.TEST.00": {
                    "meta": {
                        "distance_deg": 20.0,
                        "azimuth_deg": 35.0,
                        **phase_meta,
                    },
                    **paths,
                }
            }
            (inversion_dir / "window_index.json").write_text(
                json.dumps(index),
                encoding="utf-8",
            )

            fake_module = types.SimpleNamespace(open_db=lambda _: fake_db)
            with mock.patch.dict(sys.modules, {"instaseis": fake_module}):
                result = engine._run_instaseis_grid_search(
                    request,
                    inversion_dir,
                )

        alignment = result["p_time_alignment"]
        self.assertEqual(alignment["mode"], "phase_pick_anchored")
        self.assertEqual(len(alignment["best_solution_shifts"]), 2)
        for item in alignment["best_solution_shifts"]:
            self.assertAlmostEqual(item["shift_s"], delayed_by_samples)
            self.assertAlmostEqual(item["applied_shift_s"], delayed_by_samples)
            self.assertEqual(item["pick_source"], "manual")
        self.assertGreater(result["best_solution"]["variance_reduction"], 0.999999)

    def test_isotropic_envelope_alignment_recovers_lag_without_polarity(self) -> None:
        from scipy.signal import hilbert

        engine = InversionEngine()
        time = np.arange(240, dtype=float)
        synthetic = np.exp(-((time - 110.0) / 28.0) ** 2) * np.cos(0.22 * time)
        delayed_by_samples = 9
        observed = np.zeros_like(synthetic)
        # Reverse polarity to verify that the envelope, not the waveform sign,
        # controls the station shift.
        observed[delayed_by_samples:] = -synthetic[:-delayed_by_samples]

        shift_s, correlation = engine._select_envelope_shift(
            synthetic,
            observed,
            delta_s=1.0,
            max_shift_s=20.0,
            hilbert=hilbert,
            np=np,
        )

        self.assertEqual(shift_s, delayed_by_samples)
        self.assertIsNotNone(correlation)
        self.assertGreater(correlation, 0.99)

    def test_direct_least_squares_recovers_full_moment_tensor(self) -> None:
        engine = InversionEngine()
        origin_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        origin = UTCDateTime(origin_dt)
        event = SeismicEvent(
            event_id="synthetic-direct",
            origin_time=origin_dt,
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=5.0,
            place="synthetic",
        )

        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            event_root = root / "event"
            inversion_dir = event_root / "inversion"
            windows_dir = inversion_dir / "windows" / "XX.TEST.00"
            windows_dir.mkdir(parents=True)
            db_path = root / "fake_instaseis_db"
            db_path.mkdir()
            request = InversionRequest(
                event=event,
                event_root=event_root,
                method="least_squares",
                extra_options={
                    "instaseis_db_path": str(db_path),
                    "waveform_units": "DISP",
                    "rayleigh_period_range_s": "20-60",
                    "love_period_range_s": "20-60",
                },
            )
            fake_db = _FakeInstaseisDB(origin)
            true_moment = np.array([1.5e17, -0.8e17, 0.5e17, 1.1e17, -0.6e17, 0.9e17])
            paths: dict[str, str] = {}
            for phase, channel in (("Rayleigh_z", "BHZ"), ("Love_t", "BHT")):
                trace = _window_trace(origin, channel)
                design = engine._minson_design_matrix(
                    fake_db.get_greens_function(), phase, trace, origin, 35.0, (1.0 / 60.0, 1.0 / 20.0)
                )
                self.assertIsNotNone(design)
                trace.data = design @ true_moment
                path = windows_dir / f"{phase}.sac"
                trace.write(str(path), format="SAC")
                paths[phase] = str(path)
            index = {"XX.TEST.00": {"meta": {"distance_deg": 20.0, "azimuth_deg": 35.0}, **paths}}
            (inversion_dir / "window_index.json").write_text(json.dumps(index), encoding="utf-8")
            (inversion_dir / "results.json").write_text(
                json.dumps(
                    {
                        "grid_search": {
                            "best_solution": {
                                key: float(value)
                                for key, value in zip(("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp"), true_moment)
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            fake_module = types.SimpleNamespace(open_db=lambda _: fake_db)
            with mock.patch.dict(sys.modules, {"instaseis": fake_module}):
                result = engine._run_direct_least_squares(request, inversion_dir)
                cached_solver = InstaseisForwardSolver(fake_db, db_path)
                with mock.patch.object(
                    engine,
                    "_open_forward_solver",
                    side_effect=AssertionError(
                        "The supplied appraisal solver should be reused."
                    ),
                ):
                    fixed_result = engine.run_aligned_full_moment_tensor(
                        request,
                        inversion_dir,
                        window_shifts={
                            ("XX.TEST.00", "Rayleigh_z"): 0.0,
                            ("XX.TEST.00", "Love_t"): 0.0,
                        },
                        selected_windows={
                            ("XX.TEST.00", "Rayleigh_z"),
                            ("XX.TEST.00", "Love_t"),
                        },
                        forward_solver=cached_solver,
                    )

        solution = result["solution"]
        recovered = np.array([solution[key] for key in ("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp")])
        np.testing.assert_allclose(recovered, true_moment, rtol=1.0e-6, atol=1.0e7)
        self.assertGreater(solution["variance_reduction"], 0.999999)
        self.assertEqual(result["surface_envelope_alignment"]["effective_max_shift_s"], 30.0)
        fixed_solution = fixed_result["solution"]
        fixed_recovered = np.array(
            [
                fixed_solution[key]
                for key in (
                    "m_tt",
                    "m_pp",
                    "m_rr",
                    "m_tp",
                    "m_rt",
                    "m_rp",
                )
            ]
        )
        np.testing.assert_allclose(
            fixed_recovered,
            true_moment,
            rtol=1.0e-6,
            atol=1.0e7,
        )
        self.assertEqual(
            fixed_result["surface_envelope_alignment"]["mode"],
            "fixed_appraisal_window_shifts",
        )
        self.assertEqual(fixed_result["selected_window_count"], 2)

    def test_full_mt_source_type_decomposition_end_members(self) -> None:
        engine = InversionEngine()
        cases = (
            (
                np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
                (100.0, 0.0, 0.0),
            ),
            (
                engine._double_couple_coefficients(0.0, 90.0, 0.0),
                (0.0, 100.0, 0.0),
            ),
            (
                np.array([2.0, -1.0, -1.0, 0.0, 0.0, 0.0]),
                (0.0, 0.0, 100.0),
            ),
        )
        for moment, expected in cases:
            decomposition = engine._moment_tensor_decomposition(moment, np)
            actual = (
                decomposition["signed_isotropic_percent"],
                decomposition["double_couple_percent"],
                decomposition["clvd_percent"],
            )
            np.testing.assert_allclose(actual, expected, atol=1.0e-10)

    def test_strike_slip_tensor_matches_instaseis_sdr_convention(self) -> None:
        coefficients = InversionEngine()._double_couple_coefficients(0.0, 90.0, 0.0)

        np.testing.assert_allclose(coefficients, np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0]), atol=1.0e-12)

    def test_amplitude_spectrum_terms_recover_scale_and_mechanism(self) -> None:
        """Amplitude spectra can recover a DC basis up to the expected sign flip."""
        engine = InversionEngine()
        random = np.random.default_rng(2026)
        basis = random.normal(size=(31, 6)) + 1j * random.normal(size=(31, 6))
        true = engine._double_couple_coefficients(35.0, 55.0, -70.0)
        wrong = engine._double_couple_coefficients(145.0, 30.0, 90.0)
        scale = 2.5e16
        observed = np.abs(basis @ true) * scale
        records = [
            {
                "design_spectrum": basis,
                "observed_amplitude": observed,
                "data_energy": float(observed @ observed),
                "sample_count": len(observed),
            }
        ]
        numerator, denominator, energy, count = engine._spectral_amplitude_terms(
            np.asarray((true, wrong)), records, np
        )
        moments = numerator / denominator
        residuals = energy - 2.0 * moments * numerator + moments * moments * denominator

        self.assertEqual(count, len(observed))
        self.assertAlmostEqual(float(moments[0]), scale, delta=scale * 1.0e-12)
        # The expanded residual subtracts dot products of order data energy.
        roundoff = count * np.finfo(float).eps
        self.assertLessEqual(abs(float(residuals[0])) / energy, roundoff)
        self.assertGreater(float(residuals[1]), energy * 1.0e-3)

    def test_amplitude_spectrum_preparation_is_insensitive_to_time_shift(self) -> None:
        engine = InversionEngine()
        npts = 1024
        delta_s = 0.25
        time = np.arange(npts) * delta_s
        envelope = np.exp(-((time - 130.0) / 25.0) ** 2)
        signal = envelope * (
            np.sin(2.0 * np.pi * 0.15 * time)
            + 0.4 * np.cos(2.0 * np.pi * 0.28 * time)
        )
        design = np.column_stack(
            (signal, 0.5 * signal, np.zeros((npts, 4)))
        )
        shifted_signal = np.zeros_like(signal)
        shift = 24
        shifted_signal[shift:] = signal[:-shift]

        reference = engine._prepare_amplitude_spectrum_record(
            design, signal, delta_s, (0.1, 0.5), 0.05, "log", np
        )
        shifted = engine._prepare_amplitude_spectrum_record(
            design, shifted_signal, delta_s, (0.1, 0.5), 0.05, "log", np
        )

        self.assertIsNotNone(reference)
        self.assertIsNotNone(shifted)
        correlation = float(
            np.corrcoef(
                reference["observed_amplitude"],
                shifted["observed_amplitude"],
            )[0, 1]
        )
        self.assertGreater(correlation, 0.995)
