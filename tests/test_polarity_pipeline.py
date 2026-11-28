from __future__ import annotations

import csv
import importlib.util
import json
import sys
from argparse import Namespace
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from pyfocal.models import SeismicEvent
from pyfocal.utils.project_layout import write_event_metadata


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_wabash_20141008_polarity.py"
_SPEC = importlib.util.spec_from_file_location("polarity_pipeline", _SCRIPT)
pipeline = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pipeline)


def test_first_arrival_never_falls_back_to_an_s_phase() -> None:
    model = Mock()
    model.get_travel_times.side_effect = [[], [SimpleNamespace(name="S", time=10.0)]]
    with pytest.raises(RuntimeError, match="no P arrival"):
        pipeline._first_p_arrival(model, 10.0, 1.0)


@pytest.mark.parametrize("invalid_score", ["nan", "1.1", "-1.1"])
def test_pick_selection_prefers_an_eligible_p_over_a_closer_bad_pick(tmp_path: Path, invalid_score: str) -> None:
    event = SeismicEvent(
        event_id="test", origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        latitude=0.0, longitude=0.0, depth_km=10.0, magnitude=3.0, place="Test",
    )
    (tmp_path / "metadata").mkdir()
    write_event_metadata(tmp_path, event)
    manifest = [{"station": "XX.TEST.--", "eqnet_station_id": "XX.TEST..BH",
                 "latitude": 0.0, "longitude": 0.5, "input_file": "unused.mseed",
                 "vertical_channel": "BHZ"}]
    pick_path = tmp_path / "picks.csv"
    predicted = UTCDateTime(event.origin_time) + 10.0
    with pick_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("station_id", "phase_type", "phase_time", "phase_score", "phase_polarity"))
        writer.writeheader()
        for residual, probability, score in ((0.0, 0.99, invalid_score), (0.1, 0.1, 0.9), (0.5, 0.9, 0.8)):
            writer.writerow({"station_id": "XX.TEST..BH", "phase_type": "P",
                             "phase_time": str(predicted + residual), "phase_score": probability,
                             "phase_polarity": score})
    model = Mock()
    model.get_travel_times.return_value = [SimpleNamespace(name="P", time=10.0, takeoff_angle=120.0)]
    with patch("obspy.taup.TauPyModel", return_value=model), patch.object(pipeline, "_trace_snr", return_value=5.0):
        observations, qc = pipeline.select_polarities(
            tmp_path, manifest, pick_path, taup_model_name="ak135",
            maximum_pick_residual_s=4.0, minimum_phase_probability=0.3,
            minimum_polarity_confidence=0.5, minimum_snr=2.0,
        )
    assert len(observations) == 1
    assert observations[0].pick_residual_s == pytest.approx(0.5)
    assert observations[0].polarity_score == 0.8
    assert qc[0]["accepted"]


def test_qc_plot_accepts_a_rejected_pick_with_unavailable_snr(tmp_path: Path) -> None:
    trace = Trace(data=np.sin(np.arange(600, dtype=float) * 0.1))
    trace.stats.delta = 0.01
    trace.stats.starttime = UTCDateTime(2024, 1, 1)
    trace.stats.channel = "BHZ"
    source = tmp_path / "input.mseed"
    Stream([trace]).write(str(source), format="MSEED")
    output = tmp_path / "qc.png"
    pipeline.plot_pick_qc([{
        "station": "XX.TEST.--", "input_file": str(source), "distance_km": 20.0,
        "pick_time_utc": str(trace.stats.starttime + 2.0), "pick_residual_s": 0.1,
        "phase_probability": 0.8, "polarity_score": 0.9, "polarity": "U",
        "snr": None, "accepted": False,
    }], output)
    assert output.is_file()


@pytest.mark.parametrize("dip,gain,sign", [(-90., -10., -1), (90., -10., 1), (-90., 10., 1), (90., 10., -1)])
def test_staging_corrects_vertical_orientation_and_response_gain_sign(tmp_path, dip, gain, sign):
    event = SeismicEvent("test", datetime(2024, 1, 1, tzinfo=timezone.utc), 0., 0., 10., 3., "Test")
    (tmp_path/"metadata").mkdir()
    (tmp_path/"waveforms/raw").mkdir(parents=True)
    write_event_metadata(tmp_path, event)
    traces = Stream()
    for channel in ("BHE", "BHN", "BHZ"):
        trace = Trace(np.arange(100, dtype=np.int32), dict(network="XX", station="TEST", location="00",
                      channel=channel, starttime=UTCDateTime(event.origin_time), delta=.01))
        traces.append(trace)
    inventory = Mock()
    inventory.get_orientation.return_value = {"dip": dip}
    inventory.get_response.return_value = SimpleNamespace(instrument_sensitivity=SimpleNamespace(value=gain))
    inventory.get_coordinates.return_value = {"latitude": 0., "longitude": 1., "elevation": 0.}
    with patch("obspy.read", return_value=traces), patch("obspy.read_inventory", return_value=inventory):
        _, manifest = pipeline.stage_eqnet_inputs(tmp_path, before_origin_s=0., after_origin_s=.99)
    from obspy import read
    staged = read(manifest[0]["input_file"]).select(channel="BHZ")[0]
    np.testing.assert_allclose(staged.data, sign*np.arange(100))
    np.testing.assert_allclose(traces.select(channel="BHZ")[0].data, np.arange(100))
    assert manifest[0]["vertical_response_sign_flipped"] == (gain < 0.)


def test_eqnet_fetches_only_for_uncached_predictions(tmp_path: Path) -> None:
    checkpoint = tmp_path / "weights" / "model.pth"
    picks = tmp_path / "picks.csv"
    options = dict(
        eqnet_python=Path(sys.executable), eqnet_root=None, checkpoint=checkpoint,
        data_list=tmp_path / "inputs.txt", output=picks, highpass_hz=0.0, device="cpu", force=False,
    )
    def download(url, destination):
        assert url == pipeline.CHECKPOINT_URL
        Path(destination).write_bytes(b"test weights")

    with patch.object(pipeline.urllib.request, "urlretrieve", side_effect=download) as fetch, \
         patch.object(pipeline.subprocess, "run") as predict:
        pipeline.run_eqnet(**options)
        assert checkpoint.read_bytes() == b"test weights"
        pipeline.run_eqnet(**options)
        assert fetch.call_count == 1
        assert predict.call_count == 2

        picks.touch()
        checkpoint.unlink()
        pipeline.run_eqnet(**options)
        assert fetch.call_count == 1
        assert predict.call_count == 2
        assert pipeline.pick_checkpoint_sha256(picks) is None
        picks.with_suffix(".metadata.json").write_text(json.dumps({"checkpoint_sha256": "recorded"}))
        assert pipeline.pick_checkpoint_sha256(picks) == "recorded"


def test_failed_checkpoint_download_leaves_no_partial_weights(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    def interrupted(url, destination):
        Path(destination).write_bytes(b"partial")
        raise OSError("interrupted download")

    with patch.object(pipeline.urllib.request, "urlretrieve", side_effect=interrupted):
        with pytest.raises(OSError, match="interrupted"):
            pipeline.ensure_checkpoint(checkpoint)
    assert list(tmp_path.iterdir()) == []


def test_eqnet_checkpoint_requires_restricted_torch_loader(tmp_path: Path) -> None:
    adapter_path = _SCRIPT.with_name("eqnet_phaseplus_predict.py")
    spec = importlib.util.spec_from_file_location("eqnet_adapter", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    checkpoint = tmp_path / "weights.pth"
    calls = []

    def restricted(path, *, map_location, weights_only):
        calls.append((path, map_location, weights_only))
        return {"model": {}}

    def unrestricted(path, *, map_location):
        pytest.fail("Unrestricted deserialization attempted")

    safe_globals = Mock(return_value=nullcontext())
    torch = SimpleNamespace(load=restricted, serialization=SimpleNamespace(safe_globals=safe_globals))
    assert adapter._load_checkpoint(checkpoint, torch) == {"model": {}}
    assert calls == [(str(checkpoint), "cpu", True)]
    safe_globals.assert_called_once_with([Namespace])

    torch.load = unrestricted
    with pytest.raises(RuntimeError, match="Upgrade PyTorch"):
        adapter._load_checkpoint(checkpoint, torch)
    torch.load = restricted
    del torch.serialization.safe_globals
    with pytest.raises(RuntimeError, match="safe_globals"):
        adapter._load_checkpoint(checkpoint, torch)
    assert len(calls) == 1
