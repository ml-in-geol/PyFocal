"""Scientific handoff checks for the exploratory OBS command-line workflow."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from obspy import read, UTCDateTime, Trace, Stream
from obspy.io.sac.util import get_sac_reftime

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("obs_workflow", ROOT / "scripts/run_obs_noise_workflow.py")
workflow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workflow)


class OBSWorkflowTests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / "examples/marine_iguana/fernandina_obs.json").read_text())

    def test_training_cannot_overlap_heldout_or_event_context(self):
        config = self.config()
        config["training"][1] = config["validation"][1]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            workflow.resolve_windows(config)

    def test_missing_channel_gaps_are_rejected_before_response_removal(self):
        config = self.config()
        a = Trace(np.ones(100, dtype=np.int32))
        a.stats.network = "3H"; a.stats.station = "G47"; a.stats.channel = "LHZ"
        a.stats.starttime = UTCDateTime("2024-03-01")
        b = a.copy(); b.stats.starttime += 110
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gapped.mseed"
            Stream([a,b]).write(str(path),format="MSEED")
            with self.assertRaisesRegex(ValueError, "Gaps/overlaps"):
                workflow.calibrate_window(str(path), None, config)

    def test_sac_handoff_keeps_origin_units_and_all_station_provenance(self):
        config = self.config()
        origin = UTCDateTime(config["event"]["origin_time"])
        start = origin - 120.123456
        data = np.sin(np.arange(1000) / 20) * 1e-7
        coordinates = dict(latitude=-.6645,longitude=-92.2008,elevation=-3218.)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for station in ("G47", "G59"):
                workflow.export_variant(config,output,station,"baseline",data,start,coordinates,{"station":station})
            root = output / "candidate_events/baseline"
            processing = json.loads((root/"waveforms/processing.json").read_text())
            self.assertEqual(processing["response_output"],"VEL")
            from pyfocal.utils import read_event_metadata
            loaded = read_event_metadata(root)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(float(UTCDateTime(loaded.origin_time)-origin),0.,places=6)
            self.assertEqual(set(processing["station_provenance"]),{"G47","G59"})
            self.assertEqual(processing["status"],"exploratory_requires_signal_transfer_review")
            trace = read(str(root/"waveforms/processed/3H.G47.--.LHZ.sac"))[0]
            self.assertAlmostEqual(float(get_sac_reftime(trace.stats.sac)+trace.stats.sac.o-origin),0.,places=5)
            self.assertEqual(trace.stats.sac.kuser0,"VEL")
            self.assertTrue(np.allclose(trace.data,data,rtol=1e-6,atol=1e-14))
            self.assertAlmostEqual(trace.stats.sac.evdp,config["event"]["depth_km"],places=5)


if __name__ == "__main__":
    unittest.main()
