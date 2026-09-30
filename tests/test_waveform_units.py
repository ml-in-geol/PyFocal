from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from obspy import Trace

from pyfocal.utils.waveform_units import (
    convert_trace_units,
    normalize_waveform_unit,
    read_waveform_unit_from_event_root,
    waveform_unit_to_kind,
)


class WaveformUnitTests(unittest.TestCase):
    def test_unknown_processing_unit_is_not_mislabeled_as_displacement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            event_root = Path(temporary)
            metadata = event_root / "waveforms" / "processing.json"
            metadata.parent.mkdir(parents=True)
            metadata.write_text(
                json.dumps({"response_output": "COUNTS"}),
                encoding="utf-8",
            )
            self.assertIsNone(read_waveform_unit_from_event_root(event_root))

    def test_identity_unit_conversion_returns_an_independent_trace(self) -> None:
        trace = Trace(data=np.asarray([1.0, 2.0, 3.0], dtype=np.float64))

        converted = convert_trace_units(trace, "DISP", "DISP")

        self.assertIsNot(converted, trace)
        converted.data[0] = 99.0
        self.assertEqual(float(trace.data[0]), 1.0)

    def test_acceleration_aliases_and_forward_kind(self) -> None:
        self.assertEqual(normalize_waveform_unit("acceleration"), "ACC")
        self.assertEqual(waveform_unit_to_kind("ACC"), "acceleration")

    def test_displacement_can_be_converted_to_acceleration(self) -> None:
        times = np.arange(21, dtype=np.float64)
        trace = Trace(data=times**2)
        trace.stats.delta = 1.0

        converted = convert_trace_units(trace, "DISP", "ACC")

        np.testing.assert_allclose(converted.data[2:-2], 2.0)

    def test_acceleration_processing_metadata_is_recognized(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            event_root = Path(temporary)
            metadata = event_root / "waveforms" / "processing.json"
            metadata.parent.mkdir(parents=True)
            metadata.write_text(
                json.dumps({"response_output": "ACCELERATION"}),
                encoding="utf-8",
            )
            self.assertEqual(read_waveform_unit_from_event_root(event_root), "ACC")


if __name__ == "__main__":
    unittest.main()
