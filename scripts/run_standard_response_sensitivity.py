#!/usr/bin/env python3
"""Diagnostic only: repeat Standard without the GS.DEC05 waveform scale outlier."""
from pathlib import Path
import json

import run_illinois_depth_comparison as depth
import run_illinois_candidate_comparison as shared
from stage_illinois_candidates import DEFAULT_OUTPUT, write_json


def main():
    root = next((DEFAULT_OUTPUT/"data/events").glob("*_us6000lnhy"))
    output = DEFAULT_OUTPUT/"response_sensitivity/us6000lnhy_without_DEC05_waveforms"
    original = shared.prepare_records

    def prepare(req, directory, solver, engine):
        index = json.loads((directory/"window_index.json").read_text())
        index.pop("GS.DEC05.01", None)
        write_json(directory/"window_index.json", index)
        return original(req, directory, solver, engine)

    shared.prepare_records = prepare
    result = depth.run_event(root, output, shared.benchmark.DATABASE, 5., DEFAULT_OUTPUT/"cus_mean_1d.npz",
                            DEFAULT_OUTPUT/"response_sensitivity/no_catalog_seed_reuse")
    write_json(output/"sensitivity_note.json", dict(
        excluded_waveform_station="GS.DEC05.01", polarity_measurements="Unchanged automatic raw-count picks",
        reason="Corrected 2-10 s amplitudes thousands of times smaller than nearby stations, with strong effect on moment scaling.",
        interpretation="Suspected amplitude/response-scale issue, not proven metadata error. No rescaling was applied.",
        primary_tests="Unmodified requested station/CC protocol remains in depth_search/us6000lnhy/"))
    print([(row["mode"], row.get("pyfocal_depth_km"), row.get("pyfocal", {}).get("moment_magnitude"),
            row.get("pyfocal", {}).get("variance_reduction")) for row in result])


if __name__ == "__main__":
    main()
