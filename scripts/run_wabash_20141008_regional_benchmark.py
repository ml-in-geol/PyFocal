#!/usr/bin/env python3
"""Run the uncataloged 2014 north Wabash Valley PyFK/CRUST1 inversion."""

from __future__ import annotations

from datetime import datetime, timezone

from pyfocal.models import SeismicEvent

import run_us6000lnhy_regional_benchmark as benchmark


benchmark.__doc__ = __doc__
benchmark.EVENT = SeismicEvent(
    event_id="gamma20141008a",
    origin_time=datetime(
        2014,
        10,
        8,
        11,
        38,
        28,
        578000,
        tzinfo=timezone.utc,
    ),
    latitude=38.5331,
    longitude=-87.9628,
    depth_km=22.8,
    # Magnitude was not supplied. Grid search solves scalar moment directly,
    # so this metadata placeholder does not enter the objective.
    magnitude=0.0,
    place="Uncataloged north Wabash Valley fault zone event",
)
benchmark.USGS_EVENT_URL = ""
benchmark.CATALOG_MAGNITUDE_TYPE = "unknown"
benchmark.DEFAULT_OUTPUT_NAME = (
    "wabash_20141008_100km_broadband_pyfk_crust1_0p10_0p50_vel_"
    "22p8km_xcorr10s_station_balanced"
)


if __name__ == "__main__":
    benchmark.main()
