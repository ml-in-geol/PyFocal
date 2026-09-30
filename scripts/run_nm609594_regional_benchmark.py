#!/usr/bin/env python3
"""Run the 2012 Bellmont, Illinois regional PyFK/CRUST1 inversion."""

from __future__ import annotations

from datetime import datetime, timezone

from pyfocal.models import SeismicEvent

import run_us6000lnhy_regional_benchmark as benchmark


benchmark.__doc__ = __doc__
benchmark.EVENT = SeismicEvent(
    event_id="nm609594",
    origin_time=datetime(
        2012,
        11,
        20,
        23,
        28,
        22,
        610000,
        tzinfo=timezone.utc,
    ),
    latitude=38.4548333,
    longitude=-87.9018333,
    depth_km=18.6,
    magnitude=3.6,
    place="7 km N of Bellmont, Illinois",
)
benchmark.USGS_EVENT_URL = (
    "https://earthquake.usgs.gov/earthquakes/eventpage/nm609594/executive"
)
benchmark.CATALOG_MAGNITUDE_TYPE = "mlg"
benchmark.DEFAULT_OUTPUT_NAME = (
    "bellmont_2012_1deg_bh_pyfk_crust1_0p10_0p50_vel_"
    "18p6km_xcorr10s_unweighted"
)


if __name__ == "__main__":
    benchmark.main()
