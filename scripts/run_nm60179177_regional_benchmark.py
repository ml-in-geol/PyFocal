#!/usr/bin/env python3
"""Run the 2017 Bellmont, Illinois regional PyFK/CRUST1 inversion."""

from __future__ import annotations

from datetime import datetime, timezone

from pyfocal.models import SeismicEvent

import run_us6000lnhy_regional_benchmark as benchmark


benchmark.__doc__ = __doc__
benchmark.EVENT = SeismicEvent(
    event_id="nm60179177",
    origin_time=datetime(
        2017,
        9,
        9,
        4,
        15,
        29,
        110000,
        tzinfo=timezone.utc,
    ),
    latitude=38.425,
    longitude=-87.913,
    depth_km=11.76,
    magnitude=3.06,
    place="4 km N of Bellmont, Illinois",
)
benchmark.USGS_EVENT_URL = (
    "https://earthquake.usgs.gov/earthquakes/eventpage/nm60179177/executive"
)
benchmark.CATALOG_MAGNITUDE_TYPE = "md"
benchmark.DEFAULT_OUTPUT_NAME = (
    "bellmont_2017_1deg_broadband_pyfk_crust1_0p10_0p50_vel_"
    "11p76km_xcorr10s_station_balanced"
)


if __name__ == "__main__":
    benchmark.main()
