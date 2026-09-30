#!/usr/bin/env python3
"""Run the 2016 New Grand Chain, Illinois regional PyFK/CRUST1 inversion."""

from __future__ import annotations

from datetime import datetime, timezone

from pyfocal.models import SeismicEvent

import run_us6000lnhy_regional_benchmark as benchmark


benchmark.__doc__ = __doc__
benchmark.EVENT = SeismicEvent(
    event_id="nm60114087",
    origin_time=datetime(
        2016,
        5,
        1,
        6,
        12,
        10,
        30000,
        tzinfo=timezone.utc,
    ),
    latitude=37.2136667,
    longitude=-88.9876667,
    depth_km=16.3,
    magnitude=3.5,
    place="5 km SE of New Grand Chain, Illinois",
)
benchmark.USGS_EVENT_URL = (
    "https://earthquake.usgs.gov/earthquakes/eventpage/nm60114087/executive"
)
benchmark.CATALOG_MAGNITUDE_TYPE = "mlg"
benchmark.DEFAULT_OUTPUT_NAME = (
    "new_grand_chain_2016_1deg_hh_pyfk_crust1_0p10_0p50_vel_"
    "16p3km_xcorr10s_station_balanced"
)


if __name__ == "__main__":
    benchmark.main()
