from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import Mock, patch

from pyfocal.models import EventQuery
from pyfocal.services.catalog import USGSCatalogClient
from pyfocal.utils import parse_date


class CatalogTests(unittest.TestCase):
    def test_calendar_end_date_is_inclusive(self) -> None:
        self.assertEqual(
            parse_date("2024-01-02", end_of_day=True),
            datetime(2024, 1, 2, 23, 59, 59),
        )

    @patch("pyfocal.services.catalog.requests.get")
    def test_fdsn_query_preserves_time_of_day(self, get: Mock) -> None:
        response = Mock()
        response.json.return_value = {"features": []}
        get.return_value = response
        query = EventQuery(
            start_time=datetime(2024, 1, 1, 0, 0, 0),
            end_time=datetime(2024, 1, 7, 23, 59, 59),
        )

        events = USGSCatalogClient().search_events(query)

        self.assertEqual(events, [])
        response.raise_for_status.assert_called_once_with()
        params = get.call_args.kwargs["params"]
        self.assertEqual(params["starttime"], "2024-01-01T00:00:00")
        self.assertEqual(params["endtime"], "2024-01-07T23:59:59")


if __name__ == "__main__":
    unittest.main()
