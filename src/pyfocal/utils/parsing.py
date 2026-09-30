from __future__ import annotations

from datetime import datetime, timedelta


DATE_FMT = "%Y-%m-%d"


def parse_date(text: str, *, end_of_day: bool = False) -> datetime:
    """Parse a GUI calendar date, optionally as its inclusive final instant."""
    value = datetime.strptime(text.strip(), DATE_FMT)
    if end_of_day:
        value += timedelta(days=1) - timedelta(seconds=1)
    return value
