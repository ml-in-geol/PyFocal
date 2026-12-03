from __future__ import annotations

import math


def sample_lagged_window(values, sample_count: int, margin_samples: int, lag_samples: float):
    """Sample extended synthetics on the unchanged observation grid.

    The first synthetic sample lies margin_samples before the start of the
    observation. Positive lags delay the synthetic. Boundary values within
    floating point tolerance are treated as exact samples.
    """
    if not math.isfinite(lag_samples):
        raise ValueError("The synthetic time shift must be finite.")
    start = margin_samples - lag_samples
    rounded = round(start)
    if math.isclose(start, rounded, abs_tol=1.0e-8, rel_tol=0):
        if rounded < 0 or rounded + sample_count > len(values):
            raise ValueError("The shift exceeds the available synthetic samples.")
        return values[rounded:rounded + sample_count]

    first = math.floor(start)
    stop = first + sample_count
    if first < 0 or stop >= len(values):
        raise ValueError("The shift exceeds the available synthetic samples.")
    fraction = start - first
    return (1.0 - fraction) * values[first:stop] + fraction * values[first + 1:stop + 1]
