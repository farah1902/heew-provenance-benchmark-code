"""Re-implementation of the HEEW cleaning (TCCA) for one metered column, with a label for every cell.

Follows `energy_data_cleaning.py` (github.com/hanjiang98/HEEW-dataset, commit 3d8575f), function run1,
step by step (guide Eq. 5):
  1. values <= -0.01 become NaN;
  2. an all-NaN column becomes -1 everywhere (no further step);
     otherwise a leading NaN run becomes -1, then theta = 5 * Q75 of the non-NaN values (the -1 cells
     included; numpy linear percentile) and values > theta become NaN ("outlier");
  3. NaN cells are filled in time order; each fill can be used by later fills. The value is the mean of
     the two neighbours at +-1 h, +-24 h, +-168 h, +-720 h (first pair with both values present and inside
     the series), rounded to 3 decimals with numpy rounding; if no pair exists, one non-NaN value of the
     current column is drawn with pandas `Series.sample(1, random_state=77)` (not rounded);
  4. a column whose values are all close to 0 (np.isclose) becomes -1 everywhere.
The aggregation script then rounds every value to 3 decimals; `published_value()` applies that.

Labels (int8), one per cell:
  0 kept (the raw value, unchanged)     5 filled by the random draw
  1 filled from +-1 h                   6 leading run set to -1
  2 filled from +-24 h                  7 all-empty column set to -1
  3 filled from +-168 h                 8 all-zero column set to -1 (after filling)
  4 filled from +-720 h
`outlier` (bool) marks the cells removed by the 5 x Q75 rule before filling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OFFSETS = (1, 24, 168, 720)
LABELS = {0: "kept", 1: "fill_1h", 2: "fill_24h", 3: "fill_168h", 4: "fill_720h", 5: "fill_random",
          6: "leading_minus1", 7: "empty_column_minus1", 8: "zero_column_minus1"}
MU = 5.0
SEED = 77
_PICK: dict[int, int] = {}


def _random_pick(n: int) -> int:
    """Position drawn by pandas Series.sample(1, random_state=77) from a series of length n.
    It depends only on n, so it is cached; the draw itself is pandas' own."""
    if n not in _PICK:
        _PICK[n] = int(pd.Series(np.arange(n)).sample(1, random_state=SEED).iat[0])
    return _PICK[n]


def tcca_column(raw: np.ndarray, mu: float = MU) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (cleaned values, labels, outlier mask, threshold) for one raw column (NaN = empty cell)."""
    x = np.array(raw, dtype=float)
    n = len(x)
    lab = np.zeros(n, dtype=np.int8)
    out = np.zeros(n, dtype=bool)
    x[x <= -0.01] = np.nan
    nan = np.isnan(x)
    if nan.all():
        x[:] = -1.0
        lab[:] = 7
        return x, lab, out, np.nan
    if nan[0]:
        first = int(np.flatnonzero(~nan)[0])
        x[:first] = -1.0
        lab[:first] = 6
    theta = float(np.percentile(x[~np.isnan(x)], 75) * mu)
    out = x > theta                                   # NaN compares False
    x[out] = np.nan
    todo = np.flatnonzero(np.isnan(x))
    for t in todo:
        val = np.nan
        for k, off in enumerate(OFFSETS, start=1):
            a, b = t - off, t + off
            if a < 0 or b >= n:
                continue
            m = x[a] + x[b]
            if not np.isnan(m):
                val = np.round(np.float64(m / 2), 3)
                lab[t] = k
                break
        if np.isnan(val):
            pool = x[~np.isnan(x)]
            val = pool[_random_pick(len(pool))]
            lab[t] = 5
        x[t] = val
    if np.isclose(x, 0).all():
        x[:] = -1.0
        lab[:] = 8
    return x, lab, out, theta


def published_value(x: np.ndarray) -> np.ndarray:
    """The aggregation script's final rounding (DataFrame.round(3))."""
    return np.round(x, 3)
