# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 [author names]
# This file re-implements in Python the S-H-ESD functions of the R package AnomalyDetection (Twitter; hrbrmstr fork
# 2.0.1, commit 27bd9d0), which is licensed under the GNU General Public License, version 3; this file is therefore
# distributed under the GPL-3 (LICENSES/GPL-3.0.txt). The rest of the repository is MIT-licensed (LICENSE).
# This header is the only difference from the file used in the runs: without these eight lines the file's SHA-256 starts
# with 7153f8120178136d, the value recorded in results/nb3_forecast/predictions_manifest.json.
#
"""C-BDG2: BDG2's released cleaning (D22, D23, D28). One code path for HEEW V3, NB3 and the NB6 cleaner.

Source: BDG2 Zenodo v1.0 release (D12), commit 3d0cbaf, `notebooks/05_Anomaly-detection.ipynb` (S-H-ESD in R:
`ad_ts(df, max_anoms=0.02, direction='both')` on each meter column after `na.omit`) and
`notebooks/10_Cleaned-dataset.ipynb` (`removeAnoms`); R package AnomalyDetection (hrbrmstr fork, commit 27bd9d0:
`ad_ts` = `AnomalyDetectionTs`, `detect_anoms`, `get_gran`). The released cleaned files match the outlier-only output
(`_cleaned1`; F25), so C-BDG2 is (D23):

  Outliers: S-H-ESD on the raw values of each column (na.omit), as `ad_ts`: period from the gap between the last two
  timestamps (>= 1 day -> 7, >= 1 h -> 24), max_anoms raised to 1/n if smaller, STL (periodic, robust), residual =
  x - seasonal - median(x), generalized ESD with median/MAD, two-sided, alpha = 0.05, at most trunc(n * max_anoms)
  anomalies, ties to the earliest timestamp. Then `removeAnoms` sets the outlier cells to 9999 and replaces every
  9999 in the meter file with NaN (so a genuine 9999 reading is removed too). Removed values become NaN; no fill.
  No guard (D28; the D24 guard is superseded): near-constant columns are cleaned as in R.

Numeric path (D28, pinned so the result is deterministic on our side): float64 throughout; the closed-form periodic
robust STL of `versions.stl_periodic`; the ESD with numpy medians and scipy's Student t quantile; each column on its
own (serial and parallel runs give the same cells). Residual sensitivity: in a column whose residual, rounded to the
column's reading precision (smallest non-zero difference between distinct values), has MAD 0 ("rounding level";
the former D24 condition), the ESD runs on rounding noise, so which cells it removes depends on the last bits of the
arithmetic. Those columns are reported (`rounding_level`, `at_cap`), not changed.

Where R would stop with an error (n < 2 periods, n <= 2 periods for stl, or trunc(n * max_anoms) = 0) no anomaly is
returned and the status says which error.

BDG2's documented zero rules (notebook 10; not in the release, not applied by C-BDG2; used only by
tools/check_cbdg2.py to document the difference, F26):
  Electricity: every reading equal to 0 becomes NaN (`electricity_zeros`).
  Other meters: `find_zero_gaps` + `removeZeroGaps(df, df_gaps, 24)` (`zero_gaps`): a run of exact zeros is ended by
  the next row that is not 0 (a NaN ends it too); cnt = run length - 1; runs with cnt > 24 are removed whole; a run
  that reaches the last row keeps its last zero.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

METER_OF = {"E": "electricity", "PV": "solar", "C": "chilledwater", "H": "hotwater"}
MAX_ANOMS = 0.02
ALPHA = 0.05
SENTINEL_9999 = 9999.0


def electricity_zeros(x: np.ndarray) -> np.ndarray:
    """Step 1: every exact 0."""
    return np.asarray(x, float) == 0


def zero_gaps(x: np.ndarray, limit: int = 24) -> np.ndarray:
    """Step 2 for one column (rows in time order): BDG2's find_zero_gaps + removeZeroGaps."""
    x = np.asarray(x, float)
    n = len(x)
    out = np.zeros(n, bool)
    z = x == 0
    i = 0
    while i < n:
        if not z[i]:
            i += 1
            continue
        j = i
        while j < n and z[j]:
            j += 1
        cnt = j - i - 1
        if cnt > limit:
            out[i:j if j < n else n - 1] = True     # ended by row j; a trailing run keeps its last row
        i = j
    return out


def _period(t_ns: np.ndarray) -> int:
    """ad_ts get_gran: granularity from the last two timestamps."""
    if len(t_ns) < 2:
        return 24
    d = (np.sort(t_ns)[-1] - np.sort(t_ns)[-2]) / 1e9
    return 7 if d >= 86400 else 24 if d >= 3600 else 1440


def esd_ties_first(r: np.ndarray, max_outliers: int, alpha: float = ALPHA) -> np.ndarray:
    """Generalized ESD as in detect_anoms (two-sided, median/MAD), removing at each step the first point in time among
    those with the largest |r - median| / MAD. Returns the indices of the anomalies in r, in removal order."""
    from scipy.stats import t as student_t
    n = len(r)
    order = np.argsort(r, kind="stable")            # equal values keep time order
    a = r[order]
    lo, hi = 0, n
    top_used = {}
    removed, n_anoms = [], 0
    for i in range(1, max_outliers + 1):
        m = hi - lo
        med = 0.5 * (a[lo + (m - 1) // 2] + a[lo + m // 2])
        sigma = 1.4826 * np.median(np.abs(a[lo:hi] - med))
        if sigma == 0:
            break
        d_lo, d_hi = med - a[lo], a[hi - 1] - med
        # candidates: first in time of the lowest block and of the highest block
        j = int(np.searchsorted(a, a[hi - 1], "left"))
        j = max(j, lo)
        k = top_used.get(j, 0)
        cand_hi = order[j + k]
        cand_lo = order[lo]
        if d_hi > d_lo or (d_hi == d_lo and cand_hi < cand_lo):
            removed.append(cand_hi); R = d_hi / sigma; hi -= 1; top_used[j] = k + 1
        else:
            removed.append(cand_lo); R = d_lo / sigma; lo += 1
        p = 1 - alpha / (2 * (n - i + 1))
        tq = student_t.ppf(p, n - i - 1)
        lam = tq * (n - i) / np.sqrt((n - i - 1 + tq ** 2) * (n - i + 1))
        if R > lam:
            n_anoms = i
    return np.array(removed[:n_anoms], dtype=int)


def rounding_level(x: np.ndarray, residual: np.ndarray) -> bool:
    """D28 diagnostic (the former D24 guard condition; it no longer changes the result): True when the residual,
    rounded to the reading precision of x (smallest non-zero difference between distinct values), has MAD 0, or x has
    a single distinct value."""
    u = np.unique(x)
    if len(u) < 2:
        return True
    q = np.diff(u).min()
    rq = np.round(residual / q) * q
    return bool(np.median(np.abs(rq - np.median(rq))) == 0)


def _ad_ts(values: np.ndarray, t_ns: np.ndarray, max_anoms: float = MAX_ANOMS, alpha: float = ALPHA
           ) -> tuple[np.ndarray, str, dict]:
    """ad_ts plus diagnostics: n, cap (trunc(n * max_anoms)), rounding_level (D28), at_cap (anomalies == cap)."""
    from versions import stl_periodic
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    info = dict(n=n, cap=0, rounding_level=False, at_cap=False)
    if n == 0:
        return np.array([], int), "empty", info
    period = _period(np.asarray(t_ns))
    if max_anoms < 1 / n:
        max_anoms = 1 / n
    if n <= 2 * period:                              # detect_anoms: n < 2 periods; stl: n <= 2 periods
        return np.array([], int), "error: fewer than 2 periods", info
    k = int(np.trunc(n * max_anoms))
    info["cap"] = k
    if k == 0:
        return np.array([], int), "error: max_outliers 0", info
    seasonal, _ = stl_periodic(x, period)
    res = x - seasonal - np.median(x)
    info["rounding_level"] = rounding_level(x, res)
    idx = esd_ties_first(res, k, alpha)
    info["at_cap"] = len(idx) == k
    return idx, ("ok" if len(idx) else "none"), info


def ad_ts(values: np.ndarray, t_ns: np.ndarray, max_anoms: float = MAX_ANOMS, alpha: float = ALPHA
          ) -> tuple[np.ndarray, str]:
    """S-H-ESD as AnomalyDetection::ad_ts(direction = 'both') on a column without NaN (time order).
    Returns (indices of anomalies, status): 'ok', 'none', 'empty' or the R error it stands in for."""
    idx, status, _ = _ad_ts(values, t_ns, max_anoms, alpha)
    return idx, status


def _outliers_column(args) -> tuple[np.ndarray, str, dict]:
    x, t_ns = args
    keep = ~np.isnan(x)
    out = np.zeros(len(x), bool)
    idx, status, info = _ad_ts(x[keep], t_ns[keep])
    out[np.flatnonzero(keep)[idx]] = True
    return out, status, info


def outliers(X: np.ndarray, t_ns: np.ndarray, workers: int | None = None
             ) -> tuple[np.ndarray, list[str], list[dict]]:
    """Step 3 for every row of X (n_series, n_hours): S-H-ESD outliers, plus every raw 9999 (removeAnoms'
    df.replace(9999, np.nan) acts on the whole meter file). Returns (mask, status per row, diagnostics per row)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    jobs = [(X[i], t_ns) for i in range(X.shape[0])]
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_outliers_column, jobs, chunksize=4))
    else:
        res = [_outliers_column(j) for j in jobs]
    mask = np.vstack([r[0] for r in res]) | (X == SENTINEL_9999)
    return mask, [r[1] for r in res], [r[2] for r in res]


def clean_matrix(raw: np.ndarray, var: str = "", t_ns: np.ndarray | None = None, workers: int | None = None) -> dict:
    """C-BDG2 (D23, D28) on raw series (n_series, n_hours; NaN = no reading): S-H-ESD outliers only, removed to NaN.

    Returns value (cleaned), removed (bool, same shape), status per series ('ok', 'none', ...), and per series the
    D28 diagnostics: n (readings), cap (trunc(n * 0.02)), rounding_level (residual MAD 0 at the reading precision),
    at_cap (S-H-ESD anomalies = cap). `var` is kept for the call signature; the rule is the same for every meter."""
    from heew_io import GRID
    raw = np.atleast_2d(np.asarray(raw, dtype=np.float64))
    t_ns = GRID.values.astype("datetime64[ns]").astype(np.int64) if t_ns is None else np.asarray(t_ns, np.int64)
    rs, status, info = outliers(raw, t_ns, workers)
    x = raw.copy()
    x[rs] = np.nan
    return dict(value=x, removed=rs, status=status,
                n=np.array([d["n"] for d in info], np.int64), cap=np.array([d["cap"] for d in info], np.int64),
                rounding_level=np.array([d["rounding_level"] for d in info], bool),
                at_cap=np.array([d["at_cap"] for d in info], bool))


def documented_zero_rules(raw: np.ndarray, var: str) -> np.ndarray:
    """BDG2's documented zero rules (notebook 10), NOT part of C-BDG2 (D23): every Electricity zero, or zero runs with
    cnt > 24 on the other meters. Used only to document the difference with the release (F26)."""
    raw = np.atleast_2d(np.asarray(raw, float))
    if METER_OF.get(var, var) == "electricity":
        return electricity_zeros(raw)
    return np.vstack([zero_gaps(r) for r in raw])
