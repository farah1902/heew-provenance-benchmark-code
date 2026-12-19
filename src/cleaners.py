"""The cleaners compared in NB3 (guide §11): C0, C-lin, C-snaive, C-HEEW, C-BDG2.

Every cleaner takes one variable's raw building matrix with the injected cells emptied (NaN) and returns the cleaned
matrix and a mask of the cells it changed (deleted or replaced) among the cells that had a value before cleaning.
Input of C0, C-lin, C-snaive, C-BDG2: the valid raw values (Eq. 1; other cells NaN). Input of C-HEEW: the raw values
with their codes (TCCA reads the codes itself), as the HEEW cleaning does.

  C0        nothing (NaN kept)
  C-lin     linear interpolation of NaN runs <= 3 h with a value on both sides (as R6)
  C-snaive  weekly seasonal naive: a NaN cell takes the value at t - 168 k for the smallest k >= 1 with a value; if
            none, t + 168 k for the smallest k; otherwise stays NaN (D27)
  C-HEEW    src/tcca.py::tcca_column per column (HEEW's cleaning re-implemented exactly, D14). Its output -1
            (HEEW's code for "no value": leading runs, deleted columns, random draws of -1; F14) is read as deleted
            (NaN), so it is neither a fill nor a value (D29, our reading)
  C-BDG2    src/cbdg2.py::clean_matrix (S-H-ESD outliers only, D23; no guard, D28); removes, never fills
"""
from __future__ import annotations

import numpy as np

import cbdg2
import tcca
from provenance import valid_raw
from versions import r6_fill_short_gaps

CLEANERS = ("C0", "C-lin", "C-snaive", "C-HEEW", "C-BDG2")
WEEK = 168
# C-HEEW fill-method groups of an injected cell (frozen NB3 setting 14, D36), from tcca labels and the output value
HEEW_METHODS = ("interp_1h", "interp_24_168_720", "random_draw", "deleted_minus1")


def seasonal_naive(x: np.ndarray, period: int = WEEK) -> np.ndarray:
    """Fill NaN cells of each row from t - period * k (smallest k >= 1 with a value), else t + period * k (smallest k).

    Vectorised: each row is cut into weeks (period columns per week); within each hour-of-week the last earlier value
    is carried forward, then the first later value backward. Only the input's own values are used as sources (fills
    never chain). Same output as the loop over k (unit test against the reference loop).
    """
    x = np.array(x, float, copy=True)
    one = x.ndim == 1
    x = np.atleast_2d(x)
    r, n = x.shape
    w = -(-n // period)
    pad = np.full((r, w * period), np.nan)
    pad[:, :n] = x
    cube = pad.reshape(r, w, period)
    has = ~np.isnan(cube)
    idx = np.where(has, np.arange(w)[None, :, None], -1)
    prev = np.maximum.accumulate(idx, axis=1)                       # last week index with a value, up to this week
    nxt = np.where(has, np.arange(w)[None, :, None], w)
    nxt = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]      # first week index with a value, from this week
    out = cube.copy()
    todo = ~has
    use_prev = todo & (prev >= 0)
    ii, ww, pp = np.nonzero(use_prev)
    out[ii, ww, pp] = cube[ii, prev[ii, ww, pp], pp]
    use_next = todo & ~use_prev & (nxt < w)
    ii, ww, pp = np.nonzero(use_next)
    out[ii, ww, pp] = cube[ii, nxt[ii, ww, pp], pp]
    out = out.reshape(r, w * period)[:, :n]
    return out[0] if one else out


def run_c_heew(raw_inj: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C-HEEW with its per-cell labels: (cleaned values with -1 read as NaN, changed mask, tcca labels, -1 mask)."""
    raw_inj = np.atleast_2d(np.asarray(raw_inj, float))
    base = np.where(valid_raw(raw_inj), raw_inj, np.nan)
    had = ~np.isnan(base)
    y = np.empty_like(base)
    lab = np.zeros(base.shape, np.int8)
    for i in range(raw_inj.shape[0]):
        y[i], lab[i] = tcca.tcca_column(raw_inj[i])[:2]
    minus1 = y == -1
    y[minus1] = np.nan                                       # HEEW's -1 = no value (deleted / not installed)
    with np.errstate(invalid="ignore"):
        changed = had & ~(np.abs(y - base) <= 1e-9 * np.maximum(1.0, np.abs(base)))   # NaN output -> changed
    return y, changed, lab, minus1


def heew_fill_method(lab: np.ndarray, minus1: np.ndarray) -> np.ndarray:
    """Fill-method group per cell (D36, setting 14): an output of -1 is 'deleted_minus1' whatever its label;
    otherwise label 1 'interp_1h', labels 2-4 'interp_24_168_720', label 5 'random_draw'; anything else 'kept'."""
    lab = np.asarray(lab)
    out = np.full(lab.shape, "kept", dtype=object)
    out[lab == 1] = "interp_1h"
    out[(lab >= 2) & (lab <= 4)] = "interp_24_168_720"
    out[lab == 5] = "random_draw"
    out[np.asarray(minus1, bool)] = "deleted_minus1"
    return out


def run(name: str, raw_inj: np.ndarray, var: str, workers: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Apply cleaner `name` to raw_inj (n_series, NT; raw values with codes, injected cells NaN).
    Returns (cleaned values, changed mask: cells with a value before cleaning that were deleted or replaced).
    Deleted = changed & NaN in the output; replaced = changed & a value in the output."""
    raw_inj = np.atleast_2d(np.asarray(raw_inj, float))
    base = np.where(valid_raw(raw_inj), raw_inj, np.nan)
    had = ~np.isnan(base)
    if name == "C0":
        return base, np.zeros_like(had)
    if name == "C-lin":
        y, _ = r6_fill_short_gaps(base, 3)
        return y, np.zeros_like(had)
    if name == "C-snaive":
        return seasonal_naive(base), np.zeros_like(had)
    if name == "C-HEEW":
        y, changed, _, _ = run_c_heew(raw_inj)
        return y, changed
    if name == "C-BDG2":
        res = cbdg2.clean_matrix(base, var, workers=workers)
        return res["value"], res["removed"] & had
    raise ValueError(name)
