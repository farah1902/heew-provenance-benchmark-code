"""NB4 forecasting helpers (guide §8, §12; D06, D34, D35; design D38, accepted with D40-D46).

Each training version supplies its own inputs and targets:
  V0  published values; -1 (documented placeholder) -> NaN; target = every non-NaN cell (the E^all truth set)
  V1, V3  raw-masked values; target = PRESENT cells
  V2  HEEW-R values; inputs keep the R6 fills (SYNTH), targets are PRESENT cells only (never a filled value)
Weather comes from the same version and is used at the target hour (a perfect forecast; guide §8).

Samples are (series, issue hour tau, lead L) with target hour t = tau + L:
  h = 1       tau = t - 1, L = 1, for every hour t of the period
  day-ahead   tau = 23:00 of day D, L = 1..24 (hours 00-23 of day D + 1); only values up to tau are used
Features: y at tau, tau-1, tau-2, tau-3; y at t-24, t-48, t-168, t-336 (all <= tau because L <= 24); the means of
y over the 24 and 168 hours ending at tau (NaN-aware); the version's weather at t; hour, weekday, month and US federal
holiday (the NB3 list) at t; the lead (day-ahead only); the series index (categorical). y-based features and the
target are divided by the series' own-version scale (mean |y_t - y_{t-168}| over the version's target pairs in the
training years), so one global model serves series of different size.

Scoring (guide Eq. 7): MASE = MAE / scale, scale = mean |r_t - r_{t-168}| over the series' M = 1 pairs in the training
years (identical for every version); series without such pairs are not scored (counted).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from heew_io import GRID, NT, YEAR, WVARS
import versions as vs

LAGS_ISSUE = (0, 1, 2, 3)
LAGS_TARGET = (24, 48, 168, 336)
ROLL = (24, 168)
DA_ISSUE_HOUR = 23
PAD = 400                                   # > max lag + max lead
CAL_COLS = ("hour", "weekday", "month", "holiday")


def version_series(V: str, k: str) -> tuple[np.ndarray, np.ndarray]:
    """(values, target_ok), both (152, NT) in ENTITIES order, for training version V of variable k."""
    d = vs.load_version(V, k)
    x = np.asarray(d["value"], float).copy()
    if V == "V0":
        x[x == -1] = np.nan
        ok = ~np.isnan(x)
    else:
        ok = (d["status"] == vs.PRESENT) & ~np.isnan(x)
    return x, ok


def version_weather(V: str) -> np.ndarray:
    """(NT, len(WVARS)) weather of version V (V2: rule R8; columns in WVARS order)."""
    d = vs.load_version(V, "weather")
    cols = [str(c) for c in d["columns"]]
    w = np.asarray(d["value"], float)
    out = np.full((NT, len(WVARS)), np.nan)
    for j, c in enumerate(WVARS):
        name = "StationPressure" if (c == "Pressure" and "StationPressure" in cols) else c
        if name in cols:
            out[:, j] = w[:, cols.index(name)]
    return out


def calendar(holidays: np.ndarray) -> np.ndarray:
    """(NT, 4): hour, weekday, month, holiday flag."""
    return np.column_stack([GRID.hour, GRID.dayofweek, GRID.month, np.asarray(holidays, bool)]).astype(np.float32)


def weekly_scale_parts(y: np.ndarray, ok: np.ndarray, t_sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: (mean |y_t - y_{t-168}| over pairs where ok at t and t-168 and t_sel[t], number of pairs); the mean is
    NaN for a row without a pair and 0 when every pair is equal."""
    y = np.where(ok, y, np.nan)
    d = np.abs(y[:, 168:] - y[:, :-168])
    d[:, ~np.asarray(t_sel, bool)[168:]] = np.nan
    with warnings.catch_warnings():                       # rows without a pair: NaN, no warning
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanmean(d, axis=1)
    return s, np.isfinite(d).sum(1)


def scale_status(s: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """D48: 'ok', 'zero' (every training pair equal: left out of MASE and counted) or 'no_pairs'."""
    return np.where(np.asarray(pairs) == 0, "no_pairs", np.where(np.asarray(s) > 0, "ok", "zero"))


def weekly_scale(y: np.ndarray, ok: np.ndarray, t_sel: np.ndarray) -> np.ndarray:
    """Per row: mean |y_t - y_{t-168}| over pairs where ok at t and t-168 and t_sel[t] (NaN if none or 0: such a series
    is left out of MASE, D48)."""
    s, _ = weekly_scale_parts(y, ok, t_sel)
    return np.where(np.isfinite(s) & (s > 0), s, np.nan)


def samples(period: np.ndarray, horizon: str) -> tuple[np.ndarray, np.ndarray]:
    """(tau, lead) arrays for target hours t = tau + lead with period[t] True."""
    period = np.asarray(period, bool)
    if horizon == "h1":
        t = np.flatnonzero(period)
        t = t[t >= 1]
        return t - 1, np.ones(len(t), np.int16)
    if horizon == "da":
        tau = np.flatnonzero((np.asarray(GRID.hour) == DA_ISSUE_HOUR))
        tau = np.repeat(tau, 24)
        lead = np.tile(np.arange(1, 25, dtype=np.int16), len(tau) // 24)
        t = tau + lead
        keep = (t < NT)
        keep[keep] = period[t[keep]]
        return tau[keep], lead[keep]
    raise ValueError(horizon)


def _rolling_mean_upto(y: np.ndarray, w: int) -> np.ndarray:
    """(n, NT): NaN-aware mean of y over the w hours ending at each hour (inclusive)."""
    v = np.nan_to_num(y)
    c = (~np.isnan(y)).astype(np.float64)
    cs = np.cumsum(np.pad(v, ((0, 0), (1, 0))), axis=1)
    cc = np.cumsum(np.pad(c, ((0, 0), (1, 0))), axis=1)
    idx = np.arange(1, y.shape[1] + 1)
    lo = np.maximum(idx - w, 0)
    s = cs[:, idx] - cs[:, lo]
    n = cc[:, idx] - cc[:, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def feature_names(horizon: str) -> list[str]:
    names = [f"y_tau_m{j}" for j in LAGS_ISSUE] + [f"y_t_m{l}" for l in LAGS_TARGET] + [f"mean{w}_tau" for w in ROLL]
    names += [f"w_{c.replace(' ', '_')}" for c in WVARS] + list(CAL_COLS)
    if horizon == "da":
        names.append("lead")
    return names + ["series"]


def design(y_scaled: np.ndarray, rows: np.ndarray, tau: np.ndarray, lead: np.ndarray, weather: np.ndarray,
           cal: np.ndarray, horizon: str, series_codes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix for every (row, sample) pair: returns (X float32 (len(rows)*len(tau), F), t index per row of X).
    y_scaled: (n_all, NT) already divided by the series scale; rows: which rows of y_scaled; series_codes: the code of
    each row (default 0..len(rows)-1)."""
    rows = np.asarray(rows)
    codes = np.arange(len(rows)) if series_codes is None else np.asarray(series_codes)
    yp = np.pad(y_scaled[rows], ((0, 0), (PAD, 0)), constant_values=np.nan)
    rm = {w: np.pad(_rolling_mean_upto(y_scaled[rows], w), ((0, 0), (PAD, 0)), constant_values=np.nan) for w in ROLL}
    t = tau.astype(np.int64) + lead
    F = len(feature_names(horizon))
    X = np.empty((len(rows), len(tau), F), np.float32)
    c = 0
    for j in LAGS_ISSUE:
        X[:, :, c] = yp[:, PAD + tau - j]; c += 1
    for l in LAGS_TARGET:
        X[:, :, c] = yp[:, PAD + t - l]; c += 1
    for w in ROLL:
        X[:, :, c] = rm[w][:, PAD + tau]; c += 1
    X[:, :, c:c + weather.shape[1]] = weather[t][None, :, :]; c += weather.shape[1]
    X[:, :, c:c + cal.shape[1]] = cal[t][None, :, :]; c += cal.shape[1]
    if horizon == "da":
        X[:, :, c] = lead[None, :]; c += 1
    X[:, :, c] = codes[:, None]; c += 1
    assert c == F
    return X.reshape(-1, F), np.tile(t, len(rows))


LGBM_SPACE = dict(learning_rate=(0.02, 0.2), num_leaves=(31, 63, 127, 255), min_data_in_leaf=(20, 50, 100, 200, 500),
                  feature_fraction=(0.5, 1.0), bagging_fraction=(0.5, 1.0), lambda_l2=(1e-3, 10.0),
                  objective=("l2", "l1"))
LGBM_REFERENCE = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                      bagging_fraction=0.8, lambda_l2=0.1, objective="l2")


SEARCH_SHARE = 0.30
SEARCH_SEED = 38


def search_subset(names: list[str], share: float = SEARCH_SHARE, seed: int = SEARCH_SEED) -> list[str]:
    """D40 b: the fixed random subset of series on which every model's hyperparameter search runs, for one
    variable x level: ceil(share x n) names drawn without replacement (NumPy default_rng(seed)), returned sorted.
    Drawn from a version-independent list, so it is the same subset for every training version."""
    names = sorted(names)
    k = int(np.ceil(share * len(names) - 1e-9))
    rng = np.random.default_rng(seed)
    return sorted(str(x) for x in rng.choice(names, size=k, replace=False))


def lgbm_configs(n: int = 20, seed: int = 38) -> list[dict]:
    """D38 (proposed): configuration 0 = LGBM_REFERENCE; 1..n-1 drawn once from LGBM_SPACE (log-uniform learning
    rate and lambda_l2, uniform fractions, uniform choice for the sets). The same list for every training version."""
    rng = np.random.default_rng(seed)
    s = LGBM_SPACE
    out = [dict(LGBM_REFERENCE)]
    for _ in range(n - 1):
        out.append(dict(
            learning_rate=float(np.exp(rng.uniform(*np.log(s["learning_rate"])))),
            num_leaves=int(rng.choice(s["num_leaves"])),
            min_data_in_leaf=int(rng.choice(s["min_data_in_leaf"])),
            feature_fraction=float(rng.uniform(*s["feature_fraction"])),
            bagging_fraction=float(rng.uniform(*s["bagging_fraction"])),
            lambda_l2=float(np.exp(rng.uniform(*np.log(s["lambda_l2"])))),
            objective=str(rng.choice(s["objective"]))))
    return out


def mase_table(pred: np.ndarray, truth: np.ndarray, cells: np.ndarray, scale: np.ndarray) -> dict:
    """pred, truth, cells: (n_series, n_hours); scale: (n_series,). Series-mean MASE over series with >= 1 cell and a
    scale; cell-pooled scaled MAE (mean over all scored cells of |e| / scale of the cell's series)."""
    ok = cells & np.isfinite(scale)[:, None] & np.isfinite(truth) & np.isfinite(pred)
    e = np.abs(pred - truth) / scale[:, None]
    n = ok.sum(1)
    with np.errstate(invalid="ignore"):
        per = np.where(n > 0, np.where(ok, e, 0).sum(1) / np.maximum(n, 1), np.nan)
    return dict(series=int((n > 0).sum()), cells=int(ok.sum()),
                MASE_series_mean=float(np.nanmean(per)) if (n > 0).any() else np.nan,
                MASE_series_median=float(np.nanmedian(per)) if (n > 0).any() else np.nan,
                scaled_MAE_pooled=float(e[ok].mean()) if ok.any() else np.nan,
                series_without_scale_with_cells=int((cells.any(1) & ~np.isfinite(scale)).sum()),
                per_series=per)


# ------------------------------------------------------------------ NB4 development loop: seasonal naive and Ridge (D45)
NAIVE = {"naive_daily": (24, 7), "naive_weekly": (168, 4)}     # (period, look-back periods)
RIDGE_ALPHAS = np.logspace(-3, 3, 20)


def seasonal_naive(x: np.ndarray, period: int, k_max: int, t_idx: np.ndarray, fallback: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """x (n, NT): the version's inputs (NaN where missing). For each target hour t: the first finite value among
    x[t - period * k], k = 1 ... k_max (the nearest first); else fallback (n,). Every source hour is <= t - 24, so at
    or before the issue hour for h = 1 and for day-ahead (lead <= 24). Returns (forecast, used_fallback)."""
    t_idx = np.asarray(t_idx)
    out = np.full((x.shape[0], len(t_idx)), np.nan)
    for k in range(k_max, 0, -1):                  # nearer periods overwrite farther ones
        src = t_idx - period * k
        ok = src >= 0
        v = np.full(out.shape, np.nan)
        v[:, ok] = x[:, src[ok]]
        out = np.where(np.isfinite(v), v, out)
    fb = ~np.isfinite(out)
    return np.where(fb, np.asarray(fallback, float)[:, None], out), fb


def tao_terms(t: np.ndarray, temp_z: np.ndarray) -> np.ndarray:
    """Tao's vanilla benchmark terms at target hours t (292 columns): trend; month (12); hour x weekday (168); T, T^2,
    T^3; T^p x month (36) and T^p x hour (72), p = 1..3. temp_z: (NT,) temperature, z-scored, without gaps."""
    t = np.asarray(t)
    n = len(t)
    mo, hr, wd = GRID.month.values[t] - 1, GRID.hour.values[t], GRID.dayofweek.values[t]
    M = np.zeros((n, 12)); M[np.arange(n), mo] = 1
    HW = np.zeros((n, 168)); HW[np.arange(n), wd * 24 + hr] = 1
    Hh = np.zeros((n, 24)); Hh[np.arange(n), hr] = 1
    T = temp_z[t]
    P = np.column_stack([T, T ** 2, T ** 3])
    return np.column_stack([t / 8760.0, M, HW, P] + [P[:, [p]] * M for p in range(3)]
                           + [P[:, [p]] * Hh for p in range(3)])


def lead_onehot(lead: np.ndarray) -> np.ndarray:
    L = np.zeros((len(lead), 24)); L[np.arange(len(lead)), np.asarray(lead) - 1] = 1
    return L


def ridge_path(X: np.ndarray, y: np.ndarray, Xv: np.ndarray, alphas: np.ndarray = RIDGE_ALPHAS) -> np.ndarray:
    """Ridge on columns standardised on the training rows, y centred (unpenalised intercept); returns the predictions
    on Xv for every alpha, (len(Xv), len(alphas)). One SVD per call."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    ym = y.mean()
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    coef = Vt.T @ ((s / (s ** 2 + np.asarray(alphas)[:, None])) * (U.T @ (y - ym))).T
    return ((Xv - mu) / sd) @ coef + ym


def loo_range(v: np.ndarray) -> tuple[float, float]:
    """Leave-one-series-out range of the mean of v (finite values only): (min, max) of the n means without one."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    m = (v.sum() - v) / (len(v) - 1)
    return float(m.min()), float(m.max())
