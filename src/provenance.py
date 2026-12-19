"""Provenance of every HEEW cell: exact codes from the raw/published diff, and the flags Z, A, W, G, B, C.

Codes m (guide §5; identical to the P0 audit, `src/audit/a05_imputation.py`), metered building columns:
  0 unchanged          raw valid (> -0.01) and |published - raw| <= 1e-6
  1 filled_from_empty  raw empty, published != -1
  2 filled_from_code   raw <= -0.01, published != -1
  3 replaced_value     raw valid, published != raw and != -1
  4 deleted_to_minus1  raw valid, published == -1
  5 placeholder_empty  raw empty, published == -1
  6 placeholder_code   raw <= -0.01, published == -1
Families: M = {0}, S = {1, 2, 3}, D = {4}, P = {5, 6}.
Flags:
  Z  zero run: >= 24 consecutive hours of exact 0 strictly inside the span from the first to the last positive
     value of a series (guide Eq. 3; same rule as audit §3.4, on published values).
  A  curated share of an aggregate (guide Eq. 4): phi_t = sum |p| over member cells with m in {1,2,3} / sum |p|
     over members, placeholders counted as 0.
  W  weather: `filled` = raw empty and published present; `impossible` = Temperature, Dew Point and Humidity all
     exactly 0 in the same hour, or Pressure exactly 0 (guide R8).
  G  campus-wide gap hour; B boundary hour next to one (guide Eq. 3b, D15).
  C  campus-dip hour: the valid raw Electricity sum is > 50 % below both the same hour a week earlier and the larger
     neighbouring hour, and the hour is neither B nor G (guide Eq. 3c, D17, D19). Questionable, never "wrong".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from heew_io import runs_of

CODES = {0: "unchanged", 1: "filled_from_empty", 2: "filled_from_code", 3: "replaced_value",
         4: "deleted_to_minus1", 5: "placeholder_empty", 6: "placeholder_code"}
FAMILY = {0: "M", 1: "S", 2: "S", 3: "S", 4: "D", 5: "P", 6: "P"}
FILLED = (1, 2, 3)
TOL = 1e-6


def mask_codes(raw: np.ndarray, pub: np.ndarray) -> np.ndarray:
    """int8 codes 0-6 for arrays of equal shape (NaN = empty raw cell)."""
    raw = np.asarray(raw, float)
    pub = np.asarray(pub, float)
    empty = np.isnan(raw)
    code = raw <= -0.01
    valid = ~empty & ~code
    ph = pub == -1
    same = np.abs(pub - raw) <= TOL
    m = np.full(raw.shape, -1, dtype=np.int8)
    m[valid & same] = 0
    m[empty & ~ph] = 1
    m[code & ~ph] = 2
    m[valid & ~same & ~ph] = 3
    m[valid & ph & ~same] = 4
    m[empty & ph] = 5
    m[code & ph] = 6
    if (m < 0).any():
        raise ValueError(f"{int((m < 0).sum())} cells fit no code")
    return m


def zero_runs(x: np.ndarray, min_len: int = 24) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Flag Z for one series: (bool mask, [(start, length), ...])."""
    x = np.asarray(x, float)
    z = np.zeros(len(x), dtype=bool)
    pos = np.flatnonzero(x > 0)
    if len(pos) == 0:
        return z, []
    a, b = pos[0], pos[-1]
    st, ln = runs_of(x[a:b + 1] == 0)
    keep = ln >= min_len
    runs = [(int(s) + a, int(L)) for s, L in zip(st[keep], ln[keep])]
    for s, L in runs:
        z[s:s + L] = True
    return z, runs


def zero_run_flags(X: np.ndarray, min_len: int = 24) -> tuple[np.ndarray, pd.DataFrame]:
    """Flag Z for every row of X; returns (bool array, one row per run: row, start, hours)."""
    Z = np.zeros(X.shape, dtype=bool)
    rows = []
    for i in range(X.shape[0]):
        Z[i], runs = zero_runs(X[i], min_len)
        rows += [dict(row=i, start=s, hours=L) for s, L in runs]
    return Z, pd.DataFrame(rows, columns=["row", "start", "hours"])


def curated_share(pub_members: np.ndarray, m_members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerator and denominator of phi_t (Eq. 4) for one aggregate: arrays of shape (NT,)."""
    p = np.abs(np.where(pub_members == -1, 0.0, pub_members))
    num = np.where(np.isin(m_members, FILLED), p, 0.0).sum(0)
    return num, p.sum(0)


def valid_raw(raw: np.ndarray) -> np.ndarray:
    """Raw validity v (guide Eq. 1): numeric, > -0.01 and < 1e7."""
    raw = np.asarray(raw, float)
    with np.errstate(invalid="ignore"):
        return (raw > -0.01) & (raw < 1e7)


def active_span(raw: np.ndarray) -> np.ndarray:
    """Per row: True from the first to the last valid raw reading (D15 'active building')."""
    v = valid_raw(raw)
    act = np.zeros(v.shape, dtype=bool)
    for i in range(v.shape[0]):
        idx = np.flatnonzero(v[i])
        if len(idx):
            act[i, idx[0]:idx[-1] + 1] = True
    return act


def campus_gap_flags(raw_e: np.ndarray, share: float = 0.5, active: np.ndarray | None = None) -> pd.DataFrame:
    """Campus-wide gap hours G and boundary hours B (guide Eq. 3b, D15) from the raw Electricity of the buildings.

    raw-missing = empty or <= -0.01. G_t: missing among active buildings >= share * active buildings.
    B_t: not G_t and G at t-1 or t+1. Returns one row per hour: n_active, n_missing, missing_share, G, B.
    """
    raw_e = np.asarray(raw_e, float)
    act = active_span(raw_e) if active is None else active
    with np.errstate(invalid="ignore"):
        miss = np.isnan(raw_e) | (raw_e <= -0.01)
    n_act = act.sum(0)
    n_miss = (miss & act).sum(0)
    g = (n_act > 0) & (n_miss >= share * n_act)
    nb = np.zeros_like(g)
    nb[1:] |= g[:-1]
    nb[:-1] |= g[1:]
    return pd.DataFrame(dict(n_active=n_act, n_missing=n_miss,
                             missing_share=np.divide(n_miss, n_act, out=np.zeros(len(g)), where=n_act > 0),
                             G=g, B=nb & ~g))


def region_valid_sum(raw_e: np.ndarray) -> np.ndarray:
    """Sum over buildings of the valid raw Electricity readings per hour (Eq. 1; empty, codes and sentinels left out)."""
    raw_e = np.asarray(raw_e, float)
    return np.where(valid_raw(raw_e), raw_e, 0.0).sum(0)


def campus_dip_flags(raw_e: np.ndarray, B: np.ndarray, G: np.ndarray | None = None, share: float = 0.5,
                     week: int = 168) -> pd.DataFrame:
    """Campus-dip flag C (guide Eq. 3c, D17, D19) from the raw Electricity of the buildings.

    S_t = region_valid_sum. C_t = 1 when (a) S_t < share * S_{t-week} and (b) S_t < share * max(S_{t-1}, S_{t+1}),
    and B_t = 0 and G_t = 0 (D19). Hours without a week-earlier value (t < week) or with a zero reference are never
    flagged.
    Returns one row per hour: valid_sum, week_before, hour_before, hour_after, a, b, C.
    """
    s = region_valid_sum(raw_e)
    n = len(s)
    prev = np.full(n, np.nan)
    prev[week:] = s[:-week]
    before = np.r_[np.nan, s[:-1]]
    after = np.r_[s[1:], np.nan]
    nb = np.fmax(before, after)
    with np.errstate(invalid="ignore"):
        a = (prev > 0) & (s < share * prev)
        b = (nb > 0) & (s < share * nb)
    excl = np.asarray(B, bool) | (np.zeros(n, bool) if G is None else np.asarray(G, bool))
    return pd.DataFrame(dict(valid_sum=s, week_before=prev, hour_before=before, hour_after=after, a=a, b=b,
                             C=a & b & ~excl))


def weather_flags(raw: pd.DataFrame, pub: pd.DataFrame) -> pd.DataFrame:
    """Per hour: filled_<col> for each column, any_filled, impossible_TTdRH0, impossible_P0, impossible."""
    f = pd.DataFrame(index=pub.index)
    for c in pub.columns:
        f[f"filled_{c}"] = raw[c].isna() & pub[c].notna()
    f["any_filled"] = f.filter(like="filled_").any(axis=1)
    f["impossible_TTdRH0"] = (pub["Temperature"] == 0) & (pub["Dew Point"] == 0) & (pub["Humidity"] == 0)
    f["impossible_P0"] = pub["Pressure"] == 0
    f["impossible"] = f.impossible_TTdRH0 | f.impossible_P0
    return f
