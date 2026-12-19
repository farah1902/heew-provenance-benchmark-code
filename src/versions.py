"""HEEW data versions V0-V3 and the HEEW-R rules R1-R8 (guide §7; D15, D17-D22).

Every array has its rows in ENTITIES order (Total, CN01-CN04, BN001-BN147) and its columns on GRID (78,888 hours).
Each cell of a version carries a status:
  0 PRESENT  a value (raw or published reading)
  1 MISSING  no value (NaN)
  2 NI       not installed: leading run of raw-invalid cells, or a column with no valid raw reading (R2); in V0, −1
  3 SYNTH    filled by us (V2, rule R6 only)
Version-independent flags (all from the archive): provenance code m (0-6), Z (Eq. 3, on published values), NI,
G/B (Eq. 3b), C (Eq. 3c; never at G hours, D19), EX (D20) and the truth indicator
M = 1[m = 0](1 - Z)(1 - G)(1 - B)(1 - C) (Eq. 2, D19).
EX (excluded member, D20) = a building whose published column is entirely -1 although its raw column has valid
readings (whole-column deletions, F14). EX members are left out of every aggregate sum and membership check in V1-V3,
as they are in V0 (-1 counts as 0 there), so V0-V3 aggregates measure the same quantity. At building level V1-V3 keep
their valid raw readings (D47); they are scored as E^del-col.
Code 4 cells (valid raw readings that HEEW deleted to -1, F14) keep their raw value in V1-V3 (D47; until D47 they were
NaN), as code 3 cells always did.

  V0  published files, exactly as released (values −1 = NI).
  V1  raw values; NaN where v = 0 and where Z = 1 for Electricity and PV. Building cells at G, B and C hours keep
      their value (flagged). Aggregates: the sum of the non-EX members when every non-EX member is PRESENT or NI
      (a code 4 cell with its raw value is PRESENT); missing otherwise and at B and C hours.
  V2  HEEW-R: raw values with R1-R8 (R5 and R6 also see the code 4 readings, D47); Z, B and C cells keep their value
      (flagged). Aggregates: R7 over the non-EX members (sum of the members with a value, completeness share);
      missing at B and C hours.
  V3  C-BDG2 (D22, D23, D28; `src/cbdg2.py`): BDG2's released cleaning (S-H-ESD outliers only, no guard) on top
      of V1's masks. Aggregates as in V1.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heew_io import AGG_MEMBERS, BN, ENTITIES, GRID, NT, WVARS, YEAR, runs_of
from provenance import campus_dip_flags, campus_gap_flags, mask_codes, valid_raw, zero_run_flags

PRESENT, MISSING, NI, SYNTH = 0, 1, 2, 3
STATUS = {PRESENT: "present", MISSING: "missing", NI: "not_installed", SYNTH: "filled_by_us"}
VERSIONS = ["V0", "V1", "V2", "V3"]
METERED = ["E", "PV", "C", "H"]
Z_EXCLUDES = ("E", "PV")          # Z removes a cell from truth (and from V1) for these; flag only for C and H (Eq. 3)
AGGS = list(AGG_MEMBERS)          # Total, CN01-CN04 = rows 0-4
N_AGG = len(AGGS)
_POS = {b: i for i, b in enumerate(BN)}
MEMBER_ROWS = {a: np.array([_POS[b] for b in m]) for a, m in AGG_MEMBERS.items()}
SENTINEL = 1e7
VERSIONS_DIR = Path(__file__).resolve().parents[1] / "data" / "versions"

# ----------------------------------------------------------------------------------------------- HEEW-R rules R1-R8
def r1_missing(raw: np.ndarray) -> np.ndarray:
    """R1: empty cells and raw codes <= -0.01 are missing."""
    raw = np.asarray(raw, float)
    with np.errstate(invalid="ignore"):
        return np.isnan(raw) | (raw <= -0.01)


def r2_not_installed(missing: np.ndarray) -> np.ndarray:
    """R2: per row, the leading run of missing cells, or the whole row when every cell is missing, is NI."""
    m = np.asarray(missing, bool)
    one = m.ndim == 1
    m = np.atleast_2d(m)
    has = (~m).any(1)
    first = np.where(has, (~m).argmax(1), m.shape[1])
    out = np.arange(m.shape[1])[None, :] < first[:, None]
    return out[0] if one else out


def r3_negative(raw: np.ndarray) -> np.ndarray:
    """R3: a negative value above the code range (-0.01 < r < 0) is missing."""
    raw = np.asarray(raw, float)
    with np.errstate(invalid="ignore"):
        return (raw > -0.01) & (raw < 0)


def r4_zero_flags(x: np.ndarray, min_len: int = 24) -> np.ndarray:
    """R4 / Eq. 3: zero runs >= min_len strictly between the first and last positive value, per row."""
    z, _ = zero_run_flags(np.atleast_2d(np.asarray(x, float)), min_len)
    return z[0] if np.asarray(x).ndim == 1 else z


def r5_gross_outliers(raw: np.ndarray, factor: float = 10.0, q: float = 99.9) -> tuple[np.ndarray, np.ndarray]:
    """R5: sentinels (>= 1e7) and values > factor x the row's p_q of its positive valid raw readings.

    Returns (mask, threshold per row). A row with no positive valid reading has threshold +inf.
    """
    raw = np.atleast_2d(np.asarray(raw, float))
    thr = np.full(raw.shape[0], np.inf)
    with np.errstate(invalid="ignore"):
        pos = valid_raw(raw) & (raw > 0)
        for i in range(raw.shape[0]):
            if pos[i].any():
                thr[i] = factor * np.percentile(raw[i, pos[i]], q)
        mask = (raw >= SENTINEL) | (raw > thr[:, None])
    return mask, thr


def r6_fill_short_gaps(x: np.ndarray, max_len: int = 3, fillable: np.ndarray | None = None
                       ) -> tuple[np.ndarray, np.ndarray]:
    """R6: linear interpolation over runs of fillable NaN cells of length <= max_len with a value on both sides.

    Returns (filled copy, S mask). Works on 1-D or 2-D (per row) arrays.
    """
    x = np.array(x, float, copy=True)
    one = x.ndim == 1
    x = np.atleast_2d(x)
    gap = np.isnan(x) if fillable is None else (np.isnan(x) & np.atleast_2d(np.asarray(fillable, bool)))
    S = np.zeros(x.shape, bool)
    n = x.shape[1]
    for i in np.flatnonzero(gap.any(1)):
        st, ln = runs_of(gap[i])
        ok = (ln <= max_len) & (st > 0) & (st + ln < n)
        for s, L in zip(st[ok], ln[ok]):
            a, b = x[i, s - 1], x[i, s + L]
            if np.isnan(a) or np.isnan(b):
                continue
            x[i, s:s + L] = a + (b - a) * np.arange(1, L + 1) / (L + 1)
            S[i, s:s + L] = True
    return (x[0], S[0]) if one else (x, S)


def r7_aggregate(values: np.ndarray, status: np.ndarray, weights: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R7: aggregate recomputed from its members, with a completeness share (Eq. 4 generalised).

    values, status: (n_members, NT); weights: (n_members,) typical size of each member (mean valid raw reading).
    value = sum of the members with a value (PRESENT or SYNTH); completeness = sum of weights of PRESENT members /
    sum of weights of installed (not NI) members. Status: NI if every member is NI; MISSING if no member has a value.
    """
    has = (status == PRESENT) | (status == SYNTH)
    val = np.where(has, values, 0.0).sum(0)
    w = np.asarray(weights, float)[:, None]
    num = np.where(status == PRESENT, w, 0.0).sum(0)
    den = np.where(status != NI, w, 0.0).sum(0)
    comp = np.divide(num, den, out=np.full(val.shape, np.nan), where=den > 0)
    st = np.full(val.shape, PRESENT, np.int8)
    st[~has.any(0)] = MISSING
    st[(status == NI).all(0)] = NI
    val[st != PRESENT] = np.nan
    return val, comp.astype(np.float32), st


def r8_weather(raw_w: pd.DataFrame, max_len: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R8: impossible weather values become missing, gaps <= max_len h are interpolated, Pressure is renamed.

    Impossible: Temperature, Dew Point and Humidity all exactly 0 (those three cells), Pressure exactly 0.
    Returns (values, status) with columns WVARS, Pressure renamed StationPressure.
    """
    x = raw_w[WVARS].astype(float).copy()
    imp = (x["Temperature"] == 0) & (x["Dew Point"] == 0) & (x["Humidity"] == 0)
    x.loc[imp, ["Temperature", "Dew Point", "Humidity"]] = np.nan
    x.loc[x["Pressure"] == 0, "Pressure"] = np.nan
    arr, S = r6_fill_short_gaps(x.to_numpy().T, max_len)
    st = np.where(S, SYNTH, np.where(np.isnan(arr), MISSING, PRESENT)).astype(np.int8)
    cols = ["StationPressure" if c == "Pressure" else c for c in WVARS]
    return (pd.DataFrame(arr.T, index=raw_w.index, columns=cols),
            pd.DataFrame(st.T, index=raw_w.index, columns=cols))


# ---------------------------------------------------------------------------------------------- other building blocks
def complete_aggregate(values: np.ndarray, status: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V1/V3 aggregate rule: the sum of the members when every member is PRESENT or NI, else MISSING; NI if all NI."""
    ok = ((status == PRESENT) | (status == NI)).all(0)
    allni = (status == NI).all(0)
    val = np.where(status == PRESENT, values, 0.0).sum(0)
    st = np.where(allni, NI, np.where(ok, PRESENT, MISSING)).astype(np.int8)
    val[st != PRESENT] = np.nan
    return val, st


def _loess_design(n: int, q: int, jump: int):
    """Window indices and tricube weights of the degree-1 loess of STL (Cleveland et al. 1990; R stl's stless),
    evaluated every `jump` points and at the last point. Requires q <= n."""
    nsh = (q + 1) // 2
    pts = np.arange(1, n + 1, jump)
    if pts[-1] != n:
        pts = np.r_[pts, n]
    nleft = np.where(pts < nsh, 1, np.where(pts >= n - nsh + 1, n - q + 1, pts - nsh + 1))
    idx = nleft[:, None] + np.arange(q)[None, :]                       # 1-based
    h = np.maximum(pts - nleft, nleft + q - 1 - pts).astype(float)[:, None]
    r = np.abs(idx - pts[:, None]).astype(float)
    w = np.where(r <= 0.999 * h, np.where(r <= 0.001 * h, 1.0, (1 - (r / h) ** 3) ** 3), 0.0)
    return pts - 1, idx - 1, w


def _loess(y: np.ndarray, rw: np.ndarray, design) -> np.ndarray:
    """Robustness-weighted degree-1 loess on the design of _loess_design, linearly interpolated between points."""
    pts, idx, w0 = design
    n = len(y)
    w = w0 * rw[idx]
    a = w.sum(1, keepdims=True)
    ok = a[:, 0] > 0
    w = np.divide(w, a, out=np.zeros_like(w), where=a > 0)
    j = idx.astype(float)
    m = (w * j).sum(1, keepdims=True)
    c = (w * (j - m) ** 2).sum(1, keepdims=True)
    lin = np.sqrt(c[:, 0]) > 0.001 * (n - 1)
    adj = np.where(lin[:, None], 1 + (pts[:, None] - m) * (j - m) / np.where(c > 0, c, 1), 1.0)
    fit = np.where(ok, (w * adj * y[idx]).sum(1), y[pts])
    return np.interp(np.arange(n), pts, fit)


def stl_periodic(x: np.ndarray, period: int = 24, robust: bool = True, outer: int = 15, t_jump: int | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """STL with s.window = "periodic" (R stl; inner = 1, outer = 15 when robust). Returns (seasonal, trend).

    With a periodic seasonal window (s.degree 0, window >> series), the cycle-subseries smoother is the
    robustness-weighted mean of each cycle position and the low-pass filter of a periodic series is its mean, so the
    seasonal is the weighted position mean minus the mean over positions. The trend is the degree-1 loess with
    t.window = nextodd(ceiling(1.5 * period / (1 - 1.5 / s.window))) and t.jump = ceiling(t.window / 10).
    """
    x = np.asarray(x, float)
    n = len(x)
    sw = 10 * n + 1
    nt = int(np.ceil(1.5 * period / (1 - 1.5 / sw)))
    nt += 1 - nt % 2
    design = _loess_design(n, min(nt, n), t_jump or int(np.ceil(nt / 10)))
    pos = np.arange(n) % period
    rw = np.ones(n)
    trend = np.zeros(n)
    for it in range(outer + 1 if robust else 1):
        d = x - trend
        num = np.bincount(pos, rw * d, period)
        den = np.bincount(pos, rw, period)
        cm = np.where(den > 0, num / np.where(den > 0, den, 1), np.bincount(pos, d, period) / np.bincount(pos, None, period))
        seasonal = (cm - cm.mean())[pos]
        trend = _loess(x - seasonal, rw, design)
        if robust and it < outer:
            r = np.abs(x - seasonal - trend)
            cmad = 6 * np.median(r)
            u = np.divide(r, cmad, out=np.zeros(n), where=cmad > 0)
            rw = np.where(r <= 0.001 * cmad, 1.0, np.where(r <= 0.999 * cmad, (1 - u ** 2) ** 2, 0.0))
    return seasonal, trend


def array_sha256(a: np.ndarray) -> str:
    """Content hash of an array: dtype, shape and bytes (C order). Object arrays are refused (their bytes are
    pointers, so the hash would change from run to run)."""
    a = np.ascontiguousarray(a)
    if a.dtype == object:
        raise TypeError("array_sha256: object arrays have no stable content hash; store strings as a 'U' dtype")
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ build
def hourly_flags(raw_e: np.ndarray) -> pd.DataFrame:
    """G, B (Eq. 3b) and C (Eq. 3c; not at G or B hours, D19) per hour from the raw building Electricity (147, NT)."""
    gb = campus_gap_flags(raw_e)
    dc = campus_dip_flags(raw_e, gb.B.values, gb.G.values)          # D19: C never at G hours
    return pd.concat([gb, dc], axis=1)


def _status_from_nan(x: np.ndarray, ni: np.ndarray) -> np.ndarray:
    return np.where(ni, NI, np.where(np.isnan(x), MISSING, PRESENT)).astype(np.int8)


def excluded_members(raw_b: np.ndarray, pub_b: np.ndarray) -> np.ndarray:
    """EX (D20): building columns entirely -1 in the published file although the raw column has valid readings."""
    return (np.asarray(pub_b) == -1).all(1) & valid_raw(raw_b).any(1)


def aggregate_rows(a: str, ex: np.ndarray) -> np.ndarray:
    """Building rows (0-146) of aggregate a without its EX members."""
    rows = MEMBER_ROWS[a]
    return rows[~np.asarray(ex, bool)[rows]]


def build_variable(k: str, raw: np.ndarray, pub: np.ndarray, hourly: pd.DataFrame, log=print) -> dict:
    """Flags and V0-V3 for one metered variable. raw, pub: (152, NT) in ENTITIES order."""
    from cbdg2 import clean_matrix
    rb, pb = raw[N_AGG:], pub[N_AGG:]
    G, B, C = hourly.G.values, hourly.B.values, hourly.C.values
    BC = B | C
    GBC = G | BC
    m = mask_codes(rb, pb)
    Zall, _ = zero_run_flags(pub)
    Z = Zall[N_AGG:]
    v = valid_raw(rb)
    ni = r2_not_installed(~v)
    ex = excluded_members(rb, pb)
    zx = Z if k in Z_EXCLUDES else np.zeros_like(Z)
    M = (m == 0) & ~zx & ~GBC[None, :]
    Magg = np.zeros((N_AGG, NT), bool)
    for j, a in enumerate(AGGS):
        rows = aggregate_rows(a, ex)
        if len(rows):
            Magg[j] = (M[rows] | ni[rows]).all(0) & ~ni[rows].all(0) & ~GBC
    flags = dict(m=m, Z=Zall, NI=ni, M=M, Magg=Magg, EX=ex)

    out = {"flags": flags}
    # V0: published, exactly
    st0 = np.where(np.isnan(pub), MISSING, np.where(pub == -1, NI, PRESENT)).astype(np.int8)
    out["V0"] = dict(value=pub.copy(), status=st0)

    # V1: raw-masked; code 4 cells keep their valid raw reading (D47)
    x1 = rb.copy()
    x1[~v | zx] = np.nan
    s1 = _status_from_nan(x1, ni)
    a1, sa1 = _aggregates_complete(x1, s1, BC, ex)
    out["V1"] = dict(value=np.vstack([a1, x1]), status=np.vstack([sa1, s1]))

    # V2: HEEW-R (R1-R7; R8 is the weather)
    r5, thr = r5_gross_outliers(rb)
    miss2 = r1_missing(rb) | r3_negative(rb) | r5                       # D47: code 4 cells are not missing
    x2 = rb.copy()
    x2[miss2] = np.nan
    x2, S = r6_fill_short_gaps(x2, 3, fillable=~ni)
    s2 = np.where(S, SYNTH, _status_from_nan(x2, ni)).astype(np.int8)
    with np.errstate(invalid="ignore"):
        w = np.array([rb[i, v[i]].mean() if v[i].any() else 0.0 for i in range(len(rb))])
    a2 = np.full((N_AGG, NT), np.nan)
    sa2 = np.full((N_AGG, NT), NI, np.int8)
    comp = np.full((N_AGG, NT), np.nan, np.float32)
    for j, a in enumerate(AGGS):
        rows = aggregate_rows(a, ex)
        if len(rows):
            a2[j], comp[j], sa2[j] = r7_aggregate(x2[rows], s2[rows], w[rows])
    sa2[:, BC] = np.where(sa2[:, BC] == NI, NI, MISSING)
    a2[sa2 != PRESENT] = np.nan
    out["V2"] = dict(value=np.vstack([a2, x2]), status=np.vstack([sa2, s2]), completeness=comp,
                     r5_outlier=r5, r5_threshold=thr, member_weight=w)

    # V3: C-BDG2 (BDG2's released cleaning: S-H-ESD outliers only, D23; no guard, D28) on the valid raw values, on top
    # of V1's masks
    cb = clean_matrix(np.where(v, rb, np.nan), k)
    x3 = x1.copy()
    x3[cb["removed"]] = np.nan
    s3 = _status_from_nan(x3, ni)
    a3, sa3 = _aggregates_complete(x3, s3, BC, ex)
    out["V3"] = dict(value=np.vstack([a3, x3]), status=np.vstack([sa3, s3]), removed_shesd=cb["removed"],
                     shesd_rounding_level=cb["rounding_level"], shesd_at_cap=cb["at_cap"])
    log(f"{k}: built V0-V3")
    return out


def _aggregates_complete(x: np.ndarray, s: np.ndarray, BC: np.ndarray, ex: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray]:
    val = np.full((N_AGG, NT), np.nan)
    st = np.full((N_AGG, NT), NI, np.int8)
    for j, a in enumerate(AGGS):
        rows = aggregate_rows(a, ex)
        if len(rows):
            val[j], st[j] = complete_aggregate(x[rows], s[rows])
    st[:, BC] = np.where(st[:, BC] == NI, NI, MISSING)
    val[st != PRESENT] = np.nan
    return val, st


# ------------------------------------------------------------------------------------- evaluation sets (D30, D31)
def rep_cells(m: np.ndarray, r5: np.ndarray) -> np.ndarray:
    """E^rep at building level (D30): code-3 cells (valid raw readings that HEEW replaced) minus the cells R5 removes.
    Scored against the raw value; reported apart from E^meas, never pooled with it."""
    return (np.asarray(m) == 3) & ~np.asarray(r5, bool)


def rep_aggregate_hours(M: np.ndarray, rep: np.ndarray, ni: np.ndarray, ex: np.ndarray, gbc: np.ndarray
                        ) -> np.ndarray:
    """E^rep at aggregate level, through the members (D30; our reading, built like Magg of D20): hours where every
    non-EX member is M = 1, E^rep or not installed, at least one member is E^rep, and the hour is not G, B or C.
    Truth = the sum of the members' raw values. Inputs are building arrays (147, NT); gbc is (NT,). (N_AGG, NT) bool."""
    out = np.zeros((N_AGG, M.shape[1]), bool)
    for j, a in enumerate(AGGS):
        rows = aggregate_rows(a, ex)
        if len(rows):
            out[j] = (M[rows] | rep[rows] | ni[rows]).all(0) & rep[rows].any(0) & ~gbc
    return out


def reference_cells(M: np.ndarray, m: np.ndarray, r5: np.ndarray, gbc: np.ndarray) -> np.ndarray:
    """VRR reference cells (D31): the valid raw readings, M = 1 or code 3, minus the cells R5 removes, minus G, B and C
    hours (building arrays; gbc is (NT,))."""
    return (np.asarray(M, bool) | (np.asarray(m) == 3)) & ~np.asarray(r5, bool) & ~np.asarray(gbc, bool)[None, :]


def build_weather(raw_w: pd.DataFrame, pub_w: pd.DataFrame) -> dict:
    """Weather per version: V0 published, V1 and V3 raw (no fill), V2 rule R8."""
    def pack(df):
        a = df[WVARS].to_numpy(float)
        return dict(value=a, status=np.where(np.isnan(a), MISSING, PRESENT).astype(np.int8),
                    columns=np.array(WVARS, dtype=str))
    v2, s2 = r8_weather(raw_w)
    return {"V0": pack(pub_w), "V1": pack(raw_w), "V3": pack(raw_w),
            "V2": dict(value=v2.to_numpy(), status=s2.to_numpy().astype(np.int8),
                       columns=np.array(list(v2.columns), dtype=str))}


def count_variable(k: str, b: dict, hourly: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Counts per version for one variable: building cells and aggregate hours (the NB2 report tables)."""
    f = b["flags"]
    Zb = f["Z"][N_AGG:]
    G, B, C = hourly.G.values[None, :], hourly.B.values[None, :], hourly.C.values[None, :]
    zx = Zb if k in Z_EXCLUDES else np.zeros_like(Zb)
    removed_by_G = int(((f["m"] == 0) & ~zx & G).sum())          # G, B and C hours are disjoint
    rows_b, rows_a = [], []
    for V in VERSIONS:
        st = b[V]["status"]
        sb, sa = st[N_AGG:], st[:N_AGG]
        ex = sb != NI
        rows_b.append(dict(version=V, variable=k, truth_M1=int((f["M"] & (sb == PRESENT)).sum()),
                           present=int((sb == PRESENT).sum()), missing=int((sb == MISSING).sum()),
                           filled_by_us_S=int((sb == SYNTH).sum()), not_installed=int((sb == NI).sum()),
                           flag_Z=int((Zb & ex).sum()), flag_G=int((G & ex).sum()), flag_B=int((B & ex).sum()),
                           flag_C=int((C & ex).sum()), truth_removed_by_G=removed_by_G,
                           EX_buildings=int(f["EX"].sum())))
        for j, a in enumerate(AGGS):
            row = dict(version=V, variable=k, aggregate=a, hours_present=int((sa[j] == PRESENT).sum()),
                       hours_missing=int((sa[j] == MISSING).sum()), hours_not_installed=int((sa[j] == NI).sum()),
                       truth_hours_Magg=int(f["Magg"][j].sum()))
            if V == "V2":
                c = b[V]["completeness"][j]
                row["hours_present_incomplete"] = int(((sa[j] == PRESENT) & (c < 1)).sum())
            rows_a.append(row)
    return rows_b, rows_a


# D20: training periods of the folds (guide §8, D07)
FOLDS = {"dev": (2014, 2016), **{f"test{y}": (2014, y - 1) for y in range(2018, 2023)}}


def v1_aggregate_folds(k: str, status_v1_agg: np.ndarray, share: float = 0.5) -> list[dict]:
    """D20: an aggregate enters the V1 training arm of a fold only if >= share of its training-period hours are
    present in V1."""
    rows = []
    for j, a in enumerate(AGGS):
        for fold, (y0, y1) in FOLDS.items():
            sel = (YEAR >= y0) & (YEAR <= y1)
            pres = int((status_v1_agg[j, sel] == PRESENT).sum())
            rows.append(dict(variable=k, aggregate=a, fold=fold, train_start=y0, train_end=y1, hours=int(sel.sum()),
                             present_hours=pres, present_share=pres / sel.sum(), passes=pres >= share * sel.sum()))
    return rows


def build_all(raw: dict, pub: dict, raw_w: pd.DataFrame, pub_w: pd.DataFrame, out_dir: Path | None = VERSIONS_DIR,
              on_var=None, log=print) -> dict:
    """Build every version; write data/versions/{flags,V0..V3}/<var>.npz when out_dir is given.

    on_var(k, built) is called for each variable before its arrays are released (for checks).
    Returns {"hourly": DataFrame, "hashes": {file: {key: sha256}}, "counts_buildings", "counts_aggregates": DataFrames}.
    """
    hourly = hourly_flags(raw["E"][N_AGG:])
    hashes = {}
    rows_b, rows_a, rows_f, rows_f3, ex_rows = [], [], [], [], []

    def save(rel, arrays):
        hashes[rel] = {key: array_sha256(val) for key, val in arrays.items()}
        if out_dir is not None:
            p = Path(out_dir) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, **arrays)

    save("flags/hourly.npz", dict(G=hourly.G.values, B=hourly.B.values, C=hourly.C.values,
                                  n_active=hourly.n_active.values.astype(np.int16),
                                  n_missing=hourly.n_missing.values.astype(np.int16),
                                  valid_sum=hourly.valid_sum.values))
    for k in METERED:
        b = build_variable(k, raw[k], pub[k], hourly, log)
        save(f"flags/{k}.npz", b["flags"])
        for V in VERSIONS:
            save(f"{V}/{k}.npz", b[V])
        rb, ra = count_variable(k, b, hourly)
        rows_b += rb
        rows_a += ra
        rows_f += v1_aggregate_folds(k, b["V1"]["status"][:N_AGG])
        rows_f3 += v1_aggregate_folds(k, b["V3"]["status"][:N_AGG])
        ex_rows += [dict(variable=k, building=BN[i]) for i in np.flatnonzero(b["flags"]["EX"])]
        if on_var is not None:
            on_var(k, b)
        del b
    w = build_weather(raw_w, pub_w)
    for V in VERSIONS:
        save(f"{V}/weather.npz", w[V])
    return {"hourly": hourly, "hashes": hashes, "weather": w,
            "counts_buildings": pd.DataFrame(rows_b), "counts_aggregates": pd.DataFrame(rows_a),
            "v1_folds": pd.DataFrame(rows_f), "v3_folds": pd.DataFrame(rows_f3), "ex_members": pd.DataFrame(ex_rows, columns=["variable", "building"])}


def load_version(V: str, k: str, root: Path = VERSIONS_DIR) -> dict:
    """Arrays of one version file, e.g. load_version('V2', 'E') -> {'value', 'status', 'completeness', ...}."""
    with np.load(Path(root) / V / f"{k}.npz") as z:
        return {key: z[key] for key in z.files}


def write_manifest(path: Path, hashes: dict, archive_sha256: str, extra: dict | None = None) -> None:
    path.write_text(json.dumps(dict(archive_sha256=archive_sha256, entities=len(ENTITIES), hours=NT,
                                    first_hour=str(GRID[0]), last_hour=str(GRID[-1]), **(extra or {}),
                                    files=hashes), indent=1), encoding="utf-8")
