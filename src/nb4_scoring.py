"""NB4 scoring shared by the reports (tools/nb4_dev_report.py; D53 decomposition; D55 budget check; test folds):
evaluation sets, truth and scales for one evaluation year (guide §7, Eq. 7; D30, D34, D35, D43, D47, D48), the rows of
D48, per-series metrics and the row summary. Moved here unchanged from tools/nb4_dev_report.py (2026-12-12), with the
evaluation year as a parameter (training years = 2014 .. year - 1); year 2017 gives the development fold's numbers.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from heew_io import BN, BN_ROWS, GRID, YEAR, load_energy
from provenance import valid_raw
import forecast as fc
import versions as vs

REPO = Path(__file__).resolve().parents[1]
SETS = ["E_all", "E_meas", "E_rep", "E_del_cell", "E_del_col"]
AGG = {"E": ["Total", "CN01", "CN02", "CN03", "CN04"], "C": ["Total", "CN01", "CN02", "CN03", "CN04"],
       "H": ["CN03", "Total"], "PV": ["CN03"]}


def row_specs(k: str) -> list:
    """(set, subset, metric, role) rows per variable (D48; PV labels amended: daytime nMAE is PV's headline)."""
    if k == "PV":
        spec = [(st, "daytime", "nMAE", "headline") for st in SETS[:4]]
        spec += [(st, "all, includes night zeros", "MASE", "secondary") for st in SETS[:4]]
    else:
        spec = [(st, "all", "MASE", "headline") for st in SETS[:4]]
    if k in ("C", "H"):
        spec += [(st, "truth>0", "MASE", "secondary") for st in ("E_all", "E_meas", "E_rep")]
    return spec + [("E_del_col", "truth>0", "MASE", "secondary")]             # D48: coverage is the headline


@lru_cache(maxsize=1)
def _common():
    RAW, PUB = load_energy("raw"), load_energy("published")
    HR = vs.load_version("flags", "hourly")
    GBC = HR["G"] | HR["B"] | HR["C"]
    pvd = pd.read_csv(REPO / "results" / "nb3_injection" / "pv_daytime.csv")
    DAY = set(zip(pvd.month[pvd.daytime], pvd.hour[pvd.daytime]))
    DAYTIME = np.array([(m, h) in DAY for m, h in zip(GRID.month, GRID.hour)])
    return RAW, PUB, GBC, DAYTIME


def eval_sets(k: str, level: str, year: int = 2017, years: tuple | None = None, train_end: int | None = None) -> dict:
    """{name -> row index}, sets {set: (n, hours of year) bool}, truth {set: (n, hours)}, scale (n,), p99 (n,),
    status, ex, daytime (hours,). Scale and p99 from the training years 2014 .. year - 1.
    NB5 (D58 folds): `years` = the evaluation years (columns in time order) and `train_end` = the fold's last
    training year (scale and p99 from 2014 .. train_end); the defaults give the development fold's numbers unchanged."""
    RAW, PUB, GBC, DAYTIME = _common()
    years = (year,) if years is None else tuple(years)
    train_end = years[0] - 1 if train_end is None else train_end
    TRAIN = (YEAR >= 2014) & (YEAR <= train_end)
    VAL = np.isin(YEAR, years)
    fl = vs.load_version("flags", k)
    m, M, ex, ni = fl["m"], fl["M"], fl["EX"].astype(bool), fl["NI"]
    raw_b = RAW[k][BN_ROWS]
    pub = vs.load_version("V0", k)["value"]
    r5 = vs.load_version("V2", k)["r5_outlier"]
    if level == "building":
        names = list(BN)
        v = valid_raw(raw_b)
        pb = pub[vs.N_AGG:]
        sets = {"E_all": ~np.isnan(pb) & (pb != -1), "E_meas": M, "E_rep": vs.rep_cells(m, r5),
                "E_del_cell": (m == 4) & v & ~ex[:, None], "E_del_col": (m == 4) & v & ex[:, None]}
        truth = {"E_all": pb, "E_meas": raw_b, "E_rep": raw_b, "E_del_cell": raw_b, "E_del_col": raw_b}
        ok_scale, base = M.copy(), raw_b
        ok_scale[ex] = v[ex]                                   # D47 e: EX columns have no M = 1 cell
    else:
        names = AGG[k]
        idx = [vs.AGGS.index(a) for a in names]
        v = valid_raw(raw_b)
        tsum = np.zeros((len(idx), raw_b.shape[1]))
        for j, a in enumerate(names):
            rows = vs.aggregate_rows(a, ex)
            tsum[j] = np.where(v[rows], raw_b[rows], 0.0).sum(0)
        pa = pub[idx]
        rep = vs.rep_aggregate_hours(M, vs.rep_cells(m, r5), ni, ex, GBC)[idx]
        empty = np.zeros_like(rep)
        sets = {"E_all": ~np.isnan(pa) & (pa != -1), "E_meas": fl["Magg"][idx], "E_rep": rep,
                "E_del_cell": empty, "E_del_col": empty}
        truth = {"E_all": pa, "E_meas": tsum, "E_rep": tsum, "E_del_cell": tsum, "E_del_col": tsum}
        ok_scale, base = fl["Magg"][idx], tsum
    sc_mean, sc_pairs = fc.weekly_scale_parts(base, ok_scale, TRAIN)
    status = fc.scale_status(sc_mean, sc_pairs)                                 # D48: zero / no_pairs left out
    scale = np.where(status == "ok", sc_mean, np.nan)
    assert level == "aggregate" or not (M[ex] & TRAIN[None, :]).any()
    with np.errstate(invalid="ignore"):
        p99 = np.array([np.nanpercentile(np.where(ok_scale[i] & TRAIN, base[i], np.nan), 99)
                        if (ok_scale[i] & TRAIN).any() else np.nan for i in range(len(names))])
    p99 = np.where(p99 > 0, p99, np.nan)
    return dict(row={n: i for i, n in enumerate(names)}, names=names, sets={s: c[:, VAL] for s, c in sets.items()},
                truth={s: np.asarray(t, float)[:, VAL] for s, t in truth.items()}, scale=scale, p99=p99,
                status=status, ex=ex if level == "building" else np.zeros(len(names), bool), daytime=DAYTIME[VAL],
                year=year, years=years, train_end=train_end, hour_year=YEAR[VAL], val=VAL)


def per_series(pred, E, rows, k):
    """{(set, subset, metric, role): (per-series metric (n,), cells (n,), abs-error sum / denominator (n,), cells of
    the set before the subset (int))}."""
    out = {}
    for st, sub, met, role in row_specs(k):
        den = E["p99"][rows] if met == "nMAE" else E["scale"][rows]
        tr = E["truth"][st][rows]
        c = E["sets"][st][rows] & np.isfinite(pred) & np.isfinite(tr) & np.isfinite(den)[:, None]
        n_set = int(c.sum())
        if sub == "truth>0":
            with np.errstate(invalid="ignore"):
                c &= tr > 0
        elif sub == "daytime":
            c &= E["daytime"][None, :]
        e = np.where(c, np.abs(np.nan_to_num(pred) - np.nan_to_num(tr)), 0.0)
        n = c.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[(st, sub, met, role)] = (np.where(n > 0, e.sum(1) / np.maximum(n, 1) / den, np.nan), n,
                                         e.sum(1) / den, n_set)
    return out


def summarise(vals, cells, esum, n_set, st, status):
    ok = np.isfinite(vals)
    lo, hi = fc.loo_range(vals[ok])
    nc = int(cells[ok].sum())
    flag = "scored" if nc else ("no positive cells" if st == "E_del_col" and n_set else "no cells")
    return dict(status=flag, series=int(ok.sum()), cells=nc,
                median=float(np.median(vals[ok])) if ok.any() else np.nan,
                mean=float(vals[ok].mean()) if ok.any() else np.nan, loo_min=lo, loo_max=hi,
                pooled=float(esum[ok].sum() / nc) if nc else np.nan,
                series_left_out_scale_zero=int((status == "zero").sum()),
                series_left_out_no_scale_pair=int((status == "no_pairs").sum()))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN kept as NaN and not counted in m); as tools/nb3_posthoc.py."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="mergesort")]
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.maximum.accumulate(adj)
    return out
