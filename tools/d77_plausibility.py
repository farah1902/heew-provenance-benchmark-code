"""D77: classify every replaced reading (code 3) of a building as implausible, plausible or undetermined.

The rule is fixed in docs/decisions.md (D77) and was committed before this tool was first run. It reads raw values,
masks and flags only; no prediction and no score. Writes results/nb5/test/plausibility/:
  classes.npz            per variable (147, NT) int8: 0 not a replaced reading, 1 implausible, 2 plausible, 3 undetermined
  cells.csv.gz           one row per replaced reading: building, hour, value, p_b, e_b, e_c, s_c, rho, informative,
                         reason, class, scored (E^rep: not removed by R5), fold
  shares.csv             readings per class, variable and scope (whole record; scored replaced readings of fold A, B)
  reasons.csv            why: the criterion that set the class, and why the community test was not informative
  summary.json           the rule's parameters, the counts, and checks

Run from the repository root (about 1 min):  python -E -P -X utf8 tools/d77_plausibility.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import BN, CN_MEMBERS, GRID, METERED, NT, YEAR, load_energy  # noqa: E402
from provenance import valid_raw  # noqa: E402
import versions as vs  # noqa: E402

OUT = REPO / "results" / "nb5" / "test" / "plausibility"
OUT.mkdir(parents=True, exist_ok=True)
RULE = dict(p_q=99.9, min_measured=1000, window_days=21, min_days=7, noise_k=2.0, mad_c=1.4826,
            implausible_scale=10.0, plausible_scale=3.0, rho_implausible=0.10, rho_plausible=0.50, sentinel=1e7)
FOLDS = {"A": (2018, 2019), "B": (2020, 2022)}
CLASS = {1: "implausible", 2: "plausible", 3: "undetermined"}
COMM_ROW = {c: 1 + i for i, c in enumerate(CN_MEMBERS)}               # raw rows: Total, CN01-CN04, then buildings
OF = {b: c for c, m in CN_MEMBERS.items() for b in m}

RAW = load_energy("raw")
HR = vs.load_version("flags", "hourly")
GBC = (HR["G"] | HR["B"] | HR["C"]).values if hasattr(HR["G"], "values") else (HR["G"] | HR["B"] | HR["C"])
WEEKEND = (GRID.dayofweek.values >= 5)
HOUR = np.arange(NT)
OFFS = np.array([d for d in range(-RULE["window_days"], RULE["window_days"] + 1) if d != 0]) * 24


def usual(series: np.ndarray, ok: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """median and scaled MAD of `series` at the same hour of day, same day type, within +-21 days of each hour in t
    (t's own day left out), over cells where `ok`; NaN with fewer than min_days values. Also the number of days."""
    idx = t[:, None] + OFFS[None, :]
    inb = (idx >= 0) & (idx < NT)
    idx = np.clip(idx, 0, NT - 1)
    use = inb & ok[idx] & (WEEKEND[idx] == WEEKEND[t][:, None])
    v = np.where(use, series[idx], np.nan)
    n = use.sum(1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(v, 1)
        mad = RULE["mad_c"] * np.nanmedian(np.abs(v - med[:, None]), 1)
    few = n < RULE["min_days"]
    return np.where(few, np.nan, med), np.where(few, np.nan, mad), n


classes, rows, checks = {}, [], {}
for k in METERED:
    rb = RAW[k][vs.N_AGG:]
    fl = vs.load_version("flags", k)
    m, M = fl["m"], fl["M"].astype(bool)
    r5 = np.asarray(vs.load_version("V2", k)["r5_outlier"], bool)
    cls = np.zeros(rb.shape, np.int8)
    for i, b in enumerate(BN):
        t = np.flatnonzero(m[i] == 3)
        if not len(t):
            continue
        x = rb[i, t].astype(float)
        meas = rb[i, M[i]]
        p_b = float(np.percentile(meas, RULE["p_q"])) if M[i].sum() >= RULE["min_measured"] else np.nan
        p_ok = np.isfinite(p_b) and p_b > 0
        ub, _, nb_ = usual(rb[i].astype(float), M[i], t)
        crow = RAW[k][COMM_ROW[OF[b]]].astype(float)
        cok = valid_raw(crow) & ~GBC
        uc, sc, nc = usual(crow, cok, t)
        e_b = x - ub
        e_c = np.where(cok[t], crow[t] - uc, np.nan)
        informative = np.isfinite(e_b) & np.isfinite(e_c) & np.isfinite(sc) & (e_b > 0) & (e_b >= RULE["noise_k"] * sc)
        with np.errstate(all="ignore"):
            rho = np.where(informative, e_c / e_b, np.nan)
        big = p_ok & (x > RULE["implausible_scale"] * p_b)
        bad = (x < 0) | (x >= RULE["sentinel"])
        low_rho = informative & (rho < RULE["rho_implausible"])
        implaus = big | low_rho | bad
        plaus = ~implaus & p_ok & (x <= RULE["plausible_scale"] * p_b) & informative & (rho >= RULE["rho_plausible"])
        c = np.where(implaus, 1, np.where(plaus, 2, 3)).astype(np.int8)
        cls[i, t] = c
        why_not = np.where(~np.isfinite(ub), "no usual building value",
                  np.where(~cok[t], "community total missing or flagged hour",
                  np.where(~np.isfinite(uc), "no usual community value",
                  np.where(e_b <= 0, "building not above its usual value",
                  np.where(e_b < RULE["noise_k"] * sc, "building step below community noise", "")))))
        reason = np.where(bad, "negative or sentinel", np.where(big, "> 10 p_b", np.where(low_rho, "rho < 0.10",
                 np.where(plaus, "<= 3 p_b and rho >= 0.50", np.where(not p_ok, "p_b not applicable",
                 np.where(~informative, "community test not informative", "rule boundary (rho 0.10-0.50 or 3-10 p_b)"))))))
        yr = YEAR[t]
        fold = np.where((yr >= 2018) & (yr <= 2019), "A", np.where(yr >= 2020, "B", ""))
        rows.append(pd.DataFrame(dict(variable=k, building=b, community=OF[b], hour=t, value=x, p_b=p_b, usual_b=ub,
                                      days_b=nb_, e_b=e_b, usual_c=uc, days_c=nc, s_c=sc, e_c=e_c, rho=rho,
                                      informative=informative, not_informative_because=np.where(informative, "", why_not),
                                      reason=reason, cls=pd.Categorical.from_codes(c - 1, list(CLASS.values())),
                                      scored=~r5[i, t], fold=fold)))
    classes[k] = cls
    checks[f"{k}_every_code3_classified"] = bool(((cls > 0) == (m == 3)).all())

C = pd.concat(rows, ignore_index=True)
np.savez_compressed(OUT / "classes.npz", **classes)
C.to_csv(OUT / "cells.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
sh = []
for scope, sel in [("whole record", np.ones(len(C), bool))] + [(f"fold {f} scored", (C.fold == f) & C.scored) for f in FOLDS]:
    g = C[sel].groupby(["variable", "cls"], observed=False).size().unstack(fill_value=0)
    for k, r in g.iterrows():
        n = int(r.sum())
        sh.append(dict(scope=scope, variable=k, readings=n, buildings=int(C[sel & (C.variable == k)].building.nunique()),
                       **{f"{c}": int(r[c]) for c in CLASS.values()},
                       **{f"{c}_pct": (100 * r[c] / n if n else np.nan) for c in CLASS.values()},
                       **{f"{c}_buildings": int(C[sel & (C.variable == k) & (C.cls == c)].building.nunique())
                          for c in CLASS.values()}))
S = pd.DataFrame(sh)
S.to_csv(OUT / "shares.csv", index=False)
rs = C.groupby(["variable", "reason", "not_informative_because"]).size().rename("readings").reset_index()
rs.to_csv(OUT / "reasons.csv", index=False)
checks["classes_exclusive"] = bool(set(C.cls.unique()) <= set(CLASS.values()))
checks["plausible_within_rule"] = bool(((C.cls != "plausible") | ((C.value <= RULE["plausible_scale"] * C.p_b)
                                                                 & (C.rho >= RULE["rho_plausible"]))).all())
assert all(checks.values()), checks
(OUT / "summary.json").write_text(json.dumps(dict(decision="D77", rule=RULE, readings=len(C), checks=checks,
                                                  shares=S.round(2).to_dict("records")), indent=1), encoding="utf-8")
print(S.to_string())
