"""D63 item 2: the Eagle alignment test for NB6 part (ii), on 2016 only (pre-stated in docs/decisions.md, D63).

For each BDG2 site of D62 and for HEEW (the reference), on the hours of 2016:
  a. site-mean electricity x_t: each qualifying meter divided by its mean over its M = 1 cells of 2016 (M of
     bdg2_io.truth_mask, computed on 2016 alone); mean over the meters with M = 1 at t; missing when fewer than half
     of the site's meters have M = 1. HEEW: the same over its Electricity buildings (M of the flags file; buildings
     with no M = 1 cell in 2016 left out), Arizona time.
  b. temperature T_t: the site's airTemperature (repeated timestamps averaged, no fill); HEEW: KPHX (V1 weather).
  c. r(L) = Pearson correlation of x_t and T_{t-L} over the hours where both exist, L = -12..12 (L > 0: electricity
     follows temperature); L* = argmax (ties: the smaller |L|). On all of 2016 and per calendar month.
  d. P = hour of the maximum of the 2016 mean daily temperature profile (per month also reported).
  e. D = L*_Eagle - L*_HEEW.
Rule: shift Eagle's meter timestamps by D hours iff (1) D in {2, 3, 4}; (2) |(L*_Eagle,m - L*_HEEW,m) - D| <= 1 in at
least 10 of the 12 months; (3) |(L*_Eagle - median L* of the other four sites) - D| <= 1; (4) |P_Eagle - P_KPHX| <= 1 h.
Otherwise Eagle is left out of part (ii). The other four sites get the same numbers (reported; any that meets 1-4 goes
to the author). Chilled water: lags reported for information only.

Reads the release files and keeps the 2016 rows only; no 2017 value enters any computation. Writes
results/nb6_bdg2/alignment_2016.csv (one row per entity x meter x period), alignment_2016_xcorr.csv (r(L) curves) and
alignment_2016.json (conditions, decision, checks). Usage: python -E -P -X utf8 tools/nb6_alignment.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import bdg2_io as bio                                                      # noqa: E402
import heew_io as hio                                                      # noqa: E402
import versions as vs                                                      # noqa: E402

OUT = ROOT / "results" / "nb6_bdg2"
LAGS = np.arange(-12, 13)
MIN_PAIRS = 168                     # a month (or the year) with fewer pairs at a lag gives no r at that lag
TARGET = "Eagle"
GRID16 = pd.date_range("2016-01-01 00:00", "2016-12-31 23:00", freq="h")
N16 = len(GRID16)                   # 8,784 (leap year)


def site_mean(y: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, int]:
    """(T,) site mean of the meters scaled by their mean over M = 1 cells; missing when < half the meters have M = 1."""
    keep = M.any(1)
    y, M = y[keep], M[keep]
    mu = np.array([y[j, M[j]].mean() for j in range(len(y))])
    keep2 = mu > 0
    y, M, mu = y[keep2], M[keep2], mu[keep2]
    z = np.where(M, y / mu[:, None], np.nan)
    cnt = M.sum(0)
    with np.errstate(invalid="ignore"):
        x = np.nansum(z, 0) / np.where(cnt > 0, cnt, 1)
    x[cnt < len(y) / 2.0] = np.nan
    return x, int(len(y))


def xcorr(x: np.ndarray, T: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """r(L) and pair counts for L in LAGS: corr(x_t, T_{t-L}) over t in sel (x's index), both present."""
    n = len(x)
    r = np.full(len(LAGS), np.nan)
    k = np.zeros(len(LAGS), int)
    t_all = np.flatnonzero(sel)
    for i, L in enumerate(LAGS):
        t = t_all[(t_all - L >= 0) & (t_all - L < n)]
        a, b = x[t], T[t - L]
        ok = np.isfinite(a) & np.isfinite(b)
        k[i] = int(ok.sum())
        if k[i] >= MIN_PAIRS and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            r[i] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return r, k


def argmax_lag(r: np.ndarray) -> float:
    """L* = argmax r(L); ties: the smaller |L| (then the negative one). NaN if no r."""
    if not np.isfinite(r).any():
        return float("nan")
    best = np.nanmax(r)
    cand = [L for L, v in zip(LAGS, r) if np.isfinite(v) and v == best]
    return float(sorted(cand, key=lambda L: (abs(L), L))[0])


def peak_hour(T: np.ndarray, sel: np.ndarray) -> float:
    hrs = GRID16.hour.values
    prof = np.array([np.nanmean(T[sel & (hrs == h)]) if np.isfinite(T[sel & (hrs == h)]).any() else np.nan
                     for h in range(24)])
    return float(np.nanargmax(prof)) if np.isfinite(prof).any() else float("nan")


def circ(a: float, b: float) -> float:
    """a - b in hours on the 24 h circle, in [-12, 12)."""
    return float(((a - b + 12) % 24) - 12)


def bdg2_weather() -> dict[str, np.ndarray]:
    w = pd.read_csv(bio.DATA / "weather" / "weather.csv", usecols=["timestamp", "site_id", "airTemperature"],
                    parse_dates=["timestamp"])
    w = w[w.timestamp.dt.year == 2016]                                     # 2016 only from here on
    out = {}
    for s in bio.SITES:
        ws = w[w.site_id == s].groupby("timestamp").airTemperature.mean()    # repeated timestamps averaged (row 29)
        out[s] = ws.reindex(GRID16).to_numpy(float)
    return out


def bdg2_load(meter: str) -> dict[str, tuple[np.ndarray, int]]:
    d = bio.selected(meter)
    assert d["grid"][N16 - 1] == pd.Timestamp("2016-12-31 23:00") and d["grid"][N16] == pd.Timestamp("2017-01-01")
    raw16 = d["raw"][:, :N16].copy()                                       # 2016 only from here on
    del d["raw"]
    M16 = bio.truth_mask(raw16, meter)                                     # computed on 2016 alone
    return {s: site_mean(raw16[d["rows"][s]], M16[d["rows"][s]]) for s in bio.SITES}


def heew_load(k: str) -> tuple[tuple[np.ndarray, int], np.ndarray]:
    y16 = hio.YEAR == 2016
    assert hio.GRID[y16][0] == GRID16[0] and len(hio.GRID[y16]) == N16
    raw = hio.load_energy("raw")[k][hio.BN_ROWS][:, y16]
    M = vs.load_version("flags", k)["M"][:, y16]
    w = vs.load_version("V1", "weather")
    cols = [str(c) for c in w["columns"]]
    j = cols.index("Temperature")
    T = np.asarray(w["value"], float)[y16, j]
    if "status" in w:
        st = np.asarray(w["status"])
        st = st[y16, j] if st.ndim == 2 else st[y16]
        T = np.where(st == vs.PRESENT, T, np.nan)
    return site_mean(raw, M), T


def main() -> None:
    month = GRID16.month.values
    periods = [("2016", np.ones(N16, bool))] + [(f"2016-{m:02d}", month == m) for m in range(1, 13)]
    TW = bdg2_weather()
    rows, curves = [], []
    lag, peak = {}, {}
    for meter, k in (("electricity", "E"), ("chilledwater", "C")):
        series = {"HEEW": None, **bdg2_load(meter)}
        (xh, nh), Th = heew_load(k)
        series["HEEW"] = (xh, nh)
        for ent, (x, nmet) in series.items():
            T = Th if ent == "HEEW" else TW[ent]
            for per, sel in periods:
                r, kk = xcorr(x, T, sel)
                L = argmax_lag(r)
                P = peak_hour(T, sel)
                lag[(ent, meter, per)] = L
                peak[(ent, per)] = P
                i = int(np.nanargmax(r)) if np.isfinite(r).any() else None
                rows.append(dict(entity=ent, meter=meter, period=per, meters=nmet,
                                 hours_with_site_mean=int(np.isfinite(x[sel]).sum()),
                                 hours_with_temperature=int(np.isfinite(T[sel]).sum()),
                                 lag=L, r_max=(float(r[i]) if i is not None else np.nan),
                                 pairs_at_lag=(int(kk[i]) if i is not None else 0), temp_peak_hour=P))
                curves += [dict(entity=ent, meter=meter, period=per, L=int(Lv), r=rv, pairs=int(kv))
                           for Lv, rv, kv in zip(LAGS, r, kk)]
    tab = pd.DataFrame(rows)
    tab["offset_vs_HEEW"] = [row.lag - lag[("HEEW", row.meter, row.period)] for row in tab.itertuples()]
    tab["temp_peak_vs_KPHX"] = [circ(row.temp_peak_hour, peak[("HEEW", row.period)]) for row in tab.itertuples()]

    def conditions(site: str) -> dict:
        D = lag[(site, "electricity", "2016")] - lag[("HEEW", "electricity", "2016")]
        dm = [lag[(site, "electricity", f"2016-{m:02d}")] - lag[("HEEW", "electricity", f"2016-{m:02d}")]
              for m in range(1, 13)]
        n_cons = int(sum(np.isfinite(v) and abs(v - D) <= 1 for v in dm))
        others = [s for s in bio.SITES if s != site]
        med = float(np.median([lag[(s, "electricity", "2016")] for s in others]))
        D_alt = lag[(site, "electricity", "2016")] - med
        e = circ(peak[(site, "2016")], peak[("HEEW", "2016")])
        c = {"1_D_in_2_3_4": bool(np.isfinite(D) and D in (2, 3, 4)),
             "2_months_within_1h_ge_10": bool(n_cons >= 10),
             "3_offset_vs_other_sites_within_1h": bool(np.isfinite(D_alt) and abs(D_alt - D) <= 1),
             "4_temp_peak_within_1h_of_KPHX": bool(np.isfinite(e) and abs(e) <= 1)}
        return dict(D=D, monthly_offsets=dm, months_consistent=n_cons, other_sites=others,
                    median_lag_other_sites=med, offset_vs_other_sites=D_alt, temp_peak_hour=peak[(site, "2016")],
                    temp_peak_vs_KPHX=e, conditions=c, meets_all=bool(all(c.values())))

    res = {s: conditions(s) for s in bio.SITES}
    eagle = res[TARGET]
    decision = (f"shift Eagle's meter timestamps by {int(eagle['D'])} h (x'_t = x_(t+D))" if eagle["meets_all"]
                else "exclude Eagle from part (ii) (four sites)")
    flagged = [s for s in bio.SITES if s != TARGET and res[s]["meets_all"]]
    tz = pd.read_csv(bio.DATA / "metadata" / "metadata.csv", usecols=["site_id", "timezone"]).groupby(
        "site_id").timezone.first()
    checks = {
        "only_2016_hours": bool(len(GRID16) == N16 == 8784),
        "heew_reference_lag_defined": bool(np.isfinite(lag[("HEEW", "electricity", "2016")])),
        "every_site_year_lag_defined": bool(all(np.isfinite(lag[(s, "electricity", "2016")]) for s in bio.SITES)),
        "kphx_peak_defined": bool(np.isfinite(peak[("HEEW", "2016")])),
    }
    summary = dict(decision_ref="D63 item 2 (pre-stated 2026-12-13)", lags=[int(v) for v in LAGS],
                   min_pairs=MIN_PAIRS, heew_lag_2016=lag[("HEEW", "electricity", "2016")],
                   kphx_temp_peak_hour_2016=peak[("HEEW", "2016")], sites=res,
                   site_timezones={s: str(tz.get(s)) for s in bio.SITES}, decision_eagle=decision,
                   other_sites_meeting_the_rule=flagged,
                   chilled_water_lags_2016={e: lag[(e, "chilledwater", "2016")] for e in ["HEEW", *bio.SITES]},
                   checks=checks, all_checks_true=bool(all(checks.values())))
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "alignment_2016.csv", index=False, float_format="%.6g")
    pd.DataFrame(curves).to_csv(OUT / "alignment_2016_xcorr.csv", index=False, float_format="%.6g")
    (OUT / "alignment_2016.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    yr = tab[tab.period == "2016"]
    print(yr[["entity", "meter", "meters", "lag", "r_max", "offset_vs_HEEW", "temp_peak_hour",
              "temp_peak_vs_KPHX"]].to_string(index=False))
    for s in bio.SITES:
        print(s, "D", res[s]["D"], "monthly", res[s]["monthly_offsets"], "cons", res[s]["months_consistent"],
              "D_alt", res[s]["offset_vs_other_sites"], res[s]["conditions"])
    print("decision:", decision, "| other sites meeting the rule:", flagged, "| checks", checks)


if __name__ == "__main__":
    main()
