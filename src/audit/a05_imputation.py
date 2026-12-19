"""Section 5 - exact imputation mask from raw vs cleaned, fingerprint heuristic evaluated
against it, temporal clustering; reconciliation with the paper's missing-point counts.

Cell categories for the metered building columns (E, PV, C, H of BN001-BN147):
  0 unchanged           raw value >= 0 (or > -0.01) and cleaned == raw (|diff| <= 1e-6)
  1 filled_from_empty   raw empty, cleaned value != -1
  2 filled_from_code    raw <= -0.01 (missing code), cleaned value != -1
  3 replaced_value      raw valid, cleaned != raw and != -1 (outlier replaced by imputation)
  4 deleted_to_minus1   raw valid, cleaned == -1 (real reading turned into the placeholder)
  5 placeholder_empty   raw empty, cleaned == -1
  6 placeholder_code    raw <= -0.01, cleaned == -1
Codes 1, 2, 3 = values in the cleaned files that are not the raw measurement ("filled-in").
Saved as results/audit/imputation_mask.npz: key '<var>' -> int8 array (147, 78888), rows BN001..BN147,
columns = hours 2014-01-01 00:00 .. 2022-12-31 23:00.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import (AUDIT, BN, CN_MEMBERS, ENTITIES, EVARS, GRID, IDX, MD, METERED, MONTH, NT, OUT,
                    YEAR, YEARS, load, load_weather, save_json, ts)

t0 = time.time()
md = MD("sec5")
J = {}
CATS = ["unchanged", "filled_from_empty", "filled_from_code", "replaced_value", "deleted_to_minus1",
        "placeholder_empty", "placeholder_code"]
FILLED = [1, 2, 3]
bidx = [IDX[b] for b in BN]
masks, summ = {}, []
md.h(2, "5. Imputation fingerprints")
md.p("A raw (uncleaned) version is released in the same figshare archive (`raw data/`), so the mask below is "
     "exact: every cleaned cell is compared with the raw cell at the same file, column and hour. Only the "
     "metered columns (Electricity, PV, Cooling, Heat) of the 147 building files are classified cell by cell. "
     "Aggregate files and the derived columns (Total Energy, Emission) are recomputed by the authors' code "
     "(Sections 6-7) and are traced through the building masks.")
md.p("Categories: " + "; ".join(f"`{i}` {c}" for i, c in enumerate(CATS)) + ". "
     "`filled_from_code` means the raw cell held a negative code (almost always -0.01, the source's missing "
     "marker) and the cleaned cell holds a number. Codes 1-3 together are the filled-in values.")

cat_tot = {}
for v in METERED:
    R = np.asarray(load("raw", v), dtype=float)[bidx]
    C = np.asarray(load("cleaned", v), dtype=float)[bidx]
    empty = np.isnan(R)
    code = R <= -0.01
    valid = ~empty & ~code
    ph = C == -1
    same = np.abs(C - R) <= 1e-6
    m = np.full(R.shape, -1, dtype=np.int8)
    m[valid & same] = 0
    m[empty & ~ph] = 1
    m[code & ~ph] = 2
    m[valid & ~same & ~ph] = 3
    m[valid & ph & ~same] = 4
    m[empty & ph] = 5
    m[code & ph] = 6
    assert (m >= 0).all(), (v, int((m < 0).sum()))
    masks[v] = m
    cat_tot[EVARS[v]] = {c: int((m == i).sum()) for i, c in enumerate(CATS)}
    # per-file x year summary
    for bi, b in enumerate(BN):
        r = dict(file=b, variable=EVARS[v])
        for i, c in enumerate(CATS):
            r[c] = int((m[bi] == i).sum())
        r["filled_total"] = int(np.isin(m[bi], FILLED).sum())
        r["active_cells"] = int((C[bi] != -1).sum())
        r["filled_share_of_active"] = r["filled_total"] / r["active_cells"] if r["active_cells"] else np.nan
        r["deleted_positive_cells"] = int(((m[bi] == 4) & (R[bi] > 0)).sum())
        r["deleted_energy_raw_units"] = float(np.where((m[bi] == 4) & (R[bi] > 0), R[bi], 0).sum())
        for y in YEARS:
            r[f"filled_{y}"] = int(np.isin(m[bi][YEAR == y], FILLED).sum())
        summ.append(r)
    # replaced values: how many exceed the authors' 5 x Q75 rule on the raw column?
    if v == "E":
        pass
    del R, C
summ = pd.DataFrame(summ)
np.savez_compressed(AUDIT / "imputation_mask.npz", **masks)

md.h(3, "5.1 Cell counts by category (147 building files)")
ct = pd.DataFrame(cat_tot).T
ct["filled_total (1+2+3)"] = ct[["filled_from_empty", "filled_from_code", "replaced_value"]].sum(1)
ct.index.name = "variable"
md.table(ct, index=True)
J["categories"] = ct.to_dict("index")

# deleted real readings
dl = summ[summ.deleted_to_minus1 > 0].copy()
dl_files = dl.groupby("variable").agg(files=("file", "nunique"), deleted_cells=("deleted_to_minus1", "sum"),
                                      deleted_positive=("deleted_positive_cells", "sum")).reset_index()
J["deleted"] = dl_files.to_dict("records")
whole = []
for v in METERED:
    m = masks[v]
    for bi, b in enumerate(BN):
        n4 = int((m[bi] == 4).sum())
        if n4 > 0:
            R = np.asarray(load("raw", v)[IDX[b]], dtype=float)
            q75 = np.nanpercentile(np.where(R <= -0.01, np.nan, R), 75)
            whole.append(dict(file=b, variable=EVARS[v], deleted_cells=n4,
                              deleted_positive=int(((m[bi] == 4) & (R > 0)).sum()),
                              raw_positive_cells=int((R > 0).sum()), raw_max=float(np.nanmax(R)),
                              raw_Q75_valid=float(q75), cleaned_column_all_minus1=bool((m[bi] >= 4).all())))
wh = pd.DataFrame(whole).sort_values("deleted_positive", ascending=False)
wh.to_csv(OUT / "sec5_deleted_readings.csv", index=False)
J["deleted_detail"] = dict(n_columns=len(wh), n_columns_whole=int(wh.cleaned_column_all_minus1.sum()),
                           n_columns_q75_zero=int((wh.raw_Q75_valid <= 0).sum()))
md.h(3, "5.2 Real readings turned into the -1 placeholder (category 4)")
md.p(f"{len(wh)} building columns contain raw readings (>= 0) that are -1 in the cleaned file; in "
     f"{J['deleted_detail']['n_columns_whole']} of them the whole cleaned column is -1, and in "
     f"{J['deleted_detail']['n_columns_q75_zero']} the raw column's upper quartile (valid values) is 0. "
     "With the authors' outlier rule (threshold = 5 x Q75), a Q75 of 0 makes every positive reading an "
     "'outlier'; the remaining zeros then trigger the all-zero-column rule (`np.isclose(col, 0).all()` -> -1). "
     "Columns ranked by deleted positive readings (full list `results/audit/out/sec5_deleted_readings.csv`):")
md.table(wh.head(15))
md.table(dl_files)

# ---------------- 5.3 per year and per building --------------------------------
md.h(3, "5.3 Filled-in cells by year (codes 1-3, 147 building files)")
yr = summ.groupby("variable")[[f"filled_{y}" for y in YEARS]].sum()
yr.columns = YEARS
yr.index.name = "variable"
md.table(yr, index=True)
J["by_year"] = yr.to_dict("index")
# month x year heat-map table for Electricity
mE = np.isin(masks["E"], FILLED)
ym = pd.DataFrame(mE.sum(0), index=GRID).groupby([GRID.year, GRID.month]).sum()[0].unstack()
ym.index.name = "year"
md.p("Electricity filled-in cells by year (rows) and month (columns), summed over buildings:")
md.table(ym, index=True)
J["E_year_month"] = ym.to_dict("index")
top = (summ.groupby("file")[["filled_total", "active_cells"]].sum()
       .assign(filled_share_pct=lambda d: 100 * d.filled_total / d.active_cells)
       .sort_values("filled_share_pct", ascending=False))
md.p("Ten buildings with the highest share of filled-in cells (E, PV, C, H pooled; share of non-placeholder cells):")
md.table(top.head(10), index=True)
J["top_buildings"] = top.head(10).reset_index().to_dict("records")
pv_ = summ.pivot(index="file", columns="variable", values="filled_share_of_active")
J["top_by_var"] = {c: pv_[c].sort_values(ascending=False).head(10).round(4).to_dict() for c in pv_}

# ---------------- 5.4 region-level share ----------------------------------------
md.h(3, "5.4 Share of region and community values that come from filled-in building cells")
rows = []
share_hourly = {}
for v in METERED:
    C = np.asarray(load("cleaned", v), dtype=float)[bidx]
    Cp = np.where(C == -1, 0, C)
    f = np.isin(masks[v], FILLED)
    num = np.abs(np.where(f, Cp, 0))
    den = np.abs(Cp)
    for scope, members in [("Region", BN)] + list(CN_MEMBERS.items()):
        ii = [BN.index(b) for b in members]
        n_t, d_t = num[ii].sum(0), den[ii].sum(0)
        sh = np.divide(n_t, d_t, out=np.zeros(NT), where=d_t > 0)
        if scope == "Region":
            share_hourly[EVARS[v]] = sh
        r = dict(scope=scope, variable=EVARS[v], energy_share_pct=100 * n_t.sum() / d_t.sum() if d_t.sum() else np.nan,
                 hours_any_filled=int((f[ii].any(0)).sum()), hours_share_gt_10pct=int((sh > 0.10).sum()),
                 hours_share_gt_50pct=int((sh > 0.50).sum()), max_hourly_share_pct=100 * sh.max())
        for y in YEARS:
            s = YEAR == y
            r[f"pct_{y}"] = 100 * n_t[s].sum() / d_t[s].sum() if d_t[s].sum() else np.nan
        rows.append(r)
rs = pd.DataFrame(rows)
J["region_share"] = rs.to_dict("records")
md.p("`energy_share_pct` = sum over hours and member buildings of |filled cell value| / sum of |cell value| "
     "(placeholders as 0). `hours_*` count hours (of 78,888) in which at least one member cell is filled, or in "
     "which filled cells make up more than 10 % / 50 % of the aggregate.")
md.table(rs[["scope", "variable", "energy_share_pct", "hours_any_filled", "hours_share_gt_10pct",
             "hours_share_gt_50pct", "max_hourly_share_pct"]])
md.p("Region-level filled share by year (%):")
md.table(rs[rs.scope == "Region"][["variable"] + [f"pct_{y}" for y in YEARS]])
sh = pd.DataFrame(share_hourly, index=GRID)
sh.index.name = "timestamp"
sh.round(5).to_csv(AUDIT / "region_filled_share_hourly.csv.gz", compression="gzip")
hi = sh[sh.Electricity > 0.5]
RE = np.asarray(load("raw", "E"), dtype=float)[bidx]
hi_tab = pd.DataFrame(dict(timestamp=[str(t)[:16] for t in hi.index],
                           E_filled_share=hi.Electricity.values,
                           buildings_raw_empty=np.isnan(RE[:, [GRID.get_loc(t) for t in hi.index]]).sum(0)))
del RE
J["hours_E_share_gt_50pct"] = hi_tab.to_dict("records")
md.p(f"Hours in which more than 50 % of region Electricity comes from filled cells ({len(hi_tab)}), with the "
     "number of the 147 buildings whose raw Electricity cell is empty at that hour:")
md.table(hi_tab)

# ---------------- 5.5 reconciliation with the paper's counts --------------------
md.h(3, "5.5 The paper's missing-point counts")
cand = []
for scope, ii in [("147 BN", bidx), ("152 files", list(range(152)))]:
    for v in ["E", "PV", "C", "H", "TE", "GHG"]:
        R = np.asarray(load("raw", v), dtype=float)[ii]
        empty = np.isnan(R)
        neg = R <= -0.01
        # leading block of NaN/neg and whole-missing columns (set to -1 by the authors, not imputed)
        miss = empty | neg
        lead = np.zeros_like(miss)
        for k in range(len(ii)):
            if miss[k].all():
                lead[k] = True
            elif miss[k, 0]:
                lead[k, :np.argmax(~miss[k])] = True
        cand.append(dict(scope=scope, variable=EVARS[v], raw_empty=int(empty.sum()),
                         raw_code_le_minus0p01=int(neg.sum()), raw_empty_or_code=int(miss.sum()),
                         empty_or_code_not_leading=int((miss & ~lead).sum()),
                         empty_not_leading=int((empty & ~lead).sum())))
cd = pd.DataFrame(cand)
PAPER = {"energy consumption": 795852, "PV": 12625, "GHG": 50364, "weather": 8356}
md.p("Paper: " + ", ".join(f"{k} {v:,}" for k, v in PAPER.items()) + " missing points. Candidate counts from "
     "the raw files (`not_leading` excludes the leading run and whole-column runs that the authors set to -1):")
md.table(cd)
flat = {f"{r.scope}|{r.variable}|{c}": int(getattr(r, c)) for r in cd.itertuples()
        for c in ["raw_empty", "raw_code_le_minus0p01", "raw_empty_or_code", "empty_or_code_not_leading", "empty_not_leading"]}
sums = {}
for scope in ["147 BN", "152 files"]:
    for c in ["raw_empty", "raw_empty_or_code", "empty_or_code_not_leading", "empty_not_leading"]:
        sums[f"{scope}|E+C+H|{c}"] = sum(flat[f"{scope}|{EVARS[v]}|{c}"] for v in ["E", "C", "H"])
        sums[f"{scope}|E+C+H+TE|{c}"] = sum(flat[f"{scope}|{EVARS[v]}|{c}"] for v in ["E", "C", "H", "TE"])
allc = {**flat, **sums}
matches = {k: [n for n, val in allc.items() if val == target] for k, target in PAPER.items()}
J["paper_counts"] = dict(paper=PAPER, matches=matches, candidates=cd.to_dict("records"), sums=sums)
mt_txt = "; ".join(f"{k}: {', '.join(v)}" for k, v in matches.items() if v) or "none"
md.p(f"Exact matches with the paper's numbers among these {len(allc)} candidates (the table plus the sums E+C+H and "
     f"E+C+H+TE per column and scope): {mt_txt}.")

# ---------------- 5.6 weather ---------------------------------------------------
wr, wc = load_weather("raw"), load_weather("cleaned")
wrows = []
for c in ["Temperature", "Dew Point", "Humidity", "Wind Speed", "Wind Gust", "Pressure", "Precip"]:
    r, k = wr[c].values, wc[c].values
    wrows.append(dict(column=c, raw_empty=int(np.isnan(r).sum()), filled=int((np.isnan(r) & ~np.isnan(k)).sum()),
                      changed_valid=int((~np.isnan(r) & (np.abs(r - k) > 1e-6)).sum())))
wt = pd.DataFrame(wrows)
gaps = np.isnan(wr.Temperature.values)
from common import runs_of
st_, ln_ = runs_of(gaps)
J["weather"] = dict(table=wt.to_dict("records"), total_filled=int(wt.filled.sum()), n_gaps=len(st_),
                    longest_gap_h=int(ln_.max()) if len(ln_) else 0,
                    longest_gap_start=ts(int(st_[np.argmax(ln_)])) if len(ln_) else "")
md.h(3, "5.6 Weather file")
md.table(wt)
md.p(f"Filled weather cells: {J['weather']['total_filled']:,} (paper: 8,356). The raw Temperature column has "
     f"{len(st_)} gaps (runs of empty hours); the longest is {J['weather']['longest_gap_h']} h starting "
     f"{J['weather']['longest_gap_start']}.")

# ---------------- 5.7 fingerprint heuristic vs exact mask -----------------------
md.h(3, "5.7 How well would the paper-method fingerprints find the filled cells?")
md.p("If no raw file existed, filled cells would have to be guessed. The guess below flags a cell when it equals "
     "(within 0.0005, the 3-decimal rounding) the mean of its neighbours at +/-1 h, +/-24 h, +/-168 h or "
     "+/-720 h. A cell inside a straight-line segment of 3 points is the same condition as the +/-1 h rule "
     "(x_t = (x_t-1 + x_t+1)/2), so it adds nothing and is not listed separately. The second rule drops "
     "trivial matches where the cell and both neighbours are identical (e.g. zeros at night). Scored against "
     "the exact mask (codes 1-3 = positive) over the building files, active (non -1) cells only:")
hrows = []
for v in METERED:
    C = np.asarray(load("cleaned", v), dtype=float)[bidx]
    act = C != -1
    truth = np.isin(masks[v], FILLED)
    flag = np.zeros_like(act)
    flag_nc = np.zeros_like(act)
    for L in (1, 24, 168, 720):
        nb = np.full_like(C, np.nan)
        nb[:, L:-L] = (C[:, :-2 * L] + C[:, 2 * L:]) / 2
        ok = np.zeros_like(act)
        ok[:, L:-L] = act[:, :-2 * L] & act[:, 2 * L:]
        hit = ok & (np.abs(C - nb) <= 0.0005 + 1e-9)
        const = np.zeros_like(act)
        const[:, L:-L] = (C[:, :-2 * L] == C[:, L:-L]) & (C[:, 2 * L:] == C[:, L:-L])
        flag |= hit
        flag_nc |= hit & ~const
        del nb, ok, hit, const
    for name, fl in (("neighbour-mean (+/-1, 24, 168, 720 h)", flag), ("same, excluding constant triples", flag_nc)):
        tp = int((fl & truth & act).sum())
        fp = int((fl & ~truth & act).sum())
        fn = int((~fl & truth & act).sum())
        hrows.append(dict(variable=EVARS[v], rule=name, flagged=tp + fp, true_filled=tp + fn, TP=tp,
                          precision=tp / (tp + fp) if tp + fp else np.nan, recall=tp / (tp + fn) if tp + fn else np.nan))
    del C
ht = pd.DataFrame(hrows)
J["heuristic"] = ht.to_dict("records")
md.table(ht)

# ---------------- per-file csv --------------------------------------------------
summ.to_csv(AUDIT / "imputation_mask_summary.csv", index=False)
md.save()
save_json("sec5", J)
(OUT / "runtime_a05.txt").write_text(f"{time.time() - t0:.1f}\n")
print(ct); print(dl_files); print(wh.head(20).to_string()); print(yr); print(top.head(10)); print(rs.to_string())
print(cd.to_string()); print(matches); print(wt); print(J["weather"]); print(ht)
