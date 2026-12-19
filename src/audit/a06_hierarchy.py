"""Section 6 - hierarchy consistency (community = sum of buildings, region = sum of communities)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import (BN, CN, CN_MEMBERS, EVARS, IDX, MD, NT, OUT, YEAR, YEARS, load, save_json, ts)

t0 = time.time()
md = MD("sec6")
J = {}
md.h(2, "6. Hierarchy consistency")
TOL = 0.0015      # rounding tolerance: building and aggregate files are rounded to 3 decimals


def stats(agg, parts_sum, label, var, rule):
    d = agg - parts_sum
    ad = np.abs(d)
    rel = np.divide(ad, np.abs(agg), out=np.full(NT, np.nan), where=np.abs(agg) > 1e-9)
    i = int(np.argmax(ad))
    return dict(check=label, variable=EVARS[var], placeholder_rule=rule, max_abs_diff=float(ad.max()),
                mean_abs_diff=float(ad.mean()), share_gt_1e6=float((ad > 1e-6).mean()),
                share_gt_tol=float((ad > TOL).mean()), max_rel_err=float(np.nanmax(rel)) if np.isfinite(rel).any() else np.nan,
                median_rel_err=float(np.nanmedian(rel)) if np.isfinite(rel).any() else np.nan,
                worst_hour=ts(i), worst_agg=float(agg[i]), worst_sum=float(parts_sum[i]))


rows = []
ph_rows = []
for v in EVARS:
    X = np.asarray(load("cleaned", v), dtype=float)
    X0 = np.where(X == -1, 0, X)
    for rule, Y in (("-1 treated as 0", X0), ("-1 included as -1", X)):
        cn_sum = {}
        for c, mem in CN_MEMBERS.items():
            s = Y[[IDX[b] for b in mem]].sum(0)
            cn_sum[c] = s
            agg = X[IDX[c]] if rule == "-1 included as -1" else X0[IDX[c]]
            rows.append(stats(agg, s, f"{c} - sum(members)", v, rule))
        Ycn = Y[[IDX[c] for c in CN]].sum(0)
        aggT = X[IDX["Total"]] if rule == "-1 included as -1" else X0[IDX["Total"]]
        rows.append(stats(aggT, Ycn, "Total - sum(CN01..CN04)", v, rule))
        rows.append(stats(aggT, Y[[IDX[b] for b in BN]].sum(0), "Total - sum(BN001..BN147)", v, rule))
    # aggregate = -1 cells: are all members -1 at those hours?
    for c, mem in list(CN_MEMBERS.items()) + [("Total", None)]:
        a = X[IDX[c]]
        memx = X[[IDX[b] for b in (mem if mem else BN)]]
        m1 = a == -1
        allm = (memx == -1).all(0)
        ph_rows.append(dict(file=c, variable=EVARS[v], agg_eq_minus1_hours=int(m1.sum()),
                            members_all_minus1_hours=int(allm.sum()),
                            agg_minus1_and_members_all_minus1=int((m1 & allm).sum())))
    del X, X0
ht = pd.DataFrame(rows)
ht.to_csv(OUT / "sec6_hierarchy_full.csv", index=False)
J["hierarchy"] = ht.to_dict("records")
pht = pd.DataFrame(ph_rows)
J["agg_minus1"] = pht.to_dict("records")

md.p(f"Cleaned files, every hour (78,888). Building and aggregate files store values rounded to 3 decimals, so "
     f"differences up to about 0.001 are rounding; `share_gt_tol` uses {TOL}. Two placeholder rules are tested: "
     "-1 replaced by 0 before summing (for both the parts and the aggregate), and -1 kept as -1.")
show = ht[["check", "variable", "placeholder_rule", "max_abs_diff", "mean_abs_diff", "share_gt_1e6", "share_gt_tol",
           "max_rel_err"]]
md.h(3, "6.1 Rule '-1 treated as 0'")
md.table(show[show.placeholder_rule == "-1 treated as 0"].drop(columns="placeholder_rule"))
md.h(3, "6.2 Rule '-1 included as -1'")
md.table(show[show.placeholder_rule == "-1 included as -1"].drop(columns="placeholder_rule"))
summ = ht.groupby("placeholder_rule").agg(max_of_max_abs_diff=("max_abs_diff", "max"),
                                          checks_with_share_gt_tol_0=("share_gt_tol", lambda s: int((s == 0).sum())),
                                          n_checks=("share_gt_tol", "size")).reset_index()
J["rule_summary"] = summ.to_dict("records")
md.p("Summary by rule:")
md.table(summ)
md.p("Aggregate cells equal to -1, and whether all member buildings are -1 at those hours:")
md.table(pht[pht.agg_eq_minus1_hours > 0])

# ---------------- mapping by regression -----------------------------------------
md.h(3, "6.3 Building-to-community assignment recovered from the data")
mrows = []
assign = {}
for v in ("E", "C"):
    X = np.asarray(load("cleaned", v), dtype=float)
    X0 = np.where(X == -1, 0, X)
    B = X0[[IDX[b] for b in BN]].T          # (NT, 147)
    used = B.std(0) > 0
    for c in CN:
        y = X0[IDX[c]]
        coef = np.zeros(len(BN))
        sol, *_ = np.linalg.lstsq(B[:, used], y, rcond=None)
        coef[used] = sol
        mem = np.array([b in CN_MEMBERS[c] for b in BN])
        r = y - B @ coef
        mrows.append(dict(variable=EVARS[v], community=c, n_members_claimed=int(mem.sum()),
                          n_members_with_data=int((mem & used).sum()),
                          member_coef_min=float(coef[mem & used].min()) if (mem & used).any() else np.nan,
                          member_coef_max=float(coef[mem & used].max()) if (mem & used).any() else np.nan,
                          nonmember_abs_coef_max=float(np.abs(coef[~mem & used]).max()),
                          n_coef_gt_0p5=int((coef > 0.5).sum()), resid_max_abs=float(np.abs(r).max())))
        for b, cf in zip(BN, coef):
            if cf > 0.5:
                assign.setdefault(v, {})[b] = c
    del X, X0, B
mt = pd.DataFrame(mrows)
J["mapping"] = mt.to_dict("records")
agree = {v: sum(1 for b, c in assign.get(v, {}).items() if CN_MEMBERS[c].count(b)) for v in assign}
J["mapping_agree"] = {v: dict(assigned=len(assign[v]), agree_with_paper=agree[v]) for v in assign}
md.p("Least-squares fit of each community series on all 147 building series (placeholders as 0, constant "
     "series dropped). If the paper's mapping holds, member coefficients are 1 and non-member coefficients 0:")
md.table(mt)
md.p(f"Buildings assigned (coefficient > 0.5) and agreeing with the paper's mapping: "
     + "; ".join(f"{EVARS[v]} {d['agree_with_paper']} of {d['assigned']}" for v, d in J["mapping_agree"].items()) + ".")

# ---------------- raw hierarchy -------------------------------------------------
md.h(3, "6.4 The raw files: measured community totals vs sum of buildings")
BIG = 1e7   # raw cells above this are treated as corrupt for this comparison (counted separately)
rr = []
for v in ("E", "C", "H", "PV"):
    R = np.asarray(load("raw", v), dtype=float)
    Rv = np.where((R <= -0.01) | np.isnan(R) | (R > BIG), np.nan, R)
    for c, mem in list(CN_MEMBERS.items()) + [("Total", BN), ("Total vs CN01-04", CN)]:
        agg = Rv[IDX["Total" if c.startswith("Total") else c]]
        parts = Rv[[IDX[b] for b in mem]]
        s = np.nansum(parts, 0)
        ok = ~np.isnan(agg) & (agg > 0)
        ratio = s[ok] / agg[ok]
        r = dict(variable=EVARS[v], aggregate=c, n_members=len(mem),
                 raw_agg_cells_gt_1e7=int((R[IDX["Total" if c.startswith("Total") else c]] > BIG).sum()),
                 hours_compared=int(ok.sum()),
                 pooled_sum_over_agg_pct=100 * s[ok].sum() / agg[ok].sum() if ok.any() else np.nan,
                 median_hourly_ratio_pct=100 * float(np.median(ratio)) if ok.any() else np.nan,
                 share_hours_within_1pct=float((np.abs(ratio - 1) <= 0.01).mean()) if ok.any() else np.nan)
        for y in YEARS:
            k = ok & (YEAR == y)
            r[f"pct_{y}"] = 100 * s[k].sum() / agg[k].sum() if agg[k].sum() else np.nan
        rr.append(r)
    del R, Rv
rt = pd.DataFrame(rr)
J["raw_hierarchy"] = rt.to_dict("records")
md.p("In the raw files, CN01-CN04 and Total are the totals the source publishes for each campus and for the "
     "university (`collect energy data.py` downloads building 'Total' of each campus). Below, raw member cells "
     "that are empty, negative codes or above 1e7 count as 0, and raw aggregate cells that are empty, <= 0 or "
     "above 1e7 are skipped. `pooled_sum_over_agg_pct` = sum of members / measured aggregate, over compared "
     "hours; `pct_<year>` = same, by year:")
md.table(rt)

# cleaned aggregate vs raw aggregate
cr = []
for v in ("E", "C", "H", "PV"):
    Cc = np.asarray(load("cleaned", v), dtype=float)
    R = np.asarray(load("raw", v), dtype=float)
    for c in ["Total"] + CN:
        a, b = Cc[IDX[c]], R[IDX[c]]
        ok = ~np.isnan(b) & (b > 0) & (b <= BIG) & (a != -1)
        cr.append(dict(variable=EVARS[v], file=c, hours=int(ok.sum()), raw_cells_gt_1e7=int((b > BIG).sum()),
                       raw_max=float(np.nanmax(b)) if (~np.isnan(b)).any() else np.nan,
                       pooled_cleaned_over_raw_pct=100 * a[ok].sum() / b[ok].sum() if ok.any() else np.nan,
                       median_hourly_ratio_pct=100 * float(np.median(a[ok] / b[ok])) if ok.any() else np.nan,
                       share_hours_equal=float((np.abs(a[ok] - b[ok]) <= 0.0015).mean()) if ok.any() else np.nan))
    del Cc, R
crt = pd.DataFrame(cr)
J["cleaned_vs_raw_agg"] = crt.to_dict("records")
md.p("Cleaned aggregate files vs raw aggregate files at the same hours (raw value in (0, 1e7], cleaned value not "
     "-1). The cleaned aggregates are sums of the 147 cleaned building files, not the source's measured totals:")
md.table(crt)
md.save()
save_json("sec6", J)
(OUT / "runtime_a06.txt").write_text(f"{time.time() - t0:.1f}\n")
print(show.to_string()); print(summ); print(pht[pht.agg_eq_minus1_hours > 0]); print(mt); print(J["mapping_agree"])
print(rt.to_string()); print(crt.to_string())
