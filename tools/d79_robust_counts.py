"""D79 item 2: the paper's Diebold-Mariano counts with the autocorrelation-robust test as the main test at h = 1.

D79 (the author, 2026-12-18): at h = 1 the DM-HLN test uses the Newey-West long-run variance with the automatic
bandwidth (D76 item 3a, F58); day ahead keeps lag h - 1 = 23 (the D60 test). From stored outputs only (no prediction is
read, nothing is refitted or rescored):
  results/nb5/test/robust_dm/{A,B}/   tau.csv and dm.csv.gz at h = 1 with the Newey-West variance (D76)
  results/nb5/test/{A,B}/              tau.csv and dm.csv.gz of the D60 pass (lag h - 1; used for day ahead, and as the
                                       original counts at h = 1)
  results/nb5/test/review/c_reversals_buildings.csv   the D60 per-pair table (original counts, checked)
  results/nb5/test/review_d75/reversals.csv           the D75 reference rates (original counts, checked)
Writes results/nb5/test/d79/:
  reversals_buildings.csv  per fold x variable x horizon x condition pair: tau_b, pairs tested, significant reversals
                           and series with one, main test and original (lag 0 at h = 1) side by side
  reversals_reference.csv  the D75 comparisons (versions, whole fold and per year; years, version fixed), both
                           horizons, with and without the naives, main and original
  h2b_dm_by_class.csv      H2b per-series DM counts (MAE, E^rep, buildings, V1-V0 and V2-V0, whole fold) per D77
                           class and fold, main and original; h = 1 main rows from results/nb5/test/plausibility_nw/
                           (classes) and robust_dm/ (all), day-ahead rows from the stored D77 / D60 folders
  summary.json             the numbers quoted in the paper, main and original, and the checks

Run from the repository root (about 1 min):  python -E -P -X utf8 tools/d79_robust_counts.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
T5 = REPO / "results" / "nb5" / "test"
NW = T5 / "robust_dm"
OUT = T5 / "d79"
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = {"A": (2018, 2019), "B": (2020, 2022)}
J: dict = {"decision": "D79", "test": "DM-HLN; h = 1: Newey-West, automatic bandwidth, Bartlett; day ahead: lag h - 1"}
CHK: dict = {}

# ---------------------------------------------------------------- 1. per condition pair (tau.csv, fold period, buildings)
RV0 = pd.read_csv(T5 / "review" / "c_reversals_buildings.csv")
rows = []
for f in FOLDS:
    d60 = pd.read_csv(T5 / f / "tau.csv")
    nw = pd.read_csv(NW / f / "tau.csv")
    sel = lambda t: t[(t.level == "building") & (t.period == "fold")]
    d60, nw = sel(d60), sel(nw)
    key = ["variable", "horizon", "condition_a", "condition_b"]
    j = d60.merge(nw[key + ["tau_median", "significant_reversals", "series_with_a_reversal", "series"]], on=key,
                  how="left", suffixes=("", "_nw"))
    h1 = j.horizon == "h1"
    assert j.loc[h1, "significant_reversals_nw"].notna().all() and j.loc[~h1, "significant_reversals_nw"].isna().all()
    # tau_b does not depend on the DM variance: the h = 1 values must agree
    CHK[f"{f}_tau_h1_identical"] = bool((j.loc[h1, "tau_median"] - j.loc[h1, "tau_median_nw"]).abs().max() < 1e-12
                                         and (j.loc[h1, "series"] == j.loc[h1, "series_nw"]).all())
    j["pairs_tested"] = j.series * j.models.str.count(",").add(1).apply(lambda q: q * (q - 1) // 2)
    j["reversals_original"] = j.significant_reversals.astype(int)
    j["series_with_one_original"] = j.series_with_a_reversal.astype(int)
    j["reversals_main"] = j.significant_reversals_nw.where(h1, j.significant_reversals).astype(int)
    j["series_with_one_main"] = j.series_with_a_reversal_nw.where(h1, j.series_with_a_reversal).astype(int)
    j["dm_variance_main"] = ["Newey-West" if h else "lag h-1" for h in h1]
    j.insert(0, "fold", f)
    rows.append(j[["fold", "variable", "horizon", "condition_a", "condition_b", "models", "series", "pairs_tested",
                   "tau_median", "share_tau_1", "dm_variance_main", "reversals_main", "series_with_one_main",
                   "reversals_original", "series_with_one_original"]])
R = pd.concat(rows, ignore_index=True)
R.to_csv(OUT / "reversals_buildings.csv", index=False)

# the original columns reproduce the D60 review table exactly
k = ["fold", "variable", "horizon", "condition_a", "condition_b"]
c = R.merge(RV0, on=k, suffixes=("", "_rv"))
CHK["original_equals_c_reversals_buildings"] = bool(len(c) == len(RV0) == len(R)
                                                   and (c.reversals_original == c.significant_reversals).all()
                                                   and (c.pairs_tested == c.pairs_tested_rv).all())
pair = lambda a, b: (R.condition_a == a) & (R.condition_b == b)
J["pairs"] = {}
for (a, b), g in R.groupby(["condition_a", "condition_b"], sort=False):
    J["pairs"][f"{a} -> {b}"] = {f: dict(tests=int(x.pairs_tested.sum()),
                                         main=int(x.reversals_main.sum()), original=int(x.reversals_original.sum()),
                                         series_with_one_main=int(x.series_with_one_main.sum()),
                                         series_with_one_original=int(x.series_with_one_original.sum()),
                                         series_rows=int(x.series.sum()),
                                         h1_main=int(x[x.horizon == "h1"].reversals_main.sum()),
                                         h1_original=int(x[x.horizon == "h1"].reversals_original.sum()))
                                 for f, x in g.groupby("fold")}
p = J["pairs"]["V0/E_all -> V1/E_meas"]
CHK["original_primary_37_6830_110_6967"] = (p["A"]["original"], p["A"]["tests"], p["B"]["original"], p["B"]["tests"]) == (37, 6830, 110, 6967)
CHK["h1_primary_12_7_37_25"] = (p["A"]["h1_original"], p["A"]["h1_main"], p["B"]["h1_original"], p["B"]["h1_main"]) == (12, 7, 37, 25)
q = J["pairs"]["V0/E_rep -> V1/E_rep"]
CHK["original_rep_52_891_70_917"] = (q["A"]["original"], q["A"]["tests"], q["B"]["original"], q["B"]["tests"]) == (52, 891, 70, 917)

# ---------------------------------------------------------------- 2. D75 reference rates (dm.csv.gz; same rule as D75)
ref = []
for f, (y0, y1) in FOLDS.items():
    d60 = pd.read_csv(T5 / f / "dm.csv.gz", dtype={"period": str})
    nw = pd.read_csv(NW / f / "dm.csv.gz", dtype={"period": str})
    d60, nw = d60[d60.level == "building"], nw[nw.level == "building"]
    main = pd.concat([nw, d60[d60.horizon != "h1"]], ignore_index=True)
    key = ["variable", "horizon", "series", "model_a", "model_b"]

    def rev(dm, a_, b_):
        a = dm[(dm.period == a_[0]) & (dm.version == a_[1]) & (dm.set == a_[2])]
        b = dm[(dm.period == b_[0]) & (dm.version == b_[1]) & (dm.set == b_[2])]
        j = a.set_index(key)[["DM", "p_holm"]].join(b.set_index(key)[["DM", "p_holm"]], how="inner", lsuffix="_a", rsuffix="_b")
        j = j.dropna().reset_index()
        hit = (j.DM_a * j.DM_b < 0) & (j.p_holm_a < 0.05) & (j.p_holm_b < 0.05)
        nv = j.model_a.str.startswith("naive") | j.model_b.str.startswith("naive")
        return len(j), int(hit.sum()), int((~nv).sum()), int((hit & ~nv).sum())

    comps = [("versions, whole fold", ("fold", "V0", "E_all"), ("fold", "V1", "E_meas"))]
    ys = [str(y) for y in range(y0, y1 + 1)]
    comps += [(f"versions, {y}", (y, "V0", "E_all"), (y, "V1", "E_meas")) for y in ys]
    comps += [(f"years, {a} vs {b}", (a, "V1", "E_meas"), (b, "V1", "E_meas")) for i, a in enumerate(ys) for b in ys[i + 1:]]
    for what, a_, b_ in comps:
        n0, r0, m0, s0 = rev(d60, a_, b_)
        n1, r1, m1, s1 = rev(main, a_, b_)
        assert (n0, m0) == (n1, m1), (f, what)
        ref.append(dict(fold=f, comparison=what, pairs=n1, reversals_main=r1, reversals_original=r0,
                        pairs_without_naives=m1, reversals_without_naives_main=s1, reversals_without_naives_original=s0))
RF = pd.DataFrame(ref)
RF.to_csv(OUT / "reversals_reference.csv", index=False)
D75 = pd.read_csv(T5 / "review_d75" / "reversals.csv")
c = RF.merge(D75, on=["fold", "comparison"])
CHK["original_equals_d75_reversals"] = bool(len(c) == len(D75) == len(RF) and (c.reversals_original == c.reversals).all()
                                            and (c.reversals_without_naives_original == c.reversals_without_naives).all()
                                            and (c.pairs_x == c.pairs_y).all())
RF["kind"] = RF.comparison.str.split(",").str[0] + RF.comparison.str.contains("whole").map({True: " fold", False: " yearly"})
S = RF.groupby(["fold", "kind"])[["pairs", "reversals_main", "reversals_original", "pairs_without_naives",
                                  "reversals_without_naives_main", "reversals_without_naives_original"]].sum()
J["reference"] = {f"{f} {kd}": {c: int(v) for c, v in x.items()} for (f, kd), x in S.iterrows()}
for (f, kd), x in S.iterrows():
    for t in ("main", "original"):
        J["reference"][f"{f} {kd}"][f"pct_{t}"] = round(100 * x[f"reversals_{t}"] / x.pairs, 2)
        J["reference"][f"{f} {kd}"][f"pct_without_naives_{t}"] = round(100 * x[f"reversals_without_naives_{t}"] / x.pairs_without_naives, 2)
CHK["original_rates_d75"] = (J["reference"]["A years yearly"]["reversals_original"], J["reference"]["A years yearly"]["pairs"],
                             J["reference"]["B years yearly"]["reversals_original"], J["reference"]["B years yearly"]["pairs"],
                             J["reference"]["A versions yearly"]["reversals_original"], J["reference"]["A versions yearly"]["pairs"],
                             J["reference"]["B versions yearly"]["reversals_original"], J["reference"]["B versions yearly"]["pairs"]) \
    == (167, 6822, 670, 20563, 73, 13650, 175, 20673)
CHK["main_never_above_original_at_h1"] = bool((R[R.horizon == "h1"].reversals_main <= R[R.horizon == "h1"].reversals_original).all())
# ---------------------------------------------------------------- 3. H2b per-series DM counts per D77 class
PL, PLN = T5 / "plausibility", T5 / "plausibility_nw"


def dmrows(d):
    v = pd.read_csv(d / "version_tests.csv")
    return v[(v.period == "fold") & (v.set == "E_rep") & (v.metric == "MAE") & (v.level == "building")
             & v.contrast.isin(["V1-V0", "V2-V0"]) & (v.series > 0)]


def wrows(d):
    v = pd.read_csv(d / "version_tests.csv")
    return v[(v.period == "fold") & (v.set == "E_rep") & (v.metric == "PE") & (v.level == "building")
             & v.contrast.isin(["V1-V0", "V2-V0"]) & v.p.notna()]


H2 = pd.read_csv(PL / "scores" / "h2b_by_class.csv").set_index(["cls", "fold"])
hb = []
if all((PLN / c / f / "version_tests.csv").exists() for c in ("plausible", "implausible", "undetermined") for f in FOLDS):
    for c in ("all", "plausible", "implausible", "undetermined"):
        for f in FOLDS:
            old_d = T5 / f if c == "all" else PL / c / f
            nw_d = NW / f if c == "all" else PLN / c / f
            o, n = dmrows(old_d), dmrows(nw_d)
            o1, o24, n1 = o[o.horizon == "h1"], o[o.horizon != "h1"], n[n.horizon == "h1"]
            kk = ["model", "variable", "contrast", "series"]
            CHK[f"{c}_{f}_h1_rows_match"] = bool(len(o1) == len(n1) and
                                                 o1.sort_values(kk)[kk].reset_index(drop=True).equals(n1.sort_values(kk)[kk].reset_index(drop=True)))
            # the Wilcoxon results across series do not depend on the DM variance
            wo, wn = wrows(old_d), wrows(nw_d)
            wo = wo[wo.horizon == "h1"].set_index(["model", "variable", "contrast"]).p
            wn = wn[wn.horizon == "h1"].set_index(["model", "variable", "contrast"]).p
            CHK[f"{c}_{f}_wilcoxon_h1_identical"] = bool(len(wo) == len(wn) and (wo.sort_index() - wn.sort_index()).abs().max() < 1e-12) if len(wo) else len(wn) == 0
            row = dict(cls=c, fold=f, rows=len(o))
            for t, h1x in (("original", o1), ("main", n1)):
                row[f"tested_{t}"] = int(h1x.dm_series_tested.sum() + o24.dm_series_tested.sum())
                row[f"reference_better_{t}"] = int(h1x.dm_series_a_better.sum() + o24.dm_series_a_better.sum())
                row[f"published_better_{t}"] = int(h1x.dm_series_b_better.sum() + o24.dm_series_b_better.sum())
            h = H2.loc[(c, f)]
            CHK[f"{c}_{f}_original_equals_d77"] = (row["tested_original"], row["reference_better_original"], row["published_better_original"]) \
                == (int(h.dm_series_tested), int(h.dm_reference_better), int(h.dm_published_better))
            hb.append(row)
    HB = pd.DataFrame(hb)
    HB.to_csv(OUT / "h2b_dm_by_class.csv", index=False)
    J["h2b_dm_by_class"] = HB.to_dict(orient="records")
else:
    print("per-class Newey-West runs not complete: h2b_dm_by_class.csv not written")
    CHK["per_class_nw_runs_present"] = False
J["checks"] = CHK
(OUT / "summary.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
print(json.dumps(CHK, indent=1))
assert all(CHK.values()), CHK
for f in FOLDS:
    pm = J["pairs"]["V0/E_all -> V1/E_meas"][f]; pr = J["pairs"]["V0/E_rep -> V1/E_rep"][f]
    print(f, "primary", pm["original"], "->", pm["main"], "of", pm["tests"], "| rep", pr["original"], "->", pr["main"], "of", pr["tests"])
    for kd in ("versions fold", "versions yearly", "years yearly"):
        x = J["reference"][f"{f} {kd}"]
        print("  ", kd, x["reversals_original"], "->", x["reversals_main"], "of", x["pairs"], f"({x['pct_original']} -> {x['pct_main']} %);",
              "no naives", x["reversals_without_naives_original"], "->", x["reversals_without_naives_main"], "of", x["pairs_without_naives"],
              f"({x['pct_without_naives_original']} -> {x['pct_without_naives_main']} %)")
print("D79 counts written to", OUT.relative_to(REPO))
