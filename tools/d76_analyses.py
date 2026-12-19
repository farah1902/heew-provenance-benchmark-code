"""D76 items 3a and 3b: summaries of the re-scoring runs, from stored outputs only (no prediction is read here).

Inputs (written by tools/nb5_analysis.py, D76):
  results/nb5/test/robust_dm/{A,B}/   --dm-lag nw --parts tau,dm,versions --horizons h1 --dm-boot-check 0.02
  results/nb5/test/R_by_code/{A,B}/   --ratio-groups fill-method-by-code --parts ratio --levels building
and the D60 pass outputs in results/nb5/test/{A,B}/ for comparison. Writes results/nb5/test/d76/:
  reversals_h1.csv     significant reversals at h = 1 per condition pair and fold: D60 (lag 0) and Newey-West
  reversals_years.csv  the D75 reference rates (versions within a year, between years) at h = 1, both variances
  dm_rates_h1.csv      share of one-hour per-series DM tests with Holm p < 0.05, both variances
  version_dm_h1.csv    the per-series DM counts of the version tests (H2a P_0.99, H2b E_rep; MAE), both variances
  boot_check.csv       moving-block bootstrap against the two DM variances on the sampled tests
  R_by_code.csv        R by fill method and provenance code (gap fills, replaced readings), per fold and version;
                       checks: gap + replaced cells = the D60 filled cells; Wilcoxon W and p unchanged; D75 rates
  summary.json         the numbers quoted in docs/results_summary.md ("D76 analyses")

Run from the repository root (seconds):  python -E -P -X utf8 tools/d76_analyses.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
T5 = REPO / "results" / "nb5" / "test"
NW, RC = T5 / "robust_dm", T5 / "R_by_code"
OUT = T5 / "d76"
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = {"A": (2018, 2019), "B": (2020, 2022)}
J: dict = {}


def r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# 3a.1 reversals per condition pair (tau.csv: computed in the run, Holm across the pairs of a series)
rows = []
for f in FOLDS:
    for tag, d in (("lag0", T5 / f), ("nw", NW / f)):
        t = pd.read_csv(d / "tau.csv")
        t = t[(t.level == "building") & (t.horizon == "h1") & (t.period == "fold")].copy()
        t["pairs_tested"] = t.series * t.models.str.count(",").add(1).apply(lambda q: q * (q - 1) // 2)
        rows.append(t.assign(fold=f, variance=tag)[["fold", "variance", "variable", "condition_a", "condition_b",
                                                    "series", "pairs_tested", "significant_reversals"]])
rv = pd.concat(rows)
key = ["fold", "variable", "condition_a", "condition_b"]
w = rv.pivot_table(index=key, columns="variance", values=["significant_reversals", "pairs_tested"]).reset_index()
w.columns = ["_".join(c).strip("_") for c in w.columns]
assert (w.pairs_tested_lag0 == w.pairs_tested_nw).all(), "the same tests in both runs"
w.to_csv(OUT / "reversals_h1.csv", index=False)
g = w.groupby(["fold", "condition_a", "condition_b"])[["pairs_tested_lag0", "significant_reversals_lag0",
                                                      "significant_reversals_nw"]].sum().reset_index()
J["reversals_h1"] = {f"{a.fold} {a.condition_a} -> {a.condition_b}": [int(a.significant_reversals_lag0),
                                                                       int(a.significant_reversals_nw),
                                                                       int(a.pairs_tested_lag0)] for a in g.itertuples()}
J["reversals_h1_all_pairs"] = {f: [int(x.significant_reversals_lag0.sum()), int(x.significant_reversals_nw.sum()),
                                   int(x.pairs_tested_lag0.sum())] for f, x in g.groupby("fold")}

# 3a.2 the D75 reference rates at h = 1 (dm.csv; same join as tools/d75_review_evidence.py)
rows, rates = [], []
for f, (y0, y1) in FOLDS.items():
    for tag, d in (("lag0", T5 / f), ("nw", NW / f)):
        dm = pd.read_csv(d / "dm.csv.gz", dtype={"period": str})
        dm = dm[(dm.level == "building") & (dm.horizon == "h1")]
        k_ = ["variable", "series", "model_a", "model_b"]
        sig = dm.p_holm < 0.05
        rates.append(dict(fold=f, variance=tag, tests=int(dm.p_holm.notna().sum()), significant=int(sig.sum()),
                          share=float(sig.sum() / dm.p_holm.notna().sum())))

        def rev(a, b, what):
            j = a.set_index(k_)[["DM", "p_holm"]].join(b.set_index(k_)[["DM", "p_holm"]], how="inner",
                                                       lsuffix="_a", rsuffix="_b").dropna().reset_index()
            hit = (j.DM_a * j.DM_b < 0) & (j.p_holm_a < 0.05) & (j.p_holm_b < 0.05)
            rows.append(dict(fold=f, variance=tag, comparison=what, pairs=len(j), reversals=int(hit.sum())))

        def cond(per, V, S):
            return dm[(dm.period == per) & (dm.version == V) & (dm.set == S)]

        rev(cond("fold", "V0", "E_all"), cond("fold", "V1", "E_meas"), "versions, whole fold")
        ys = [str(y) for y in range(y0, y1 + 1)]
        for y in ys:
            rev(cond(y, "V0", "E_all"), cond(y, "V1", "E_meas"), "versions, within a year")
        for i, a in enumerate(ys):
            for b in ys[i + 1:]:
                rev(cond(a, "V1", "E_meas"), cond(b, "V1", "E_meas"), "years, version fixed")
ry = pd.DataFrame(rows).groupby(["fold", "variance", "comparison"])[["pairs", "reversals"]].sum().reset_index()
ry["pct"] = 100 * ry.reversals / ry.pairs
ry.to_csv(OUT / "reversals_years.csv", index=False)
J["reversals_years_h1"] = {f"{a.fold} {a.variance} {a.comparison}": [int(a.reversals), int(a.pairs), r(a.pct, 2)]
                           for a in ry.itertuples()}
# reference check: both horizons of the stored D60 file reproduce the D75 rates (review_d75/reversals.csv)
d75 = pd.read_csv(T5 / "review_d75" / "reversals.csv")
for f, (y0, y1) in FOLDS.items():
    dm = pd.read_csv(T5 / f / "dm.csv.gz", dtype={"period": str})
    dm = dm[dm.level == "building"]
    k2 = ["variable", "horizon", "series", "model_a", "model_b"]
    for y in [str(v) for v in range(y0, y1 + 1)]:
        a, b = (dm[(dm.period == y) & (dm.version == V) & (dm.set == S)] for V, S in (("V0", "E_all"), ("V1", "E_meas")))
        j = a.set_index(k2)[["DM", "p_holm"]].join(b.set_index(k2)[["DM", "p_holm"]], how="inner", lsuffix="_a",
                                                     rsuffix="_b").dropna()
        hit = int(((j.DM_a * j.DM_b < 0) & (j.p_holm_a < 0.05) & (j.p_holm_b < 0.05)).sum())
        ref = d75[(d75.fold == f) & (d75.comparison == f"versions, {y}")].iloc[0]
        assert (hit, len(j)) == (ref.reversals, ref.pairs), (f, y, hit, len(j), ref.reversals, ref.pairs)
J["d75_reference_reproduced"] = True
rt = pd.DataFrame(rates)
rt.to_csv(OUT / "dm_rates_h1.csv", index=False)
J["dm_significant_share_h1"] = {f"{a.fold} {a.variance}": r(a.share, 4) for a in rt.itertuples()}

# 3a.3 version tests at h = 1: Wilcoxon (across series) must be identical; per-series DM counts change
rows = []
for f in FOLDS:
    a = pd.read_csv(T5 / f / "version_tests.csv")
    b = pd.read_csv(NW / f / "version_tests.csv")
    k_ = ["model", "variable", "level", "horizon", "period", "set", "metric", "contrast"]
    a = a[(a.horizon == "h1")]
    m = a.merge(b, on=k_, suffixes=("_lag0", "_nw"))
    assert len(m) == len(a) == len(b), "the same version tests in both runs"
    # the Wilcoxon statistic and raw p do not use the DM variance: they must be identical. Their Holm values are not
    # compared: the family (period | set | metric) spans both horizons in the D60 run and h = 1 only in this one, so
    # the run's Holm is smaller by construction; the H2 counts are those of the D60 run (stored Holm, unchanged)
    same_w = all(np.allclose(m[f"{c}_lag0"].fillna(-1), m[f"{c}_nw"].fillna(-1)) for c in ("W", "p", "median_diff"))
    assert same_w, "Wilcoxon results changed"
    J[f"wilcoxon_unchanged_{f}"] = bool(same_w)
    x = m[(m.metric == "MAE") & (m.level == "building") & m.set.isin(["P99", "E_rep"]) & (m.period == "fold")
          & m.contrast.isin(["V1-V0", "V2-V0"])]
    for s, y in x.groupby("set"):
        rows.append(dict(fold=f, set=s, rows=len(y),
                         **{f"{c}_{v}": int(y[f"{c}_{v}"].sum()) for c in ("dm_series_a_better", "dm_series_b_better",
                                                                          "dm_series_tested") for v in ("lag0", "nw")}))
vd = pd.DataFrame(rows)
vd.to_csv(OUT / "version_dm_h1.csv", index=False)
J["version_dm_h1"] = vd.to_dict("records")

# 3a.4 bootstrap check
bc = pd.concat([pd.read_csv(NW / f / "dm_boot_check.csv").assign(fold=f) for f in FOLDS])
bc = bc.dropna(subset=["p_lag0", "p_nw", "p_boot_24h"])
s = dict(tests=len(bc), nw_lag_median=r(bc.nw_lag.median(), 1),
         sig_lag0=r((bc.p_lag0 < 0.05).mean(), 4), sig_nw=r((bc.p_nw < 0.05).mean(), 4),
         sig_boot=r((bc.p_boot_24h < 0.05).mean(), 4),
         agree_boot_lag0=r(((bc.p_boot_24h < 0.05) == (bc.p_lag0 < 0.05)).mean(), 4),
         agree_boot_nw=r(((bc.p_boot_24h < 0.05) == (bc.p_nw < 0.05)).mean(), 4),
         lag0_sig_boot_not=int(((bc.p_lag0 < 0.05) & (bc.p_boot_24h >= 0.05)).sum()),
         nw_sig_boot_not=int(((bc.p_nw < 0.05) & (bc.p_boot_24h >= 0.05)).sum()),
         boot_sig_nw_not=int(((bc.p_boot_24h < 0.05) & (bc.p_nw >= 0.05)).sum()),
         variance_ratio_median=r(np.median((bc.DM_lag0 / bc.DM_nw) ** 2), 3))
pd.DataFrame([s]).to_csv(OUT / "boot_check.csv", index=False)
J["boot_check"] = s

# 3b. R by fill method and provenance code, models trained on the published files (V0) and on HEEW-R (V2)
mr = pd.concat([pd.read_csv(RC / f / "matched_ratio.csv").assign(fold=f) for f in FOLDS])
mr[["method", "code"]] = mr.group.str.split("|", expand=True)
# check: gap fills + replaced readings = the D60 run's filled cells (codes 1-3), in every row of every period
st = pd.concat([pd.read_csv(T5 / f / "matched_ratio.csv").assign(fold=f) for f in FOLDS])
kk = ["fold", "model", "variable", "horizon", "version", "period"]
both = mr.groupby(kk + ["method"]).filled_cells.sum().rename("split").reset_index().merge(
    st.rename(columns={"group": "method"})[kk + ["method", "filled_cells"]], on=kk + ["method"], how="outer")
assert both.notna().all().all() and (both.split == both.filled_cells).all(), "split cells != D60 filled cells"
J["split_cells_add_up"] = True
mr = mr[(mr.period == "fold") & mr.version.isin(["V0", "V2"])]
# filled cells per fold, version, method and code at h = 1: per variable the largest count over models, summed
cells_h1 = (mr[mr.horizon == "h1"].groupby(["fold", "version", "method", "code", "variable"]).filled_cells.max()
            .groupby(["fold", "version", "method", "code"]).sum().rename("filled_cells_h1"))
sc = mr[mr.status == "scored"].copy()
sc["above"], sc["below"] = sc.R_pooled_ci_lo > 1, sc.R_pooled_ci_hi < 1
tab = sc.groupby(["fold", "version", "method", "code"]).agg(
    R_median=("R_pooled", "median"), R_min=("R_pooled", "min"), R_max=("R_pooled", "max"), rows=("R_pooled", "size"),
    ci_above_1=("above", "sum"), ci_below_1=("below", "sum")).reset_index()
nos = mr[mr.status != "scored"].groupby(["fold", "version", "method", "code"]).size().rename("rows_without_cells")
tab = tab.merge(nos.reset_index(), on=["fold", "version", "method", "code"], how="left").fillna({"rows_without_cells": 0})
tab = tab.merge(cells_h1.reset_index(), on=["fold", "version", "method", "code"], how="left")
byvar = sc.groupby(["fold", "version", "method", "code", "variable"]).R_pooled.median().rename("R_median").reset_index()
tab.to_csv(OUT / "R_by_code.csv", index=False)
byvar.to_csv(OUT / "R_by_code_by_variable.csv", index=False)
J["R_by_code"] = {f"{a.fold} {a.version} {a.method} {a.code}": [r(a.R_median, 2), int(a.rows), int(a.ci_above_1),
                                                                int(a.ci_below_1)] for a in tab.itertuples()}
(OUT / "summary.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
print(json.dumps(J, indent=1))
