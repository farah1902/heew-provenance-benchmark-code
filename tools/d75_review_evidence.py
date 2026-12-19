"""D75 step 4: evidence for the triage of the independent review, from stored tables and masks only.

No prediction is read and no score is computed: every number comes from the tables of the D60 scoring pass
(results/nb5/test/), from the provenance masks, or from counting cells. Writes results/nb5/test/review_d75/:
  pe_by_variable.csv       median PE on the replaced readings per variable, fold and version; V0/V1 ratio; buildings
  input_share.csv          LightGBM and ridge input share per variable and fold (MASE variables and PV)
  R_by_version.csv         matched ratio R per training version and fill group (medians over rows)
  R_published_models.csv   matched ratio R of models trained on and fed the published files, per fill group
  top1.csv                 share of buildings whose best model is the same; best model by median MASE
  reversals.csv            significant reversals with and without the naives; between test years as a reference rate
  look_ahead.csv           measured test cells whose published lag inputs hold a fill that used later values
  all_minus_measured.csv   what the All set holds besides measured cells, test years
  replaced_concentration.csv  buildings holding the scored replaced readings, share of the top three, run lengths
  evidence.json            the numbers quoted in the triage and in the paper

Run from the repository root (about 1 min):  python -E -P -X utf8 tools/d75_review_evidence.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import METERED, YEAR  # noqa: E402

T5 = REPO / "results" / "nb5" / "test"
NB1 = REPO / "results" / "nb1_provenance"
OUT = T5 / "review_d75"
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = {"A": (2018, 2019), "B": (2020, 2022)}
V3 = ["V0", "V1", "V2"]
ev: dict = {}


def r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# 1. peak error on the replaced readings
pk = pd.concat([pd.read_csv(T5 / f / "peaks.csv").assign(fold=f) for f in FOLDS])
pk = pk[(pk.period == "fold") & (pk.set == "E_rep") & (pk.level == "building") & pk.version.isin(V3)]
t = pk.pivot_table(index=["fold", "variable"], columns="version", values="PE_median", aggfunc="median")
t["ratio_V0_V1"] = t.V0 / t.V1
t["buildings"] = pk.groupby(["fold", "variable"]).series.max()
pool = pk.pivot_table(index="fold", columns="version", values="PE_median", aggfunc="median")
nopv = pk[pk.variable != "PV"].pivot_table(index="fold", columns="version", values="PE_median", aggfunc="median")
t.reset_index().to_csv(OUT / "pe_by_variable.csv", index=False)
ev["PE_replaced"] = {"pooled": pool.round(2).T.to_dict(), "without_PV": nopv.round(2).T.to_dict(),
                     "ratio_pooled": (pool.V0 / pool.V1).round(2).to_dict(),
                     "ratio_without_PV": (nopv.V0 / nopv.V1).round(2).to_dict(),
                     "ratio_min": r(t.ratio_V0_V1.min(), 2), "ratio_max": r(t.ratio_V0_V1.max(), 2)}

# 2. input share of the version effect on the replaced readings
d = pd.read_csv(T5 / "review" / "d_decomposition.csv")
d = d[(d.set == "E_rep") & (d.level == "building") & d.model.isin(["lgbm", "ridge"]) & d.subset.isin(["all", "daytime"])]
d = d[(d.variable != "PV") | (d.metric == "nMAE")]
g = d.groupby(["model", "fold", "variable"]).input_share.agg(["min", "median", "max", "size"]).reset_index()
g.to_csv(OUT / "input_share.csv", index=False)
ev["input_share"] = {f"{m}_{f}": dict(rows=int(len(x)), median=r(x.input_share.median()), min=r(x.input_share.min()),
                                      max=r(x.input_share.max())) for (m, f), x in d.groupby(["model", "fold"])}

# 3. matched ratio of models trained on and fed the published files
mr = pd.concat([pd.read_csv(T5 / f / "matched_ratio.csv").assign(fold=f) for f in FOLDS])
mr = mr[(mr.period == "fold") & (mr.status == "scored")]
mr["above"], mr["below"] = mr.R_pooled_ci_lo > 1, mr.R_pooled_ci_hi < 1
rv = mr.groupby(["fold", "version", "group"]).agg(R_median=("R_pooled", "median"), rows=("R_pooled", "size"),
                                                  ci_above_1=("above", "sum"), ci_below_1=("below", "sum")).reset_index()
rv.to_csv(OUT / "R_by_version.csv", index=False)
v0 = mr[mr.version == "V0"]
v0.groupby(["fold", "variable", "group"]).R_pooled.median().reset_index().to_csv(OUT / "R_published_models.csv", index=False)
ev["R_V0"] = {f"{a.fold}_{a.group}": [r(a.R_median, 2), int(a.ci_above_1), int(a.ci_below_1), int(a.rows)]
              for a in rv[rv.version == "V0"].itertuples()}
ec = v0[v0.variable.isin(["E", "C"]) & v0.group.isin(["interp_1h", "interp_24_168_720"])]
ecm = ec.groupby(["fold", "variable", "group"]).R_pooled.median()
ev["R_V0_E_C_interpolated"] = [r(ecm.min(), 2), r(ecm.max(), 2)]

# 4. best model: share of buildings with the same best model, and by median MASE
ta = pd.concat([pd.read_csv(T5 / f / "tau.csv").assign(fold=f) for f in FOLDS])
ta = ta[(ta.period == "fold") & (ta.level == "building") & (ta.condition_a == "V0/E_all") & (ta.condition_b == "V1/E_meas")]
top = ta[["fold", "variable", "horizon", "series", "tau_median", "share_tau_1", "top1_agreement"]].copy()
sc = pd.concat([pd.read_csv(T5 / f / "scores.csv").assign(fold=f) for f in FOLDS])
sc = sc[(sc.period == "fold") & (sc.level == "building") & (sc.scope == "V0V1V2")]
sc = sc[((sc.variable == "PV") & (sc.metric == "nMAE")) | ((sc.variable != "PV") & (sc.subset == "all"))]
for (V, S), tag in {("V0", "E_all"): "pub", ("V1", "E_meas"): "ref"}.items():
    x = sc[(sc.version == V) & (sc.set == S)].sort_values("median")
    b = x.groupby(["fold", "variable", "horizon"])
    top = top.merge(b.model.first().rename(f"best_{tag}").reset_index(), on=["fold", "variable", "horizon"])
    gap = (b["median"].nth(1).reset_index(drop=True) - b["median"].nth(0).reset_index(drop=True))
    m = x.groupby(["fold", "variable", "horizon"])["median"].apply(lambda s: s.iloc[1] - s.iloc[0]).rename(f"margin_{tag}")
    top = top.merge(m.reset_index(), on=["fold", "variable", "horizon"])
top["best_changes"] = top.best_pub != top.best_ref
top.to_csv(OUT / "top1.csv", index=False)
ev["top1"] = dict(agreement_min=r(top.top1_agreement.min()), agreement_max=r(top.top1_agreement.max()),
                  settings=len(top), best_by_median_changes=int(top.best_changes.sum()),
                  changed=[f"{a.fold} {a.variable} {a.horizon}: {a.best_pub} -> {a.best_ref} "
                           f"({a.margin_pub:.3f}, {a.margin_ref:.3f})" for a in top[top.best_changes].itertuples()])

# 5. significant reversals, with and without the naives, and between test years (same version and set)
rows = []
for f, (y0, y1) in FOLDS.items():
    dm = pd.read_csv(T5 / f / "dm.csv.gz", dtype={"period": str})
    dm = dm[dm.level == "building"]
    key = ["variable", "horizon", "series", "model_a", "model_b"]

    def rev(a, b, what):
        j = a.set_index(key)[["DM", "p_holm"]].join(b.set_index(key)[["DM", "p_holm"]], how="inner", lsuffix="_a", rsuffix="_b")
        j = j.dropna().reset_index()
        hit = (j.DM_a * j.DM_b < 0) & (j.p_holm_a < 0.05) & (j.p_holm_b < 0.05)
        nv = j.model_a.str.startswith("naive") | j.model_b.str.startswith("naive")
        rows.append(dict(fold=f, comparison=what, pairs=len(j), reversals=int(hit.sum()),
                         pairs_without_naives=int((~nv).sum()), reversals_without_naives=int((hit & ~nv).sum())))

    def cond(per, V, S):
        return dm[(dm.period == per) & (dm.version == V) & (dm.set == S)]

    rev(cond("fold", "V0", "E_all"), cond("fold", "V1", "E_meas"), "versions, whole fold")
    ys = [str(y) for y in range(y0, y1 + 1)]
    for y in ys:
        rev(cond(y, "V0", "E_all"), cond(y, "V1", "E_meas"), f"versions, {y}")
    for i, a in enumerate(ys):
        for b in ys[i + 1:]:
            rev(cond(a, "V1", "E_meas"), cond(b, "V1", "E_meas"), f"years, {a} vs {b}")
rv2 = pd.DataFrame(rows)
rv2.to_csv(OUT / "reversals.csv", index=False)
rv2["kind"] = rv2.comparison.str.split(",").str[0] + np.where(rv2.comparison.str.contains("whole"), " fold", " yearly")
s = rv2.groupby(["fold", "kind"])[["pairs", "reversals", "pairs_without_naives", "reversals_without_naives"]].sum()
s["pct"] = 100 * s.reversals / s.pairs
s["pct_without_naives"] = 100 * s.reversals_without_naives / s.pairs_without_naives
ev["reversals"] = {" ".join(k): {c: r(v, 2) for c, v in x.items()} for k, x in s.iterrows()}

# 6. look-ahead: lag inputs of the published files that hold a fill made with values later than the issue hour
codes, labels = np.load(NB1 / "provenance_codes.npz"), np.load(NB1 / "fill_labels.npz")
flags = {k: np.load(REPO / "data" / "versions" / "flags" / f"{k}.npz") for k in METERED}
LAGS = {"h1": [1, 2, 3, 4, 24, 48, 168, 336]}
OFF = {1: 1, 2: 24, 3: 168, 4: 720}
rows = []
for k in METERED:
    lab, M, m = labels[k], flags[k]["M"], codes[k]
    n, nt = lab.shape
    later, exact, draw = (np.zeros((n, nt), bool) for _ in range(3))
    for lag in LAGS["h1"]:
        L = np.zeros((n, nt), np.int8)
        L[:, lag:] = np.where(np.isin(m[:, :-lag], (1, 2, 3)), lab[:, :-lag], 0)
        for c, off in OFF.items():
            later |= (L == c) & (off >= lag)
            exact |= (L == c) & (off == lag)
        draw |= L == 5
    for f, (y0, y1) in FOLDS.items():
        y = (YEAR >= y0) & (YEAR <= y1)
        for S, mask in {"measured": M, "replaced": m == 3}.items():
            c = mask & y
            rows.append(dict(variable=k, fold=f, set=S, cells=int(c.sum()), later=int((later & c).sum()),
                             target_itself=int((exact & c).sum()), random_draw=int((draw & c).sum())))
la = pd.DataFrame(rows)
for c in ("later", "target_itself", "random_draw"):
    la[f"{c}_pct"] = 100 * la[c] / la.cells
la.to_csv(OUT / "look_ahead.csv", index=False)
ev["look_ahead_h1"] = {S: {c: [r(x[c].min(), 2), r(x[c].max(), 2)] for c in ("later_pct", "target_itself_pct", "random_draw_pct")}
                       for S, x in la.groupby("set")}

# 7. what All holds besides measured cells (published non-placeholder building cells, test years)
rows = []
for k in METERED:
    m, M, Z = codes[k], flags[k]["M"], flags[k]["Z"][5:]
    for f, (y0, y1) in FOLDS.items():
        y = (YEAR >= y0) & (YEAR <= y1)
        al = np.isin(m, (0, 1, 2, 3)) & y
        rows.append(dict(variable=k, fold=f, all=int(al.sum()), measured=int((M & y).sum()),
                         gap_fills=int((np.isin(m, (1, 2)) & y).sum()), replaced=int(((m == 3) & y).sum()),
                         zero_runs=int(((m == 0) & ~M & Z & y).sum()), flagged_hours=int(((m == 0) & ~M & ~Z & y).sum())))
am = pd.DataFrame(rows)
assert (am["all"] == am[["measured", "gap_fills", "replaced", "zero_runs", "flagged_hours"]].sum(axis=1)).all()
am["zero_run_share_of_rest_pct"] = 100 * am.zero_runs / (am["all"] - am.measured)
am.to_csv(OUT / "all_minus_measured.csv", index=False)
ev["all_minus_measured"] = am.round(2).to_dict("records")

# 8. aggregates on the replaced readings: raw-based versions worse in MASE
ag = pd.concat([pd.read_csv(T5 / f / "scores.csv").assign(fold=f) for f in FOLDS])
ag = ag[(ag.period == "fold") & (ag.level == "aggregate") & (ag.set == "E_rep")]
ag = ag[((ag.variable == "PV") & (ag.metric == "nMAE")) | ((ag.variable != "PV") & (ag.subset == "all"))]
w = []
for sc_, V in (("V0V1V2", "V1"), ("V0V1V2", "V2"), ("V0V2", "V2")):
    x = ag[ag.scope == sc_].pivot_table(index=["fold", "variable", "horizon", "model"], columns="version", values="median")
    if V in x:
        x = x.dropna(subset=["V0", V])
        w.append(x.assign(worse=x[V] > x.V0, scope=sc_, v=V).reset_index()[["fold", "scope", "v", "worse"]])
w = pd.concat(w)
ev["aggregates_replaced_raw_based_worse"] = {" ".join(k): [int(x.worse.sum()), len(x)] for k, x in w.groupby(["fold", "scope", "v"])}
# 9. concentration of the replaced readings that are scored (code 3 minus the gross outliers, E^rep)
rows = []
for k in METERED:
    r5 = np.load(REPO / "data" / "versions" / "V2" / f"{k}.npz")["r5_outlier"]
    rep = (codes[k] == 3) & ~np.asarray(r5, bool)
    for f, (y0, y1) in FOLDS.items():
        x = rep[:, (YEAR >= y0) & (YEAR <= y1)]
        n_b = np.sort(x.sum(1))[::-1]
        e = np.diff(np.pad(x.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        run = np.concatenate([np.flatnonzero(e[i] == -1) - np.flatnonzero(e[i] == 1) for i in range(len(x))])
        rows.append(dict(variable=k, fold=f, readings=int(x.sum()), buildings=int((n_b > 0).sum()),
                         top3_share_pct=100 * n_b[:3].sum() / n_b.sum(), runs=len(run), run_median_h=float(np.median(run)),
                         run_p90_h=float(np.percentile(run, 90)), single_hour_runs_pct=100 * float((run == 1).mean())))
co = pd.DataFrame(rows)
co.to_csv(OUT / "replaced_concentration.csv", index=False)
ev["replaced_concentration"] = co.round(1).to_dict("records")
(OUT / "evidence.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
print(json.dumps(ev, indent=1))
