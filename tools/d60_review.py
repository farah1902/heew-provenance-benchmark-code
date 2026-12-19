"""D60 review (D70, 2026-12-16): tables from the stored D60 outputs and the stored NB1/NB2/NB3/NB6 files only.
No prediction is read and no forecast is scored; nothing here is a new run (the author's review, items 2a-2h).

Sources: results/nb5/test/{A,B}/ (inflation, matched_ratio, per_series, dm, tau, tau_series, decomposition, del_col,
practical_summary), results/nb5/test/d61/ (scores, changed_cells_summary), results/nb3_injection/test_pooled_*.csv,
results/nb6_bdg2/test_pooled_*.csv, and for item b the stored provenance (data/versions flags: m, M, Z; NB1 fill
labels; NB2 campus flags G, B and C hours through src/nb4_scoring).

Outputs (results/nb5/test/review/): a_inflation.csv, b_fill_proximity.csv, b_R_real_vs_injected.csv,
c_community_E_pairs_B.csv, c_region_total_rankings.csv, c_reversals_buildings.csv, d_decomposition.csv,
e_d61_R_I.csv, e_d61_tau.csv, e_d61_changed.csv, f_fill_error.csv, f_vrr.csv, g_del_col.csv, h_practical.csv,
review.json (the summary numbers quoted in docs/results_summary.md "D60 review").

    python -E -P -X utf8 -W ignore tools/d60_review.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
T = REPO / "results" / "nb5" / "test"
OUT = T / "review"
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = ("A", "B")
FOLD_YEARS = {"A": (2018, 2019), "B": (2020, 2021, 2022)}
TRAIN_END = {"A": 2017, "B": 2019}
J: dict = {}


def headline(df: pd.DataFrame) -> pd.DataFrame:
    """The headline row per variable (D48): MASE on all cells; PV daytime nMAE."""
    pv = (df.variable == "PV") & (df.subset == "daytime") & (df.metric == "nMAE")
    other = (df.variable != "PV") & (df.subset == "all") & (df.metric == "MASE")
    return df[pv | other]


def rd(x, n=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


# ------------------------------------------------------------------ a. inflation index I (Eq. 8)
A_ = []
for f in FOLDS:
    d = headline(pd.read_csv(T / f / "inflation.csv"))
    d = d[d.period == "fold"].copy()
    d.insert(0, "fold", f)
    A_.append(d)
A_ = pd.concat(A_)
A_.to_csv(OUT / "a_inflation.csv", index=False)
J["a"] = {}
for f in FOLDS:
    x = A_[A_.fold == f]
    J["a"][f] = dict(rows=len(x), I_gt_0=int((x.I_median > 0).sum()), I_lt_0=int((x.I_median < 0).sum()),
                     I_median_median=rd(x.I_median.median(), 4), I_median_min=rd(x.I_median.min(), 4),
                     I_median_max=rd(x.I_median.max(), 4),
                     ci_excludes_0_above=int((x.I_ci_lo > 0).sum()), ci_excludes_0_below=int((x.I_ci_hi < 0).sum()),
                     by_variable={v: dict(rows=len(g), I_gt_0=int((g.I_median > 0).sum()),
                                          I_lt_0=int((g.I_median < 0).sum()), median=rd(g.I_median.median(), 4),
                                          min=rd(g.I_median.min(), 4), max=rd(g.I_median.max(), 4))
                                  for v, g in x.groupby("variable")},
                     by_level={lv: dict(rows=len(g), I_gt_0=int((g.I_median > 0).sum()),
                                        median=rd(g.I_median.median(), 4)) for lv, g in x.groupby("level")},
                     by_version={vv: dict(rows=len(g), I_gt_0=int((g.I_median > 0).sum()),
                                          median=rd(g.I_median.median(), 4)) for vv, g in x.groupby("version")})


# ------------------------------------------------------------------ b. where real fills sit; R real vs injected
def near(mask: np.ndarray, w: int = 24) -> np.ndarray:
    """True where a True cell lies within +-w hours along the last axis."""
    x = np.atleast_2d(mask).astype(np.int32)
    c = np.cumsum(np.pad(x, ((0, 0), (w + 1, w))), axis=1)
    out = (c[:, 2 * w + 1:] - c[:, :x.shape[1]]) > 0
    return out if mask.ndim == 2 else out[0]


import versions as vs  # noqa: E402
from heew_io import BN, YEAR  # noqa: E402
from nb4_scoring import _common, eval_sets  # noqa: E402

_, _, GBC, _ = _common()
GBC = np.asarray(GBC, bool)
assert GBC.shape == YEAR.shape, GBC.shape
nGBC = near(GBC)
U = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz", dtype={"fold": str})
LAB = np.load(REPO / "results" / "nb1_provenance" / "fill_labels.npz")
GROUP = {1: "interp_1h", 2: "interp_24_168_720", 3: "interp_24_168_720", 4: "interp_24_168_720", 5: "random_draw"}
B_ = []
for k in ("E", "C", "H", "PV"):
    fl = vs.load_version("flags", k)
    m, Z = fl["m"], fl["Z"][vs.N_AGG:]
    lab = LAB[k]
    nZ, n3 = near(Z), near(m == 3)
    for f in FOLDS:
        cols = np.isin(YEAR, FOLD_YEARS[f])
        E = eval_sets(k, "building", years=FOLD_YEARS[f], train_end=TRAIN_END[f])
        names = U[(U.fold == f) & (U.variable == k) & (U.level == "building") & U.in_V0].series.tolist()
        rows = np.array([E["row"][n] for n in names])
        bnrow = np.array([list(BN).index(n) for n in names])
        Eall, Emeas = E["sets"]["E_all"][rows], E["sets"]["E_meas"][rows]
        mm, ll = m[bnrow][:, cols], lab[bnrow][:, cols]
        prox = {"GBC": np.broadcast_to(nGBC[cols], Eall.shape), "Z": nZ[bnrow][:, cols], "code3": n3[bnrow][:, cols]}
        groups = {"measured (E^meas)": Emeas, "filled m 1-3": Eall & np.isin(mm, (1, 2, 3)),
                  "gap fills m 1-2": Eall & np.isin(mm, (1, 2)), "replaced m 3": Eall & (mm == 3)}
        for gv in ("interp_1h", "interp_24_168_720", "random_draw"):
            codes = [c for c, g in GROUP.items() if g == gv]
            groups[f"filled {gv}"] = Eall & np.isin(mm, (1, 2, 3)) & np.isin(ll, codes)
        for gname, cells in groups.items():
            n = int(cells.sum())
            r = dict(variable=k, fold=f, cells_group=gname, series=len(names), cells=n)
            for p_, a in prox.items():
                r[f"near_{p_}"] = float((a & cells).sum() / n) if n else np.nan
            excl3 = prox["GBC"] | prox["Z"]
            r["near_GBC_or_Z"] = float((excl3 & cells).sum() / n) if n else np.nan
            r["near_any"] = float(((excl3 | prox["code3"]) & cells).sum() / n) if n else np.nan
            if gname == "replaced m 3":                      # every code-3 cell lies in a code-3 run
                r["near_code3"] = r["near_any"] = np.nan
            B_.append(r)
B_ = pd.DataFrame(B_)
B_.to_csv(OUT / "b_fill_proximity.csv", index=False)

MAP = {"lgbm_s0": "lgbm", "nhits_s0": "nhits"}
mr = []
for f in FOLDS:
    x = pd.read_csv(T / f / "matched_ratio.csv")
    x = x[(x.period == "fold") & (x.version == "V2") & x.variable.isin(["E", "C"])]
    mr.append(x[["model", "variable", "horizon", "group", "R_pooled", "R_pooled_ci_lo", "R_pooled_ci_hi"]]
              .assign(fold=f))
mr = pd.concat(mr)
real = mr.pivot_table(index=["variable", "fold", "horizon", "model"], columns="group", values="R_pooled")
real.columns = [f"real_V2_{c}" for c in real.columns]
S61 = pd.read_csv(T / "d61" / "scores.csv")
S61 = S61[S61.R_pooled.notna() & ~S61.model.isin(["all_cpu", "all_with_nhits"])].copy()
S61["model"] = S61.model.replace(MAP)
S61["col"] = "inj_" + S61.cleaner + " " + S61.subset
inj = S61.groupby(["variable", "fold", "horizon", "model", "col"]).R_pooled.median().unstack("col")
BR = real.join(inj, how="outer").reset_index()
BR.to_csv(OUT / "b_R_real_vs_injected.csv", index=False)
keep = [c for c in BR.columns if c.startswith(("real_V2_", "inj_C-HEEW all", "inj_C-HEEW method interp",
                                               "inj_C-HEEW method random", "inj_C-lin all", "inj_C-snaive all"))]
J["b_R"] = {f"{v} {f}": {c: rd(g[c].median()) for c in keep} for (v, f), g in BR.groupby(["variable", "fold"])}


# ------------------------------------------------------------------ c. aggregates: swapped pairs, region, reversals
def tau_b(x: np.ndarray, y: np.ndarray) -> float:
    iu, ju = np.triu_indices(len(x), 1)
    sx, sy = np.sign(x[iu] - x[ju]), np.sign(y[iu] - y[ju])
    den = np.sqrt((sx != 0).sum() * (sy != 0).sum())
    return float((sx * sy).sum() / den) if den else np.nan


ORDER = ["naive_daily", "naive_weekly", "ridge", "lgbm", "nhits", "patchtst"]
ps = pd.read_csv(T / "B" / "per_series.csv.gz")
dm = pd.read_csv(T / "B" / "dm.csv.gz")
taus = pd.read_csv(T / "B" / "tau_series.csv.gz")
tau = pd.read_csv(T / "B" / "tau.csv")
C_ = []
for hz in ("h1", "da"):
    for (va, sa, vb, sb) in [("V0", "E_all", "V1", "E_meas"), ("V0", "E_meas", "V1", "E_meas"),
                             ("V0", "E_meas", "V2", "E_meas"), ("V0", "E_all", "V2", "E_meas")]:
        trow = tau[(tau.variable == "E") & (tau.level == "aggregate") & (tau.horizon == hz) & (tau.period == "fold")
                   & (tau.condition_a == f"{va}/{sa}") & (tau.condition_b == f"{vb}/{sb}")]
        models = trow.models.iloc[0].split(",")
        tsr = taus[(taus.variable == "E") & (taus.level == "aggregate") & (taus.horizon == hz) & (taus.period == "fold")
                   & (taus.condition_a == f"{va}/{sa}") & (taus.condition_b == f"{vb}/{sb}")]
        for s in tsr.series:
            def vals(v, st):
                q = ps[(ps.variable == "E") & (ps.level == "aggregate") & (ps.horizon == hz) & (ps.period == "fold")
                       & (ps.version == v) & (ps.set == st) & (ps.scope == "V0V1V2") & (ps.subset == "all")
                       & (ps.metric == "MASE") & (ps.series == s)]
                return q.set_index("model").value
            xa, xb = vals(va, sa), vals(vb, sb)
            nrev = 0
            for ma, mb in combinations([mm_ for mm_ in ORDER if mm_ in models], 2):
                ga, gb = np.sign(xa[ma] - xa[mb]), np.sign(xb[ma] - xb[mb])

                def dmrow(v, st):
                    q = dm[(dm.variable == "E") & (dm.level == "aggregate") & (dm.horizon == hz) & (dm.period == "fold")
                           & (dm.version == v) & (dm.set == st) & (dm.series == s) & (dm.model_a == ma)
                           & (dm.model_b == mb)]
                    assert len(q) == 1, (hz, v, st, s, ma, mb, len(q))
                    return float(q.DM.iloc[0]), float(q.p_holm.iloc[0])
                Da, Pa = dmrow(va, sa)
                Db, Pb = dmrow(vb, sb)
                rev = (np.sign(Da) != np.sign(Db)) and Pa < 0.05 and Pb < 0.05
                nrev += int(rev)
                if ga == gb:
                    continue
                cls = ("reversal: significant in both" if Pa < 0.05 and Pb < 0.05 else
                       f"significant in {va}/{sa} only" if Pa < 0.05 else
                       f"significant in {vb}/{sb} only" if Pb < 0.05 else "tied in both")
                C_.append(dict(horizon=hz, condition_a=f"{va}/{sa}", condition_b=f"{vb}/{sb}", series=s,
                               model_a=ma, model_b=mb, mase_a_cond_a=xa[ma], mase_b_cond_a=xa[mb],
                               mase_a_cond_b=xb[ma], mase_b_cond_b=xb[mb], DM_cond_a=Da, p_holm_cond_a=Pa,
                               DM_cond_b=Db, p_holm_cond_b=Pb, classification=cls))
            assert nrev == int(tsr[tsr.series == s].reversals.iloc[0]), (hz, va, sa, vb, sb, s)
C_ = pd.DataFrame(C_)
C_.to_csv(OUT / "c_community_E_pairs_B.csv", index=False)
J["c_community_B"] = {f"{h} {a} -> {b}": g.classification.value_counts().to_dict()
                      for (h, a, b), g in C_.groupby(["horizon", "condition_a", "condition_b"])}

R_ = []
for f in FOLDS:
    p = pd.read_csv(T / f / "per_series.csv.gz")
    p = p[(p.variable == "E") & (p.level == "aggregate") & (p.series == "Total") & (p.period == "fold")
          & (p.subset == "all") & (p.metric == "MASE") & (p.scope == "V0V2")]
    conds = [c for c in (("V0", "E_all"), ("V0", "E_meas"), ("V2", "E_all"), ("V2", "E_meas"))
             if len(p[(p.version == c[0]) & (p.set == c[1])])]
    for hz in ("h1", "da"):
        rk = {}
        for v, st in conds:
            q = p[(p.horizon == hz) & (p.version == v) & (p.set == st)].set_index("model").value
            q = q.reindex([m_ for m_ in ORDER if m_ in q.index])
            rk[f"{v}/{st}"] = q
            R_.append(dict(fold=f, horizon=hz, condition=f"{v}/{st}", kind="ranking", cells=None,
                           ranking=" < ".join(q.sort_values().index), **{m_: q[m_] for m_ in q.index}))
        for a, b in combinations(list(rk), 2):
            ms_ = [m_ for m_ in ORDER if m_ in rk[a].index and m_ in rk[b].index]
            R_.append(dict(fold=f, horizon=hz, condition=f"{a} -> {b}", kind="tau_b (post hoc)",
                           ranking=None, tau_b=tau_b(rk[a][ms_].values, rk[b][ms_].values)))
R_ = pd.DataFrame(R_)
R_.to_csv(OUT / "c_region_total_rankings.csv", index=False)
J["c_region_total_tau"] = {f"{r.fold} {r.horizon} {r.condition}": rd(r.tau_b)
                           for r in R_[R_.kind == "tau_b (post hoc)"].itertuples()}

V_ = []
for f in FOLDS:
    t = pd.read_csv(T / f / "tau.csv")
    t = t[(t.level == "building") & (t.period == "fold")].copy()
    t["pairs_tested"] = t.series * t.models.str.count(",").add(1).apply(lambda q: q * (q - 1) // 2)
    t.insert(0, "fold", f)
    V_.append(t[["fold", "variable", "horizon", "condition_a", "condition_b", "models", "series", "pairs_tested",
                 "significant_reversals", "series_with_a_reversal", "tau_median", "share_tau_1"]])
V_ = pd.concat(V_)
V_.to_csv(OUT / "c_reversals_buildings.csv", index=False)
J["c_reversals"] = {f: {f"{a} -> {b}": dict(reversals=int(g.significant_reversals.sum()),
                                            series_with_one=int(g.series_with_a_reversal.sum()),
                                            series=int(g.series.sum()), pairs_tested=int(g.pairs_tested.sum()))
                        for (a, b), g in V_[V_.fold == f].groupby(["condition_a", "condition_b"])}
                    for f in FOLDS}


# ------------------------------------------------------------------ d. training vs input split
D_ = []
for f in FOLDS:
    d = headline(pd.read_csv(T / f / "decomposition.csv"))
    d = d[(d.period == "fold") & d.set.isin(["E_rep", "E_meas"])].copy()
    d.insert(0, "fold", f)
    with np.errstate(invalid="ignore", divide="ignore"):
        d["input_share"] = d.input / d.total
    D_.append(d)
D_ = pd.concat(D_)
D_.to_csv(OUT / "d_decomposition.csv", index=False)
J["d"] = {}
for (f, st, mdl, lv), g in D_.groupby(["fold", "set", "model", "level"]):
    big = g[g.total.abs() > 0.05]                              # shares only where the total is not near 0
    J["d"][f"{f} {st} {mdl} {lv}"] = dict(rows=len(g), total_median=rd(g.total.median()),
                                          training_median=rd(g.training.median()), input_median=rd(g.input.median()),
                                          training_min=rd(g.training.min()), training_max=rd(g.training.max()),
                                          input_min=rd(g.input.min()), input_max=rd(g.input.max()),
                                          share_rows=len(big), input_share_median=rd(big.input_share.median()),
                                          input_share_min=rd(big.input_share.min()),
                                          input_share_max=rd(big.input_share.max()))


# ------------------------------------------------------------------ e. D61 measures
S = pd.read_csv(T / "d61" / "scores.csv")
e1 = S[(S.subset == "all") & ~S.model.isin(["all_cpu", "all_with_nhits"])]
e1 = e1.groupby(["variable", "fold", "horizon", "cleaner", "model"])[
    ["mase_median", "ref_mase_median", "delta_mase_median", "I_pooled", "R_pooled", "filled_cells"]].median()
e1.reset_index().to_csv(OUT / "e_d61_R_I.csv", index=False)
J["e_RI"] = {c: dict(R_median=rd(g.R_pooled.median()), R_min=rd(g.R_pooled.min()), R_max=rd(g.R_pooled.max()),
                     I_median=rd(g.I_pooled.median(), 4), I_min=rd(g.I_pooled.min(), 4), I_max=rd(g.I_pooled.max(), 4),
                     delta_mase_median=rd(g.delta_mase_median.median(), 4),
                     delta_mase_min=rd(g.delta_mase_median.min(), 4), delta_mase_max=rd(g.delta_mase_median.max(), 4))
             for c, g in e1.reset_index().groupby("cleaner")}
e2 = S[S.model.isin(["all_cpu", "all_with_nhits"])]
e2 = e2.groupby(["variable", "fold", "horizon", "cleaner", "model"])[["tau_median", "tau_mean", "top1_agreement"]] \
    .median().reset_index()
e2.to_csv(OUT / "e_d61_tau.csv", index=False)
J["e_tau"] = {f"{c} {m_}": dict(rows=len(g), tau_median_median=rd(g.tau_median.median()),
                                tau_median_min=rd(g.tau_median.min()), top1_median=rd(g.top1_agreement.median()))
              for (c, m_), g in e2.groupby(["cleaner", "model"])}
CC = pd.read_csv(T / "d61" / "changed_cells_summary.csv")
e3 = CC.groupby(["variable", "fold", "cleaner", "model"]).agg(
    changed=("changed", "sum"), changed_target=("changed_target", "sum"),
    changed_target_eligible=("changed_target_eligible", "sum"),
    changed_target_eligible_sampled=("changed_target_eligible_sampled", "sum"), mase_median=("mase_median", "median"),
    ref_mase_median=("ref_mase_median", "median"), delta_mase_median=("delta_mase_median", "median")).reset_index()
e3["changed"] = e3.changed / 2                                      # the counts repeat for the two horizons
e3["changed_target"] = e3.changed_target / 2
e3["changed_target_eligible"] = e3.changed_target_eligible / 2
e3["changed_target_eligible_sampled"] = e3.changed_target_eligible_sampled / 2
e3.to_csv(OUT / "e_d61_changed.csv", index=False)
J["e_changed"] = {f"{c} {v} {f}": dict(changed_cells=rd(g.changed.iloc[0], 1),
                                       changed_target=rd(g.changed_target.iloc[0], 1),
                                       eligible=rd(g.changed_target_eligible.iloc[0], 1),
                                       eligible_sampled=rd(g.changed_target_eligible_sampled.iloc[0], 1),
                                       mase_cleaner_input_median=rd(g.mase_median.median()),
                                       mase_ref_input_median=rd(g.ref_mase_median.median()),
                                       delta_median=rd(g.delta_mase_median.median()))
                  for (c, v, f), g in e3.groupby(["cleaner", "variable", "fold"])}


# ------------------------------------------------------------------ f. fill error and VRR, HEEW (NB3) vs BDG2 (NB6)
h = pd.read_csv(REPO / "results" / "nb3_injection" / "test_pooled_fill_error.csv")
b = pd.read_csv(REPO / "results" / "nb6_bdg2" / "test_pooled_fill_error.csv")
PAIR = {"E": "electricity", "C": "chilledwater"}
F_ = []
for k, mt in PAIR.items():
    for res, bins, cls in (("A", ("1", "2-3", "all"), ("C-lin", "C-snaive", "C-HEEW")),
                           ("B", ("1", "2-3", "4-24", ">24", "all"), ("C-snaive", "C-HEEW"))):
        for bn in bins:
            for c in cls:
                hh = h[(h.variable == k) & (h.rate == 0.08) & (h.result == res) & (h.subset == "all")
                       & (h.cleaner == c) & (h.length_bin == bn)]
                bb = b[(b.meter == mt) & (b.rate == 0.08) & (b.result == res) & (b.subset == "all")
                       & (b.cleaner == c) & (b.length_bin == bn)]
                F_.append(dict(heew_variable=k, bdg2_meter=mt, result=res, length_bin=bn, cleaner=c,
                               heew_FE_mean=hh.FE_mean_mean.iloc[0] if len(hh) else np.nan,
                               bdg2_FE_mean=bb.FE_mean_mean.iloc[0] if len(bb) else np.nan,
                               heew_FE_median=hh.FE_median_mean.iloc[0] if len(hh) else np.nan,
                               bdg2_FE_median=bb.FE_median_mean.iloc[0] if len(bb) else np.nan))
F_ = pd.DataFrame(F_)
F_.to_csv(OUT / "f_fill_error.csv", index=False)
hv = pd.read_csv(REPO / "results" / "nb3_injection" / "test_pooled_vrr.csv")
bv = pd.read_csv(REPO / "results" / "nb6_bdg2" / "test_pooled_vrr.csv")
G_ = []
for k, mt in PAIR.items():
    for c in ("C0", "C-lin", "C-snaive", "C-HEEW", "C-BDG2"):
        hh = hv[(hv.variable == k) & (hv.rate == 0.08) & (hv.cleaner == c)]
        bb = bv[(bv.meter == mt) & (bv.rate == 0.08) & (bv.cleaner == c)]
        G_.append(dict(heew_variable=k, bdg2_meter=mt, cleaner=c, heew_VRR=hh.VRR_mean.iloc[0],
                       heew_VRR_M1=hh.VRR_M1_mean.iloc[0], heew_VRR_code3=hh.VRR_code3_mean.iloc[0],
                       bdg2_VRR=bb.VRR_mean.iloc[0]))
pd.DataFrame(G_).to_csv(OUT / "f_vrr.csv", index=False)


# ------------------------------------------------------------------ g. E^del-col coverage and accuracy
G2 = []
for f in FOLDS:
    d = pd.read_csv(T / f / "del_col.csv")
    cov = d[d.part == "coverage"].copy()
    cov["fold"] = f
    acc = d[(d.part != "coverage") & (d.period == "fold")].copy()
    acc["fold"] = f
    G2 += [cov, acc]
G2 = pd.concat(G2)
G2.to_csv(OUT / "g_del_col.csv", index=False)
cov = G2[G2.part == "coverage"]
J["g_cov"] = {f"{f} {k} {v}": dict(buildings_max_year=int(g.buildings.max()), cells=int(g.cells.sum()),
                                   cells_positive=int(g.cells_positive.sum()), status=sorted(g.status.unique()))
              for (f, k, v), g in cov.groupby(["fold", "variable", "version"]) if g.cells.sum() > 0}
acc = G2[(G2.part != "coverage") & (G2.status == "scored")]
J["g_acc"] = {f"{f} {k} {v}": dict(rows=len(g), median_median=rd(g["median"].median()),
                                   min=rd(g["median"].min()), max=rd(g["median"].max()), series=int(g.series.max()))
              for (f, k, v), g in acc.groupby(["fold", "variable", "version"])}


# ------------------------------------------------------------------ h. practical impact (§13)
H_ = []
for f in FOLDS:
    p = pd.read_csv(T / f / "practical_summary.csv")
    p = p[p.period == "fold"].copy()
    p.insert(0, "fold", f)
    H_.append(p)
H_ = pd.concat(H_)
H_.to_csv(OUT / "h_practical.csv", index=False)
bl = H_[H_.series == "buildings (median)"]
J["h_buildings"] = {f"{f} {k} {v}": dict(rows=len(g), peak_err_pct=rd(g.peak_err_pct.median(), 2),
                                         top10_mae_pct=rd(g.top10_mae_pct.median(), 2),
                                         top10_bias_pct=rd(g.top10_bias_pct.median(), 2),
                                         top10_hits=rd(g.top10_hits.median(), 2))
                    for (f, k, v), g in bl.groupby(["fold", "variable", "version"])}
ag = H_[H_.series != "buildings (median)"]
J["h_aggregates"] = {f"{f} {k} {v}": dict(rows=len(g), peak_err_pct=rd(g.peak_err_pct.median(), 2),
                                          top10_mae_pct=rd(g.top10_mae_pct.median(), 2),
                                          top10_bias_pct=rd(g.top10_bias_pct.median(), 2))
                     for (f, k, v), g in ag.groupby(["fold", "variable", "version"])}

J["b_prox"] = {f"{r.variable} {r.fold} {r.cells_group}": dict(cells=int(r.cells), GBC=rd(r.near_GBC),
                                                              Z=rd(r.near_Z), code3=rd(r.near_code3),
                                                              any=rd(r.near_any))
               for r in B_.itertuples()}
(OUT / "review.json").write_text(json.dumps(J, indent=1, default=str), encoding="utf-8")
print(f"D60 review written: {len(list(OUT.glob('*.csv')))} CSV files + review.json in {OUT.relative_to(REPO)}")
