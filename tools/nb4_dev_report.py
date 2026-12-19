"""Scores of the NB4 development-fold loop (tools/nb4_dev_run.py) on 2017: SELECTION YEAR, NOT OUT-OF-SAMPLE.

Evaluation sets (guide §7, Eq. 7; D30, D34, D43, D47, D48), cells of 2017:
  buildings  E_all: published value present and not -1, truth published; E_meas: M = 1, truth raw; E_rep: code 3
             minus R5, truth raw; E_del_cell: code 4 in non-EX columns, truth raw (every version); E_del_col: code 4
             in EX columns, truth raw.
  aggregates E_all: published aggregate present and not -1; E_meas: Magg = 1; E_rep: the aggregate E^rep hours (D30);
             truth for E_meas and E_rep: the sum of the non-EX members' valid raw values.
Rows (D48): headline = MASE, median over series, all cells of the set; PV: the daytime nMAE (D35; divided by the
series' p99 of M = 1 (Magg) truth in 2014-2016). Secondary rows: Heat and Cooling, E_all, E_meas and E_rep on the
cells with truth > 0; PV, MASE on all cells (subset "all, includes night zeros"; D48 amended). E_del_col (D48): coverage first (coverage_E_del_col.csv: buildings and cells per version; V0: "no series,
not forecastable"); accuracy second, only on the cells with a positive raw reading, for V1- and V2-trained models
(scope "V1V2"), with the cell count; "no positive cells" where there is none (Cooling).
Scale: the guide's (mean |r_t - r_{t-168}| over M = 1 (aggregates: Magg = 1) pairs in 2014-2016). EX columns have no
M = 1 cell: their scale (and PV p99) uses the column's valid raw readings in 2014-2016 (D47 e). A series whose scale
is 0 (every training pair equal) or has no pair is left out of MASE and counted (D48; series_left_out.csv); so is a
series a unit left out because its own-version training scale is 0 (nb4_dev_run.py).
Per (model, variable, level, horizon, version, seed, set, subset) on the series present in every compared version
(scope "V0V1V2"; aggregates also "V0V2", the D26 comparison when V1 lacks an aggregate; E_del_col: "V1V2"): median over
series (headline), series mean, leave-one-series-out range of the mean, pooled scaled error (cell mean of |e| / scale),
series, cells, series left out for a zero scale. LightGBM: per seed, then the mean and s.d. over seeds 0-2.
Runtime: wall time (perf_counter). A LightGBM configuration or refit seed that took more than 10 times the same item's
median in the other versions, and over 600 s above it, is listed in runtime_outliers.csv; the per-family total is
given with and without that excess (one configuration's wall time spans a 5.1 h Windows standby on 2026-12-07;
System event log).
Deep models (D49, D50): N-HiTS (h = 1 and day-ahead) and PatchTST (day-ahead), Electricity and Cooling, buildings and
aggregates, from the Colab loop (results/nb4_forecast/dev_deep/units/, predictions in data/interim/nb4_dev_deep/pred/),
joined only when all 540 units are there. Same evaluation sets, scopes, rows and scores as the CPU models; mean and s.d.
over seeds 0-4; labelled "budget-capped" (1,000 steps, weights of the best validation check). Their selection is the
building search (aggregates reuse it, D49 item 2); their runtime is GPU time on a Colab T4 (deep_budget.csv), not
comparable with the CPU wall times.
Outputs (results/nb4_forecast/dev/): scores_seed.csv, scores.csv, per_series.csv.gz, selected.csv, runtime.csv,
runtime_outliers.csv, coverage_E_del_col.csv, series_left_out.csv, deep_budget.csv, lowest_median.csv,
lowest_test.csv (D54: lowest or tied), summary.json, tables.md (the report as tables).
Run from the repo root: python -E -P -X utf8 tools/nb4_dev_report.py   (about 2 min)
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import ENTITIES, YEAR                                     # noqa: E402
import forecast as fc                                                 # noqa: E402
import versions as vs                                                 # noqa: E402

DEV = REPO / "results" / "nb4_forecast" / "dev"
RUNS = DEV / "runs"
PRED = REPO / "data" / "interim" / "nb4_dev" / "pred"
DEV_DEEP = REPO / "results" / "nb4_forecast" / "dev_deep"
PRED_DEEP = REPO / "data" / "interim" / "nb4_dev_deep" / "pred"
DEEP, DEEP_UNITS, DEEP_SEEDS = ["nhits", "patchtst"], 540, 5            # D49, D50
TRAIN = (YEAR >= 2014) & (YEAR <= 2016)
VAL = YEAR == 2017
# evaluation sets, rows, per-series metrics, summary: src/nb4_scoring.py (moved there unchanged, 2026-12-12)
from nb4_scoring import SETS, AGG, row_specs, eval_sets, per_series, summarise, holm   # noqa: E402


units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*.json"))]
units = [u for u in units if not u["settings"].get("quick")]
assert all(u.get("test_years_used", []) == [] for u in units if u.get("n_series"))
preds = []                                   # (model, k, level, hz, V, seed, file, folder)
for u in units:
    s = u["settings"]
    if not u.get("n_series"):
        continue
    fam, k, lvl, hz, V = s["family"], s["variable"], s["level"], s["horizon"], s["version"]
    if fam == "naive":
        for mdl in fc.NAIVE:
            preds.append((mdl, k, lvl, hz, V, 0, f"{mdl}_{k}_{lvl}_{hz}_{V}", PRED))
    elif fam == "ridge":
        preds.append(("ridge", k, lvl, hz, V, 0, f"ridge_{k}_{lvl}_{hz}_{V}", PRED))
    else:
        for r in u["refits"]:
            preds.append(("lgbm", k, lvl, hz, V, r["seed"], f"lgbm_{k}_{lvl}_{hz}_{V}_s{r['seed']}", PRED))
# deep models (D49, D50): joined only when the Colab loop is complete
deep_units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((DEV_DEEP / "units").glob("*.json"))
              if not p.name.endswith("_selected.json")]
deep_sel = {json.loads(p.read_text(encoding="utf-8"))["group"]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((DEV_DEEP / "units").glob("*_selected.json"))}
DEEP_IN = len(deep_units) == DEEP_UNITS
if not DEEP_IN:
    print(f"deep models not joined: {len(deep_units)} of {DEEP_UNITS} units")
    deep_units, deep_sel = [], {}
assert all(u["test_years_used"] == [] and not u["settings"]["smoke"] for u in deep_units)
for u in deep_units:
    s = u["settings"]
    if s["part"] != "search":
        preds.append((s["family"], s["variable"], s["level"], s["horizon"], s["version"], s["seed"], u["key"],
                      PRED_DEEP))
P = pd.DataFrame(preds, columns=["model", "variable", "level", "horizon", "version", "seed", "file", "folder"])

rows_seed, rows_ser, left_out = [], [], []
UNI = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz").query("fold == 'dev'")
for (k, lvl), g in P.groupby(["variable", "level"]):
    E = eval_sets(k, lvl)
    for (mdl, hz), gg in g.groupby(["model", "horizon"]):
        loaded = {}
        for _, r in gg.iterrows():
            z = np.load(r.folder / f"{r.file}.npz")
            loaded[(r.version, r.seed)] = ([str(x) for x in z["names"]], z["pred"].astype(float))
        have = {V: set(n) for (V, s), (n, _) in loaded.items()}
        scopes = {"V0V1V2": set.intersection(*[have.get(V, set()) for V in ("V0", "V1", "V2")])}
        if lvl == "aggregate":
            scopes["V0V2"] = set.intersection(*[have.get(V, set()) for V in ("V0", "V2")])
        else:
            scopes["V1V2"] = set.intersection(*[have.get(V, set()) for V in ("V1", "V2")])      # E_del_col (D47)
        for (V, seed), (names, pr) in loaded.items():
            for sc, keep in scopes.items():
                if V not in sc:
                    continue
                sel = [i for i, n in enumerate(names) if n in keep]
                if not sel:
                    continue
                rows = np.array([E["row"][names[i]] for i in sel])
                res = per_series(pr[sel], E, rows, k)
                for (st, sub, met, role), (vals, cells, esum, n_set) in res.items():
                    if (sc == "V1V2") != (st == "E_del_col"):        # E_del_col only on V1V2; the rest elsewhere
                        continue
                    rows_seed.append(dict(model=mdl, variable=k, level=lvl, horizon=hz, version=V, seed=seed,
                                          scope=sc, set=st, subset=sub, metric=met, role=role,
                                          **summarise(vals, cells, esum, n_set, st, E["status"][rows])))
                    rows_ser += [dict(model=mdl, variable=k, level=lvl, horizon=hz, version=V, seed=seed, scope=sc,
                                      set=st, subset=sub, metric=met, series=names[i], value=vals[j],
                                      cells=int(cells[j]))
                                 for j, i in enumerate(sel) if np.isfinite(vals[j])]
    uni = set(UNI[(UNI.variable == k) & (UNI.level == lvl)].series)
    for i in np.flatnonzero(E["status"] != "ok"):                     # D48: evaluation scale 0 or without a pair
        if E["names"][i] not in uni:
            continue
        left_out.append(dict(fold="dev", variable=k, level=lvl, series=E["names"][i], ex=bool(E["ex"][i]),
                             reason=f"evaluation scale {E['status'][i]}", units="all units with this series"))
SS = pd.DataFrame(rows_seed)
DEV.mkdir(parents=True, exist_ok=True)
SS.to_csv(DEV / "scores_seed.csv", index=False)
keys = ["model", "variable", "level", "horizon", "version", "scope", "set", "subset", "metric", "role", "status"]
S = SS.groupby(keys).agg(seeds=("seed", "nunique"), series=("series", "first"), cells=("cells", "first"),
                         median=("median", "mean"), median_sd=("median", "std"), mean=("mean", "mean"),
                         mean_sd=("mean", "std"), loo_min=("loo_min", "mean"), loo_max=("loo_max", "mean"),
                         pooled=("pooled", "mean"),
                         series_left_out_scale_zero=("series_left_out_scale_zero", "first"),
                         series_left_out_no_scale_pair=("series_left_out_no_scale_pair", "first")).reset_index()
S["budget_capped"] = S.model.isin(DEEP)                      # D49 item 3: 1,000 steps, best-check weights (D50)
S.to_csv(DEV / "scores.csv", index=False)
# lowest median per headline row (F36's ranking rule), over every model scored in the row and over the CPU models only
_lw = []
for kk, g in S[(S.role == "headline") & (S.status == "scored")].groupby(
        ["level", "scope", "set", "variable", "horizon", "version"]):
    g = g.sort_values(["median", "model"])
    cpu = g[~g.model.isin(DEEP)]
    _lw.append(dict(zip(["level", "scope", "set", "variable", "horizon", "version"], kk),
                    models=len(g), lowest=g.model.iloc[0], lowest_median=g["median"].iloc[0],
                    second=g.model.iloc[1], second_median=g["median"].iloc[1],
                    margin=g["median"].iloc[1] - g["median"].iloc[0],
                    lowest_median_sd=g.median_sd.iloc[0], second_median_sd=g.median_sd.iloc[1],
                    lowest_cpu=cpu.model.iloc[0], deep_in_row=bool(g.model.isin(DEEP).any())))
LW = pd.DataFrame(_lw)
LW.to_csv(DEV / "lowest_median.csv", index=False)
PS = pd.DataFrame(rows_ser)
PS = PS.groupby(["model", "variable", "level", "horizon", "version", "scope", "set", "subset", "metric", "series"]).agg(
    value=("value", "mean"), cells=("cells", "first"), seeds=("seed", "nunique")).reset_index()
PS.to_csv(DEV / "per_series.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
# D54: "lowest" or "tied" per headline row. The lowest-median model against the next (second-lowest median): Wilcoxon
# signed-rank across the row's series on the paired per-series values (LightGBM and deep models: seed means),
# two-sided (scipy, zero differences dropped), Holm-adjusted within the row family = one table of one fold (level,
# scope, set, subset, metric; every variable, horizon and version in it). "lowest" if the adjusted p < 0.05 and the
# median paired difference < 0; otherwise "tied". Rows with <= 5 paired series (every aggregate row) are "not tested".
from scipy import stats as _st   # noqa: E402
_lt = []
for r in LW.itertuples():
    sub_, met_ = next((s2, m2) for s2t, s2, m2, ro in row_specs(r.variable) if s2t == r.set and ro == "headline")
    q = PS[(PS.level == r.level) & (PS.scope == r.scope) & (PS.set == r.set) & (PS.subset == sub_)
           & (PS.metric == met_) & (PS.variable == r.variable) & (PS.horizon == r.horizon) & (PS.version == r.version)]
    a = q[q.model == r.lowest].set_index("series").value
    b = q[q.model == r.second].set_index("series").value
    d = (a - b).dropna()
    row = dict(fold="dev", level=r.level, scope=r.scope, set=r.set, subset=sub_, metric=met_, variable=r.variable,
               horizon=r.horizon, version=r.version, lowest=r.lowest, next=r.second, series_paired=len(d),
               median_diff=float(d.median()) if len(d) else np.nan, lowest_better_series=int((d < 0).sum()),
               W=np.nan, p=np.nan, family=f"dev | {r.level} | {r.scope} | {r.set} | {sub_} | {met_}")
    if len(d) > 5 and (d != 0).any():
        w_ = _st.wilcoxon(d.values, alternative="two-sided")
        row.update(W=float(w_.statistic), p=float(w_.pvalue))
    _lt.append(row)
LT = pd.DataFrame(_lt)
LT["family_size"] = LT.groupby("family").p.transform(lambda s: int(s.notna().sum()))
LT["p_holm"] = LT.groupby("family").p.transform(lambda s: pd.Series(holm(s.values), index=s.index))
LT["label"] = np.where(LT.series_paired <= 5, "not tested",
                       np.where((LT.p_holm < 0.05) & (LT.median_diff < 0), "lowest", "tied"))
LT.to_csv(DEV / "lowest_test.csv", index=False)

sel_rows, rt_rows = [], []
for u in units:
    s = u["settings"]
    if not u.get("n_series"):
        continue
    base = dict(family=s["family"], variable=s["variable"], level=s["level"], horizon=s["horizon"],
                version=s["version"], n_series=u["n_series"], n_search=u.get("n_search"))
    rt_rows.append(dict(base, runtime_s=u["runtime_s"],
                        search_s=sum(x["runtime_s"] for x in u.get("search", [])) if s["family"] == "lgbm" else None,
                        refit_s=sum(x["runtime_s"] for x in u.get("refits", [])) if s["family"] == "lgbm" else None))
    if s["family"] == "ridge":
        sel_rows.append(dict(base, selected=u["selected"], selected_value=u["selected_alpha"],
                             own_val_MASE=u["own_val_MASE_all"], at_grid_edge=u["selected_at_grid_edge"]))
    elif s["family"] == "lgbm":
        it = [r["best_iteration"] for r in u["refits"]]
        sel_rows.append(dict(base, selected=u["selected"], selected_value=json.dumps(u["configs"][u["selected"]]),
                             own_val_MASE=float(np.mean([r["own_val_MASE"] for r in u["refits"]])),
                             best_iterations=json.dumps(it),
                             search_best_iterations=json.dumps([x["best_iteration"] for x in u["search"]]),
                             refits_at_round_cap=int(sum(r["at_round_cap"] for r in u["refits"]))))
# deep models: one selection per (family, variable, horizon, version), from the building search; aggregates reuse it
DU = pd.DataFrame([dict(family=u["settings"]["family"], variable=u["settings"]["variable"],
                        level=u["settings"]["level"], horizon=u["settings"]["horizon"],
                        version=u["settings"]["version"], part=u["settings"]["part"], config=u["settings"]["config"],
                        seed=u["settings"]["seed"], n_series=u["settings"]["n_series"],
                        cfg=json.dumps(u["settings"]["cfg"], sort_keys=True), own_val_MASE=u["own_val_MASE"],
                        gpu_s=u["frame_s"] + u["fit_s"] + u["predict_s"], gpu=u["gpu"],
                        improving=bool(u["budget"]["improving"]), best_restored_step=u["best_restored_step"],
                        names=json.dumps(u["names"]) if u.get("names") else None) for u in deep_units])
for g, sj in deep_sel.items():
    fam, k, hz, V = g.split("_")
    d = DU[(DU.family == fam) & (DU.variable == k) & (DU.horizon == hz) & (DU.version == V)]
    ref, srch, agg = d[d.part == "refit"], d[d.part == "search"], d[d.part == "aggregate_refit"]
    assert len(ref) == len(agg) == DEEP_SEEDS and len(srch) == 20 and (ref.config == sj["selected"]).all() \
        and (agg.config == sj["selected"]).all()
    sel_rows.append(dict(family=fam, variable=k, level="building", horizon=hz, version=V,
                         n_series=int(ref.n_series.iloc[0]), n_search=int(srch.n_series.iloc[0]),
                         selected=int(sj["selected"]), selected_value=ref.cfg.iloc[0],
                         own_val_MASE=float(ref.own_val_MASE.mean()),
                         refits_improving=int(ref.improving.sum()),
                         refits_best_at_last_check=int((ref.best_restored_step == 1000).sum()),
                         aggregate_refits_improving=int(agg.improving.sum()),
                         search_improving=int(srch.improving.sum())))
SEL = pd.DataFrame(sel_rows)
if len(SEL):
    same = SEL.groupby(["family", "variable", "level", "horizon"]).selected.nunique().rename("versions_differ")
    SEL = SEL.merge((same > 1).reset_index(), on=["family", "variable", "level", "horizon"])
    SEL["same_across_versions"] = ~SEL.versions_differ
    SEL = SEL.drop(columns="versions_differ")
SEL.to_csv(DEV / "selected.csv", index=False)
RT = pd.DataFrame(rt_rows)
# Runtime outliers: runtime_s is wall time (perf_counter). A LightGBM search configuration or refit seed is flagged
# when it took more than RT_FLAG times the median of the same configuration (seed) in the other versions of the same
# (variable, level, horizon) and the excess is over RT_MIN_EXCESS_S (short aggregate fits differ by their rounds);
# the excess over that median is reported, not removed from runtime_s.
RT_FLAG, RT_MIN_EXCESS_S = 10, 600
_it = []
for u in units:
    s = u["settings"]
    if s["family"] != "lgbm" or not u.get("n_series"):
        continue
    for part in ("search", "refits"):
        for i, x in enumerate(u.get(part, [])):
            _it.append(dict(variable=s["variable"], level=s["level"], horizon=s["horizon"], version=s["version"],
                            part=part, item=i, runtime_s=x["runtime_s"]))
IT = pd.DataFrame(_it)
out_rows = []
for r in IT.itertuples():
    oth = IT[(IT.variable == r.variable) & (IT.level == r.level) & (IT.horizon == r.horizon) & (IT.part == r.part)
             & (IT.item == r.item) & (IT.version != r.version)].runtime_s
    if len(oth) and r.runtime_s > RT_FLAG * oth.median() and r.runtime_s - oth.median() > RT_MIN_EXCESS_S:
        out_rows.append(dict(family="lgbm", variable=r.variable, level=r.level, horizon=r.horizon, version=r.version,
                             part=r.part, item=r.item, runtime_s=round(r.runtime_s, 1),
                             median_other_versions_s=round(oth.median(), 1),
                             excess_s=round(r.runtime_s - oth.median(), 1)))
OUT = pd.DataFrame(out_rows, columns=["family", "variable", "level", "horizon", "version", "part", "item",
                                      "runtime_s", "median_other_versions_s", "excess_s"])
OUT.to_csv(DEV / "runtime_outliers.csv", index=False)
RT = RT.merge(OUT.groupby(["family", "variable", "level", "horizon", "version"]).excess_s.sum()
              .rename("flagged_excess_s").reset_index(), how="left",
              on=["family", "variable", "level", "horizon", "version"])
RT["flagged_excess_s"] = RT.flagged_excess_s.fillna(0.0)
RT.to_csv(DEV / "runtime.csv", index=False)
fam_h = (RT.groupby("family").runtime_s.sum() / 3600).round(3).to_dict()
fam_h_wo = ((RT.groupby("family").runtime_s.sum() - RT.groupby("family").flagged_excess_s.sum()) / 3600).round(3)\
    .to_dict()
# D48: a series a unit left out because its own-version training scale is 0 (or has no pair)
_vs_cache = {}
for u in units:
    st_ = u["settings"]
    if not u.get("dropped"):
        continue
    kk, VV = st_["variable"], st_["version"]
    if (VV, kk) not in _vs_cache:
        _vs_cache[(VV, kk)] = fc.version_series(VV, kk)
    x_, ok_ = _vs_cache[(VV, kk)]
    rr = np.array([ENTITIES.index(n) for n in u["dropped"]])
    m_, n_ = fc.weekly_scale_parts(x_[rr], ok_[rr], TRAIN)
    for n, why in zip(u["dropped"], fc.scale_status(m_, n_)):
        left_out.append(dict(fold="dev", variable=kk, level=st_["level"], series=n, ex=None,
                             reason=f"own-version training scale {why} ({VV})", units=u["key"]))
LO = pd.DataFrame(left_out)
LO = (LO.groupby(["fold", "variable", "level", "series", "reason"], dropna=False)
        .agg(ex=("ex", "first"), units=("units", lambda x: "; ".join(sorted(set(x))))).reset_index())
LO.to_csv(DEV / "series_left_out.csv", index=False)

# deep models: budget (D49 item 3) and GPU time (Colab T4) per family, horizon and part
if len(DU):
    DB = (DU.groupby(["family", "horizon", "part"])
          .agg(fits=("improving", "size"), gpu_h=("gpu_s", lambda x: x.sum() / 3600),
               improving_at_last_check=("improving", "sum"),
               best_at_last_check=("best_restored_step", lambda x: int((x == 1000).sum())),
               gpu=("gpu", lambda x: "; ".join(sorted(set(map(str, x)))))).reset_index())
    # deep refits see the same series as the CPU units of the same variable, level and version (bundle hash, D50 d)
    _cpu_names = {}
    for u in units:
        s = u["settings"]
        if u.get("n_series") and s["family"] == "lgbm":
            _cpu_names[(s["variable"], s["level"], s["horizon"], s["version"])] = sorted(
                str(n) for n in np.load(PRED / f"lgbm_{s['variable']}_{s['level']}_{s['horizon']}_{s['version']}_s0.npz")
                ["names"])
    deep_series_equal_cpu = all(
        sorted(np.load(PRED_DEEP / f"{f}.npz")["names"].astype(str).tolist()) ==
        _cpu_names[(r.variable, r.level, r.horizon, r.version)] for r, f in
        zip(P[P.model.isin(DEEP)].itertuples(), P[P.model.isin(DEEP)].file))
else:
    DB = pd.DataFrame(columns=["family", "horizon", "part", "fits", "gpu_h", "improving_at_last_check",
                               "best_at_last_check", "gpu"])
    deep_series_equal_cpu = None
DB.to_csv(DEV / "deep_budget.csv", index=False)

# D48: E_del_col is reported as coverage first (dev fold = evaluation year 2017; universe buildings)
EDC = pd.read_csv(REPO / "results" / "nb4_forecast" / "edel_split_counts.csv").query("fold == 'dev'")
UC = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_counts.csv").query("fold == 'dev' and level == 'building'")
cov = []
for r in EDC.itertuples():
    uc = UC[UC.variable == r.variable].iloc[0]
    for V in ("V0", "V1", "V2", "V3"):
        n_ser = int(uc[f"ex_present_{V}"])
        status = ("no E_del_col cells" if r.del_col_cells_in_universe == 0 else
                  "no series, not forecastable" if V == "V0" else
                  "series present; accuracy on raw > 0 cells" + ("" if V != "V3" else " (V3 not in the dev loop)"))
        cov.append(dict(fold="dev", eval_year=int(r.eval_year), variable=r.variable, version=V, status=status,
                        buildings=int(r.del_col_buildings_in_universe), cells=int(r.del_col_cells_in_universe),
                        cells_zero=int(r.del_col_cells_in_universe_zero),
                        buildings_positive=int(r.del_col_buildings_in_universe_positive),
                        cells_positive=int(r.del_col_cells_in_universe_positive),
                        buildings_with_series_in_version=n_ser))
COV = pd.DataFrame(cov)
COV.to_csv(DEV / "coverage_E_del_col.csv", index=False)
dc = SS[(SS.set == "E_del_col") & (SS.scope == "V1V2")]
pos = EDC.set_index("variable").del_col_cells_in_universe_positive
summary = dict(tool="tools/nb4_dev_report.py", label="2017 = selection year, not out-of-sample", fold="dev",
               python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
               units=len(units), units_with_series=int(sum(1 for u in units if u.get("n_series"))),
               runtime_h_per_family=fam_h,
               runtime_h_per_family_without_flagged_excess=fam_h_wo,
               runtime_note=f"wall time (perf_counter); items over {RT_FLAG}x the same item's median in the other "
                            f"versions and over {RT_MIN_EXCESS_S} s above it are listed in runtime_outliers.csv "
                            "(excess not removed from runtime_s)",
               runtime_outliers=OUT.to_dict("records"),
               backend=sorted({u.get("backend") for u in units if u.get("backend")}),
               package_versions=[u.get("versions") for u in units if u.get("versions")][-1:],
               deep_joined=DEEP_IN, deep_units=len(deep_units), deep_families=DEEP if DEEP_IN else [],
               deep_label="budget-capped: 1,000 steps, weights of the best validation check (D49 item 3, D50); "
                          "seeds 0-4; Colab T4 GPU time, not comparable with the CPU wall times",
               deep_gpu_h_per_family=(DU.groupby("family").gpu_s.sum() / 3600).round(3).to_dict() if len(DU) else {},
               deep_fits_improving_at_last_check=int(DU.improving.sum()) if len(DU) else None,
               deep_fits_best_at_last_check=int((DU.best_restored_step == 1000).sum()) if len(DU) else None,
               deep_package_versions=sorted({json.dumps(u["versions"], sort_keys=True) for u in deep_units}),
               rows="D48: headline = MASE, median over series, all cells (PV: daytime nMAE, D35); secondary: C "
                    "and H truth > 0 (E_all, E_meas, E_rep), PV MASE on all cells (includes night zeros), E_del_col "
                    "raw > 0 (V1, V2)",
               checks=dict(no_test_year_used=all(u.get("test_years_used", []) == [] for u in units + deep_units),
                           deep_series_equal_cpu_units=deep_series_equal_cpu,
                           deep_cells_equal_lgbm=bool(S[S.model.isin(DEEP)].merge(
                               S[S.model == "lgbm"], on=["variable", "level", "horizon", "version", "scope", "set",
                                                         "subset", "metric"], suffixes=("", "_l"))
                               .pipe(lambda d: ((d.series == d.series_l) & (d.cells == d.cells_l)).all()))
                           if DEEP_IN else None,
                           E_del_col_not_scored_for_V0=bool(not (SS[(SS.set == "E_del_col") & (SS.version == "V0")]
                                                                .series > 0).any()),
                           E_del_col_only_on_positive_raw_cells=bool((dc.subset == "truth>0").all()),
                           E_del_col_positive_cells_match_universe_counts=bool(all(
                               (dc[dc.variable == kk].cells == pos.get(kk, 0)).all() for kk in dc.variable.unique())),
                           left_out_matches_eval_scale_status=bool(sorted(map(tuple, LO[LO.reason.str.startswith(
                               "evaluation")][["variable", "level", "series"]].values.tolist())) == sorted(map(
                               tuple, pd.read_csv(REPO / "results" / "nb4_forecast" / "eval_scale_status.csv").query(
                                   "fold == 'dev'")[["variable", "level", "series"]].values.tolist()))),
                           zero_scale_series_not_scored=bool(not PS.merge(
                               LO[LO.reason.str.startswith("evaluation")][["variable", "level", "series"]],
                               on=["variable", "level", "series"]).shape[0])),
               series_left_out=LO.to_dict("records"),
               E_del_col_coverage=COV.to_dict("records"))
summary["lowest_or_tied_D54"] = [dict(level=lv, set=st, label=lb, rows=int(n)) for (lv, st, lb), n in
                                LT.groupby(["level", "set", "label"]).size().items()]
(DEV / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")

# tables.md: the report as markdown tables; every number is from the frames written above.
MODELS, VARS_ = ["naive_daily", "naive_weekly", "ridge", "lgbm", "nhits", "patchtst"], ["E", "C", "H", "PV"]
SHOW = {"nhits": "nhits (budget-capped)", "patchtst": "patchtst (budget-capped)"}


def _f(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def _cell(r):
    if r is None:
        return "–"
    if r["status"] != "scored":
        return r["status"]
    return f"{_f(r['median'])} ({_f(r['mean'])}; {_f(r['loo_min'])}–{_f(r['loo_max'])})"


md = ["# NB4 development fold: 2017 = selection year, not out-of-sample", "",
      "Generated by `tools/nb4_dev_report.py`. Score cells: median over series (series mean; leave-one-series-out "
      "range of the mean). LightGBM: mean over seeds 0-2. Metric MASE, except PV's headline (daytime nMAE, D35). "
      "Rows follow D48. E_del_cell has no cell in the 2017 universe for any variable (edel_split_counts.csv), so it "
      "has no row."
      + (" N-HiTS (h = 1, day-ahead) and PatchTST (day-ahead), Electricity and Cooling only (D49): mean over seeds 0-4; "
         "budget-capped (1,000 steps, weights of the best validation check; D49 item 3, D50); the aggregates reuse the "
         "building configuration (D49 item 2)." if DEEP_IN else ""), ""]


def score_table(title, q):
    md.extend([f"## {title}", "",
               "| variable | level | scope | horizon | set | subset | metric | model | series | cells | V0 | V1 | V2 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
    g = S[q].copy()
    g["_v"], g["_m"] = g.variable.map(VARS_.index), g.model.map(MODELS.index)
    kk_ = ["variable", "level", "scope", "horizon", "set", "subset", "metric", "model"]
    g = g.sort_values(["_v", "level", "scope", "horizon", "set", "subset", "_m"])
    for kk, grp in g.groupby(kk_, sort=False):
        byv = {r["version"]: r for r in grp.to_dict("records")}
        r0 = next(iter(byv.values()))
        md.append("| " + " | ".join(list(kk[:-1]) + [SHOW.get(kk[-1], kk[-1]), str(int(r0["series"])),
                                                     str(int(r0["cells"]))]
                                    + [_cell(byv.get(V)) for V in ("V0", "V1", "V2")]) + " |")
    md.append("")


score_table("Headline rows", (S.role == "headline") & (S.status == "scored"))
md.extend(["## Lowest median per headline row (lowest_median.csv)", "",
           "Rows: headline, scored; buildings scope V0V1V2, aggregates V0V1V2 and V0V2; one row per version. Counts of "
           "the model with the lowest median (ties: model name order), all models scored in the row.", "",
           "| level | scope | set | rows | lowest median: rows per model | rows with a deep model | rows where a deep "
           "model is lowest |", "|---|---|---|---|---|---|---|"])
for (lv, sc, st), g in LW.groupby(["level", "scope", "set"]):
    cnt = "; ".join(f"{SHOW.get(m, m)} {n}" for m, n in g.lowest.value_counts().items())
    md.append(f"| {lv} | {sc} | {st} | {len(g)} | {cnt} | {int(g.deep_in_row.sum())} | "
              f"{int(g.lowest.isin(DEEP).sum())} |")
md.append("")
md.extend(["## Lowest or tied (D54; lowest_test.csv)", "",
           "The lowest-median model against the next: Wilcoxon signed-rank across series (two-sided), Holm within the "
           "family (one table: level, scope, set, subset, metric), p < 0.05 and a negative median difference = "
           "\"lowest\"; otherwise \"tied\"; <= 5 series (all aggregate rows) = \"not tested\" (ranking only).", "",
           "| level | scope | set | rows | lowest | tied | not tested |", "|---|---|---|---|---|---|---|"])
for (lv, sc, st), g in LT.groupby(["level", "scope", "set"]):
    md.append(f"| {lv} | {sc} | {st} | {len(g)} | {int((g.label == 'lowest').sum())} | "
              f"{int((g.label == 'tied').sum())} | {int((g.label == 'not tested').sum())} |")
md.extend(["", "| variable | horizon | set | version | lowest median | next | series | median difference | p (Holm) "
           "| label |", "|---|---|---|---|---|---|---|---|---|---|"])
for r in LT[(LT.level == "building") & LT.set.isin(["E_meas", "E_all"])].assign(
        _v=lambda d: d.variable.map(VARS_.index)).sort_values(["_v", "horizon", "set", "version"]).itertuples():
    md.append(f"| {r.variable} | {r.horizon} | {r.set} | {r.version} | {SHOW.get(r.lowest, r.lowest)} | "
              f"{SHOW.get(r.next, r.next)} | {r.series_paired} | {r.median_diff:.4f} | {_f(r.p_holm, 4)} | {r.label} |")
md.append("")
score_table("Secondary rows (Heat and Cooling truth > 0; PV MASE on all cells, includes night zeros)",
            (S.role == "secondary") & (S.set != "E_del_col") & (S.status == "scored"))
md.extend(["## E_del_col: coverage first (D48)", "",
           "| variable | version | status | buildings | cells | cells with raw = 0 | buildings with raw > 0 | "
           "cells with raw > 0 | buildings with a series in the version |", "|---|---|---|---|---|---|---|---|---|"])
for r in COV.assign(_v=COV.variable.map(VARS_.index)).sort_values(["_v", "version"]).itertuples():
    md.append(f"| {r.variable} | {r.version} | {r.status} | {r.buildings} | {r.cells} | {r.cells_zero} | "
              f"{r.buildings_positive} | {r.cells_positive} | {r.buildings_with_series_in_version} |")
md.append("")
score_table("E_del_col: accuracy second, cells with raw > 0, V1- and V2-trained models (D48)",
            (S.set == "E_del_col") & (S.status != "no cells"))
md.extend(["## Selected configuration per unit", "",
           "Ridge: grid index (alpha); * = at the edge of the grid. LightGBM: configuration index (refits that hit "
           "the 3,000-round cap, of 3). Seasonal naive: no selection (daily and weekly are both reported). N-HiTS, "
           "PatchTST: configuration index from the building search (building refits still improving at the last check, "
           "of 5); the aggregates reuse it (D49 item 2).", "",
           "| family | variable | level | horizon | V0 | V1 | V2 | same across versions |",
           "|---|---|---|---|---|---|---|---|"])
SELm = SEL.assign(_v=SEL.variable.map(VARS_.index), _f=SEL.family.map(["ridge", "lgbm", "nhits", "patchtst"].index))
for (fam, kv, lv, hz), grp in SELm.sort_values(["_f", "_v", "level", "horizon"]).groupby(
        ["family", "variable", "level", "horizon"], sort=False):
    cs = []
    for V in ("V0", "V1", "V2"):
        rr = grp[grp.version == V]
        if not len(rr):
            cs.append("–")
            continue
        rr = rr.iloc[0]
        cs.append(f"{int(rr.selected)} ({float(rr.selected_value):.3g}){'*' if bool(rr.at_grid_edge) else ''}"
                  if fam == "ridge" else f"{int(rr.selected)} (cap {int(rr.refits_at_round_cap)}/3)"
                  if fam == "lgbm" else f"{int(rr.selected)} (improving {int(rr.refits_improving)}/{DEEP_SEEDS})")
    md.append(f"| {fam} | {kv} | {lv} | {hz} | " + " | ".join(cs)
              + f" | {'yes' if bool(grp.same_across_versions.iloc[0]) else 'no'} |")
_rid, _lgb = SEL[SEL.family == "ridge"], SEL[SEL.family == "lgbm"]
_same = SEL.groupby(["family", "variable", "level", "horizon"]).same_across_versions.first().groupby("family")
md.extend(["", f"Ridge units at the grid edge: {int(_rid.at_grid_edge.astype(bool).sum())} of {len(_rid)}. "
               f"LightGBM refits at the round cap: {int(_lgb.refits_at_round_cap.sum())} of {3 * len(_lgb)}. "
               "Same selection in V0, V1 and V2: " + "; ".join(f"{fam_} {int(v.sum())} of {len(v)}"
                                                                for fam_, v in _same) + ".", ""])
if DEEP_IN:
    md.extend(["## Deep models: step budget and GPU time (D49 item 3; Colab T4)", "",
               "Improving = validation-loss slope over the last 100 steps < 0; best at last check = the restored weights "
               "are those of step 1,000. GPU time = frame + fit + prediction, not comparable with the CPU wall times.",
               "", "| family | horizon | part | fits | improving at the last check | best at the last check | GPU h |",
               "|---|---|---|---|---|---|---|"])
    for r in DB.itertuples():
        md.append(f"| {r.family} | {r.horizon} | {r.part} | {r.fits} | {r.improving_at_last_check} | "
                  f"{r.best_at_last_check} | {r.gpu_h:.2f} |")
    md.extend(["", f"All deep fits: {int(DU.improving.sum())} of {len(DU)} still improving at the last check; "
                   f"{int((DU.best_restored_step == 1000).sum())} of {len(DU)} best at step 1,000; "
                   f"{DU.gpu_s.sum() / 3600:.2f} GPU-hours.", ""])
md.extend(["## Runtime per family (wall time, 8 threads, local CPU)", "",
           "| family | units | recorded h | flagged excess h | without the excess h |", "|---|---|---|---|---|"])
for fam_, grp in RT.groupby("family"):
    md.append(f"| {fam_} | {len(grp)} | {grp.runtime_s.sum() / 3600:.2f} | {grp.flagged_excess_s.sum() / 3600:.2f} | "
              f"{(grp.runtime_s.sum() - grp.flagged_excess_s.sum()) / 3600:.2f} |")
md.append("")
for r in OUT.itertuples():
    md.append(f"Flagged: {r.family} {r.variable} {r.level} {r.horizon} {r.version}, {r.part} item {r.item}: "
              f"{r.runtime_s:.0f} s against a median of {r.median_other_versions_s:.1f} s in the other versions.")
md.extend(["", "## Series left out of MASE (D48)", "", "| variable | level | series | reason | units |",
           "|---|---|---|---|---|"])
for r in LO.itertuples():
    md.append(f"| {r.variable} | {r.level} | {r.series} | {r.reason} | {r.units} |")
(DEV / "tables.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))
print(json.dumps(summary, indent=1, default=str))
