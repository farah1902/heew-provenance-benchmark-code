"""Generate the NB4 notebooks (forecasting, guide §8, §12; design D38, proposed). Edit this file, never the notebooks.

Stages:
  --stage smoke   notebooks/NB4_smoke.ipynb: LightGBM only, Electricity, building level, h = 1, trained on V0 and on
                  V1, DEVELOPMENT FOLD ONLY (train 2014-2016, validate 2017). 20 configurations selected on each
                  version's own 2017 targets (MASE), then the selected configuration with seeds 0-4. Scores on 2017:
                  E^all (published targets), E^meas, E^rep and E^del (raw targets; D34). Test folds 2018-2022 are
                  never touched (D08).
Run (from the repository root):
  python -E -P -X utf8 tools/make_nb4_forecast.py --stage smoke
  python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB4_smoke.ipynb --ExecutePreprocessor.timeout=21600
Needs data/versions/ from NB2 and results/nb3_injection/ is not used.
"""
import argparse
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=("smoke",), default="smoke")
STAGE = ap.parse_args().stage
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# NB4 — Forecasting, smoke test on the development fold

Guide §8 (forecasting setup), §7 (versions, evaluation sets), §12 (MASE, Eq. 7); D06 (inputs with missing values),
D08 (test folds run once), D34 (E^rep and E^del scored against raw for every training version); design **D38
(proposed)**.

**Scope:** LightGBM only; Electricity; building level; h = 1; trained on **V0** (published) and on **V1**
(raw-masked); **development fold only**: train 2014–2016, validate 2017. **Test folds 2018–2022 are not used:** no
value of 2018–2022 enters any feature, target or score (checked).

**Protocol (D38):** each version supplies its own inputs and targets (V0: published, −1 → NaN; V1: present raw-masked
cells), its own weather (perfect forecast) and its own per-series scale. One global LightGBM model over the buildings.
20 configurations (the same list for both versions), each trained with early stopping on the version's own 2017
targets; the configuration with the lowest series-mean MASE on the version's own 2017 targets (version-own scale) is
selected, then refitted with seeds 0–4. Scores on 2017 against the guide's MASE scale (M = 1 pairs, 2014–2016, the same
for every version).

**Outputs:** `results/nb4_forecast/smoke_configs.csv`, `smoke_search.csv`, `smoke_scores.csv`, `smoke_scores_pooled.csv`,
`smoke_per_series.csv.gz`, `smoke_summary.json`.
""")

code(r"""
import json, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "heew_io.py").exists())
sys.path.insert(0, str(REPO / "src"))
from heew_io import load_energy, BN, BN_ROWS, GRID, NT, YEAR, ARCHIVE_SHA256
import versions as vs, injection as inj, forecast as fc

assert lgb.__version__ == "4.6.0", lgb.__version__                  # pinned (requirements.txt)
OUT = REPO / "results" / "nb4_forecast"; OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time(); CHECKS = {}
K, LEVEL, HORIZON, VERSIONS = "E", "building", "h1", ["V0", "V1"]
TRAIN = (YEAR >= 2014) & (YEAR <= 2016); VAL = YEAR == 2017
TEST_YEARS = (YEAR >= 2018)                                          # never used (D08)
SEEDS = [0, 1, 2, 3, 4]; N_CONFIGS = 20; THREADS = 8
print("archive", ARCHIVE_SHA256[:12], "| lightgbm", lgb.__version__, "| variable", K, LEVEL, HORIZON, VERSIONS)
""")

md(r"""
## 1. Truth, evaluation sets and the scoring scale (guide §7, Eq. 7; D30, D34)
Building cells of 2017. **E^all:** published value present and not −1; truth = published value. **E^meas:** M = 1;
truth = raw. **E^rep:** code 3 minus R5 cells; truth = raw. **E^del:** code 4; truth = raw. **Scoring scale:** mean
|r_t − r_{t−168}| over the building's M = 1 pairs with t in 2014–2016 (no fallback; buildings without it are not
scored).
""")

code(r"""
RAW_B = load_energy("raw")[K][BN_ROWS]
FL = vs.load_version("flags", K)
R5 = vs.load_version("V2", K)["r5_outlier"]
PUB_B = vs.load_version("V0", K)["value"][vs.N_AGG:]
SETS = {"E_all": (~np.isnan(PUB_B)) & (PUB_B != -1), "E_meas": FL["M"], "E_rep": vs.rep_cells(FL["m"], R5),
        "E_del": FL["m"] == 4}
TRUTH = {"E_all": PUB_B, "E_meas": RAW_B, "E_rep": RAW_B, "E_del": RAW_B}
SCORE_SCALE = fc.weekly_scale(RAW_B, FL["M"], TRAIN)
CHECKS["meas_truth_equals_published"] = bool(np.allclose(RAW_B[FL["M"]], PUB_B[FL["M"]], atol=1e-6))
pd.DataFrame([dict(set=s, cells_2017=int((c[:, VAL]).sum()), buildings_2017=int(c[:, VAL].any(1).sum())) for s, c in SETS.items()]
             + [dict(set="buildings_with_scoring_scale", cells_2017=np.nan, buildings_2017=int(np.isfinite(SCORE_SCALE).sum()))])
""")

md(r"""
## 2. Versions: values, targets, weather, own scales, scope
A building is in a version's scope when it has a target and an own scale in 2014–2016. Buildings outside the scope of
either version are left out of the comparison (counted); every score below is on the buildings in both scopes.
""")

code(r"""
HOL = inj.holiday_hours(); CAL = fc.calendar(HOL)
VD = {}
for V in VERSIONS:
    x, ok = fc.version_series(V, K)
    xb, okb = x[vs.N_AGG:], ok[vs.N_AGG:]
    sc = fc.weekly_scale(xb, okb, TRAIN)
    scope = np.isfinite(sc) & (okb & TRAIN[None, :]).any(1)
    VD[V] = dict(x=xb, ok=okb, scale=sc, scope=scope, weather=fc.version_weather(V))
SCOPE = np.logical_and.reduce([VD[V]["scope"] for V in VERSIONS])
ROWS = np.flatnonzero(SCOPE)
CHECKS["scope_rows_have_scoring_scale"] = bool(np.isfinite(SCORE_SCALE[ROWS]).all())
pd.DataFrame([dict(version=V, buildings_in_scope=int(VD[V]["scope"].sum()),
                   train_targets=int((VD[V]["ok"] & TRAIN[None, :])[ROWS].sum()),
                   val_targets=int((VD[V]["ok"] & VAL[None, :])[ROWS].sum()),
                   weather_missing_share_train=float(np.isnan(VD[V]["weather"][TRAIN]).mean())) for V in VERSIONS]
             + [dict(version="both", buildings_in_scope=len(ROWS))])
""")

md(r"""
## 3. Features (D38): h = 1
Per sample (building, hour t): y at t−1 … t−4; y at t−24, t−48, t−168, t−336; means of the 24 h and 168 h ending at
t−1; the version's weather at t; hour, weekday, month, US federal holiday at t; the building index (categorical). y and
the target are divided by the building's own-version scale. Training rows: t in 2014–2016 with a version target.
Validation rows: t in 2017 with a version target (early stopping and selection). Prediction: every 2017 hour.
""")

code(r"""
NAMES = fc.feature_names(HORIZON)
CAT = [NAMES.index("series")]

def build(V):
    d = VD[V]
    ys = d["x"] / d["scale"][:, None]
    out = {}
    for name, period in (("train", TRAIN), ("val", VAL)):
        tau, lead = fc.samples(period, HORIZON)
        X, t = fc.design(ys, ROWS, tau, lead, d["weather"], CAL, HORIZON, series_codes=np.arange(len(ROWS)))
        r = np.repeat(np.arange(len(ROWS)), len(tau))
        y = ys[ROWS[r], t]; ok = d["ok"][ROWS[r], t]
        out[name] = dict(X=X, y=y.astype(np.float32), ok=ok, r=r, t=t)
    CHECKS[f"{V}_no_feature_or_target_from_test_years"] = bool(
        not TEST_YEARS[out["train"]["t"]].any() and not TEST_YEARS[out["val"]["t"]].any()
        and int(out["val"]["t"].max()) < int(np.flatnonzero(TEST_YEARS)[0]))
    return out

t1 = time.time()
DATA = {V: build(V) for V in VERSIONS}
print("features built in", round(time.time() - t1), "s;",
      {V: (int(DATA[V]["train"]["ok"].sum()), int(DATA[V]["val"]["ok"].sum())) for V in VERSIONS}, "train/val rows")
""")

md(r"""
## 4. The 20 configurations (D38) and the search on each version's own 2017 targets
Configuration 0 is a fixed reference; 1–19 are drawn once (NumPy seed 38) from the space: learning rate log-uniform
[0.02, 0.2]; num_leaves {31, 63, 127, 255}; min_data_in_leaf {20, 50, 100, 200, 500}; feature_fraction U[0.5, 1];
bagging_fraction U[0.5, 1] (every iteration); lambda_l2 log-uniform [1e-3, 10]; objective {l2, l1}. Up to 3,000
rounds, early stopping after 100 rounds without gain in validation L1. Selection: lowest series-mean MASE on the
version's own 2017 targets with the version's own scale (what a user of that version could compute). Seed 0.
""")

code(r"""
CONFIGS = fc.lgbm_configs(N_CONFIGS, seed=38)
pd.DataFrame(CONFIGS).to_csv(OUT / "smoke_configs.csv", index_label="config")

BASE = dict(feature_pre_filter=False, verbose=-1, max_bin=255, force_row_wise=True, deterministic=True, num_threads=THREADS)
DSETS, DSET_S = {}, {}
for V in VERSIONS:                       # binned once per version, reused by every configuration and seed
    t1 = time.time()
    tr, va = DATA[V]["train"], DATA[V]["val"]
    dtr = lgb.Dataset(tr["X"][tr["ok"]], tr["y"][tr["ok"]], feature_name=NAMES, categorical_feature=CAT, params=BASE,
                      free_raw_data=True)
    dva = lgb.Dataset(va["X"][va["ok"]], va["y"][va["ok"]], reference=dtr, feature_name=NAMES, categorical_feature=CAT)
    dtr.construct(); dva.construct()
    DSETS[V] = (dtr, dva); DSET_S[V] = round(time.time() - t1, 1)
    del tr["X"], tr["y"]                 # training features are no longer needed
print("datasets built (s):", DSET_S)

def fit(V, cfg, seed):
    dtr, dva = DSETS[V]
    params = dict(BASE, **cfg, metric="l1", bagging_freq=1, bagging_seed=seed, feature_fraction_seed=seed)
    t1 = time.time()
    bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    return bst, time.time() - t1

def own_val_mase(V, bst):
    va = DATA[V]["val"]
    p = bst.predict(va["X"], num_iteration=bst.best_iteration)
    e = np.abs(p - va["y"])
    df = pd.DataFrame(dict(r=va["r"][va["ok"]], e=e[va["ok"]]))
    return float(df.groupby("r").e.mean().mean()), p

rows_s, BEST = [], {}
for V in VERSIONS:
    for i, cfg in enumerate(CONFIGS):
        bst, rt = fit(V, cfg, 0)
        m, p = own_val_mase(V, bst)
        rows_s.append(dict(version=V, config=i, own_val_MASE=m, best_iteration=bst.best_iteration, runtime_s=round(rt, 1)))
        print(V, i, round(m, 4), bst.best_iteration, round(rt), "s", flush=True)
        if V not in BEST or m < BEST[V]["m"]:
            BEST[V] = dict(m=m, config=i, bst=bst)
SEARCH = pd.DataFrame(rows_s); SEARCH.to_csv(OUT / "smoke_search.csv", index=False)
print({V: (BEST[V]["config"], round(BEST[V]["m"], 4)) for V in VERSIONS})
""")

md(r"""
## 5. Selected configuration, seeds 0–4, predictions for 2017
""")

code(r"""
PRED, RT = {}, []
for V in VERSIONS:
    cfg = CONFIGS[BEST[V]["config"]]
    for s in SEEDS:
        if s == 0:
            bst, rt = BEST[V]["bst"], float(SEARCH[(SEARCH.version == V) & (SEARCH.config == BEST[V]["config"])].runtime_s.iloc[0])
        else:
            bst, rt = fit(V, cfg, s)
        va = DATA[V]["val"]
        p = bst.predict(va["X"], num_iteration=bst.best_iteration) * VD[V]["scale"][ROWS][va["r"]]
        P = np.full((len(BN), NT), np.nan)
        P[ROWS[va["r"]], va["t"]] = p
        PRED[(V, s)] = P
        RT.append(dict(version=V, seed=s, config=BEST[V]["config"], best_iteration=bst.best_iteration, runtime_s=round(rt, 1)))
        print(V, "seed", s, "done", round(rt), "s", flush=True)
RTD = pd.DataFrame(RT)
CHECKS["predictions_cover_2017_scope"] = all(np.isfinite(PRED[(V, 0)][ROWS][:, VAL]).all() for V in VERSIONS)
CHECKS["no_prediction_outside_2017"] = all(not np.isfinite(PRED[(V, 0)][:, ~VAL]).any() for V in VERSIONS)
RTD
""")

md(r"""
## 6. Scores on 2017 (guide Eq. 7; D34)
Per version × seed × set: series-mean MASE (buildings with ≥ 1 cell of the set), median over buildings, cell-pooled
scaled MAE; on the buildings in both scopes. E^rep and E^del are scored against raw for both versions (D34).
""")

code(r"""
rows, per = [], []
for (V, s), P in PRED.items():
    for name, cells in SETS.items():
        c = np.zeros_like(cells); c[ROWS] = cells[ROWS]; c[:, ~VAL] = False
        r = fc.mase_table(P, TRUTH[name], c, SCORE_SCALE)
        ps = r.pop("per_series")
        rows.append(dict(version=V, seed=s, set=name, **r))
        if s == 0:
            per += [dict(version=V, set=name, building=BN[i], MASE=ps[i]) for i in ROWS if np.isfinite(ps[i])]
SC = pd.DataFrame(rows); SC.to_csv(OUT / "smoke_scores.csv", index=False)
pd.DataFrame(per).to_csv(OUT / "smoke_per_series.csv.gz", index=False, compression="gzip")
POOL = SC.groupby(["version", "set"]).agg(series=("series", "first"), cells=("cells", "first"),
                                          MASE_mean=("MASE_series_mean", "mean"), MASE_sd=("MASE_series_mean", "std"),
                                          MASE_median_mean=("MASE_series_median", "mean"),
                                          pooled_mean=("scaled_MAE_pooled", "mean"), pooled_sd=("scaled_MAE_pooled", "std")).reset_index()
POOL.to_csv(OUT / "smoke_scores_pooled.csv", index=False)
POOL.round(4)
""")

code(r"""
RUN = RTD.merge(SEARCH.groupby("version").runtime_s.agg(search_total_s="sum", search_mean_s="mean").reset_index(), on="version")
S = dict(notebook="NB4_smoke (development fold)", python=platform.python_version(), numpy=np.__version__,
         pandas=pd.__version__, lightgbm=lgb.__version__, archive_sha256=ARCHIVE_SHA256, threads=THREADS,
         runtime_s=round(time.time() - T0, 1), variable=K, level=LEVEL, horizon=HORIZON, versions=VERSIONS,
         train_years=[2014, 2016], validation_year=2017, test_folds_used=[], buildings_scored=len(ROWS),
         buildings_out_of_scope=[BN[i] for i in np.flatnonzero(~SCOPE)], selected={V: BEST[V]["config"] for V in VERSIONS},
         dataset_build_s=DSET_S, runtime_per_fit=RTD.to_dict("records"), search_runtime_s=SEARCH.groupby("version").runtime_s.sum().to_dict(),
         checks=CHECKS, scores=POOL.to_dict("records"))
(OUT / "smoke_summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8")
assert all(CHECKS.values()), {k: v for k, v in CHECKS.items() if not v}
print("NB4 smoke done;", len(CHECKS), "checks true; runtime", round(time.time() - T0), "s")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"}})
path = REPO / "notebooks" / "NB4_smoke.ipynb"
nbf.write(nb, path)
print("wrote", path.relative_to(REPO), len(cells), "cells")
