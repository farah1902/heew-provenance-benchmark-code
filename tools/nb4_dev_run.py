"""NB4, DEVELOPMENT FOLD ONLY (train 2014-2016, validate 2017; D07, D38 as accepted with D40-D45): seasonal naive
(daily, weekly), Ridge (Tao's vanilla benchmark terms + lags; D42) and LightGBM, for Electricity, Cooling, Heat and PV
(Tier A/B), building and aggregate level, h = 1 and day-ahead, trained on V0, V1 and V2. Test folds are never run.

A unit = (model family, variable, level, horizon, version). Units run cheapest first (naive, Ridge, LightGBM) and are
skipped when finished with the same settings hash and the same input hash (D47: a hash of the unit's input arrays;
resumable); LightGBM also resumes inside a unit (each search configuration and each refit seed is saved, with the
input hash; progress made on other inputs is set aside as *.stale.json). Every array is cut at 2017-12-31 23:00, so no value of 2018-2022 can enter (checked).

Series (D43): the fold's universe present in the version (universe_series.csv.gz) with an own-version scale.
Search (D40 b, D44): buildings on the fixed 30 % subset, aggregates on all series; the selected configuration is the
one with the lowest series-mean MASE on the version's own 2017 targets (own scale). Seeds (D45): LightGBM refits on
all series with seeds 0-2; Ridge and the naives are deterministic.
- Seasonal naive: the version's input value at t - 24 (daily; else t - 48 ... t - 168) or t - 168 (weekly; else
  t - 336 ... t - 672); else the series' own-version training mean (counted). The daily naive is the same forecast
  for both horizons (every source hour is <= t - 24).
- Ridge (per series): the 292 Tao terms (trend, month, hour x weekday, T, T^2, T^3 and their month and hour
  interactions; T = the version's temperature, gaps interpolated, z-scored on 2014-2016), the 10 lag features of
  LightGBM (D38 item 3) computed on seasonal-naive-filled inputs (D06) with 10 matching missing-share features, and
  the lead as 24 indicators (day-ahead); columns standardised; 20 alphas log-spaced 1e-5 ... 1e5 (D52; was 1e-3 ...
  1e3); the target scaled by the own-version scale; the fitted coefficients are saved (data/interim/nb4_dev/models/).
- LightGBM: as the smoke test (D38 items 3, 7): global per variable x level; 20 configurations; up to 3,000 rounds;
  early stopping after 100 rounds on the version's own 2017 targets (L1); 8 threads.
Outputs: predictions (kW etc., 2017) in data/interim/nb4_dev/pred/ (git-ignored); one JSON per unit in
results/nb4_forecast/dev/runs/. Scores: tools/nb4_dev_report.py.
Run from the repo root: python -E -P -X utf8 tools/nb4_dev_run.py [--families naive,ridge,lgbm] [--quick]
[--stamp-input-hashes] (writes the input hash into finished units that lack one, from the current version files,
and runs nothing; used once, before the D47 rebuild, on the files the units were run on)
(--quick: PV aggregate, 2 configurations, 50 rounds, seed 0, into data/interim/nb4_dev_quick/; a code check.)
D58 LightGBM V3 control ("control: V1 configuration, one seed"): --families lgbm --versions V3 --config-from V1
--seeds 0: no search; the configuration selected for V1 of the same variable, level and horizon; one refit (seed 0)
on all series with early stopping on the version's own 2017 targets, as every other refit; its best iteration is the
number of rounds of the V3 test-fold refits (tools/nb4_fold_run.py).
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import ARCHIVE_SHA256, ENTITIES, GRID, NT, YEAR   # noqa: E402
import deep                                                    # noqa: E402  (numpy helpers only)
import forecast as fc                                          # noqa: E402
import injection as inj                                        # noqa: E402
import nb4_models as nbm                                       # noqa: E402  (D52 Ridge grid, kept models)

ap = argparse.ArgumentParser()
ap.add_argument("--families", default="naive,ridge,lgbm")
ap.add_argument("--vars", default="E,C,H,PV")
ap.add_argument("--levels", default="building,aggregate")
ap.add_argument("--versions", default="V0,V1,V2",
                help="training versions; V3 (C-BDG2) for the LightGBM control of D38 item 11 (D51)")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--config-from", default=None,
                help="D58: LightGBM without search, using the configuration selected for this version (e.g. V1)")
ap.add_argument("--seeds", default="0,1,2", help="LightGBM refit seeds (D58 V3 control: 0)")
ap.add_argument("--stamp-input-hashes", action="store_true",
                help="D47: write the input hash into finished units (and LightGBM progress) without running anything")
ap.add_argument("--dry-run", action="store_true",
                help="D47: list the units that would run (new, or settings / input hash changed) and write "
                     "WORK/rerun_plan.csv; runs nothing")
args = ap.parse_args()

FAMILIES = args.families.split(",")
VARS = args.vars.split(",")
LEVELS, HZ, VERSIONS = args.levels.split(","), ["h1", "da"], args.versions.split(",")
N_CONFIGS, ROUNDS, SEEDS, THREADS = 20, 3000, [int(s) for s in args.seeds.split(",")], 8
CONFIG_FROM = args.config_from
if args.quick:
    VARS, LEVELS, N_CONFIGS, ROUNDS, SEEDS = ["PV"], ["aggregate"], 2, 50, [0]
WORK = REPO / "data" / "interim" / ("nb4_dev_quick" if args.quick else "nb4_dev")
PRED = WORK / "pred"
PROG = WORK / "progress"
MODELS = WORK / "models"                       # D52/D53: fitted Ridge models (coefficients), git-ignored
RUNS = (WORK / "runs") if args.quick else (REPO / "results" / "nb4_forecast" / "dev" / "runs")
for d in (PRED, PROG, RUNS, MODELS):
    d.mkdir(parents=True, exist_ok=True)

TRAIN = (YEAR >= 2014) & (YEAR <= 2016)
VAL = YEAR == 2017
NDEV = int((YEAR <= 2017).sum())                 # arrays are cut here: hours 0 ... 2017-12-31 23:00
T17 = int(np.flatnonzero(VAL)[0])
assert np.flatnonzero(YEAR <= 2017)[-1] == NDEV - 1 and VAL[T17:NDEV].all()
CAL = fc.calendar(inj.holiday_hours())[:NDEV]
U = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz").query("fold == 'dev'")
SUB = pd.read_csv(REPO / "results" / "nb4_forecast" / "search_subsets.csv")
SAMPLES = {(p, hz): fc.samples(per, hz) for p, per in (("train", TRAIN), ("val", VAL)) for hz in HZ}
for hz in HZ:
    tau, lead = SAMPLES[("val", hz)]
    assert np.array_equal(np.sort(tau + lead), np.arange(T17, NDEV)), "every 2017 hour once"
    assert (tau + lead).max() < NDEV and (SAMPLES[("train", hz)][0] + SAMPLES[("train", hz)][1]).max() < T17


@lru_cache(maxsize=2)
def version_data(k: str, V: str):
    x, ok = fc.version_series(V, k)
    w = fc.version_weather(V)
    return x[:, :NDEV], ok[:, :NDEV], w[:NDEV]


def unit_data(k: str, level: str, V: str) -> dict:
    x, ok, w = version_data(k, V)
    u = U[(U.variable == k) & (U.level == level) & U[f"in_{V}"]]
    names = sorted(u.series)
    rows = np.array([ENTITIES.index(n) for n in names])
    own = fc.weekly_scale(x[rows], ok[rows], TRAIN[:NDEV])
    keep = np.isfinite(own) & (ok[rows] & TRAIN[None, :NDEV]).any(1)
    dropped = [n for n, kp in zip(names, keep) if not kp]
    names = [n for n, kp in zip(names, keep) if kp]
    rows, own = rows[keep], own[keep]
    if level == "building":
        s = set(SUB.query("variable == @k and level == 'building' and in_subset").series)
        sub = [n for n in names if n in s]
    else:
        sub = list(names)                                                  # D44
    return dict(names=names, rows=rows, own=own, x=x[rows], ok=ok[rows], w=w, sub=sub, dropped=dropped)


def key_of(fam, k, level, hz, V):
    return f"{fam}_{k}_{level}_{hz}_{V}"


def input_hash(D) -> str:
    """D47: hash of a unit's input arrays (series names, search names, values, target mask, weather, own scale), cut at
    2017-12-31 23:00. A finished unit is rerun only when this hash (or the settings hash) changes."""
    h = hashlib.sha256(json.dumps([list(D["names"]), list(D["sub"])]).encode())
    for a in (D["x"], D["ok"], D["w"], D["own"]):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def settings_hash(d) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save_pred(name, names, P):
    np.savez_compressed(PRED / f"{name}.npz", pred=P.astype(np.float32), names=np.array(names))


def own_val_mase(pred_scaled, ys_val, ok_val):
    """Series-mean MASE (own scale) on the version's own 2017 targets; inputs (n, 8760) in scaled units."""
    e = np.where(ok_val, np.abs(pred_scaled - ys_val), 0.0)
    n = ok_val.sum(1)
    per = np.where(n > 0, e.sum(1) / np.maximum(n, 1), np.nan)
    return float(np.nanmean(per)), per


def to_cols(t):
    return np.asarray(t) - T17


# ---------------------------------------------------------------------------------------------------- families
def run_naive(k, level, hz, V, D):
    tau, lead = SAMPLES[("val", hz)]
    t = tau + lead
    fb_mean = np.array([np.nanmean(np.where(D["ok"][i] & TRAIN[:NDEV], D["x"][i], np.nan)) for i in range(len(D["rows"]))])
    out = {}
    for name, (period, kmax) in fc.NAIVE.items():
        f, fb = fc.seasonal_naive(D["x"], period, kmax, t, fb_mean)
        P = np.full((len(D["rows"]), NDEV - T17), np.nan)
        P[:, to_cols(t)] = f
        save_pred(key_of(name, k, level, hz, V), D["names"], P)
        okv = D["ok"][:, T17:]
        out[name] = dict(fallback_cells=int(fb.sum()),
                         own_val_MASE=own_val_mase(P / D["own"][:, None], D["x"][:, T17:] / D["own"][:, None], okv)[0])
    return out


def ridge_inputs(k, level, hz, V, D):
    ys = D["x"] / D["own"][:, None]
    yf, miss = deep.snaive_fill(ys)                                     # D06: inputs only
    mf = np.where(np.isfinite(ys), 0.0, 1.0)
    temp = pd.Series(D["w"][:, 0]).interpolate(limit_direction="both").to_numpy()
    mu, sd = np.nanmean(temp[TRAIN[:NDEV]]), np.nanstd(temp[TRAIN[:NDEV]])
    temp_z = np.zeros(NT)
    temp_z[:NDEV] = (temp - mu) / (sd if sd > 0 else 1.0)
    return ys, yf, mf, temp_z, float(mu), float(sd if sd > 0 else 1.0)


def run_ridge(k, level, hz, V, D):
    ys, yf, mf, temp_z, t_mu, t_sd = ridge_inputs(k, level, hz, V, D)
    n = len(D["rows"])
    alphas = nbm.RIDGE_ALPHAS_D52                                       # D52 (was fc.RIDGE_ALPHAS, 1e-3 ... 1e3)
    fitted = []
    per_alpha = np.full((n, len(alphas)), np.nan)
    preds = np.full((n, len(alphas), NDEV - T17), np.nan, np.float32)
    parts = {}
    for p in ("train", "val"):
        tau, lead = SAMPLES[(p, hz)]
        XL, t = fc.design(yf, np.arange(n), tau, lead, D["w"], CAL, hz)
        XM, _ = fc.design(mf, np.arange(n), tau, lead, D["w"], CAL, hz)
        nl = len(fc.LAGS_ISSUE) + len(fc.LAGS_TARGET) + len(fc.ROLL)
        XL, XM = XL[:, :nl].reshape(n, len(tau), nl), XM[:, :nl].reshape(n, len(tau), nl)
        XM = np.where(np.isfinite(XM), XM, 1.0)
        XL = np.where(np.isfinite(XL), XL, 0.0)
        base = fc.tao_terms(tau + lead, temp_z)
        if hz == "da":
            base = np.column_stack([base, fc.lead_onehot(lead)])
        parts[p] = (XL, XM, base, tau + lead)
    XLt, XMt, Bt, tt = parts["train"]
    XLv, XMv, Bv, tv = parts["val"]
    t0 = time.perf_counter()
    for i in range(n):
        okt = D["ok"][i, tt]
        X = np.column_stack([Bt[okt], XLt[i][okt], XMt[i][okt]])
        Xv = np.column_stack([Bv, XLv[i], XMv[i]])
        mdl = nbm.ridge_fit(X, ys[i, tt][okt], alphas)                  # = fc.ridge_path, coefficients kept
        P = nbm.ridge_predict(mdl, Xv)                                  # (8760, 20), scaled units
        fitted.append(mdl)
        preds[i][:, to_cols(tv)] = P.T
        okv = D["ok"][i, T17:]
        yv = ys[i, T17:]
        e = np.where(okv[None, :], np.abs(preds[i] - np.nan_to_num(yv)[None, :]), 0.0)
        per_alpha[i] = e.sum(1) / okv.sum() if okv.any() else np.nan
    fit_s = time.perf_counter() - t0
    sub = np.array([nm in set(D["sub"]) for nm in D["names"]])
    search = np.nanmean(per_alpha[sub], axis=0)
    best = int(np.nanargmin(search))
    save_pred(key_of("ridge", k, level, hz, V), D["names"], preds[:, best] * D["own"][:, None])
    np.savez_compressed(MODELS / f"{key_of('ridge', k, level, hz, V)}.npz", names=np.array(D["names"]), own=D["own"],
                        alphas=alphas, selected=best, temp_mu=t_mu, temp_sd=t_sd,
                        mu=np.stack([f["mu"] for f in fitted]), sd=np.stack([f["sd"] for f in fitted]),
                        coef=np.stack([f["coef"] for f in fitted]), ym=np.array([f["ym"] for f in fitted]))
    return dict(alphas=alphas.tolist(), search_MASE_subset=search.tolist(), selected=best,
                selected_alpha=float(alphas[best]), own_val_MASE_all=float(np.nanmean(per_alpha[:, best])),
                n_columns=int(Bt.shape[1] + 2 * XLt.shape[2]), fit_s=fit_s,
                selected_at_grid_edge=bool(best in (0, len(alphas) - 1)))


def run_lgbm(k, level, hz, V, D, key):
    import lightgbm as lgb
    assert lgb.__version__ == "4.6.0", lgb.__version__
    ys = D["x"] / D["own"][:, None]
    NAMES = fc.feature_names(hz)
    CAT = [NAMES.index("series")]
    BASE = dict(feature_pre_filter=False, verbose=-1, max_bin=255, force_row_wise=True, deterministic=True,
                num_threads=THREADS)
    CONFIGS = fc.lgbm_configs(N_CONFIGS, seed=38)
    prog_path = PROG / f"{key}.progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    if prog.get("input_hash") != D["input_hash"]:                       # D47: progress of other inputs is discarded
        if prog_path.exists():
            prog_path.replace(prog_path.with_suffix(".stale.json"))
        prog = dict(search={}, refits={}, input_hash=D["input_hash"])

    def build(idx):
        out = {}
        for p in ("train", "val"):
            tau, lead = SAMPLES[(p, hz)]
            X, t = fc.design(ys, idx, tau, lead, D["w"], CAL, hz, series_codes=np.arange(len(idx)))
            r = np.repeat(np.arange(len(idx)), len(tau))
            out[p] = dict(X=X, y=ys[idx[r], t].astype(np.float32), ok=D["ok"][idx[r], t], r=r, t=t)
        dtr = lgb.Dataset(out["train"]["X"][out["train"]["ok"]], out["train"]["y"][out["train"]["ok"]],
                          feature_name=NAMES, categorical_feature=CAT, params=BASE, free_raw_data=True)
        dva = lgb.Dataset(out["val"]["X"][out["val"]["ok"]], out["val"]["y"][out["val"]["ok"]], reference=dtr,
                          feature_name=NAMES, categorical_feature=CAT)
        dtr.construct(); dva.construct()
        del out["train"]
        return dtr, dva, out["val"]

    def fit(dtr, dva, cfg, seed):
        params = dict(BASE, **cfg, metric="l1", bagging_freq=1, bagging_seed=seed, feature_fraction_seed=seed)
        t1 = time.perf_counter()
        bst = lgb.train(params, dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        return bst, time.perf_counter() - t1

    def val_pred(bst, va, n):
        p = bst.predict(va["X"], num_iteration=bst.best_iteration)
        P = np.full((n, NDEV - T17), np.nan)
        P[va["r"], to_cols(va["t"])] = p
        return P

    n_all = len(D["rows"])
    sub_idx = np.array([i for i, nm in enumerate(D["names"]) if nm in set(D["sub"])])
    okv = D["ok"][:, T17:]
    if CONFIG_FROM:                                                     # D58: no search, the CONFIG_FROM selection
        src = json.loads((RUNS / f"{key_of('lgbm', k, level, hz, CONFIG_FROM)}.json").read_text(encoding="utf-8"))
        best = int(src["selected"])
        assert src["configs"][best] == json.loads(json.dumps(CONFIGS[best], default=float)), "configuration list differs"
    elif len(prog["search"]) < N_CONFIGS:
        t1 = time.perf_counter()
        dtr, dva, va = build(sub_idx)
        build_s = time.perf_counter() - t1
        for i, cfg in enumerate(CONFIGS):
            if str(i) in prog["search"]:
                continue
            bst, rt = fit(dtr, dva, cfg, 0)
            P = val_pred(bst, va, len(sub_idx))
            m, _ = own_val_mase(P, ys[sub_idx, T17:], okv[sub_idx])
            prog["search"][str(i)] = dict(own_val_MASE=m, best_iteration=bst.best_iteration, runtime_s=rt,
                                          build_s=build_s if i == 0 else None)
            prog_path.write_text(json.dumps(prog, indent=1))
            print(f"  {key} config {i}: {m:.4f} it {bst.best_iteration} {rt:.0f} s", flush=True)
        del dtr, dva, va
    if not CONFIG_FROM:
        S = pd.DataFrame([dict(config=int(c), **v) for c, v in prog["search"].items()]).sort_values("config")
        best = int(S.loc[S.own_val_MASE.idxmin(), "config"])
    if len(prog["refits"]) < len(SEEDS):
        t1 = time.perf_counter()
        dtr, dva, va = build(np.arange(n_all))
        build_s = time.perf_counter() - t1
        for s in SEEDS:
            if str(s) in prog["refits"]:
                continue
            bst, rt = fit(dtr, dva, CONFIGS[best], s)
            P = val_pred(bst, va, n_all)
            m, _ = own_val_mase(P, ys[:, T17:], okv)
            save_pred(key_of("lgbm", k, level, hz, V) + f"_s{s}", D["names"], P * D["own"][:, None])
            prog["refits"][str(s)] = dict(own_val_MASE=m, best_iteration=bst.best_iteration, runtime_s=rt,
                                          build_s=build_s, at_round_cap=bool(bst.best_iteration >= ROUNDS - 100))
            prog_path.write_text(json.dumps(prog, indent=1))
            print(f"  {key} refit seed {s}: {m:.4f} it {bst.best_iteration} {rt:.0f} s", flush=True)
    out = dict(configs=CONFIGS, search=[] if CONFIG_FROM else S.to_dict("records"), selected=best,
               refits=[dict(seed=int(s), **v) for s, v in prog["refits"].items()])
    if CONFIG_FROM:
        out.update(config_from=CONFIG_FROM, label=f"control: {CONFIG_FROM} configuration, one seed" if len(SEEDS) == 1
                   else f"control: {CONFIG_FROM} configuration")
    return out


# ---------------------------------------------------------------------------------------------------- loop
VERSIONS_INFO = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
T_START = time.perf_counter()
PLAN = []
for fam in FAMILIES:
    for k in VARS:
        for V in VERSIONS:
            for level in LEVELS:
                for hz in HZ:
                    key = key_of(fam, k, level, hz, V)
                    settings = dict(family=fam, variable=k, level=level, horizon=hz, version=V, configs=N_CONFIGS,
                                    rounds=ROUNDS, seeds=SEEDS if fam == "lgbm" else None, quick=args.quick,
                                    archive=ARCHIVE_SHA256[:16])
                    if fam == "ridge":                                  # D52: the widened grid reruns Ridge only
                        settings["ridge_alphas"] = "D52: logspace(-5, 5, 20)"
                    if fam == "lgbm" and CONFIG_FROM:                   # D58 V3 control; other units unchanged
                        settings.update(config_from=CONFIG_FROM, configs=0, design="D58 control")
                    h = settings_hash(settings)
                    js = RUNS / f"{key}.json"
                    old = json.loads(js.read_text()) if js.exists() else {}
                    D = unit_data(k, level, V)
                    D["input_hash"] = ih = input_hash(D)
                    if args.stamp_input_hashes:                                 # D47: record, run nothing
                        if old.get("settings_hash") == h and "input_hash" not in old:
                            old.update(input_hash=ih, input_hash_stamped_after_run=True)
                            js.write_text(json.dumps(old, indent=1, default=float))
                            print(f"{key}: stamped {ih}", flush=True)
                        pp = PROG / f"{key}.progress.json"
                        if fam == "lgbm" and pp.exists():
                            pg = json.loads(pp.read_text())
                            if "input_hash" not in pg:
                                pg["input_hash"] = ih
                                pp.write_text(json.dumps(pg, indent=1))
                                print(f"{key}: progress stamped {ih}", flush=True)
                        continue
                    if old.get("settings_hash") == h and old.get("input_hash") == ih:
                        PLAN.append(dict(unit=key, family=fam, variable=k, level=level, horizon=hz, version=V,
                                         status="keep", input_hash_old=old.get("input_hash"), input_hash_new=ih))
                        continue
                    PLAN.append(dict(unit=key, family=fam, variable=k, level=level, horizon=hz, version=V,
                                     status="rerun" if old else "new", input_hash_old=old.get("input_hash"),
                                     input_hash_new=ih, n_series_old=old.get("n_series"), n_series_new=len(D["names"])))
                    if args.dry_run:
                        continue
                    if old:
                        print(f"{key}: rerun (input hash {old.get('input_hash')} -> {ih})", flush=True)
                    if not D["names"]:
                        js.write_text(json.dumps(dict(key=key, settings=settings, settings_hash=h, input_hash=ih,
                                                      n_series=0, dropped=D["dropped"]), indent=1))
                        continue
                    t0 = time.perf_counter()
                    print(f"{key}: {len(D['names'])} series, search {len(D['sub'])}", flush=True)
                    if fam == "naive":
                        res = run_naive(k, level, hz, V, D)
                    elif fam == "ridge":
                        res = run_ridge(k, level, hz, V, D)
                    else:
                        import lightgbm as lgb
                        VERSIONS_INFO["lightgbm"] = lgb.__version__
                        res = run_lgbm(k, level, hz, V, D, key)
                    rt = time.perf_counter() - t0
                    js.write_text(json.dumps(dict(key=key, settings=settings, settings_hash=h, input_hash=ih,
                                                  n_series=len(D["names"]), n_search=len(D["sub"]),
                                                  names=D["names"], search_names=D["sub"], dropped=D["dropped"],
                                                  runtime_s=rt, backend=f"local CPU ({platform.processor()}), "
                                                  f"{THREADS} threads", versions=VERSIONS_INFO,
                                                  test_years_used=[], **res), indent=1, default=float))
                    print(f"{key}: done in {rt:.0f} s", flush=True)
if args.dry_run:
    pl = pd.DataFrame(PLAN)
    pl.to_csv(WORK / "rerun_plan.csv", index=False)
    print(pl.groupby(["family", "status"]).size().to_string())
    print(pl[pl.status != "keep"].unit.tolist())
print(f"loop finished in {time.perf_counter() - T_START:.0f} s")
