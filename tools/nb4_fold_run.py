"""NB4 folds for the frozen designs (D51, D57): seasonal naives (daily, weekly), LightGBM and Ridge, refitted per fold
with the development fold's settings, and every fitted model saved with its feature pipeline.

Folds (guide §8, D58; the yearly folds of D07 are superseded): "dev" = train 2014-2016, predict 2017 (a REPRODUCTION
of the development refits, the check that gates the test folds); "A" = train 2014-2017, predict 2018-2019; "B" = train
2014-2019, predict 2020-2022. Scores are reported per fold and per test year. TEST FOLDS ARE RUN ONCE (D08): after the
run they are recorded as spent and no setting of these models may change.

Seeds (--seeds, LightGBM only): the refit seeds of the test folds (D58 item 3); the dev fold reproduces the same seeds.
A dev-fold unit finished with more seeds is kept (its other settings must be equal).

Order: every unit's dev fold first, then A, then B for every unit. The dev fold must reproduce the saved
development predictions (data/interim/nb4_dev/pred/) exactly, for every unit and seed; any difference stops the run
before a test year is touched.

Per unit (family, variable, level, horizon, version) and fold, with the development fold's rules (tools/nb4_dev_run.py):
  series: the fold's universe present in the version (universe_series.csv.gz) with an own-version scale on the fold's
          training years; inputs and targets of the version (forecast.version_series, version_weather); arrays cut at
          the last hour of the evaluation year, so no later value enters.
  seasonal naive: the version's value at t - 24 (... t - 168) / t - 168 (... t - 672), else the own-version mean of the
          fold's training years (counted).
  LightGBM: the development fold's selected configuration and, per seed 0-2, the development refit's best iteration as
          the number of rounds (D38 item 7: no early stopping, no evaluation-year target is used in training); features
          of D38 item 3 on the fold's own-version scale; 8 threads, deterministic.
  Ridge (D57): one model per series, the development fold's selected alpha of the D52 grid (logspace(-5, 5, 20));
          Tao terms on the temperature z-scored over the fold's training years, the version's lags and rolling means
          (gaps filled by the seasonal naive, inputs only, D06) and their missing-value flags; columns standardised on
          the series' training rows; the same arithmetic as tools/nb4_dev_run.py (all 20 alphas from one SVD, then the
          selected column), so the dev fold reproduces the development predictions exactly.
Saved per unit and fold: predictions (data/interim/nb4_folds/pred/, kW, the evaluation year), LightGBM boosters
(data/interim/nb4_folds/models/*.txt.gz, LightGBM model text), Ridge models (data/interim/nb4_folds/models/ridge_*.npz:
per series mu, sd, coefficients for every alpha, intercept; own scales; temperature mean and sd) and the feature pipeline in the run JSON
(results/nb4_forecast/folds/runs/: series names in code order, own-version scales, feature names, categorical column,
configuration, rounds, parameters, the naive fallback means, input hash, code hashes), so predictions with other inputs
can be made later without refitting (D53).
Run from the repo root: python -E -P -X utf8 -W ignore tools/nb4_fold_run.py [--families naive,ridge,lgbm]
  [--versions V0,V1,V2] [--folds dev,A,B] [--seeds 0,1,2] [--vars E,C,H,PV] [--levels building,aggregate]
"""
import argparse
import gzip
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
from heew_io import ARCHIVE_SHA256, ENTITIES, NT, YEAR   # noqa: E402
import deep                                              # noqa: E402  (numpy helpers only: snaive_fill)
import forecast as fc                                    # noqa: E402
import injection as inj                                  # noqa: E402
import nb4_models as nbm                                 # noqa: E402  (D52 Ridge grid, fit, predict)

ap = argparse.ArgumentParser()
ap.add_argument("--families", default="naive,lgbm")
ap.add_argument("--versions", default="V0,V1,V2")
ap.add_argument("--folds", default="dev,A,B")
ap.add_argument("--seeds", default="0,1,2", help="LightGBM refit seeds (D58 item 3; V3 control: 0)")
ap.add_argument("--vars", default="E,C,H,PV")
ap.add_argument("--levels", default="building,aggregate")
ap.add_argument("--horizons", default="h1,da")
args = ap.parse_args()

FAMILIES, VERSIONS, FOLDS = args.families.split(","), args.versions.split(","), args.folds.split(",")
VARS, LEVELS, HZ = args.vars.split(","), args.levels.split(","), args.horizons.split(",")
FOLD_SPEC = {"dev": (2016, (2017,)), "A": (2017, (2018, 2019)), "B": (2019, (2020, 2021, 2022))}   # D58
assert all(f in FOLD_SPEC for f in FOLDS) and FOLDS == sorted(FOLDS, key=lambda f: FOLD_SPEC[f][0])
SEEDS, THREADS = [int(s) for s in args.seeds.split(",")], 8
DESIGN = "D51"
DEV_RUNS = REPO / "results" / "nb4_forecast" / "dev" / "runs"
DEV_PRED = REPO / "data" / "interim" / "nb4_dev" / "pred"
WORK = REPO / "data" / "interim" / "nb4_folds"
PRED, MODELS, PROG = WORK / "pred", WORK / "models", WORK / "progress"
RUNS = REPO / "results" / "nb4_forecast" / "folds" / "runs"
for d in (PRED, MODELS, PROG, RUNS):
    d.mkdir(parents=True, exist_ok=True)
U_ALL = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz", dtype={"fold": str})
HOL = inj.holiday_hours()


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


CODE = dict(tool=sha_file(Path(__file__)), forecast=sha_file(REPO / "src" / "forecast.py"),
            nb4_models=sha_file(REPO / "src" / "nb4_models.py"), deep=sha_file(REPO / "src" / "deep.py"))


class Fold:
    def __init__(self, fold: str):
        self.fold = fold
        self.train_end, self.years = FOLD_SPEC[fold]
        self.year = self.years[0]
        assert self.years[0] == self.train_end + 1 and list(self.years) == list(range(self.years[0], self.years[-1] + 1))
        self.TRAIN = (YEAR >= 2014) & (YEAR <= self.train_end)
        self.EVAL = (YEAR >= self.years[0]) & (YEAR <= self.years[-1])
        self.NCUT = int((YEAR <= self.years[-1]).sum())
        self.T0 = int(np.flatnonzero(self.EVAL)[0])
        self.NE = self.NCUT - self.T0
        assert np.flatnonzero(YEAR <= self.years[-1])[-1] == self.NCUT - 1 and self.EVAL[self.T0:self.NCUT].all()
        self.CAL = fc.calendar(HOL)[:self.NCUT]
        self.U = U_ALL[U_ALL.fold == fold]
        self.S = {(p, hz): fc.samples(per, hz) for p, per in (("train", self.TRAIN), ("eval", self.EVAL)) for hz in HZ}
        for hz in HZ:
            tau, lead = self.S[("eval", hz)]
            assert np.array_equal(np.sort(tau + lead), np.arange(self.T0, self.NCUT)), "every evaluation hour once"
            assert (self.S[("train", hz)][0] + self.S[("train", hz)][1]).max() < self.T0


@lru_cache(maxsize=2)
def version_full(k: str, V: str):
    x, ok = fc.version_series(V, k)
    return x, ok, fc.version_weather(V)


def unit_data(F: Fold, k: str, level: str, V: str) -> dict:
    x, ok, w = version_full(k, V)
    x, ok, w = x[:, :F.NCUT], ok[:, :F.NCUT], w[:F.NCUT]
    u = F.U[(F.U.variable == k) & (F.U.level == level) & F.U[f"in_{V}"]]
    names = sorted(u.series)
    rows = np.array([ENTITIES.index(n) for n in names], dtype=int)
    own = fc.weekly_scale(x[rows], ok[rows], F.TRAIN[:F.NCUT])
    keep = np.isfinite(own) & (ok[rows] & F.TRAIN[None, :F.NCUT]).any(1)
    dropped = [n for n, kp in zip(names, keep) if not kp]
    names = [n for n, kp in zip(names, keep) if kp]
    rows, own = rows[keep], own[keep]
    return dict(names=names, rows=rows, own=own, x=x[rows], ok=ok[rows], w=w, dropped=dropped)


def input_hash(D) -> str:
    h = hashlib.sha256(json.dumps(list(D["names"])).encode())
    for a in (D["x"], D["ok"], D["w"], D["own"]):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def save_pred(name, names, P):
    np.savez_compressed(PRED / f"{name}.npz", pred=P.astype(np.float32), names=np.array(names))


def check_dev(name, names, P):
    """dev fold: the prediction must equal the saved development prediction (float32, NaN in the same places)."""
    z = np.load(DEV_PRED / f"{name}.npz")
    ref, new = z["pred"], P.astype(np.float32)
    assert [str(s) for s in z["names"]] == list(names), f"{name}: series differ from the development unit"
    same = ref.shape == new.shape and np.array_equal(np.isnan(ref), np.isnan(new)) and \
        np.array_equal(np.nan_to_num(ref), np.nan_to_num(new))
    if not same:
        d = np.nanmax(np.abs(ref.astype(float) - new)) if ref.shape == new.shape else np.inf
        raise SystemExit(f"STOP: {name}: dev fold does not reproduce the development prediction (max |diff| {d})")
    return True


def dev_unit(fam, k, level, hz, V):
    js = DEV_RUNS / f"{fam}_{k}_{level}_{hz}_{V}.json"
    if not js.exists():
        return None
    return json.loads(js.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------- families
def run_naive(F, k, level, hz, V, D):
    tau, lead = F.S[("eval", hz)]
    t = tau + lead
    fb_mean = np.array([np.nanmean(np.where(D["ok"][i] & F.TRAIN[:F.NCUT], D["x"][i], np.nan))
                        for i in range(len(D["rows"]))])
    out = {}
    for name, (period, kmax) in fc.NAIVE.items():
        f, fb = fc.seasonal_naive(D["x"], period, kmax, t, fb_mean)
        P = np.full((len(D["rows"]), F.NE), np.nan)
        P[:, t - F.T0] = f
        nm = f"{name}_{k}_{level}_{hz}_{V}"
        if F.fold == "dev":
            check_dev(nm, D["names"], P)
        save_pred(f"{nm}_{F.fold}", D["names"], P)
        out[name] = dict(fallback_cells=int(fb.sum()))
    return dict(models=out, pipeline=dict(fallback_mean=fb_mean.tolist()))


def run_lgbm(F, k, level, hz, V, D, dev, key):
    import lightgbm as lgb
    assert lgb.__version__ == "4.6.0", lgb.__version__
    ys = D["x"] / D["own"][:, None]
    NAMES = fc.feature_names(hz)
    CAT = [NAMES.index("series")]
    BASE = dict(feature_pre_filter=False, verbose=-1, max_bin=255, force_row_wise=True, deterministic=True,
                num_threads=THREADS)
    cfg = dev["configs"][dev["selected"]]
    rounds_all = {int(r["seed"]): int(r["best_iteration"]) for r in dev["refits"]}
    assert set(SEEDS) <= set(rounds_all), f"{key}: development refits lack a seed of {SEEDS}"
    rounds = {s: rounds_all[s] for s in SEEDS}
    assert all(1 <= r <= 3000 for r in rounds.values())
    prog_path = PROG / f"{key}.progress.json"
    prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
    if prog.get("input_hash") != D["input_hash"]:
        prog = dict(refits={}, input_hash=D["input_hash"])
    n = len(D["rows"])
    idx = np.arange(n)
    todo = [s for s in SEEDS if str(s) not in prog["refits"]]
    if todo:
        t1 = time.perf_counter()
        tau, lead = F.S[("train", hz)]
        X, t = fc.design(ys, idx, tau, lead, D["w"], F.CAL, hz, series_codes=idx)
        r = np.repeat(idx, len(tau))
        y = ys[idx[r], t].astype(np.float32)
        ok = D["ok"][idx[r], t]
        dtr = lgb.Dataset(X[ok], y[ok], feature_name=NAMES, categorical_feature=CAT, params=BASE, free_raw_data=True)
        dtr.construct()
        n_train_rows = int(ok.sum())
        del X, y, ok, r, t
        tau_e, lead_e = F.S[("eval", hz)]
        Xe, te = fc.design(ys, idx, tau_e, lead_e, D["w"], F.CAL, hz, series_codes=idx)
        re_ = np.repeat(idx, len(tau_e))
        build_s = time.perf_counter() - t1
        for s in todo:
            params = dict(BASE, **cfg, metric="l1", bagging_freq=1, bagging_seed=s, feature_fraction_seed=s)
            t2 = time.perf_counter()
            bst = lgb.train(params, dtr, num_boost_round=rounds[s])
            fit_s = time.perf_counter() - t2
            assert bst.current_iteration() == rounds[s]
            p = bst.predict(Xe, num_iteration=rounds[s])
            P = np.full((n, F.NE), np.nan)
            P[re_, te - F.T0] = p
            nm = f"lgbm_{k}_{level}_{hz}_{V}_s{s}"
            if F.fold == "dev":
                check_dev(nm, D["names"], P * D["own"][:, None])
            save_pred(f"{nm}_{F.fold}", D["names"], P * D["own"][:, None])
            mtxt = bst.model_to_string(num_iteration=rounds[s]).encode("utf-8")
            mp = MODELS / f"{nm}_{F.fold}.txt.gz"
            with gzip.GzipFile(mp, "wb", compresslevel=6, mtime=0) as fh:
                fh.write(mtxt)
            prog["refits"][str(s)] = dict(rounds=rounds[s], fit_s=fit_s, build_s=build_s, n_train_rows=n_train_rows,
                                          model_file=mp.name, model_sha=hashlib.sha256(mtxt).hexdigest()[:16],
                                          dev_reproduced=True if F.fold == "dev" else None)
            prog_path.write_text(json.dumps(prog, indent=1))
            print(f"  {key} seed {s}: {rounds[s]} rounds, {fit_s:.0f} s", flush=True)
        del dtr, Xe
    return dict(selected=dev["selected"], config=cfg, refits=[dict(seed=int(s), **v) for s, v in prog["refits"].items()],
                pipeline=dict(feature_names=NAMES, categorical=CAT, series_codes="index in names", params=dict(
                    BASE, **cfg, metric="l1", bagging_freq=1), seed_params=["bagging_seed", "feature_fraction_seed"],
                    own_scale_rule="mean |y_t - y_{t-168}| over the version's target pairs in the fold's training years",
                    design="forecast.design (D38 item 3)"))


def run_ridge(F, k, level, hz, V, D, dev):
    """D57: Ridge per fold, the development fold's selected alpha; arithmetic of tools/nb4_dev_run.py run_ridge."""
    alphas = nbm.RIDGE_ALPHAS_D52
    assert len(dev["alphas"]) == len(alphas) and np.allclose(dev["alphas"], alphas), "Ridge dev unit not on the D52 grid"
    best = int(dev["selected"])
    n = len(D["rows"])
    ys = D["x"] / D["own"][:, None]
    yf, _ = deep.snaive_fill(ys)                                        # D06: inputs only
    mf = np.where(np.isfinite(ys), 0.0, 1.0)
    temp = pd.Series(D["w"][:, 0]).interpolate(limit_direction="both").to_numpy()
    tr = F.TRAIN[:F.NCUT]
    t_mu, t_sd = np.nanmean(temp[tr]), np.nanstd(temp[tr])
    temp_z = np.zeros(NT)
    temp_z[:F.NCUT] = (temp - t_mu) / (t_sd if t_sd > 0 else 1.0)
    t_sd = float(t_sd if t_sd > 0 else 1.0)
    nl = len(fc.LAGS_ISSUE) + len(fc.LAGS_TARGET) + len(fc.ROLL)
    parts = {}
    for p in ("train", "eval"):
        tau, lead = F.S[(p, hz)]
        XL, _ = fc.design(yf, np.arange(n), tau, lead, D["w"], F.CAL, hz)
        XM, _ = fc.design(mf, np.arange(n), tau, lead, D["w"], F.CAL, hz)
        XL, XM = XL[:, :nl].reshape(n, len(tau), nl), XM[:, :nl].reshape(n, len(tau), nl)
        XM = np.where(np.isfinite(XM), XM, 1.0)
        XL = np.where(np.isfinite(XL), XL, 0.0)
        base = fc.tao_terms(tau + lead, temp_z)
        if hz == "da":
            base = np.column_stack([base, fc.lead_onehot(lead)])
        parts[p] = (XL, XM, base, tau + lead)
    XLt, XMt, Bt, tt = parts["train"]
    XLv, XMv, Bv, tv = parts["eval"]
    preds = np.full((n, F.NE), np.nan, np.float32)
    fitted, n_train_rows = [], []
    t0 = time.perf_counter()
    for i in range(n):
        okt = D["ok"][i, tt]
        X = np.column_stack([Bt[okt], XLt[i][okt], XMt[i][okt]])
        Xv = np.column_stack([Bv, XLv[i], XMv[i]])
        mdl = nbm.ridge_fit(X, ys[i, tt][okt], alphas)
        preds[i, tv - F.T0] = nbm.ridge_predict(mdl, Xv)[:, best]      # (8760, 20) then the selected column, float32
        fitted.append(mdl)
        n_train_rows.append(int(okt.sum()))
    fit_s = time.perf_counter() - t0
    P = preds * D["own"][:, None]
    nm = f"ridge_{k}_{level}_{hz}_{V}"
    if F.fold == "dev":
        check_dev(nm, D["names"], P)
    save_pred(f"{nm}_{F.fold}", D["names"], P)
    M = dict(mu=np.stack([f["mu"] for f in fitted]), sd=np.stack([f["sd"] for f in fitted]),
             coef=np.stack([f["coef"] for f in fitted]), ym=np.array([f["ym"] for f in fitted]))
    mp = MODELS / f"{nm}_{F.fold}.npz"
    np.savez_compressed(mp, names=np.array(D["names"]), own=D["own"], alphas=alphas, selected=best,
                        temp_mu=float(t_mu), temp_sd=t_sd, **M)
    h = hashlib.sha256()
    for a in (M["mu"], M["sd"], M["coef"], M["ym"], D["own"]):
        h.update(np.ascontiguousarray(a).tobytes())
    return dict(alphas=alphas.tolist(), selected=best, selected_alpha=float(alphas[best]), fit_s=fit_s,
                svd_gesvd_series=[nm_ for nm_, f in zip(D["names"], fitted) if f["svd"] != "gesdd"],
                n_columns=int(Bt.shape[1] + 2 * nl), n_train_rows=n_train_rows, model_file=mp.name,
                model_sha=h.hexdigest()[:16], pipeline=dict(temp_mu=float(t_mu), temp_sd=t_sd, temperature="weather column 0, gaps interpolated "
                              "(ends: nearest), z-scored on the fold's training years",
                              columns="Tao terms (forecast.tao_terms; + lead one-hot for da), lags and rolling means "
                              "(forecast.design, first %d columns) on the seasonal-naive-filled inputs, their "
                              "missing-value flags" % nl, standardise="per series on its training rows (nb4_models)",
                              own_scale_rule="mean |y_t - y_{t-168}| over the version's target pairs in the fold's "
                              "training years", prediction="nb4_models.ridge_predict, all alphas, column 'selected'"))


# ------------------------------------------------------------------------------------------------------- loop
VERSIONS_INFO = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
T_START = time.perf_counter()
for fold in FOLDS:
    F = Fold(fold)
    print(f"== fold {fold}: train {F.train_end - 2013} years (2014-{F.train_end}), evaluate "
          f"{'-'.join(str(y) for y in sorted({F.years[0], F.years[-1]}))}", flush=True)
    for fam in FAMILIES:
        for k in VARS:
            for V in VERSIONS:
                for level in LEVELS:
                    for hz in HZ:
                        base = f"{fam}_{k}_{level}_{hz}_{V}"
                        key = f"{base}_{fold}"
                        dev = dev_unit(fam, k, level, hz, V)
                        if dev is None or not dev.get("n_series"):
                            print(f"{key}: no development unit with series; skipped", flush=True)
                            continue
                        # the dev fold keeps the D51 settings (finished units are skipped by their hash); A, B: D58
                        settings = dict(design=DESIGN if fold == "dev" else "D58", family=fam, variable=k,
                                        level=level, horizon=hz, version=V, fold=fold, eval_year=F.year,
                                        train_years=[2014, F.train_end],
                                        seeds=SEEDS if fam == "lgbm" else None, archive=ARCHIVE_SHA256[:16],
                                        dev_settings_hash=dev["settings_hash"], dev_input_hash=dev.get("input_hash"),
                                        selected=dev.get("selected"),
                                        rounds={int(r["seed"]): int(r["best_iteration"]) for r in dev["refits"]
                                                if fold == "dev" or int(r["seed"]) in SEEDS}
                                        if fam == "lgbm" else None)
                        if fold != "dev":
                            settings["eval_years"] = list(F.years)
                        if fam == "ridge":                              # D57; naive/LightGBM settings unchanged
                            settings["ridge_alphas"] = "D52: logspace(-5, 5, 20)"
                        h = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]
                        js = RUNS / f"{key}.json"
                        D = unit_data(F, k, level, V)
                        D["input_hash"] = ih = input_hash(D)
                        old = json.loads(js.read_text()) if js.exists() else {}
                        if old.get("settings_hash") == h and old.get("input_hash") == ih:
                            continue
                        if fold == "dev" and fam == "lgbm" and old.get("input_hash") == ih and \
                                {a: b for a, b in old.get("settings", {}).items() if a != "seeds"} == \
                                json.loads(json.dumps({a: b for a, b in settings.items() if a != "seeds"})) and \
                                set(SEEDS) <= set(old["settings"].get("seeds") or []):
                            continue                                    # D58: dev fold done with more seeds
                        if fold == "dev":
                            assert D["names"] == dev["names"], f"{key}: series differ from the development unit"
                        if not D["names"]:
                            js.write_text(json.dumps(dict(key=key, settings=settings, settings_hash=h, input_hash=ih,
                                                          n_series=0, dropped=D["dropped"]), indent=1))
                            continue
                        t0 = time.perf_counter()
                        print(f"{key}: {len(D['names'])} series", flush=True)
                        if fam == "naive":
                            res = run_naive(F, k, level, hz, V, D)
                        elif fam == "ridge":
                            res = run_ridge(F, k, level, hz, V, D, dev)
                        else:
                            import lightgbm as lgb
                            VERSIONS_INFO["lightgbm"] = lgb.__version__
                            res = run_lgbm(F, k, level, hz, V, D, dev, key)
                        rt = time.perf_counter() - t0
                        js.write_text(json.dumps(dict(
                            key=key, settings=settings, settings_hash=h, input_hash=ih, n_series=len(D["names"]),
                            names=D["names"], own_scale=D["own"].tolist(), dropped=D["dropped"], runtime_s=rt,
                            dev_reproduced=(fold == "dev"), code=CODE, backend=f"local CPU ({platform.processor()}), "
                            f"{THREADS} threads", versions=VERSIONS_INFO,
                            test_years_used=[] if fold == "dev" else list(F.years), **res), indent=1, default=float))
                        print(f"{key}: done in {rt:.0f} s", flush=True)
    print(f"== fold {fold} finished at {time.perf_counter() - T_START:.0f} s", flush=True)
print(f"fold loop finished in {time.perf_counter() - T_START:.0f} s")
