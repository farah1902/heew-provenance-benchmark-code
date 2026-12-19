"""D53: version effect = training effect + input effect, from predictions with swapped inputs (no refit).

For a model trained on version A and fed the inputs of version B, S(A, B) = its score (median over series). For V1 (and
V2) against V0: total = S(V1, V1) - S(V0, V0). Headline (D56, symmetric; sums exactly to the total):
  training = 1/2 [S(V1, V0) - S(V0, V0)] + 1/2 [S(V1, V1) - S(V0, V1)]
  input    = 1/2 [S(V0, V1) - S(V0, V0)] + 1/2 [S(V1, V1) - S(V1, V0)]
Also the one-order versions (D53): training with V0 inputs S(V1, V0) - S(V0, V0), training with V1 inputs
S(V1, V1) - S(V0, V1), input on the V0 model S(V0, V1) - S(V0, V0), input on the V1 model S(V1, V1) - S(V1, V0), and
the interaction = total - (training with V0 inputs) - (input on the V0 model), as F40.

Models (the saved fits; nothing is refitted):
  seasonal naives  the fold runner's run JSON (results/nb4_forecast/folds/runs/naive_*_<fold>.json): series names and
                   the fallback means of A's training years; B's values at t - 24 ... / t - 168 ...
  Ridge            data/interim/nb4_dev/models/ridge_*.npz (D52): per series the standardisation, coefficients, selected
                   alpha, temperature z-score and own-version scale of A
  LightGBM         the fold runner's boosters (data/interim/nb4_folds/models/lgbm_*_s<seed>_<fold>.txt.gz) and run JSON
                   (names in code order, own-version scales, rounds per seed)
Inputs of B (D53 a, b): B's load values (every lag and rolling mean, the Ridge seasonal-naive input fill and mask) and
B's weather, through A's pipeline: A's own-version scale, A's series codes, A's temperature z-score, A's fallback mean.
Series: those of A present in B's unit; the decomposition uses scope V0V1V2 (series in the V0, V1 and V2 units of the
model), so the four scores of an effect share their series. Check (D53 d): S(A, A) from this code reproduces the saved
prediction of every unit and seed exactly (float32), else the unit stops with an error.
Scoring: tools/nb4_dev_report.py's (src/nb4_scoring.py), headline rows of E^all, E^meas and E^rep (D48: MASE, all
cells; PV daytime nMAE), guide scale; LightGBM per seed 0-1 (D58), then the mean of the medians.
Development fold: predictions and scores ("selection year": 2017 selected the configurations). Test folds A and B
(D64): --fold A|B --predict-only writes the swapped predictions and the reproduction check (S(A, A) = the saved fold
prediction) and NO score; tools/nb5_analysis.py scores them in the D60 pass (decomposition.csv). Ridge models of the
test folds: data/interim/nb4_folds/models/ridge_*_<fold>.npz (D57); LightGBM boosters and naive JSONs per fold. Units whose saved model is not there yet are listed as pending. Outputs are merged: the units run now replace their
earlier rows, the others are kept (so LightGBM can be added when its boosters exist); --decompose-only recomputes the
decomposition from scores.csv.
Outputs: results/nb4_forecast/version_effect/<fold>/scores.csv (every S(A, B) and seed), decomposition.csv,
reproduction.csv, naive_fallback.csv, checks.json; swapped predictions in data/interim/nb4_version_effect/pred/ (git-ignored).
D69 (2026-12-15, the author; compute-driven, no score seen): on folds A and B (--predict-only) the swapped predictions
written after D69 hold only the cells they are scored on: E^rep and E^del-cell in full + the fixed 10 % cell sample
(src/cell_sample.py) for E^meas and E^all; NaN elsewhere (key cells = "d69" in the file). LightGBM predicts only those
rows; the naives and Ridge are computed on every cell and masked (exact). The S(A, A) check compares on the same
cells. --full-rows restores every cell. Files written before D69 (every cell) are scored on the same sample by NB5.
Run from the repo root: python -E -P -X utf8 -W ignore tools/nb4_version_effect.py [--families naive,ridge,lgbm]
  [--threads 4]
"""
import argparse
import gzip
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import ENTITIES, YEAR   # noqa: E402
import cell_sample as cs             # noqa: E402
import deep                          # noqa: E402
import forecast as fc                # noqa: E402
import injection as inj              # noqa: E402
import nb4_models as nbm             # noqa: E402
from nb4_scoring import eval_sets, per_series, row_specs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="dev", choices=["dev", "A", "B"])
ap.add_argument("--predict-only", action="store_true",
                help="D64: swapped predictions and the reproduction check only, no score (required for folds A, B)")
ap.add_argument("--families", default="naive,ridge,lgbm")
ap.add_argument("--vars", default="E,C,H,PV")
ap.add_argument("--levels", default="building,aggregate")
ap.add_argument("--horizons", default="h1,da")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--seeds", default="0,1", help="LightGBM seeds (D58: 0,1; D68: folds A and B with seed 0 only)")
ap.add_argument("--out", default=None, help="another output folder (code checks); default results/.../<fold>")
ap.add_argument("--full-rows", action="store_true", help="D69 off: predict every test-year cell")
ap.add_argument("--d69-compare", action="store_true",
                help="D69 gate (with --out <scratch>): compare each new swap file with the saved full-row file of the "
                     "same name on the D69 cells; writes <out>/d69_gate.json")
ap.add_argument("--decompose-only", action="store_true",
                help="no prediction: recompute decomposition.csv and checks.json from the saved scores.csv")
args = ap.parse_args()

FOLD = args.fold
if FOLD != "dev" and not args.predict_only:
    raise SystemExit("D60/D64: test folds A and B take --predict-only here (no score before the D60 pass)")
FOLD_SPEC = {"dev": (2017,), "A": (2018, 2019), "B": (2020, 2021, 2022)}        # D58, as tools/nb4_fold_run.py
EVAL_YEARS = FOLD_SPEC[FOLD]
YEAR_EVAL = EVAL_YEARS[0]
VERSIONS, SEEDS = ["V0", "V1", "V2"], [int(x) for x in args.seeds.split(",")]   # LightGBM seeds 0-1: the D58 test
                                                        # design (no seed-2 refit after D58); D68: seed 0 on A and B
PAIRS = [("V0", "V0"), ("V1", "V1"), ("V2", "V2"), ("V1", "V0"), ("V2", "V0"), ("V0", "V1"), ("V0", "V2")]
SETS3 = ["E_all", "E_meas", "E_rep"]
TRAIN = (YEAR >= 2014) & (YEAR <= YEAR_EVAL - 1)
EVAL = np.isin(YEAR, EVAL_YEARS)
NCUT = int((YEAR <= EVAL_YEARS[-1]).sum())
T0 = int(np.flatnonzero(EVAL)[0])
NE = NCUT - T0
CAL = fc.calendar(inj.holiday_hours())[:NCUT]
SAMP = {hz: fc.samples(EVAL, hz) for hz in ("h1", "da")}
FRUNS = REPO / "results" / "nb4_forecast" / "folds" / "runs"
DEV_PRED = REPO / "data" / "interim" / "nb4_dev" / "pred"
RIDGE_MODELS = REPO / "data" / "interim" / ("nb4_dev" if FOLD == "dev" else "nb4_folds") / "models"
RSUF = "" if FOLD == "dev" else f"_{FOLD}"                  # test-fold Ridge models carry the fold (D57)
FOLD_PRED = REPO / "data" / "interim" / "nb4_folds" / "pred"
BOOSTERS = REPO / "data" / "interim" / "nb4_folds" / "models"
OUT = Path(args.out) if args.out else REPO / "results" / "nb4_forecast" / "version_effect" / FOLD
SWAP = (OUT / "pred") if args.out else REPO / "data" / "interim" / "nb4_version_effect" / "pred"
for d in (OUT, SWAP):
    d.mkdir(parents=True, exist_ok=True)
D69 = FOLD in ("A", "B") and args.predict_only and not args.full_rows
_E69: dict = {}


def d69_cells(k, level, names):
    """D69: (len(names), NE) bool = E^rep | E^del-cell | the fixed 10 % sample of (fold, variable, level)."""
    key = (k, level, tuple(names))
    if key not in _E69:
        if not any(kk[:2] == (k, level) for kk in _E69):
            _E69.clear()
        E = eval_sets(k, level, years=EVAL_YEARS, train_end=YEAR_EVAL - 1)
        assert E["sets"]["E_rep"].shape[1] == NE
        r = np.array([E["row"][n] for n in names])
        _E69[key] = E["sets"]["E_rep"][r] | E["sets"]["E_del_cell"][r] | cs.rows_for(FOLD, k, level, names)
    return _E69[key]


@lru_cache(maxsize=3)
def version_full(k, V):
    x, ok = fc.version_series(V, k)
    return x[:, :NCUT], fc.version_weather(V)[:NCUT]


def inputs_of(k, B, names_A, names_B):
    """B's load values aligned to A's series (NaN rows where B has no such series) and B's weather."""
    x, w = version_full(k, B)
    inB = np.array([n in set(names_B) for n in names_A])
    xa = np.full((len(names_A), NCUT), np.nan)
    rows = np.array([ENTITIES.index(n) for n in names_A], dtype=int)
    xa[inB] = x[rows[inB]]
    return xa, w, inB


def same32(ref, new):
    ref, new = np.asarray(ref, np.float32), np.asarray(new, np.float32)
    return ref.shape == new.shape and np.array_equal(np.isnan(ref), np.isnan(new)) and \
        np.array_equal(np.nan_to_num(ref), np.nan_to_num(new))


def fold_json(fam, k, level, hz, V):
    p = FRUNS / f"{fam}_{k}_{level}_{hz}_{V}_{FOLD}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------------------------------------- predictors
def predict_naive(k, level, hz, A, B, names_B):
    j = fold_json("naive", k, level, hz, A)
    names = j["names"]
    xa, _, inB = inputs_of(k, B, names, names_B)
    tau, lead = SAMP[hz]
    t = tau + lead
    out = {}
    for model, (period, kmax) in fc.NAIVE.items():
        f, fb = fc.seasonal_naive(xa, period, kmax, t, np.array(j["pipeline"]["fallback_mean"]))
        P = np.full((len(names), NE), np.nan)
        P[:, t - T0] = f
        P[~inB] = np.nan
        out[(model, None)] = (names, P.astype(np.float32), int(fb[inB].sum()))
    return out


def predict_ridge(k, level, hz, A, B, names_B):
    z = np.load(RIDGE_MODELS / f"ridge_{k}_{level}_{hz}_{A}{RSUF}.npz")
    names, own, best = [str(n) for n in z["names"]], z["own"], int(z["selected"])
    assert np.allclose(z["alphas"], nbm.RIDGE_ALPHAS_D52)
    xa, w, inB = inputs_of(k, B, names, names_B)
    ys = xa / own[:, None]
    yf, _ = deep.snaive_fill(ys)
    mf = np.where(np.isfinite(ys), 0.0, 1.0)
    temp = pd.Series(w[:, 0]).interpolate(limit_direction="both").to_numpy()
    temp_z = (temp - float(z["temp_mu"])) / float(z["temp_sd"])                # A's z-score (D53 b)
    tau, lead = SAMP[hz]
    n = len(names)
    XL, tv = fc.design(yf, np.arange(n), tau, lead, w, CAL, hz)
    XM, _ = fc.design(mf, np.arange(n), tau, lead, w, CAL, hz)
    nl = len(fc.LAGS_ISSUE) + len(fc.LAGS_TARGET) + len(fc.ROLL)
    XL, XM = XL[:, :nl].reshape(n, len(tau), nl), XM[:, :nl].reshape(n, len(tau), nl)
    XM = np.where(np.isfinite(XM), XM, 1.0)
    XL = np.where(np.isfinite(XL), XL, 0.0)
    base = fc.tao_terms(tau + lead, temp_z)
    if hz == "da":
        base = np.column_stack([base, fc.lead_onehot(lead)])
    tcol = (tau + lead) - T0
    P = np.full((n, NE), np.nan, np.float32)
    for i in np.flatnonzero(inB):
        Xv = np.column_stack([base, XL[i], XM[i]])
        m = dict(mu=z["mu"][i], sd=z["sd"][i], coef=z["coef"][i], ym=float(z["ym"][i]))
        P[i, tcol] = nbm.ridge_predict(m, Xv)[:, best].astype(np.float32)   # as the run: (8760, 20), then alpha
    return {("ridge", None): (names, (P * own[:, None]).astype(np.float32), None)}


def predict_lgbm(k, level, hz, A, B, names_B):
    import lightgbm as lgb
    assert lgb.__version__ == "4.6.0", lgb.__version__
    j = fold_json("lgbm", k, level, hz, A)
    names, own = j["names"], np.array(j["own_scale"])
    rounds = {int(r["seed"]): int(r["rounds"]) for r in j["refits"]}
    xa, w, inB = inputs_of(k, B, names, names_B)
    ys = xa / own[:, None]
    n = len(names)
    idx = np.arange(n)
    tau, lead = SAMP[hz]
    Xe, te = fc.design(ys, idx, tau, lead, w, CAL, hz, series_codes=idx)
    re_ = np.repeat(idx, len(tau))
    if D69:                                             # only the rows that are scored
        keep = d69_cells(k, level, names)[re_, te - T0]
        Xe, re_, te = Xe[keep], re_[keep], te[keep]
    out = {}
    for s in SEEDS:
        with gzip.open(BOOSTERS / f"lgbm_{k}_{level}_{hz}_{A}_s{s}_{FOLD}.txt.gz", "rb") as fh:
            bst = lgb.Booster(model_str=fh.read().decode("utf-8"))
        p = bst.predict(Xe, num_iteration=rounds[s], num_threads=args.threads)
        P = np.full((n, NE), np.nan)
        P[re_, te - T0] = p
        P = P * own[:, None]
        P[~inB] = np.nan
        out[("lgbm", s)] = (names, P.astype(np.float32), None)
    return out


def saved_pred(model, k, level, hz, V, seed):
    f = f"{model}_{k}_{level}_{hz}_{V}" + (f"_s{seed}" if seed is not None else "")
    z = np.load(DEV_PRED / f"{f}.npz") if FOLD == "dev" else np.load(FOLD_PRED / f"{f}_{FOLD}.npz")
    return [str(n) for n in z["names"]], z["pred"]


def available(fam, k, level, hz):
    if fam == "naive":
        return all(fold_json("naive", k, level, hz, V) for V in VERSIONS)
    if fam == "ridge":
        return all((RIDGE_MODELS / f"ridge_{k}_{level}_{hz}_{V}{RSUF}.npz").exists() for V in VERSIONS)
    return all(fold_json("lgbm", k, level, hz, V) and all(
        (BOOSTERS / f"lgbm_{k}_{level}_{hz}_{V}_s{s}_{FOLD}.txt.gz").exists() for s in SEEDS) for V in VERSIONS)


def unit_names(fam, k, level, hz, V):
    if fam == "ridge":
        return [str(n) for n in np.load(RIDGE_MODELS / f"ridge_{k}_{level}_{hz}_{V}{RSUF}.npz")["names"]]
    return fold_json(fam, k, level, hz, V)["names"]


PREDICT = dict(naive=predict_naive, ridge=predict_ridge, lgbm=predict_lgbm)


def fam_models(fam):
    return {"naive": [("naive_daily", None), ("naive_weekly", None)], "ridge": [("ridge", None)],
            "lgbm": [("lgbm", s) for s in SEEDS]}[fam]


def swap_file(m_, k, level, hz, A_, B_, s_):
    return SWAP / (f"{m_}_{k}_{level}_{hz}_{A_}_in{B_}" + (f"_s{s_}" if s_ is not None else "") + f"_{FOLD}.npz")


def gates_recorded(fam, k, level, hz):
    """D68: the group's S(A, A) checks are in reproduction.csv (a run stopped mid-way kept its files, not its checks)."""
    p_ = OUT / "reproduction.csv"
    if not p_.exists() or p_.stat().st_size <= 2:
        return False
    ck = pd.read_csv(p_)
    ck = ck[(ck.variable == k) & (ck.level == level) & (ck.horizon == hz) & ck.reproduced.astype(bool)]
    have = {(r.model, r.version, -1 if pd.isna(r.seed) else int(r.seed)) for r in ck.itertuples()}
    return {(m_, V, -1 if s_ is None else s_) for m_, s_ in fam_models(fam) for V in VERSIONS} <= have


def flush_predict_only():
    """predict-only: write the reproduction checks and fallback counts so far (after every group, D68) and the record."""
    OUTP = OUT
    for name_, new_ in (("reproduction.csv", pd.DataFrame(checks)), ("naive_fallback.csv", pd.DataFrame(fallback))):
        f_ = OUTP / name_                               # an empty table is written as a 1-2 byte file
        old_ = pd.read_csv(f_) if f_.exists() and f_.stat().st_size > 2 else pd.DataFrame()
        if len(old_) and len(new_):
            done_ = set(map(tuple, new_[["model", "variable", "level", "horizon"]].drop_duplicates().values))
            old_ = old_[~old_.apply(lambda r: (r.model, r.variable, r.level, r.horizon) in done_, axis=1)]
        pd.concat([old_, new_], ignore_index=True).to_csv(OUTP / name_, index=False)
    rp_ = OUTP / "reproduction.csv"
    ck_ = pd.read_csv(rp_) if rp_.exists() and rp_.stat().st_size > 2 else pd.DataFrame()
    nfiles = len(list(SWAP.glob(f"*_{FOLD}.npz")))
    (OUTP / "predict_checks.json").write_text(json.dumps(dict(
        decision="D53, D56, D64 (predictions before D60, no score); D68 (LightGBM seeds " + args.seeds + ")",
        fold=FOLD, eval_years=list(EVAL_YEARS), seeds_lgbm=SEEDS,
        cells=("D69: files written after 2026-12-15 hold E^rep, E^del-cell and the 10 % sample only" if D69
               else "every test-year cell"),
        reproduced=f"{int(ck_.reproduced.sum())} of {len(ck_)}" if len(ck_) else "0 of 0",
        swapped_pred_files=nfiles, swapped_pred_bytes=sum(p.stat().st_size for p in SWAP.glob(f"*_{FOLD}.npz")),
        pending_this_run=pending, runtime_s_this_run=round(time.perf_counter() - T_START, 1), scored=False),
        indent=1) + "\n", encoding="utf-8")
    return nfiles, ck_

# ------------------------------------------------------------------------------------------------------- loop
rows, checks, pending, fallback, done_units, gate69 = [], [], [], [], set(), []
T_START = time.perf_counter()
for k in ([] if args.decompose_only else args.vars.split(",")):
    for level in args.levels.split(","):
        E = None
        for fam in args.families.split(","):
            for hz in args.horizons.split(","):
                if not available(fam, k, level, hz):
                    pending.append(f"{fam}_{k}_{level}_{hz}")
                    continue
                if args.predict_only and all(swap_file(m_, k, level, hz, A_, B_, s_).exists()
                                             for A_, B_ in PAIRS if A_ != B_ for m_, s_ in fam_models(fam)) \
                        and gates_recorded(fam, k, level, hz):
                    print(f"{fam} {k} {level} {hz}: swapped predictions and checks there, skipped", flush=True)
                    continue
                if not args.predict_only:
                    E = E or eval_sets(k, level, YEAR_EVAL)
                names_V = {V: unit_names(fam, k, level, hz, V) for V in VERSIONS}
                if not all(names_V.values()):
                    continue
                scope = set.intersection(*[set(v) for v in names_V.values()])
                heads = {st: next((s2, m2) for s2t, s2, m2, ro in row_specs(k) if s2t == st and ro == "headline")
                         for st in SETS3}
                t0 = time.perf_counter()
                done_units.add((fam, k, level, hz))
                for A, B in PAIRS:
                    if args.predict_only and fam == "lgbm" and A != B and all(
                            swap_file(m_, k, level, hz, A, B, s_).exists() for m_, s_ in fam_models(fam)):
                        continue                                # D68: a stopped run's finished files are kept
                    res = PREDICT[fam](k, level, hz, A, B, names_V[B])
                    for (model, seed), (names, P, fb) in res.items():
                        cm = d69_cells(k, level, names) if D69 else None
                        if cm is not None:                              # D69: the scored cells only
                            P = np.where(cm, P, np.nan).astype(np.float32)
                        if A == B:                                      # D53 d: reproduces the saved prediction
                            n_ref, ref = saved_pred(model, k, level, hz, A, seed)
                            ok = n_ref == names and (same32(ref, P) if cm is None else
                                                     same32(np.asarray(ref)[cm], P[cm]))
                            checks.append(dict(model=model, variable=k, level=level, horizon=hz, version=A,
                                               seed=seed, reproduced=bool(ok)))
                            if not ok:
                                raise SystemExit(f"STOP: {model} {k} {level} {hz} {A} s{seed}: S(A, A) does not "
                                                 "reproduce the saved prediction")
                        else:
                            f = f"{model}_{k}_{level}_{hz}_{A}_in{B}" + (f"_s{seed}" if seed is not None else "")
                            extra = dict(cells=np.array("d69")) if cm is not None else {}
                            np.savez_compressed(SWAP / f"{f}_{FOLD}.npz", pred=P, names=np.array(names), **extra)
                            if args.d69_compare:                  # D69 gate against the saved full-row file
                                zf = np.load(REPO / "data" / "interim" / "nb4_version_effect" / "pred" / f"{f}_{FOLD}.npz")
                                full, okr = zf["pred"], np.array([n in set(names_V[B]) for n in names])
                                a_, b_ = full[cm], P[cm]
                                d_ = np.abs(a_.astype(float) - b_.astype(float))
                                gate69.append(dict(file=f"{f}_{FOLD}.npz", names_equal=[str(x) for x in zf["names"]] == names,
                                                   exact=bool(same32(a_, b_)),
                                                   max_abs_diff=float(np.nanmax(d_)) if np.isfinite(d_).any() else 0.0,
                                                   cells=int(cm.sum()), cells_all=int(cm.size),
                                                   finite_on_cells_in_B=bool(np.isfinite(P[cm & okr[:, None]]).all()),
                                                   nan_outside=bool(np.isnan(P[~cm]).all())))
                        if fb is not None:
                            fallback.append(dict(model=model, variable=k, level=level, horizon=hz, train=A, inputs=B,
                                                 fallback_cells=fb))
                        if args.predict_only:                   # D64: no score before the D60 pass
                            continue
                        sel = [i for i, nm in enumerate(names) if nm in scope]
                        r_ = np.array([E["row"][names[i]] for i in sel])
                        out = per_series(P.astype(float)[sel], E, r_, k)
                        for st in SETS3:
                            sub, met = heads[st]
                            v = out[(st, sub, met, "headline")][0]
                            okv = np.isfinite(v)
                            rows.append(dict(model=model, variable=k, level=level, horizon=hz, train=A, inputs=B,
                                             seed=seed, set=st, subset=sub, metric=met, scope="V0V1V2",
                                             series=int(okv.sum()),
                                             median=float(np.median(v[okv])) if okv.any() else np.nan))
                if args.predict_only:
                    flush_predict_only()
                print(f"{fam} {k} {level} {hz}: {len(scope)} series in scope, {time.perf_counter() - t0:.0f} s",
                      flush=True)

if args.predict_only:                               # D64: reproduction check and fallback counts only, no score
    nfiles, ck_ = flush_predict_only()
    if args.d69_compare:
        g_ = dict(decision="D69 item 2", fold=FOLD, threads=args.threads, seeds_lgbm=SEEDS, files=gate69,
                  runtime_s=round(time.perf_counter() - T_START, 1),
                  reproduced=f"{int(ck_.reproduced.sum())} of {len(ck_)}" if len(ck_) else "0 of 0",
                  passed=bool(gate69) and all(r["names_equal"] and (r["exact"] or r["max_abs_diff"] <= 1e-9)
                                              and r["finite_on_cells_in_B"] and r["nan_outside"] for r in gate69)
                  and len(ck_) > 0 and bool(ck_.reproduced.all()))
        (OUT / "d69_gate.json").write_text(json.dumps(g_, indent=1) + "\n", encoding="utf-8")
        print(f"D69 gate: passed {g_['passed']}, {len(gate69)} files, {g_['runtime_s']} s", flush=True)
    print(f"fold {FOLD}: {nfiles} swapped prediction files; reproduced "
          f"{int(ck_.reproduced.sum()) if len(ck_) else 0} of {len(ck_)}; no score")
    raise SystemExit(0)

# merge with the saved files: rows of the units run now replace their earlier rows; other units are kept
FAMILY_OF = lambda m: "naive" if m.startswith("naive") else m          # noqa: E731
def merge(new, path, cols=("model", "variable", "level", "horizon")):
    if not path.exists():
        return new
    old = pd.read_csv(path)
    keep = ~old.apply(lambda r: (FAMILY_OF(r["model"]), r["variable"], r["level"], r["horizon"]) in done_units, axis=1)
    return pd.concat([old[keep], new], ignore_index=True) if len(new) else old[keep]
SC = merge(pd.DataFrame(rows), OUT / "scores.csv")
SC = SC.sort_values(["model", "variable", "level", "horizon", "train", "inputs", "set", "seed"],
                    na_position="first").reset_index(drop=True)
SC.to_csv(OUT / "scores.csv", index=False)
CK = merge(pd.DataFrame(checks), OUT / "reproduction.csv")
CK.to_csv(OUT / "reproduction.csv", index=False)
FB = merge(pd.DataFrame(fallback), OUT / "naive_fallback.csv")
FB.to_csv(OUT / "naive_fallback.csv", index=False)
keys = ["model", "variable", "level", "horizon", "set", "subset", "metric", "scope"]
S = SC.groupby(keys + ["train", "inputs"]).agg(median=("median", "mean"), median_sd=("median", "std"),
                                                seeds=("seed", "nunique"), series=("series", "first")).reset_index()
dec = []
for kk, g in S.groupby(keys):
    m = {(r.train, r.inputs): r.median for r in g.itertuples()}
    nser = int(g.series.max())
    for B in ("V1", "V2"):
        if not all(p in m for p in [("V0", "V0"), (B, B), (B, "V0"), ("V0", B)]):
            continue
        s00, sbb, sb0, s0b = m[("V0", "V0")], m[(B, B)], m[(B, "V0")], m[("V0", B)]
        tot = sbb - s00
        tr0, tr1, in0, in1 = sb0 - s00, sbb - s0b, s0b - s00, sbb - sb0
        tr, inp = 0.5 * tr0 + 0.5 * tr1, 0.5 * in0 + 0.5 * in1                  # D56 headline
        dec.append(dict(zip(keys, kk), versus=B, label="selection year", series=nser, S_V0_V0=s00, S_B_B=sbb,
                        S_B_V0=sb0, S_V0_B=s0b, total=tot, training=tr, input=inp, training_V0_inputs=tr0,
                        training_B_inputs=tr1, input_V0_model=in0, input_B_model=in1,
                        interaction=tot - tr0 - in0, sum_check=tr + inp - tot))
DEC = pd.DataFrame(dec)
assert not len(DEC) or DEC.sum_check.abs().max() < 1e-12, "D56: training + input must equal the total"
DEC.to_csv(OUT / "decomposition.csv", index=False)
naive_train = DEC[DEC.model.str.startswith("naive")] if len(DEC) else DEC
pending_all = sorted(set(f"{f}_{k}_{lv}_{h}" for f in ("naive", "ridge", "lgbm") for k in ("E", "C", "H", "PV")
                         for lv in ("building", "aggregate") for h in ("h1", "da"))
                     - set(f"{FAMILY_OF(m)}_{k}_{lv}_{h}" for m, k, lv, h in
                           SC[["model", "variable", "level", "horizon"]].drop_duplicates().itertuples(index=False)))
summary = dict(decision="D53, D56", fold=FOLD, label="selection year (2017 selected the configurations)",
               reproduced=f"{int(CK.reproduced.sum())} of {len(CK)}" if len(CK) else "0 of 0",
               units_without_scores=pending_all, pending_this_run=pending, rows=len(DEC),
               sum_check_max_abs=float(DEC.sum_check.abs().max()) if len(DEC) else None,
               naive_training_V0_inputs_max_abs=float(naive_train.training_V0_inputs.abs().max())
               if len(naive_train) else None,
               naive_training_B_inputs_max_abs=float(naive_train.training_B_inputs.abs().max())
               if len(naive_train) else None,
               naive_training_headline_max_abs=float(naive_train.training.abs().max()) if len(naive_train) else None,
               naive_fallback_cells_by_inputs=FB.groupby(["train", "inputs"]).fallback_cells.sum().to_dict()
               if len(FB) else {}, deep_models="development fold: not done (D56: deferred to the test folds; weights saved by the deep test-fold notebook)",
               runtime_s=time.perf_counter() - T_START)
summary["naive_fallback_cells_by_inputs"] = {f"{a}|{b}": int(v) for (a, b), v in
                                             summary["naive_fallback_cells_by_inputs"].items()}
(OUT / "checks.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
pd.set_option("display.width", 220)
if len(DEC):
    print(DEC[DEC.level == "building"].round(4).to_string(index=False))
print(json.dumps(summary))
