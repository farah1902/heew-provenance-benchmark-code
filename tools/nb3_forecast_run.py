"""D61 (accepted 2026-12-13): forecasting on NB3's injected cells, prediction only, with the saved V2-trained test-fold
models (guide §11). NO SCORE IS COMPUTED HERE.

Design (docs/decisions.md D61):
  masks    NB3 test seeds 0-9, the 8 % masks of Electricity and Cooling (buildings), rebuilt from
           results/nb3_injection/test_events.csv.gz and checked against mask_sha256 of test_summary.json (D37: never
           re-drawn).
  inputs   each cleaner's WHOLE output series (src/cleaners.py, frozen, on NB3's input: the raw values with the
           injected cells emptied) in place of the V2 series; "ref" = the valid raw values without injection (C0's
           construction, no gap). Weather (V2), calendar and each series' own V2 scale (training years) unchanged.
  models   the saved V2-trained test-fold models, no refit: seasonal naives (daily, weekly; the fold run's fallback
           means), Ridge (data/interim/nb4_folds/models/ridge_*_V2_{A,B}.npz), LightGBM seed 0
           (lgbm_*_V2_s0_{A,B}.txt.gz). N-HiTS seed 0 runs on Colab from the D59 weights (separate notebook).
  cells    every eligible cell (NB3 source stretches, injected or not) of the fold's test years (A 2018-2019,
           B 2020-2022).
Gate of the prediction path: fed the V2 series itself, each model must reproduce its saved fold-run prediction
exactly on those cells (float32).

Modes:
  --time-one   one LightGBM unit, timed: seed 0, cleaner C-lin, Electricity, fold A, h = 1 (after the V2
               reproduction of the same unit); writes results/nb3_forecast/timing.json and the measured projection.
               Predictions go to a scratch folder and are deleted; nothing is scored. Allowed before D60 (D61).
  --predict    (D64, the author's instruction of 2026-12-14) the full D61 PREDICTION set, no score: for Electricity
               and Cooling, folds A and B, h = 1 and day-ahead, the models naive_daily, naive_weekly (fold-run fallback
               means), ridge (saved V2 models) and lgbm_s0 (saved V2 boosters, seed 0), each fed
                 V2        the gate: must reproduce the saved fold-run predictions (naives and Ridge on every
                           test-year cell, LightGBM on the eligible cells), else the run stops;
                 ref       the valid raw values without injection (one per unit);
                 s<seed>_<cleaner>   test seeds 0-9 x the five cleaners (whole output series).
               Saved (git-ignored): data/interim/nb3_forecast/pred/<k>_<fold>_<input>.npz, float32 predictions at the
               unit's eligible test-year cells (keys <hz>__<model>, order of cells/<k>_<fold>.npz); fills/<k>_s<seed>.npz:
               each cleaner's value and C-HEEW's fill method at the injected cells of 2018-2022 (inputs, not scores).
               results/nb3_forecast/predictions_manifest.json: input hashes, model hashes, gate results, times, sizes.
               Resumable: a finished file with its sidecar .json is skipped. N-HiTS (seed 0) stays for its Colab session.
               The measures (D61 item 7) are computed in the D60 scoring pass, not here.
  D69 (2026-12-15, the author; compute-driven, no score seen): the s<seed>_<cleaner> files written after D69 hold
               predictions only at the cells they are scored on: the injected cells in full + the fixed 10 % cell
               sample (src/cell_sample.py), within the eligible cells; NaN at the other eligible cells (same layout).
               LightGBM predicts only those rows; the naives and Ridge are computed on every cell and masked (exact).
               V2 and ref stay full. --full-rows restores the full set. --d69-gate k,fold,seed,cleaner: predicts one
               finished file's subset and checks it against the saved full-row file on those cells (timed; no score).
Run from the repo root, with the CPU free (8 threads): python -E -P -X utf8 -W ignore tools/nb3_forecast_run.py --time-one
  (or --predict, as a process of its own: data/interim/nb3_forecast/launch.ps1)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import BN, BN_ROWS, ENTITIES, NT, YEAR, load_energy  # noqa: E402
import cell_sample as cs  # noqa: E402
import cleaners as cl  # noqa: E402
import deep  # noqa: E402  (snaive_fill only)
import forecast as fc  # noqa: E402
import injection as inj  # noqa: E402
import nb4_models as nbm  # noqa: E402
import versions as vs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--time-one", action="store_true")
ap.add_argument("--predict", action="store_true", help="D64: the full D61 prediction set, no score")
ap.add_argument("--only", default="", help="--predict smoke test: e.g. 'E,A,h1' (gate only, written to scratch)")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--full-rows", action="store_true", help="D69 off: predict every eligible cell of the seed files")
ap.add_argument("--d69-gate", default="", help="D69 gate: k,fold,seed,cleaner of a finished full-row file")
ap.add_argument("--repair-manifest", action="store_true",
                help="D60 fix (2026-12-16): add the entries of finished files missing from the manifest, from their "
                     "sidecar .json (and their V2 gates from run.log); reads no prediction")
A = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])   # importable: D61 N-HiTS bundle

NB3 = REPO / "results" / "nb3_injection"
RUNS = REPO / "results" / "nb4_forecast" / "folds" / "runs"
FOLDPRED = REPO / "data" / "interim" / "nb4_folds" / "pred"
MODELS = REPO / "data" / "interim" / "nb4_folds" / "models"
OUT = REPO / "results" / "nb3_forecast"
SCRATCH = REPO / "data" / "interim" / "nb3_forecast" / "scratch"
FOLD_SPEC = {"A": (2017, (2018, 2019)), "B": (2019, (2020, 2021, 2022))}     # D58
VARS, HZ, RATE = ("E", "C"), ("h1", "da"), 0.08
SEEDS = list(inj.TEST_SEEDS)
INPUTS = cl.CLEANERS + ("ref",)
U_ALL = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz", dtype={"fold": str})
HOL = inj.holiday_hours()
T0 = time.time()


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ NB3: eligible cells, masks, cleaners
def nb3_eligible(k: str) -> np.ndarray:
    """(len(BN), NT) bool: NB3's eligible cells of the test phase (members with M = 1 at the community's Magg hours,
    2014-2022), the union of the four communities (make_nb3_injection.py section 2)."""
    f = vs.load_version("flags", k)
    el_all = np.zeros((len(BN), NT), bool)
    groups = {}
    for g in inj.GROUPS:
        j = vs.AGGS.index(g)
        rows = vs.aggregate_rows(g, f["EX"])
        el = inj.eligible_cells(f["M"], f["Magg"][j], rows)
        el_all[rows] |= el
        groups[g] = (rows, el)
    return el_all, groups


def rebuild_mask(ev: pd.DataFrame, groups: dict) -> np.ndarray:
    """The 8 % mask of one (seed, variable) from its saved events: building events cover their own cells; a
    simultaneous event covers the eligible cells of every member of its community in its hours (inject_nested)."""
    m = np.zeros((len(BN), NT), bool)
    bn = {b: i for i, b in enumerate(BN)}
    for g, b, s, L in ev[["group", "building", "start_idx", "length"]].itertuples(index=False):
        if b == "all":
            rows, el = groups[g]
            m[rows, s:s + L] |= el[:, s:s + L]
        else:
            m[bn[b], s:s + L] = True
    return m


def mask_for(seed: int, k: str, EV: pd.DataFrame, groups: dict, sha: dict) -> np.ndarray:
    m = rebuild_mask(EV[(EV.seed == seed) & (EV.variable == k)], groups)
    h = hashlib.sha256(np.packbits(m).tobytes()).hexdigest()
    assert h == sha[f"s{seed}_{k}_{RATE}"], f"mask s{seed} {k}: rebuilt mask differs from test_summary.json"
    return m


def cleaner_series(name: str, raw_b: np.ndarray, mask: np.ndarray, k: str) -> np.ndarray:
    """(len(BN), NT) the cleaner's whole output (NaN = no value; C-HEEW's -1 -> NaN) on NB3's input."""
    if name == "ref":
        return np.where(cl.valid_raw(raw_b), raw_b, np.nan)
    raw_inj = raw_b.copy()
    raw_inj[mask] = np.nan
    if name == "C-HEEW":
        return cl.run_c_heew(raw_inj)[0]
    return cl.run(name, raw_inj, k)[0]


# ------------------------------------------------------------------ the fold's V2 unit (tools/nb4_fold_run.py rules)
class Unit:
    """Series, own scales, weather and samples of the V2 building unit of (variable, fold), checked against the
    fold-run JSON (names, own scales, input hash)."""

    def __init__(self, k: str, fold: str, el_all: np.ndarray):
        self.k, self.fold = k, fold
        train_end, years = FOLD_SPEC[fold]
        self.TRAIN = (YEAR >= 2014) & (YEAR <= train_end)
        self.EVAL = (YEAR >= years[0]) & (YEAR <= years[-1])
        self.NCUT = int((YEAR <= years[-1]).sum())
        self.T0 = int(np.flatnonzero(self.EVAL)[0])
        self.NE = self.NCUT - self.T0
        self.CAL = fc.calendar(HOL)[:self.NCUT]
        x, ok = fc.version_series("V2", k)
        w = fc.version_weather("V2")
        x, ok, self.w = x[:, :self.NCUT], ok[:, :self.NCUT], w[:self.NCUT]
        U = U_ALL[(U_ALL.fold == fold) & (U_ALL.variable == k) & (U_ALL.level == "building") & U_ALL["in_V2"]]
        names = sorted(U.series)
        rows = np.array([ENTITIES.index(n) for n in names], dtype=int)
        own = fc.weekly_scale(x[rows], ok[rows], self.TRAIN[:self.NCUT])
        keep = np.isfinite(own) & (ok[rows] & self.TRAIN[None, :self.NCUT]).any(1)
        self.names = [n for n, kp in zip(names, keep) if kp]
        rows, self.own = rows[keep], own[keep]
        self.x_v2, self.ok = x[rows], ok[rows]
        js = {hz: json.loads((RUNS / f"lgbm_{k}_building_{hz}_V2_{fold}.json").read_text(encoding="utf-8")) for hz in HZ}
        for hz, d in js.items():
            assert d["names"] == self.names, f"{k} {fold} {hz}: series differ from the fold run"
            assert np.array_equal(np.asarray(d["own_scale"]), self.own), f"{k} {fold} {hz}: own scales differ"
            assert d["input_hash"] == self.input_hash(), f"{k} {fold} {hz}: V2 input hash differs from the fold run"
        self.js = js
        bn_of = {int(r): i for i, r in enumerate(BN_ROWS)}
        self.bnpos = np.array([bn_of[ENTITIES.index(n)] for n in self.names])
        self.sel = el_all[self.bnpos][:, self.T0:self.NCUT]           # eligible cells of the test years
        self.S = {hz: fc.samples(self.EVAL, hz) for hz in HZ}

    def input_hash(self) -> str:
        h = hashlib.sha256(json.dumps(list(self.names)).encode())
        for a in (self.x_v2, self.ok, self.w, self.own):
            a = np.ascontiguousarray(a)
            h.update(f"{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
        return h.hexdigest()[:16]

    def lgbm(self, xc: np.ndarray, hz: str, seed: int = 0, cells: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """LightGBM seed `seed` on input series xc (n, NCUT, kW): predictions (n, NE) at the eligible cells (D69:
        at `cells` only, when given), kW."""
        import lightgbm as lgb
        assert lgb.__version__ == "4.6.0", lgb.__version__
        ref = next(r for r in self.js[hz]["refits"] if int(r["seed"]) == seed)
        if not hasattr(self, "_bst"):
            self._bst = {}
        if (hz, seed) not in self._bst:                       # loaded once per unit, horizon and seed
            txt = gzip.open(MODELS / ref["model_file"], "rb").read()
            assert hashlib.sha256(txt).hexdigest()[:16] == ref["model_sha"], "booster file differs from the fold run"
            self._bst[(hz, seed)] = lgb.Booster(model_str=txt.decode("utf-8"))
        bst = self._bst[(hz, seed)]
        n = len(self.names)
        idx = np.arange(n)
        t1 = time.perf_counter()
        tau, lead = self.S[hz]
        X, te = fc.design(xc / self.own[:, None], idx, tau, lead, self.w, self.CAL, hz, series_codes=idx)
        re_ = np.repeat(idx, len(tau))
        keep = (self.sel if cells is None else cells)[re_, te - self.T0]
        Xk = X[keep]
        del X
        build_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        p = bst.predict(Xk, num_iteration=int(ref["rounds"]), num_threads=A.threads)
        pred_s = time.perf_counter() - t2
        P = np.full((n, self.NE), np.nan)
        P[re_[keep], te[keep] - self.T0] = p
        return P * self.own[:, None], dict(build_s=build_s, predict_s=pred_s, rows=int(keep.sum()),
                                           rows_all=int(len(keep)), rounds=int(ref["rounds"]))

    def check_v2(self, P: np.ndarray, hz: str, seed: int = 0) -> bool:
        """The V2 input must reproduce the saved fold-run prediction on the eligible cells (float32)."""
        z = np.load(FOLDPRED / f"lgbm_{self.k}_building_{hz}_V2_s{seed}_{self.fold}.npz")
        assert [str(s) for s in z["names"]] == self.names
        ref, new = z["pred"][self.sel], P.astype(np.float32)[self.sel]
        return bool(np.array_equal(np.isnan(ref), np.isnan(new)) and np.array_equal(np.nan_to_num(ref), np.nan_to_num(new)))


# ------------------------------------------------------------------ D64: the full prediction set (no score)
NAIVES = ("naive_daily", "naive_weekly")
MODELS_D61 = NAIVES + ("ridge", "lgbm_s0")
PRED = REPO / "data" / "interim" / "nb3_forecast" / "pred"
FILLS = REPO / "data" / "interim" / "nb3_forecast" / "fills"
CELLS = REPO / "data" / "interim" / "nb3_forecast" / "cells"
CODE_FROZEN = ("cleaners.py", "tcca.py", "cbdg2.py", "injection.py", "provenance.py")


def sha16(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def arr_hash(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return sha16(f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes())


class UnitFull(Unit):
    """Unit with the naive and Ridge prediction paths of tools/nb4_fold_run.py (run_naive, run_ridge), applied to
    other inputs without refitting."""

    def __init__(self, k, fold, el_all):
        super().__init__(k, fold, el_all)
        self.js_naive = {hz: json.loads((RUNS / f"naive_{k}_building_{hz}_V2_{fold}.json").read_text(encoding="utf-8"))
                         for hz in HZ}
        self.js_ridge = {hz: json.loads((RUNS / f"ridge_{k}_building_{hz}_V2_{fold}.json").read_text(encoding="utf-8"))
                         for hz in HZ}
        for hz in HZ:
            for d in (self.js_naive[hz], self.js_ridge[hz]):
                assert d["names"] == self.names and d["input_hash"] == self.input_hash(), f"{k} {fold} {hz}: fold run"
        # Ridge: temperature z-score as run_ridge (weather column 0, interpolated, training years); checked
        temp = pd.Series(self.w[:, 0]).interpolate(limit_direction="both").to_numpy()
        tr = self.TRAIN[:self.NCUT]
        t_mu, t_sd = np.nanmean(temp[tr]), np.nanstd(temp[tr])
        self.temp_z = np.zeros(NT)
        self.temp_z[:self.NCUT] = (temp - t_mu) / (t_sd if t_sd > 0 else 1.0)
        self.ridge = {}
        for hz in HZ:
            d = self.js_ridge[hz]
            z = np.load(MODELS / d["model_file"])
            assert [str(x) for x in z["names"]] == self.names and np.array_equal(z["own"], self.own)
            assert float(z["temp_mu"]) == float(t_mu) and float(z["temp_sd"]) == float(t_sd if t_sd > 0 else 1.0)
            h = hashlib.sha256()
            for a in (z["mu"], z["sd"], z["coef"], z["ym"], z["own"]):
                h.update(np.ascontiguousarray(a).tobytes())
            assert h.hexdigest()[:16] == d["model_sha"], "Ridge model file differs from the fold run"
            tau, lead = self.S[hz]
            base = fc.tao_terms(tau + lead, self.temp_z)
            if hz == "da":
                base = np.column_stack([base, fc.lead_onehot(lead)])
            self.ridge[hz] = dict(mu=z["mu"], sd=z["sd"], coef=z["coef"], ym=z["ym"], best=int(z["selected"]),
                                  base=base, sha=d["model_sha"])
            assert int(z["selected"]) == int(d["selected"])

    def naive(self, xc, hz):
        tau, lead = self.S[hz]
        t = tau + lead
        fb_mean = np.asarray(self.js_naive[hz]["pipeline"]["fallback_mean"], float)
        out = {}
        for name, (period, kmax) in fc.NAIVE.items():
            f, _ = fc.seasonal_naive(xc, period, kmax, t, fb_mean)
            P = np.full((len(self.names), self.NE), np.nan)
            P[:, t - self.T0] = f
            out[name] = P
        return out

    def ridge_pred(self, xc, hz):
        R = self.ridge[hz]
        n = len(self.names)
        ys = xc / self.own[:, None]
        yf, _ = deep.snaive_fill(ys)                                    # D06: inputs only
        mf = np.where(np.isfinite(ys), 0.0, 1.0)
        nl = len(fc.LAGS_ISSUE) + len(fc.LAGS_TARGET) + len(fc.ROLL)
        tau, lead = self.S[hz]
        XL, _ = fc.design(yf, np.arange(n), tau, lead, self.w, self.CAL, hz)
        XM, _ = fc.design(mf, np.arange(n), tau, lead, self.w, self.CAL, hz)
        XL, XM = XL[:, :nl].reshape(n, len(tau), nl), XM[:, :nl].reshape(n, len(tau), nl)
        XM = np.where(np.isfinite(XM), XM, 1.0)
        XL = np.where(np.isfinite(XL), XL, 0.0)
        tv = tau + lead
        preds = np.full((n, self.NE), np.nan, np.float32)
        for i in range(n):
            Xv = np.column_stack([R["base"], XL[i], XM[i]])
            m = dict(mu=R["mu"][i], sd=R["sd"][i], coef=R["coef"][i], ym=R["ym"][i])
            preds[i, tv - self.T0] = nbm.ridge_predict(m, Xv)[:, R["best"]]
        return preds * self.own[:, None]

    def predict_all(self, xc, hz, cells=None):
        """{model: (n, NE) kW} for the four D61 CPU models on input xc (n, NCUT); times per model. D69: `cells` (n, NE)
        bool = the cells kept (LightGBM predicts only those; the naives and Ridge are masked to them)."""
        out, tm = {}, {}
        t = time.perf_counter()
        out.update(self.naive(xc, hz))
        tm["naives_s"] = time.perf_counter() - t
        t = time.perf_counter()
        out["ridge"] = self.ridge_pred(xc, hz)
        tm["ridge_s"] = time.perf_counter() - t
        out["lgbm_s0"], tl = self.lgbm(xc, hz, 0, cells)
        tm["lgbm_s"] = tl["build_s"] + tl["predict_s"]
        if cells is not None:
            for m in NAIVES + ("ridge",):
                out[m] = np.where(cells, out[m], np.nan)
            tm["lgbm_rows"] = tl["rows"]
        return out, tm

    def saved(self, model, hz):
        nm = {"naive_daily": f"naive_daily_{self.k}_building_{hz}_V2_{self.fold}",
              "naive_weekly": f"naive_weekly_{self.k}_building_{hz}_V2_{self.fold}",
              "ridge": f"ridge_{self.k}_building_{hz}_V2_{self.fold}",
              "lgbm_s0": f"lgbm_{self.k}_building_{hz}_V2_s0_{self.fold}"}[model]
        z = np.load(FOLDPRED / f"{nm}.npz")
        assert [str(s) for s in z["names"]] == self.names
        return z["pred"]

    def gate(self, P, model, hz) -> bool:
        """V2 input: equal to the saved fold-run prediction (float32), naives and Ridge on every test-year cell,
        LightGBM on the eligible cells (it predicts only those)."""
        ref, new = self.saved(model, hz), P.astype(np.float32)
        if model == "lgbm_s0":
            ref, new = ref[self.sel], new[self.sel]
        return bool(ref.shape == new.shape and np.array_equal(np.isnan(ref), np.isnan(new))
                    and np.array_equal(np.nan_to_num(ref), np.nan_to_num(new)))


def d69_cells(U, mask) -> np.ndarray:
    """D69: (n, NE) bool = eligible & (injected | the fixed 10 % sample)."""
    return U.sel & (mask[U.bnpos][:, U.T0:U.NCUT] | U.samp)


def cs_sha(k, fold) -> str:
    man = json.loads((cs.DIR / "sample_manifest.json").read_text(encoding="utf-8"))
    return man["files"][f"sample_{fold}_{k}_building.npz"]["sha256"]


def save_atomic(path: Path, meta: dict, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    meta["bytes"] = path.stat().st_size
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")


def done(path: Path) -> bool:
    return path.exists() and path.with_suffix(".json").exists()


def sidecar(path: Path) -> dict:
    """The meta save_atomic wrote beside a finished file (equal to its manifest entry)."""
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def run_repair_manifest():
    """D60 fix (2026-12-16). The manifest is written after each seed loop; the process stopped for D69 (2026-12-15
    18:30-19:02) had finished C_{A,B}_V2, C_{A,B}_ref and C_{A,B}_s0_C0 after its last write, and the D69 relaunch
    skipped them as done without adding them. Adds each finished file's sidecar meta (the same dict the manifest
    stores) and, for a V2 file, its gate lines from run.log (the V2 file is saved only after every gate passes).
    Reads sidecar .json files and the log only, no prediction."""
    import re
    man_path = OUT / "predictions_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    added, gates = [], {}
    for p in sorted(PRED.glob("*.npz")):
        if ".tmp." in p.name or not done(p) or p.name in man["files"]:
            continue
        man["files"][p.name] = sidecar(p)
        added.append(p.name)
    logtxt = (REPO / "data" / "interim" / "nb3_forecast" / "run.log").read_text(encoding="utf-8")
    for k in VARS:
        for fold in FOLD_SPEC:
            if f"{k}_{fold}_V2.npz" not in man["files"]:
                continue
            for hz in HZ:
                key = f"{k}_{fold}_{hz}"
                if key in man["gate"]:
                    continue
                hit = re.findall(rf"^(\S+ \S+) GATE {k} {fold} {hz}: (\{{.*\}})$", logtxt, re.M)
                assert len(hit) == 1, (key, hit)
                g = {a: b == "True" for a, b in re.findall(r"'([^']+)': (True|False)", hit[0][1])}
                assert set(g) == set(MODELS_D61) and all(g.values()), (key, g)
                man["gate"][key] = g
                gates[key] = hit[0][0]
    want = len(VARS) * len(FOLD_SPEC) * (2 + len(SEEDS) * len(cl.CLEANERS))
    assert len(man["files"]) == want == man["n_pred_files"], (len(man["files"]), want, man["n_pred_files"])
    man["repaired"] = dict(date="2026-12-16", tool="tools/nb3_forecast_run.py --repair-manifest",
                           files_added=added, gates_from_run_log=gates,
                           reason="entries lost when the pre-D69 process stopped between a file and the next "
                                  "manifest write; found by the D60 pass (D61 step, KeyError, no score written)")
    man_path.write_text(json.dumps(man, indent=1, default=float), encoding="utf-8")
    log(f"manifest repaired: {len(added)} files added {added}; gates from run.log {gates}; "
        f"{len(man['files'])} entries")


def run_predict():
    import lightgbm as lgb
    assert lgb.__version__ == "4.6.0", lgb.__version__
    smoke = [x for x in A.only.split(",") if x]
    pred_dir = SCRATCH / "pred" if smoke else PRED
    for d in (pred_dir, FILLS, CELLS):
        d.mkdir(parents=True, exist_ok=True)
    summ = json.loads((NB3 / "test_summary.json").read_text(encoding="utf-8"))
    EV = pd.read_csv(NB3 / "test_events.csv.gz")
    code = {f: sha16((REPO / "src" / f).read_bytes()) for f in CODE_FROZEN}
    man_path = OUT / "predictions_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if (man_path.exists() and not smoke) else {}
    if not A.full_rows:
        man["d69"] = ("seed files written after D69 (2026-12-15): predictions at the injected cells + the fixed 10 % "
                      "sample only (NaN at the other eligible cells); V2, ref and the earlier files: every eligible cell")
    man.update(decision="D61 predictions (D64: before the D60 scoring pass, no score)", scored=False,
               models=list(MODELS_D61), horizons=list(HZ), rate=RATE, seeds=SEEDS, cleaners=list(cl.CLEANERS),
               code_sha16=code, lightgbm=lgb.__version__, threads=A.threads,
               layout=dict(pred="data/interim/nb3_forecast/pred/<k>_<fold>_<input>.npz: keys <hz>__<model>, float32 "
                                "kW at the unit's eligible test-year cells, row-major over (series in cells file "
                                "order, test-year hour)", cells="data/interim/nb3_forecast/cells/<k>_<fold>.npz: names, "
                                "T0, NE, sel (bool, series x test-year hour)",
                           fills="data/interim/nb3_forecast/fills/<k>_s<seed>.npz: bn_row, t (injected cells of "
                                 "2018-2022, building order of heew_io.BN), value_<cleaner> float32 (NaN = no value), "
                                 "heew_method (index in cleaners.HEEW_METHODS, -1 = kept)"))
    man.setdefault("files", {})
    man.setdefault("gate", {})
    man.setdefault("cleaner_s", {})
    T_RUN = time.time()
    for k in VARS:
        if smoke and k != smoke[0]:
            continue
        RAW_B = load_energy("raw")[k][BN_ROWS]
        el_all, groups = nb3_eligible(k)
        units = {}
        for fold in FOLD_SPEC:
            if smoke and fold != smoke[1]:
                continue
            t = time.perf_counter()
            U = UnitFull(k, fold, el_all)
            U.samp = cs.rows_for(fold, k, "building", U.names)          # D69: the fixed 10 % sample
            units[fold] = U
            cp = CELLS / f"{k}_{fold}.npz"
            np.savez_compressed(cp, names=np.array(U.names), T0=U.T0, NE=U.NE, sel=U.sel)
            log(f"unit {k} {fold}: {len(U.names)} series, {int(U.sel.sum())} eligible test-year cells "
                f"({time.perf_counter() - t:.0f} s)")
        # 1. gate: the V2 input reproduces every saved fold-run prediction; 2. the reference (no injection)
        ref_series = cleaner_series("ref", RAW_B, None, k)
        for fold, U in units.items():
            hzs = [smoke[2]] if smoke else list(HZ)
            for inp, x_full in (("V2", None), ("ref", ref_series)):
                path = pred_dir / f"{k}_{fold}_{inp}.npz"
                if done(path) and not smoke:
                    man["files"].setdefault(path.name, sidecar(path))
                    continue
                xc = U.x_v2 if inp == "V2" else x_full[U.bnpos][:, :U.NCUT]
                arrays, meta = {}, dict(variable=k, fold=fold, input=inp, input_hash=arr_hash(xc), times={},
                                        n_cells=int(U.sel.sum()), lgbm_model_sha=U.js[HZ[0]]["refits"][0]["model_sha"])
                for hz in hzs:
                    P, tm = U.predict_all(xc, hz)
                    meta["times"][hz] = tm
                    if inp == "V2":
                        g = {m: U.gate(P[m], m, hz) for m in MODELS_D61}
                        man["gate"][f"{k}_{fold}_{hz}"] = g
                        log(f"GATE {k} {fold} {hz}: {g}")
                        if not all(g.values()):
                            if not smoke:
                                man_path.write_text(json.dumps(man, indent=1, default=float), encoding="utf-8")
                            raise SystemExit(f"STOP: V2 input does not reproduce the fold run ({k} {fold} {hz})")
                    for m in MODELS_D61:
                        arrays[f"{hz}__{m}"] = P[m].astype(np.float32)[U.sel]
                    meta["ridge_model_sha_" + hz] = U.ridge[hz]["sha"]
                save_atomic(path, meta, **arrays)
                man["files"][path.name] = {a: b for a, b in meta.items()}
                log(f"{path.name}: {meta['times']}")
        if smoke:                                 # the cleaner path once (process pool of C-BDG2), no prediction
            mask = mask_for(0, k, EV, groups, summ["mask_sha256"])
            for c in ("C-HEEW", "C-BDG2"):
                t = time.perf_counter()
                xs = cleaner_series(c, RAW_B, mask, k)
                log(f"smoke cleaner {c} seed 0: {time.perf_counter() - t:.0f} s, {int(np.isfinite(xs).sum())} values")
            log("smoke done (gate, reference, two cleaners; scratch output)")
            return
        # 3. test seeds x cleaners
        for seed in SEEDS:
            names_needed = [PRED / f"{k}_{f}_s{seed}_{c}.npz" for f in units for c in cl.CLEANERS]
            fills_path = FILLS / f"{k}_s{seed}.npz"
            if all(done(p) for p in names_needed) and done(fills_path):
                continue
            mask = mask_for(seed, k, EV, groups, summ["mask_sha256"])
            test_cells = mask & (YEAR >= 2018)[None, :]
            bn_row, tt = np.nonzero(test_cells)
            fills = dict(bn_row=bn_row.astype(np.int16), t=tt.astype(np.int32))
            for c in cl.CLEANERS:
                t = time.perf_counter()
                if c == "C-HEEW":
                    raw_inj = RAW_B.copy()
                    raw_inj[mask] = np.nan
                    xs, _, lab, minus1 = cl.run_c_heew(raw_inj)
                    meth = cl.heew_fill_method(lab[test_cells], minus1[test_cells])
                    fills["heew_method"] = np.array([cl.HEEW_METHODS.index(v) if v in cl.HEEW_METHODS else -1
                                                     for v in meth], np.int8)
                else:
                    xs = cleaner_series(c, RAW_B, mask, k)
                man["cleaner_s"][f"{k}_s{seed}_{c}"] = round(time.perf_counter() - t, 1)
                fills[f"value_{c}"] = xs[test_cells].astype(np.float32)
                for fold, U in units.items():
                    path = PRED / f"{k}_{fold}_s{seed}_{c}.npz"
                    if done(path):
                        man["files"].setdefault(path.name, sidecar(path))
                        continue
                    xc = xs[U.bnpos][:, :U.NCUT]
                    arrays, meta = {}, dict(variable=k, fold=fold, input=f"s{seed}_{c}", seed=seed, cleaner=c,
                                            input_hash=arr_hash(xc), times={}, n_cells=int(U.sel.sum()),
                                            injected_test_cells=int(mask[U.bnpos][:, U.T0:U.NCUT].sum()))
                    cells = None if A.full_rows else d69_cells(U, mask)
                    if cells is not None:
                        meta.update(cells="D69: injected + 10 % sample, within the eligible cells; NaN elsewhere",
                                    pred_cells=int(cells.sum()), sample_sha256=cs_sha(k, fold))
                    for hz in HZ:
                        P, tm = U.predict_all(xc, hz, cells)
                        meta["times"][hz] = tm
                        for m in MODELS_D61:
                            arrays[f"{hz}__{m}"] = P[m].astype(np.float32)[U.sel]
                    save_atomic(path, meta, **arrays)
                    man["files"][path.name] = meta
                    log(f"{path.name}: {sum(x for v in meta['times'].values() for kk, x in v.items() if kk.endswith('_s')):.0f} s")
                del xs
            save_atomic(fills_path, dict(variable=k, seed=seed, cells=int(test_cells.sum()),
                                         mask_sha256=summ["mask_sha256"][f"s{seed}_{k}_{RATE}"]), **fills)
            man["runtime_s_this_session"] = round(time.time() - T_RUN, 1)
            man_path.write_text(json.dumps(man, indent=1, default=float), encoding="utf-8")
    fin = {d.name: [p for p in d.glob("*.npz") if ".tmp." not in p.name] for d in (PRED, FILLS, CELLS)}
    man["storage_bytes"] = {nm: sum(p.stat().st_size for p in ps) for nm, ps in fin.items()}
    man["n_pred_files"] = len(fin["pred"])
    man["complete"] = man["n_pred_files"] == len(VARS) * len(FOLD_SPEC) * (2 + len(SEEDS) * len(cl.CLEANERS))
    man["runtime_s_this_session"] = round(time.time() - T_RUN, 1)
    man_path.write_text(json.dumps(man, indent=1, default=float), encoding="utf-8")
    log(f"D61 predictions finished: {man['n_pred_files']} files, complete {man['complete']}, storage "
        f"{sum(man['storage_bytes'].values()) / 1e9:.2f} GB")


# ------------------------------------------------------------------ modes
def run_time_one():

    log("D61 timing: seed 0, cleaner C-lin, Electricity, fold A, h1, LightGBM seed 0; threads", A.threads)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    summ = json.loads((NB3 / "test_summary.json").read_text(encoding="utf-8"))
    EV = pd.read_csv(NB3 / "test_events.csv.gz")
    k, fold, hz, seed, cleaner = "E", "A", "h1", 0, "C-lin"
    t = time.perf_counter()
    RAW_B = load_energy("raw")[k][BN_ROWS]
    el_all, groups = nb3_eligible(k)
    mask = mask_for(seed, k, EV, groups, summ["mask_sha256"])
    t_mask = time.perf_counter() - t
    log(f"mask s{seed} {k} rebuilt and hash-checked: {int(mask.sum())} injected cells; {t_mask:.0f} s")
    t = time.perf_counter()
    U = Unit(k, fold, el_all)
    t_unit = time.perf_counter() - t
    log(f"unit {k} {fold}: {len(U.names)} series; eligible test-year cells {int(U.sel.sum())}; "
        f"injected among them {int(mask[U.bnpos][:, U.T0:U.NCUT].sum())}; {t_unit:.0f} s")
    P2, tm2 = U.lgbm(U.x_v2, hz, seed)
    ok2 = U.check_v2(P2, hz, seed)
    log(f"V2 reproduction on the eligible cells: {ok2}; build {tm2['build_s']:.0f} s, predict {tm2['predict_s']:.0f} s, "
        f"{tm2['rows']} of {tm2['rows_all']} rows")
    assert ok2, "STOP: the prediction path does not reproduce the saved fold-run prediction"
    t = time.perf_counter()
    xc = cleaner_series(cleaner, RAW_B, mask, k)[U.bnpos][:, :U.NCUT]
    t_clean = time.perf_counter() - t
    Pc, tmc = U.lgbm(xc, hz, seed)
    np.savez_compressed(SCRATCH / "time_one.npz", pred=Pc.astype(np.float32))      # not scored; deleted below
    (SCRATCH / "time_one.npz").unlink()
    log(f"UNIT TIMED: cleaner {t_clean:.0f} s; LightGBM build {tmc['build_s']:.0f} s, predict {tmc['predict_s']:.0f} s, "
        f"{tmc['rows']} rows")

    # projection: LightGBM per-row prediction and build rates of this unit, times every (variable, fold, horizon) unit's
    # eligible rows, for 10 seeds x 5 cleaners + the reference once + the V2 reproduction once
    rate_pred = tmc["predict_s"] / tmc["rows"]
    rate_build = tmc["build_s"] / tmc["rows_all"]
    units = []
    for kk in VARS:
        el_k, _ = (el_all, None) if kk == k else nb3_eligible(kk)
        for ff in FOLD_SPEC:
            Uk = U if (kk, ff) == (k, fold) else Unit(kk, ff, el_k)
            for hh in HZ:
                rows_all = len(Uk.names) * len(Uk.S[hh][0])
                rows = int(Uk.sel.sum())
                rounds = int(next(r for r in Uk.js[hh]["refits"] if int(r["seed"]) == 0)["rounds"])
                units.append(dict(variable=kk, fold=ff, horizon=hh, series=len(Uk.names), rows_all=rows_all,
                                  eligible_rows=rows, rounds=rounds,
                                  s_per_input=rate_build * rows_all + rate_pred * rows * rounds / tmc["rounds"]))
    n_inputs = len(SEEDS) * len(cl.CLEANERS) + 2                     # + ref + V2 reproduction, once per unit
    lgbm_h = sum(u["s_per_input"] for u in units) * n_inputs / 3600
    res = dict(decision="D61", measured=dict(unit="seed 0, C-lin, E, fold A, h1, LightGBM seed 0", threads=A.threads,
                                             mask_s=round(t_mask, 1), unit_setup_s=round(t_unit, 1),
                                             cleaner_s=round(t_clean, 1), v2_reproduced=ok2, v2=tm2, cleaner_input=tmc,
                                             predict_s_per_row=rate_pred, build_s_per_row=rate_build),
               projection=dict(units=units, inputs_per_unit=n_inputs,
                               lightgbm_cpu_h=round(lgbm_h, 2),
                               basis="measured per-row build and prediction times of the timed unit; prediction time "
                                     "scaled by each unit's eligible rows and its round count; 10 seeds x 5 cleaners + "
                                     "the no-injection reference + the V2 reproduction"),
               machine=platform.processor(), python=platform.python_version(), runtime_s=round(time.time() - T0, 1),
               scored=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    log(f"projection: LightGBM {lgbm_h:.1f} CPU-h on {A.threads} threads; written results/nb3_forecast/timing.json")


def run_d69_gate():
    """D69 item 2: one finished full-row seed file: rebuild its input, predict the D69 subset, compare with the saved
    file on those cells (exact float32, or within 1e-9) and time it. Writes results/nb3_forecast/d69_gate.json. No
    score."""
    import lightgbm as lgb
    assert lgb.__version__ == "4.6.0", lgb.__version__
    k, fold, seed, c = A.d69_gate.split(",")
    seed = int(seed)
    path = PRED / f"{k}_{fold}_s{seed}_{c}.npz"
    assert done(path), f"{path.name}: not finished"
    meta0 = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert "pred_cells" not in meta0, "the gate compares with a full-row file (written before D69)"
    summ = json.loads((NB3 / "test_summary.json").read_text(encoding="utf-8"))
    EV = pd.read_csv(NB3 / "test_events.csv.gz")
    RAW_B = load_energy("raw")[k][BN_ROWS]
    el_all, groups = nb3_eligible(k)
    U = UnitFull(k, fold, el_all)
    U.samp = cs.rows_for(fold, k, "building", U.names)
    mask = mask_for(seed, k, EV, groups, summ["mask_sha256"])
    t = time.perf_counter()
    xs = cleaner_series(c, RAW_B, mask, k)
    cleaner_s = time.perf_counter() - t
    xc = xs[U.bnpos][:, :U.NCUT]
    assert arr_hash(xc) == meta0["input_hash"], "rebuilt input differs from the saved file's"
    cells = d69_cells(U, mask)
    csel = cells[U.sel]
    z = np.load(path)
    out = dict(file=path.name, threads=A.threads, eligible_cells=int(U.sel.sum()), pred_cells=int(cells.sum()),
               injected_cells=int((mask[U.bnpos][:, U.T0:U.NCUT] & U.sel).sum()),
               sampled_eligible_cells=int((U.samp & U.sel).sum()), cleaner_s=round(cleaner_s, 1), horizons={})
    for hz in HZ:
        P, tm = U.predict_all(xc, hz, cells)
        res = {}
        for m in MODELS_D61:
            new = P[m].astype(np.float32)[U.sel]
            a, b = z[f"{hz}__{m}"][csel], new[csel]
            same = bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(np.nan_to_num(a), np.nan_to_num(b)))
            d = np.abs(a.astype(float) - b.astype(float))
            res[m] = dict(exact=same, max_abs_diff=float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                          finite_on_cells=bool(np.isfinite(b).all()), nan_outside=bool(np.isnan(new[~csel]).all()))
        out["horizons"][hz] = dict(models=res, times_subset=tm, times_full_row=meta0["times"][hz])
    out["subset_s"] = round(sum(v for h in out["horizons"].values() for kk, v in h["times_subset"].items()
                                if kk.endswith("_s")), 1)
    out["full_row_s"] = round(sum(v for h in out["horizons"].values() for v in h["times_full_row"].values()), 1)
    out["passed"] = all(r["exact"] or r["max_abs_diff"] <= 1e-9 for h in out["horizons"].values()
                        for r in h["models"].values()) and all(r["finite_on_cells"] and r["nan_outside"]
                                                               for h in out["horizons"].values()
                                                               for r in h["models"].values())
    gp = OUT / "d69_gate.json"
    allg = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {}
    allg[path.stem] = out
    gp.write_text(json.dumps(allg, indent=1, default=float), encoding="utf-8")
    log(f"D69 gate {path.name}: passed {out['passed']}; subset {out['subset_s']} s (+ cleaner {out['cleaner_s']} s) "
        f"vs full rows {out['full_row_s']} s; cells {out['pred_cells']} of {out['eligible_cells']}")


if __name__ == "__main__":                      # C-BDG2 uses a process pool (spawn on Windows): guard the modes
    if A.repair_manifest:
        run_repair_manifest()
    elif A.d69_gate:
        run_d69_gate()
    elif A.predict:
        run_predict()
    elif A.time_one:
        run_time_one()
    else:
        raise SystemExit("use --time-one (timing) or --predict (D64: predictions only, no score)")
