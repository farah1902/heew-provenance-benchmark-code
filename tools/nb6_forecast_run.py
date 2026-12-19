"""NB6 part (ii): BDG2 forecasting with LightGBM on three versions (D62 (ii); docs/transfer_protocol.md rows 22-35;
D63: Eagle left out, four sites). PREDICTIONS ONLY (D64): no 2017 score is computed or opened before the D60 scoring
pass; this tool never reads a 2017 value as a target.

Sites Bull, Fox, Hog, Moose; meter types electricity and chilled water; the qualifying meters of D62
(bdg2_io.selected); BDG2's grid (2016-01-01 00:00 to 2017-12-31 23:00, 17,544 h).
Versions (row 31; the same qualifying meters in every version, before the scale rule):
  B-raw   raw-masked, the V1 analogue: M of bdg2_io.truth_mask (valid raw reading, minus electricity zero runs >= 24 h
          inside the span of positive readings); everything else NaN; no fill.
  B-HEEW  C-HEEW output, the V0 analogue: tcca_column per meter on its 2016-2017 raw values (cleaners.run_c_heew);
          -1 -> NaN, as V0's placeholder (forecast.version_series); target = every non-NaN cell (V0's rule).
  B-rel   the release, the V3 analogue (V3 = V1 with the S-H-ESD removals): B-raw with the cells the release removes
          set to NaN. The release's cleaned file equals the raw file wherever it has a value (checked here: no changed
          value, no added value), so B-rel = the cleaned file restricted to B-raw's cells.
Model (rows 22-30): LightGBM 4.6.0; HEEW's V1-selected configuration of the development fold, Electricity buildings
for electricity and Cooling buildings for chilled water, per horizon (results/nb4_forecast/dev/runs/lgbm_*_V1.json);
rounds re-estimated on BDG2: early stopping (100 rounds patience, cap 3,000, metric l1) fitted on 2016-01..2016-09
and validated on 2016-10..2016-12 (the version's own targets), then a refit on all of 2016 with that round count;
seeds 0-1, each with its own early-stopping fit. Features: forecast.design unchanged (lags 24, 48, 168, 336; issue
lags 0-3; rolling means 24, 168; weather at t; hour, weekday, month, US federal holiday on BDG2's timestamps; lead for
day-ahead; series index, categorical). Weather per site from weather.csv (repeated timestamps averaged, no fill), in
the HEEW column order: Temperature = airTemperature, Dew Point = dewTemperature, Humidity = absent (NaN), Wind Speed =
windSpeed, Wind Gust = absent (NaN), Pressure = seaLvlPressure, Precip = precipDepth1HR (as released). Scale: each
version's own weekly scale over 2016 (forecast.weekly_scale); a meter without one is left out of that version and
listed (as tools/nb4_fold_run.py::unit_data).
Saved (git-ignored, data/interim/nb6_bdg2/forecast/): pred/<type>_<hz>_<version>_s<seed>.npz (float32 kW-equivalent,
meters x 8,760 h of 2017; names), models/*.txt.gz (boosters), sets_<type>.npz (the cell labels the D60 scoring pass
needs: M, valid, C-HEEW changed / -1 / label, release removals, R5 cells; no score). Run records (no score):
results/nb6_bdg2/forecast_runs/<type>_<hz>_<version>.json and results/nb6_bdg2/forecast_summary.json.
Usage (repository root):
  python -E -P -X utf8 -W ignore tools/nb6_forecast_run.py --smoke          # Moose, electricity, h1, B-raw, seed 0,
                                                                            # 30 rounds max; scratch output
  python -E -P -X utf8 -W ignore tools/nb6_forecast_run.py --threads 4      # the run (resumable per seed)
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
import bdg2_io as bio  # noqa: E402
import cleaners as cl  # noqa: E402
import forecast as fc  # noqa: E402
from heew_io import WVARS  # noqa: E402
from provenance import valid_raw  # noqa: E402
from versions import r5_gross_outliers  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--threads", type=int, default=8)
A = ap.parse_args()

SITES = ("Moose",) if A.smoke else ("Bull", "Fox", "Hog", "Moose")          # D63: Eagle out of part (ii)
TYPES = ("electricity",) if A.smoke else bio.TYPES
HZ = ("h1",) if A.smoke else ("h1", "da")
VERSIONS = ("B-raw",) if A.smoke else ("B-raw", "B-HEEW", "B-rel")
SEEDS = (0,) if A.smoke else (0, 1)
ROUNDS, PATIENCE = (30, 10) if A.smoke else (3000, 100)
WORK = REPO / "data" / "interim" / "nb6_bdg2" / ("forecast_smoke" if A.smoke else "forecast")
PRED, MODELS = WORK / "pred", WORK / "models"
RUNS = WORK / "runs" if A.smoke else REPO / "results" / "nb6_bdg2" / "forecast_runs"
SUMMARY = WORK / "forecast_summary.json" if A.smoke else REPO / "results" / "nb6_bdg2" / "forecast_summary.json"
DEV_RUNS = REPO / "results" / "nb4_forecast" / "dev" / "runs"
EXPECTED = {"electricity": 414, "chilledwater": 290}                       # alignment_2016.json (D63 Outcome)
for d in (PRED, MODELS, RUNS):
    d.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def sha16(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def sha_file(p: Path) -> str:
    return sha16(p.read_bytes())


CODE = dict(tool=sha_file(Path(__file__)), forecast=sha_file(REPO / "src" / "forecast.py"),
            bdg2_io=sha_file(REPO / "src" / "bdg2_io.py"), cleaners=sha_file(REPO / "src" / "cleaners.py"),
            tcca=sha_file(REPO / "src" / "tcca.py"))


# ------------------------------------------------------------------ grid, calendar, samples, weather
def samples_b(grid: pd.DatetimeIndex, period: np.ndarray, hz: str) -> tuple[np.ndarray, np.ndarray]:
    """forecast.samples on BDG2's grid: h1 tau = t - 1; da tau = 23:00, leads 1-24, target in `period`."""
    period = np.asarray(period, bool)
    if hz == "h1":
        t = np.flatnonzero(period)
        t = t[t >= 1]
        return t - 1, np.ones(len(t), np.int16)
    tau = np.repeat(np.flatnonzero(np.asarray(grid.hour) == fc.DA_ISSUE_HOUR), 24)
    lead = np.tile(np.arange(1, 25, dtype=np.int16), len(tau) // 24)
    t = tau + lead
    keep = t < len(grid)
    keep[keep] = period[t[keep]]
    return tau[keep], lead[keep]


def site_weather(grid: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """{site: (NT_B, len(WVARS))} in HEEW's column order (row 29); absent columns NaN; no fill."""
    cols = {"Temperature": "airTemperature", "Dew Point": "dewTemperature", "Wind Speed": "windSpeed",
            "Pressure": "seaLvlPressure", "Precip": "precipDepth1HR"}
    w = pd.read_csv(bio.DATA / "weather" / "weather.csv", parse_dates=["timestamp"])
    out = {}
    for s in SITES:
        ws = w[w.site_id == s].groupby("timestamp")[list(cols.values())].mean().reindex(grid)
        a = np.full((len(grid), len(WVARS)), np.nan)
        for j, c in enumerate(WVARS):
            if c in cols:
                a[:, j] = ws[cols[c]].to_numpy(float)
        out[s] = a
    return out


# ------------------------------------------------------------------ versions and cell labels
def build_type(meter: str) -> dict:
    sel = bio.selected(meter, sites=SITES)
    raw, grid = sel["raw"], sel["grid"]
    assert A.smoke or len(sel["names"]) == EXPECTED[meter], (meter, len(sel["names"]))
    valid = valid_raw(raw)
    M = bio.truth_mask(raw, meter)
    cleaned = bio.load_raw(meter, cleaned=True)[sel["names"]].to_numpy(float).T
    pc = np.isfinite(cleaned)
    check = dict(cleaned_value_changed=int((valid & pc & ~np.isclose(raw, cleaned, rtol=1e-9, atol=1e-9)).sum()),
                 cleaned_value_added=int((pc & ~valid).sum()))
    assert check["cleaned_value_changed"] == 0 and check["cleaned_value_added"] == 0, check
    rel_removed = valid & ~pc
    y_heew, heew_changed, heew_lab, heew_minus1 = cl.run_c_heew(raw)
    r5, _ = r5_gross_outliers(raw)
    V = {"B-raw": np.where(M, raw, np.nan),
         "B-HEEW": y_heew,
         "B-rel": np.where(M & ~rel_removed, raw, np.nan)}
    return dict(sel=sel, grid=grid, raw=raw, valid=valid, M=M, V=V, rel_removed=rel_removed, heew_changed=heew_changed,
                heew_lab=heew_lab, heew_minus1=heew_minus1, r5=r5, check=check)


def arr_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ one (type, horizon, version)
def run_unit(meter: str, B: dict, W: dict, CAL: np.ndarray, hz: str, ver: str, summ: dict):
    import lightgbm as lgb
    assert lgb.__version__ == "4.6.0", lgb.__version__
    k = bio.HEEW_VAR[meter]
    key = f"{meter}_{hz}_{ver}"
    grid = B["grid"]
    year, month = np.asarray(grid.year), np.asarray(grid.month)
    TRAIN, FIT, VAL, TEST = (year == 2016), (year == 2016) & (month <= 9), (year == 2016) & (month >= 10), (year == 2017)
    x = B["V"][ver]
    ok = np.isfinite(x)
    names_all = B["sel"]["names"]
    own = fc.weekly_scale(x, ok, TRAIN)
    keep = np.isfinite(own) & (ok & TRAIN[None, :]).any(1)
    names = [n for n, kp in zip(names_all, keep) if kp]
    dropped = [n for n, kp in zip(names_all, keep) if not kp]
    site = B["sel"]["site"][keep]
    x, ok, own = x[keep], ok[keep], own[keep]
    ys = x / own[:, None]
    dev = json.loads((DEV_RUNS / f"lgbm_{k}_building_{hz}_V1.json").read_text(encoding="utf-8"))
    cfg = dev["configs"][dev["selected"]]
    NAMES = fc.feature_names(hz)
    CAT = [NAMES.index("series")]
    BASE = dict(feature_pre_filter=False, verbose=-1, max_bin=255, force_row_wise=True, deterministic=True,
                num_threads=A.threads)
    ih = arr_hash(np.array(names), x, ok, own, *[W[s] for s in SITES])
    js_path = RUNS / f"{key}.json"
    rec = json.loads(js_path.read_text(encoding="utf-8")) if js_path.exists() else {}
    if rec.get("input_hash") != ih:
        rec = dict(key=key, meter=meter, horizon=hz, version=ver, input_hash=ih, refits={})
    todo = [s for s in SEEDS if str(s) not in rec["refits"] or not (PRED / f"{key}_s{s}.npz").exists()]
    if not todo:
        log(f"{key}: done, skipped")
        return rec
    log(f"{key}: {len(names)} meters ({len(dropped)} left out: no own 2016 scale)")
    t1 = time.perf_counter()

    def design(period):
        """rows for every (meter, sample) with target in period, site by site (each site its own weather)."""
        tau, lead = samples_b(grid, period, hz)
        Xs, ts, rs = [], [], []
        for s in SITES:
            idx = np.flatnonzero(site == s)
            if not len(idx):
                continue
            X, t = fc.design(ys, idx, tau, lead, W[s], CAL, hz, series_codes=idx)
            Xs.append(X)
            ts.append(t)
            rs.append(np.repeat(idx, len(tau)))
        return np.concatenate(Xs), np.concatenate(ts), np.concatenate(rs)

    parts = {}
    for p, per in (("fit", FIT), ("val", VAL), ("train", TRAIN)):
        X, t, r = design(per)
        okr = ok[r, t]
        parts[p] = (X[okr], ys[r, t][okr].astype(np.float32))
        del X
    Xe, te, re_ = design(TEST)                    # 2017 rows: features only (inputs up to the issue hour)
    t_test0 = int(np.flatnonzero(TEST)[0])
    build_s = time.perf_counter() - t1
    dfit = lgb.Dataset(parts["fit"][0], parts["fit"][1], feature_name=NAMES, categorical_feature=CAT, params=BASE,
                       free_raw_data=True)
    dval = lgb.Dataset(parts["val"][0], parts["val"][1], reference=dfit, feature_name=NAMES, categorical_feature=CAT)
    dtr = lgb.Dataset(parts["train"][0], parts["train"][1], feature_name=NAMES, categorical_feature=CAT, params=BASE,
                      free_raw_data=True)
    dfit.construct(); dval.construct(); dtr.construct()
    rows = {p: int(len(v[1])) for p, v in parts.items()}
    del parts
    for s in todo:
        params = dict(BASE, **cfg, metric="l1", bagging_freq=1, bagging_seed=s, feature_fraction_seed=s)
        t2 = time.perf_counter()
        es = lgb.train(params, dfit, num_boost_round=ROUNDS, valid_sets=[dval],
                       callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        es_s = time.perf_counter() - t2
        rounds = int(es.best_iteration)
        assert 1 <= rounds <= ROUNDS
        t3 = time.perf_counter()
        bst = lgb.train(params, dtr, num_boost_round=rounds)
        fit_s = time.perf_counter() - t3
        assert bst.current_iteration() == rounds
        t4 = time.perf_counter()
        p = bst.predict(Xe, num_iteration=rounds)
        pred_s = time.perf_counter() - t4
        P = np.full((len(names), int(TEST.sum())), np.nan)
        P[re_, te - t_test0] = p
        P = (P * own[:, None]).astype(np.float32)
        assert np.isfinite(P).all()
        np.savez_compressed(PRED / f"{key}_s{s}.npz", pred=P, names=np.array(names))
        mtxt = bst.model_to_string(num_iteration=rounds).encode("utf-8")
        with gzip.GzipFile(MODELS / f"{key}_s{s}.txt.gz", "wb", compresslevel=6, mtime=0) as fh:
            fh.write(mtxt)
        rec["refits"][str(s)] = dict(rounds=rounds, at_cap=bool(rounds >= ROUNDS - PATIENCE),
                                     es_best_l1_val_2016q4=float(es.best_score["valid_0"]["l1"]),
                                     es_fit_s=es_s, fit_s=fit_s, predict_s=pred_s, build_s=build_s,
                                     model_sha=sha16(mtxt), pred_file=f"pred/{key}_s{s}.npz")
        rec.update(names=names, dropped=dropped, own_scale=own.tolist(), config=cfg, config_from=
                   f"results/nb4_forecast/dev/runs/lgbm_{k}_building_{hz}_V1.json (selected {dev['selected']})",
                   rows=rows, sites=list(SITES), seeds=list(SEEDS), rounds_cap=ROUNDS, patience=PATIENCE,
                   features=NAMES, code=CODE, lightgbm=lgb.__version__, threads=A.threads,
                   machine=platform.processor(), test_rows=int(len(te)), scored=False,
                   test_year_used_as_target=False)
        js_path.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
        log(f"  {key} seed {s}: early stopping at {rounds} rounds ({es_s:.0f} s), refit {fit_s:.0f} s, "
            f"predict {pred_s:.0f} s")
    return rec


# ------------------------------------------------------------------ main
if __name__ == "__main__":                       # cleaners and C-BDG2 helpers may use process pools (spawn)
    summ = dict(decision="D62 (ii), D63 (four sites), D64 (predictions before D60, no score)", sites=list(SITES),
                types=list(TYPES), horizons=list(HZ), versions=list(VERSIONS), seeds=list(SEEDS), scored=False,
                units={}, checks={})
    if SUMMARY.exists() and not A.smoke:
        summ.update({k_: v for k_, v in json.loads(SUMMARY.read_text(encoding="utf-8")).items()
                     if k_ in ("units", "checks")})
    for meter in TYPES:
        t = time.perf_counter()
        B = build_type(meter)
        grid = B["grid"]
        W = site_weather(grid)
        CAL = np.column_stack([grid.hour, grid.dayofweek, grid.month, bio.holiday_hours(grid)]).astype(np.float32)
        np.savez_compressed(WORK / f"sets_{meter}.npz", names=np.array(B["sel"]["names"]), site=B["sel"]["site"],
                            M=B["M"], valid=B["valid"], rel_removed=B["rel_removed"], heew_changed=B["heew_changed"],
                            heew_label=B["heew_lab"], heew_minus1=B["heew_minus1"], r5=B["r5"],
                            t_ns=bio.t_ns(grid))
        summ["checks"][meter] = dict(B["check"], meters=len(B["sel"]["names"]),
                                     per_site={s: int(len(r)) for s, r in B["sel"]["rows"].items()},
                                     weather_missing_share={s: [round(float(np.isnan(W[s][:, j]).mean()), 4)
                                                                for j in range(len(WVARS))] for s in SITES},
                                     version_cells={v: int(np.isfinite(x).sum()) for v, x in B["V"].items()},
                                     setup_s=round(time.perf_counter() - t, 1))
        log(f"{meter}: {len(B['sel']['names'])} meters, setup {time.perf_counter() - t:.0f} s; {summ['checks'][meter]}")
        for hz in HZ:
            for ver in VERSIONS:
                rec = run_unit(meter, B, W, CAL, hz, ver, summ)
                summ["units"][f"{meter}_{hz}_{ver}"] = dict(meters=len(rec.get("names", [])),
                                                             dropped=rec.get("dropped", []),
                                                             rounds={s: r["rounds"] for s, r in rec["refits"].items()})
                SUMMARY.write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    preds = [p for p in PRED.glob("*.npz")]
    summ["storage_bytes"] = dict(pred=sum(p.stat().st_size for p in preds),
                                 models=sum(p.stat().st_size for p in MODELS.glob("*.txt.gz")),
                                 sets=sum(p.stat().st_size for p in WORK.glob("sets_*.npz")))
    summ["n_pred_files"] = len(preds)
    summ["complete"] = len(preds) == len(TYPES) * len(HZ) * len(VERSIONS) * len(SEEDS)
    summ["runtime_s_this_session"] = round(time.time() - T0, 1)
    SUMMARY.write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    log(f"NB6 part (ii) predictions: {len(preds)} files, complete {summ['complete']}; no score")
