"""NB6 part (ii) measures (D62 rows 32-33, D64): scores the saved 2017 LightGBM predictions on BDG2 (Bull, Fox, Hog,
Moose; D63) for the three versions B-raw, B-HEEW, B-rel, both horizons, seeds 0-1.

THE 2017 SCORE RUNS ONCE, IN THE D60 SCORING PASS (after the deep test folds). Before that, only --selftest (synthetic
arrays, no BDG2 file read) and --check (lists what the pass needs, reads no prediction) may run.

Evaluation sets on the 2017 hours (docs/transfer_protocol.md row 32), from data/interim/nb6_bdg2/forecast/sets_<type>.npz
written by tools/nb6_forecast_run.py; truth = the raw reading except for E^all-B:
  E_all_B   cells where the version has a value; truth = the version's own value (B-HEEW: C-HEEW's output)
  E_meas_B  M & ~heew_changed            (measured, and C-HEEW leaves the reading unchanged)
  E_rep_B   valid & heew_changed & ~heew_minus1 & ~r5   (C-HEEW replaced a valid reading; R5's gross cells out)
  E_del_B   valid & heew_minus1          (C-HEEW deletes a valid reading: -1)
  E_rem_B   rel_removed                  (valid readings the released cleaned file removes)
Metric (row 33, frozen): MASE with the Eq. 7 scale = mean |r_t - r_{t-168}| over M = 1 pairs of the training year
2016 (NB4's training-years rule; D48: a meter with a zero scale or no pair is left out and counted); per-meter MASE,
median over meters, seed mean of seeds 0-1 before the median. Tests: Wilcoxon signed-rank across meters on the
per-meter seed-mean MASE, contrasts B-HEEW - B-raw and B-rel - B-raw on the meters both versions keep, Holm in the
family (type, horizon, set) (D54). Also per site and the truth > 0 subset.

Outputs (results/nb6_bdg2/scores/): scores.csv (type, horizon, version, seed, set, subset, site, meters, cells, median,
mean, pooled), per_meter.csv.gz, version_tests.csv, summary.json.

    python -E -P -X utf8 tools/nb6_forecast_score.py --selftest
    python -E -P -X utf8 tools/nb6_forecast_score.py --check
    python -E -P -X utf8 tools/nb6_forecast_score.py --scoring-pass        # D60 only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

WORK = REPO / "data" / "interim" / "nb6_bdg2" / "forecast"
RUNS = REPO / "results" / "nb6_bdg2" / "forecast_runs"
SUMMARY_RUN = REPO / "results" / "nb6_bdg2" / "forecast_summary.json"
OUT = REPO / "results" / "nb6_bdg2" / "scores"
DEEP_STATUS = REPO / "results" / "nb4_forecast" / "deep_test" / "status.csv"
TYPES, HZ, VERSIONS, SEEDS = ("electricity", "chilledwater"), ("h1", "da"), ("B-raw", "B-HEEW", "B-rel"), (0, 1)
SETS = ("E_all_B", "E_meas_B", "E_rep_B", "E_del_B", "E_rem_B")
CONTRASTS = (("B-HEEW", "B-raw"), ("B-rel", "B-raw"))


# ------------------------------------------------------------------ measures (pure functions; the selftest uses them)
def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values; NaN kept and not counted (as src/nb4_scoring.holm)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m:
        order = ok[np.argsort(p[ok], kind="mergesort")]
        out[order] = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    return out


def eq7_scale(raw: np.ndarray, M: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(scale, status): mean |r_t - r_{t-168}| over M = 1 pairs with t in the training year; D48 status."""
    v = np.where(M, raw, np.nan)
    d = np.abs(v[:, 168:] - v[:, :-168])
    d[:, ~np.asarray(train, bool)[168:]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanmean(d, axis=1)
    pairs = np.isfinite(d).sum(1)
    status = np.where(pairs == 0, "no_pairs", np.where(s > 0, "ok", "zero"))
    return np.where(status == "ok", s, np.nan), status


def per_meter(pred: np.ndarray, truth: np.ndarray, cells: np.ndarray, scale: np.ndarray):
    """(per-meter MASE (n,), cells (n,), |e|/scale sums (n,)); NaN where a meter has no cell or no scale."""
    c = cells & np.isfinite(pred) & np.isfinite(truth) & np.isfinite(scale)[:, None]
    e = np.where(c, np.abs(np.nan_to_num(pred) - np.nan_to_num(truth)), 0.0)
    n = c.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, e.sum(1) / np.maximum(n, 1) / scale, np.nan), n, e.sum(1) / scale


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon signed-rank on paired per-meter values a - b (finite pairs only)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    ok = np.isfinite(d)
    W = p = np.nan
    if ok.sum() > 5 and (d[ok] != 0).any():
        w = stats.wilcoxon(d[ok])
        W, p = float(w.statistic), float(w.pvalue)
    return dict(meters=int(ok.sum()), median_diff=float(np.median(d[ok])) if ok.any() else np.nan,
                meters_a_lower=int((d[ok] < 0).sum()), W=W, p=p)


def eval_sets(S: dict, V: dict, raw: np.ndarray, test: np.ndarray) -> dict:
    """{set: (cells (n, 2017 h), truth (n, 2017 h)) per version for E_all_B, shared otherwise}."""
    T = lambda a: np.asarray(a)[:, test]   # noqa: E731
    base = {"E_meas_B": T(S["M"] & ~S["heew_changed"]),
            "E_rep_B": T(S["valid"] & S["heew_changed"] & ~S["heew_minus1"] & ~S["r5"]),
            "E_del_B": T(S["valid"] & S["heew_minus1"]),
            "E_rem_B": T(S["rel_removed"])}
    out = {st: (c, T(raw)) for st, c in base.items()}
    out["E_all_B"] = {v: (np.isfinite(T(x)), T(x)) for v, x in V.items()}
    return out


# ------------------------------------------------------------------ selftest (synthetic arrays only)
def selftest() -> dict:
    rng = np.random.default_rng(64)
    n, NT = 30, 24 * 7 * 6
    train = np.zeros(NT, bool)
    train[: NT // 2] = True
    raw = 10 + np.sin(np.arange(NT) * 2 * np.pi / 24)[None, :] + rng.normal(0, 0.5, (n, NT))
    M = np.ones((n, NT), bool)
    M[0] = False                                                   # no pair at all
    raw[1] = 5.0                                                   # zero scale
    sc, st = eq7_scale(raw, M, train)
    d = np.abs(raw[2, 168:] - raw[2, :-168])[train[168:]]
    truth = raw[:, ~train]
    pa = truth + rng.normal(0, 1.0, truth.shape)
    pb = truth + rng.normal(0, 0.2, truth.shape)
    cells = np.ones_like(truth, bool)
    ma, na_, _ = per_meter(pa, truth, cells, sc)
    mb, _, _ = per_meter(pb, truth, cells, sc)
    direct = np.abs(pa[2] - truth[2]).mean() / sc[2]
    ct = contrast(mb, ma)
    S = dict(M=np.ones((2, 6), bool), valid=np.ones((2, 6), bool),
             heew_changed=np.array([[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0]], bool),
             heew_minus1=np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]], bool),
             r5=np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]], bool),
             rel_removed=np.array([[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0]], bool))
    E = eval_sets(S, {"B-raw": np.ones((2, 6))}, np.ones((2, 6)), np.ones(6, bool))
    checks = {
        "status_no_pairs_and_zero": st[0] == "no_pairs" and st[1] == "zero" and (st[2:] == "ok").all(),
        "scale_matches_direct": bool(np.isclose(sc[2], d.mean())),
        "left_out_meters_have_no_mase": bool(np.isnan(ma[:2]).all() and np.isfinite(ma[2:]).all()),
        "mase_matches_direct": bool(np.isclose(ma[2], direct)),
        "better_model_lower_and_significant": ct["median_diff"] < 0 and ct["p"] < 1e-4 and ct["meters"] == n - 2,
        "holm": bool(np.allclose(holm(np.array([0.01, 0.04, np.nan, 0.03])), [0.03, 0.06, np.nan, 0.06],
                                 equal_nan=True)),
        "E_meas_excludes_changed": int(E["E_meas_B"][0].sum()) == 9,
        "E_rep_excludes_minus1_and_r5": int(E["E_rep_B"][0].sum()) == 1 and bool(E["E_rep_B"][0][0, 1]),
        "E_del_is_minus1": int(E["E_del_B"][0].sum()) == 1 and bool(E["E_del_B"][0][0, 2]),
        "E_rem_is_release_removed": int(E["E_rem_B"][0].sum()) == 1 and bool(E["E_rem_B"][0][0, 3]),
        "E_all_per_version": set(E["E_all_B"]) == {"B-raw"},
    }
    return {k: bool(v) for k, v in checks.items()}


# ------------------------------------------------------------------ readiness (reads no prediction)
def readiness() -> dict:
    out = {}
    if DEEP_STATUS.exists():
        stt = pd.read_csv(DEEP_STATUS)
        out["deep_test_done"] = bool(len(stt) and (stt["status"] == "done").all())
        out["deep_test_units"] = f"{int((stt['status'] == 'done').sum())}/{len(stt)}"
    else:
        out["deep_test_done"] = False
    summ = json.loads(SUMMARY_RUN.read_text(encoding="utf-8")) if SUMMARY_RUN.exists() else {}
    want = [f"{t}_{h}_{v}_s{s}.npz" for t in TYPES for h in HZ for v in VERSIONS for s in SEEDS]
    have = {p.name for p in (WORK / "pred").glob("*.npz")} if (WORK / "pred").exists() else set()
    out["nb6_pred_files"] = f"{len(set(want) & have)}/{len(want)}"
    out["nb6_complete"] = bool(summ.get("complete")) and set(want) <= have
    out["sets_files"] = all((WORK / f"sets_{t}.npz").exists() for t in TYPES)
    return out


# ------------------------------------------------------------------ the scoring pass
def scoring_pass():
    import bdg2_io as bio
    import cleaners as cl
    import forecast as fc
    from provenance import valid_raw

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, pm_rows, tests = [], [], []
    for meter in TYPES:
        S = dict(np.load(WORK / f"sets_{meter}.npz", allow_pickle=False))
        sel = bio.selected(meter, sites=("Bull", "Fox", "Hog", "Moose"))
        names_all = list(sel["names"])
        assert names_all == list(S["names"]), meter
        raw = sel["raw"]
        grid = sel["grid"]
        year = np.asarray(grid.year)
        TRAIN, TEST = year == 2016, year == 2017
        assert (valid_raw(raw) == S["valid"]).all() and (bio.truth_mask(raw, meter) == S["M"]).all()
        y_heew, changed, _, minus1 = cl.run_c_heew(raw)
        assert (changed == S["heew_changed"]).all() and (minus1 == S["heew_minus1"]).all()
        V = {"B-raw": np.where(S["M"], raw, np.nan), "B-HEEW": y_heew,
             "B-rel": np.where(S["M"] & ~S["rel_removed"], raw, np.nan)}
        scale, status = eq7_scale(raw, S["M"], TRAIN)
        E = eval_sets(S, V, raw, TEST)
        site = np.asarray(S["site"])
        for hz in HZ:
            seedmean = {}
            for ver in VERSIONS:
                rec = json.loads((RUNS / f"{meter}_{hz}_{ver}.json").read_text(encoding="utf-8"))
                keep = np.array([n in set(rec["names"]) for n in names_all])
                assert [n for n, k in zip(names_all, keep) if k] == rec["names"]
                own = fc.weekly_scale(V[ver][keep], np.isfinite(V[ver][keep]), TRAIN)
                assert np.allclose(own, rec["own_scale"], rtol=1e-9), (meter, hz, ver)   # same inputs as the fit
                acc = {}
                for s in SEEDS:
                    z = np.load(WORK / "pred" / f"{meter}_{hz}_{ver}_s{s}.npz")
                    assert list(z["names"]) == rec["names"]
                    P = np.full((len(names_all), int(TEST.sum())), np.nan)
                    P[keep] = z["pred"].astype(float)
                    for st in SETS:
                        c, tr = E[st][ver] if st == "E_all_B" else E[st]
                        for sub in ("all", "truth>0"):
                            cc = c & (tr > 0) if sub == "truth>0" else c
                            m_, n_, es = per_meter(P, tr, cc, scale)
                            acc.setdefault((st, sub), []).append(m_)
                            for st_site in ("all",) + tuple(np.unique(site)):
                                r = np.isfinite(m_) & ((site == st_site) if st_site != "all" else True)
                                rows.append(dict(type=meter, horizon=hz, version=ver, seed=s, set=st, subset=sub,
                                                 site=st_site, meters=int(r.sum()), cells=int(n_[r].sum()),
                                                 median=float(np.median(m_[r])) if r.any() else np.nan,
                                                 mean=float(m_[r].mean()) if r.any() else np.nan,
                                                 pooled=float(es[r].sum() / n_[r].sum()) if n_[r].sum() else np.nan,
                                                 meters_left_out_scale_zero=int((status == "zero").sum()),
                                                 meters_left_out_no_pair=int((status == "no_pairs").sum())))
                            if sub == "all":
                                pm_rows += [dict(type=meter, horizon=hz, version=ver, seed=s, set=st, meter=n,
                                                 site=site[i], mase=m_[i], cells=int(n_[i]))
                                            for i, n in enumerate(names_all) if np.isfinite(m_[i])]
                for key, lst in acc.items():
                    seedmean[(ver,) + key] = np.nanmean(np.vstack(lst), 0) if np.isfinite(np.vstack(lst)).any() \
                        else np.full(len(names_all), np.nan)
            for st in SETS:
                for sub in ("all", "truth>0"):
                    for a, b in CONTRASTS:
                        tests.append(dict(type=meter, horizon=hz, set=st, subset=sub, contrast=f"{a}-{b}",
                                          family=f"{meter} | {hz} | {st} | {sub}",
                                          **contrast(seedmean[(a, st, sub)], seedmean[(b, st, sub)])))
    R = pd.DataFrame(rows)
    T = pd.DataFrame(tests)
    T["p_holm"] = T.groupby("family").p.transform(lambda s: pd.Series(holm(s.values), index=s.index))
    R.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(pm_rows).to_csv(OUT / "per_meter.csv.gz", index=False)
    T.to_csv(OUT / "version_tests.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(dict(
        decision="D62 rows 32-33, D60 scoring pass", sets=list(SETS), contrasts=[f"{a}-{b}" for a, b in CONTRASTS],
        scale="Eq. 7 over M = 1 pairs of 2016 (D48 left-out counted)", runtime_s=round(time.perf_counter() - t0, 1),
        files=["scores.csv", "per_meter.csv.gz", "version_tests.csv"]), indent=1), encoding="utf-8")
    print(f"NB6 part (ii) scored: {len(R)} rows, {len(T)} tests, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check", action="store_true", help="what the scoring pass needs (reads no prediction)")
    ap.add_argument("--scoring-pass", action="store_true")
    ap.add_argument("--out", default=None, help="output folder (D68: the D60 pass writes results/nb5/test/nb6)")
    A = ap.parse_args()
    if A.out:
        OUT = Path(A.out)
    if A.selftest:
        res = selftest()
        print(json.dumps(res, indent=1))
        assert all(res.values()), res
        print("selftest passed (synthetic arrays; no BDG2 file read)")
        sys.exit(0)
    ready = readiness()
    if A.check or not A.scoring_pass:
        print(json.dumps(ready, indent=1))
        if not A.scoring_pass:
            print("D60/D64: the NB6 2017 score runs once, in the scoring pass after the deep test folds "
                  "(--scoring-pass then).")
        sys.exit(0 if A.check else 1)
    if not (ready["deep_test_done"] and ready["nb6_complete"] and ready["sets_files"]):
        sys.exit(f"D60 gate not met: {ready}")
    scoring_pass()
