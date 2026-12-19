"""D49 item 4: re-project the GPU hours of the deep models in NB4 from the Colab T4 timing (D45, F37), and the budget
statistics of the 8 timing fits (D49 item 3).

Inputs: results/nb4_forecast/deep_timing/timing_fits.csv and run_*.json (tools/nb4_deep_pull.py), universe_counts.csv
(D43), the effective search subsets (D44). Same timing model as tools/nb4_deep_pull.py: fit(n) = a + b n (a: the
1,000 training steps and fixed cost; b n: the validation passes), predict(n) = p0 + p1 n; a test-fold fit costs a
(no validation). The step budget stays 1,000 (D49 item 3), so a and b are used as measured.

Plans (per variable E, C x version V0, V1, V2):
  d49        N-HiTS h = 1 and day-ahead; PatchTST day-ahead only (D49 item 1).
             Development fold: buildings, 20 search fits on the fixed subset + 5 refits (seeds 0-4) on all buildings,
             each with a 2017 prediction; aggregates, no search: 5 refits with the building configuration (D49 item 2).
             Test folds 2018-2022: 5 seeds x (a + predict(n_fold)), buildings and aggregates.
  d49_10cfg  the same with 10 search configurations (the effect asked for in D49 item 4).
  d58        D58 test folds: A (train 2014-2017, predict 2018-2019) and B (train 2014-2019, predict 2020-2022),
             5 seeds x (a + evaluation years x predict(n_fold)) (the prediction is timed for one year); development
             as d49 (done: 15.82 GPU-h measured).
  d58_nhits3000  d58 with N-HiTS at 3,000 steps (D55 pending): N-HiTS a x 3 (an upper bound: a includes fixed costs).
Outputs: results/nb4_forecast/deep_timing/projection_d49.csv, projection_d49.json, timing_budget.csv.
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_projection.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import deep  # noqa: E402

RES = REPO / "results" / "nb4_forecast" / "deep_timing"
F = pd.read_csv(RES / "timing_fits.csv").set_index(["model", "horizon"])
U = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_counts.csv", dtype={"fold": str})
SUB_EFF = {"E": 42, "C": 28}                                     # D44 effective building subsets (dev fold)
PLANS = {"d49": dict(configs=20), "d49_10cfg": dict(configs=10), "d58": dict(configs=20, folds="AB", nhits=1),
         "d58_nhits3000": dict(configs=20, folds="AB", nhits=3)}
FOLDS_D58 = (("A", 2), ("B", 3))                                 # D58: test fold, evaluation years
SCOPE = [("NHITS", "h1"), ("NHITS", "da"), ("PatchTST", "da")]   # D49 item 1
SEEDS, TEST_YEARS, LIMIT_H = 5, range(2018, 2023), 35.0


def n_present(fold, k, lvl, V):
    return int(U.query("fold == @fold and variable == @k and level == @lvl").iloc[0][f"present_{V}"])


rows = []
for plan, spec in PLANS.items():
    for m, hz in SCOPE:
        f = F.loc[(m, hz)]

        def fit(n):
            return f.a_s + f.b_s_per_series * n

        def pred(n):
            return max(f.p0_s + f.p1_s_per_series * n, 0.0)

        a_train = max(f.a_s, 0.0)
        for k in ("E", "C"):
            for V in ("V0", "V1", "V2"):
                for lvl in ("building", "aggregate"):
                    n_dev = n_present("dev", k, lvl, V)
                    if lvl == "building":
                        search = spec["configs"] * (fit(SUB_EFF[k]) + pred(SUB_EFF[k]))
                    else:
                        search = 0.0                              # D49 item 2: no aggregate search
                    refit = SEEDS * (fit(n_dev) + pred(n_dev))
                    if spec.get("folds") == "AB":                 # D58
                        a_m = a_train * (spec["nhits"] if m == "NHITS" else 1)
                        test = sum(SEEDS * (a_m + ey * pred(n_present(fd, k, lvl, V))) for fd, ey in FOLDS_D58)
                    else:
                        test = sum(SEEDS * (a_train + pred(n_present(str(y), k, lvl, V))) for y in TEST_YEARS)
                    rows.append(dict(plan=plan, model=m, horizon=hz, variable=k, level=lvl, version=V, n_dev=n_dev,
                                     search_fits=spec["configs"] if lvl == "building" else 0, refits=SEEDS,
                                     dev_search_h=search / 3600, dev_refit_h=refit / 3600,
                                     dev_h=(search + refit) / 3600, test_h=test / 3600))
P = pd.DataFrame(rows)
P.to_csv(RES / "projection_d49.csv", index=False)

budget = []
for p in sorted(RES.glob("run_*.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    budget.append(dict(key=r["key"], n_series=r["settings"]["n_series"], max_steps=r["settings"]["max_steps"],
                       **deep.budget_stats(r["valid_traj"])))
B = pd.DataFrame(budget)
B.to_csv(RES / "timing_budget.csv", index=False)

out = dict(source="timing_fits.csv (Colab T4, 2026-12-07; F37)", limit_h=LIMIT_H, step_budget=1000, plans={})
for plan in PLANS:
    q = P[P.plan == plan]
    dev, test = float(q.dev_h.sum()), float(q.test_h.sum())
    out["plans"][plan] = dict(
        dev_h=dev, test_h=test, total_h=dev + test, within_limit=bool(dev + test <= LIMIT_H),
        by_model_horizon={f"{m}_{h}": dict(dev=float(g.dev_h.sum()), test=float(g.test_h.sum()))
                          for (m, h), g in q.groupby(["model", "horizon"])},
        by_variable_level={f"{k}_{lvl}": dict(dev=float(g.dev_h.sum()), test=float(g.test_h.sum()))
                           for (k, lvl), g in q.groupby(["variable", "level"])},
        dev_search_h=float(q.dev_search_h.sum()), dev_refit_h=float(q.dev_refit_h.sum()))
out["timing_fits_budget"] = dict(fits=len(B), improving_at_last_check=int(B.improving.fillna(False).sum()),
                                 best_at_last_check=int((B.best_step == B.last_step).sum()))
(RES / "projection_d49.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

pd.set_option("display.width", 200)
for plan, o in out["plans"].items():
    print(f"{plan}: dev {o['dev_h']:.2f} h (search {o['dev_search_h']:.2f}, refits {o['dev_refit_h']:.2f}), "
          f"test {o['test_h']:.2f} h, total {o['total_h']:.2f} h, within {LIMIT_H} h: {o['within_limit']}")
    for k, v in o["by_model_horizon"].items():
        print(f"   {k:12s} dev {v['dev']:6.2f}  test {v['test']:6.2f}")
print(B.round(6).to_string(index=False))
print(out["timing_fits_budget"])
