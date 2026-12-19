"""Projection for D61 (PROPOSED): forecasting on NB3's injected cells, prediction only (guide §11, last measurement).

Reads only saved files; computes no score and opens no test-fold prediction:
- results/nb3_injection/test_events.csv.gz (the 8 % masks = every event of a (seed, variable, community); D29 a) ->
  injected cells per seed, variable and test fold (A: 2018-2019, B: 2020-2022);
- results/nb4_forecast/folds/runs/lgbm_<k>_building_<hz>_V2_<fold>.json (fit and run times; V1 where V2 is not done)
  -> LightGBM prediction + saving time per seed = (runtime - build - fits) / seeds, per predicted row;
- results/nb4_forecast/dev_deep/units/nhits_<k>_building_<hz>_V2_s*.json (T4 prediction and frame times, one year).
The rows predicted are the eligible cells of the test years (source stretches, D27 item 3), estimated as injected
cells / 0.08 (the 8 % mask is drawn uniformly over the eligible cells). Upper bound for LightGBM: the fold-run time
includes saving the predictions and the gzip of the booster.

Writes results/nb3_forecast/plan.json. Usage: python -E -P -X utf8 tools/nb3_forecast_plan.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from heew_io import GRID  # noqa: E402

OUT = ROOT / "results" / "nb3_forecast"
RUNS = ROOT / "results" / "nb4_forecast" / "folds" / "runs"
DEEP = ROOT / "results" / "nb4_forecast" / "dev_deep" / "units"
VARS, HZ, FOLDS = ("E", "C"), ("h1", "da"), {"A": (2018, 2019), "B": (2020, 2021, 2022)}
SEEDS, CLEANERS, LGBM_SEEDS, NHITS_SEEDS, RATE = range(10), ("C0", "C-lin", "C-snaive", "C-HEEW", "C-BDG2"), 2, 3, 0.08
yr = np.asarray(GRID.year)
hours = {f: int(np.isin(yr, ys).sum()) for f, ys in FOLDS.items()}

# injected cells per (seed, variable, fold)
ev = pd.read_csv(ROOT / "results" / "nb3_injection" / "test_events.csv.gz")
ev = ev[ev.variable.isin(VARS)]
inj = {}
for (s, k), g in ev.groupby(["seed", "variable"]):
    for f, ys in FOLDS.items():
        n = 0
        for a, L, c in zip(g.start_idx, g.length, g.cells):
            n += int(np.isin(yr[a:a + L], ys).sum()) * (c // L)
        inj[(int(s), k, f)] = n
inj_med = {f"{k}_{f}": st.median(inj[(s, k, f)] for s in SEEDS) for k in VARS for f in FOLDS}
elig = {key: v / RATE for key, v in inj_med.items()}

# LightGBM: prediction + saving per seed and per row, from the fold runs
lg, lg_rows = {}, {}
for k in VARS:
    for hz in HZ:
        for f in FOLDS:
            for V in ("V2", "V1"):
                p = RUNS / f"lgbm_{k}_building_{hz}_{V}_{f}.json"
                if p.exists():
                    break
            d = json.loads(p.read_text(encoding="utf-8"))
            fits = sum(r["fit_s"] for r in d["refits"])
            pred = (d["runtime_s"] - d["refits"][0]["build_s"] - fits) / len(d["refits"])
            rows = d["n_series"] * hours[f]
            frac = min(1.0, elig[f"{k}_{f}"] / rows)
            lg[f"{k}_{hz}_{f}"] = dict(source=p.name, pred_s_per_seed_all_rows=round(pred, 1), rows_all=rows,
                                       rows_eligible=round(elig[f"{k}_{f}"]), share=round(frac, 3),
                                       pred_s_per_seed_eligible=round(pred * frac, 1))
per_seed_cleaner = sum(v["pred_s_per_seed_eligible"] for v in lg.values()) * LGBM_SEEDS / 3600
lgbm = dict(units=lg, h_per_test_seed_and_cleaner_both_lgbm_seeds=round(per_seed_cleaner, 3),
            cpu_h={"5 cleaners, LightGBM seeds 0-1": round(per_seed_cleaner * 50, 1),
                   "4 cleaners (C0 = C-BDG2 at injected cells), seeds 0-1": round(per_seed_cleaner * 40, 1),
                   "5 cleaners, seed 0": round(per_seed_cleaner * 25, 1),
                   "4 cleaners, seed 0": round(per_seed_cleaner * 20, 1)},
            note="upper bound: the fold-run time includes saving predictions and the booster gzip; time one unit first")

# N-HiTS: T4 prediction + frame per evaluation year (development fold), x test years, all rows (upper)
nh = {}
for k in VARS:
    for hz in HZ:
        u = [json.loads(p.read_text(encoding="utf-8")) for p in DEEP.glob(f"nhits_{k}_building_{hz}_V2_s*.json")]
        u = [x for x in u if "predict_s" in x]
        nh[f"{k}_{hz}"] = dict(n=len(u), predict_s_per_year=round(st.median(x["predict_s"] for x in u), 2),
                               frame_s=round(st.median(x["frame_s"] for x in u), 2))
years = sum(len(v) for v in FOLDS.values())
per = sum(v["predict_s_per_year"] * years + v["frame_s"] * len(FOLDS) for v in nh.values())  # one model seed
nhits = dict(units=nh, s_per_test_seed_cleaner_model_seed=round(per, 1),
             gpu_h_5_cleaners=round(per * NHITS_SEEDS * 50 / 3600, 2),
             note="prediction and frames only, on a T4; add loading the 24 saved V2 units and building the inputs "
                  "(not measured); upper estimate x1.5")
nhits["gpu_h_5_cleaners_upper"] = round(nhits["gpu_h_5_cleaners"] * 1.5, 2)

res = dict(decision="D61 (PROPOSED)", rate=RATE, test_seeds=list(SEEDS), cleaners=list(CLEANERS),
           test_hours=hours, injected_cells_test_years_median=inj_med,
           injected_cells_test_years_range={f"{k}_{f}": [min(inj[(s, k, f)] for s in SEEDS),
                                                          max(inj[(s, k, f)] for s in SEEDS)] for k in VARS for f in FOLDS},
           lightgbm=lgbm, nhits=nhits)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "plan.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
