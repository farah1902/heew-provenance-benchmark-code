"""NB4 compute estimate per model family, with the 30 % search subset (D40 item b). No model is scored.

Measured on this machine (8 threads) and projected; every projection is linear in the stated driver:
  - LightGBM: the NB4 smoke test (`results/nb4_forecast/smoke_*.json|csv`; Electricity buildings, h = 1, 139 series,
    3 training years). Fit time is taken as proportional to training rows (series x years); prediction time per
    2017 prediction = (notebook runtime - search fits - refits) / (2 versions x 25 predictions).
  - Ridge: one fit of scikit-learn Ridge on a random design of the Tao-style size (26,280 rows = 3 years; 300 columns),
    median of 5; the design is not the real one (it is not built yet).
  - MSTL + AutoETS (statsforecast): fit + 24-step forecast on BN002 Electricity (V0) ending 2016-12-31 23:00, for each
    season set x window of D38 item 7 (damped allowed / not). One series only.
  - Chronos-Bolt: `results/nb4_forecast/chronos_timing_sample7*.json` (tools/chronos_timing.py).
  - N-HiTS and PatchTST: not measured (Colab GPU); fit counts only.
Series counts are guide §8 (Tier A/B). Dev fold = train 2014-2016, validate 2017; test folds = 2018-2022 (not run).
Needs statsforecast and scikit-learn (run with the Chronos environment of tools/chronos_timing.py).
Run from the repo root: <env>/Scripts/python -X utf8 tools/nb4_compute_estimate.py   (about 6 min)
Writes results/nb4_forecast/compute_estimate.json and compute_estimate.csv.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import GRID, IDX                         # noqa: E402
import forecast as fc                                  # noqa: E402

O = REPO / "results" / "nb4_forecast"
SHARE = 0.30
VERSIONS = 3                                           # V0, V1, V2 (V3 is a later LightGBM control)
HORIZONS = 2
TEST_YEARS = {2018: 4, 2019: 5, 2020: 6, 2021: 7, 2022: 8}   # training years per test fold
# guide §8 Tier A/B: buildings and aggregate series per variable
SERIES = {"E": dict(building=146, aggregate=5, tier="A"), "C": dict(building=91, aggregate=5, tier="A"),
          "H": dict(building=45, aggregate=2, tier="B"), "PV": dict(building=46, aggregate=1, tier="B")}
res = dict(share=SHARE, versions=VERSIONS, horizons=HORIZONS, series=SERIES, families={})


def n_sub(n):
    return math.ceil(SHARE * n)


# ------------------------------------------------------------------------------------------------- LightGBM (measured)
S = json.loads((O / "smoke_summary.json").read_text(encoding="utf-8"))
SE = pd.read_csv(O / "smoke_search.csv")
RT = pd.DataFrame(S["runtime_per_fit"])
n0 = S["buildings_scored"]
search_fit = SE.groupby("version").runtime_s.sum().mean()            # 20 configurations, all 139 series
refit = RT[RT.seed > 0].runtime_s.mean()                             # one fit of the selected configuration
pred = (S["runtime_s"] - SE.runtime_s.sum() - RT[RT.seed > 0].runtime_s.sum()) / (2 * 25)
unit_test = sum(5 * (refit * yrs / 3 + pred) for yrs in TEST_YEARS.values())     # 139 series
rows = []
for k, d in SERIES.items():
    for lvl in ("building", "aggregate"):
        n = d[lvl]
        dev = (n_sub(n) / n0) * (search_fit + 20 * pred) + (n / n0) * 5 * (refit + pred)   # one level-horizon-version
        rows.append(dict(family="LightGBM", variable=k, level=lvl, dev_h=dev * VERSIONS * HORIZONS / 3600,
                         test_h=unit_test * n / n0 * VERSIONS * HORIZONS / 3600))
res["families"]["LightGBM"] = dict(measured="NB4 smoke test", search_fit_s_139=search_fit, refit_s_139=refit,
                                   prediction_s_139=pred, unit_test_s_139=unit_test,
                                   note="fit time proportional to training rows; aggregates scaled by series count")

# ---------------------------------------------------------------------------------------------------- Ridge (measured)
from sklearn.linear_model import Ridge                 # noqa: E402
rng = np.random.default_rng(0)
X = rng.standard_normal((26280, 300)).astype(np.float64)
y = rng.standard_normal(26280)
ts = []
for _ in range(5):
    t = time.perf_counter()
    Ridge(alpha=1.0).fit(X, y)
    ts.append(time.perf_counter() - t)
t_ridge = float(np.median(ts))
for k, d in SERIES.items():
    for lvl in ("building", "aggregate"):
        n = d[lvl]
        dev = (20 * n_sub(n) + n) * t_ridge * VERSIONS * HORIZONS
        test = sum(n * t_ridge * yrs / 3 for yrs in TEST_YEARS.values()) * VERSIONS * HORIZONS
        rows.append(dict(family="Ridge", variable=k, level=lvl, dev_h=dev / 3600, test_h=test / 3600))
res["families"]["Ridge"] = dict(measured="random 26,280 x 300 design, median of 5", fit_s=t_ridge,
                                note="one fit per series and alpha; deterministic (no seeds)")

# ------------------------------------------------------------------------------------------- MSTL + AutoETS (measured)
from statsforecast.models import MSTL, AutoETS         # noqa: E402
import statsforecast                                    # noqa: E402
x, _ = fc.version_series("V0", "E")
yb = x[IDX["BN002"]]
tau = int(np.flatnonzero(GRID == np.datetime64("2016-12-31T23:00"))[0])
mt = []
for seas in ([24, 168], [24, 168, 8766]):
    for weeks in (4, 8, 13, 26, 52):
        for damped in (False, True):
            yy = yb[tau - 168 * weeks + 1: tau + 1]
            t = time.perf_counter()
            m = MSTL(season_length=seas, trend_forecaster=AutoETS(model="ZZN", damped=damped)).fit(yy)
            m.predict(h=24)
            mt.append(dict(seasons=str(seas), weeks=weeks, damped=damped, fit_predict_s=time.perf_counter() - t))
MT = pd.DataFrame(mt)
mean_all = MT.fit_predict_s.mean()
mean_daily_weekly = MT[MT.seasons == "[24, 168]"].fit_predict_s.mean()
ISSUES_DA = 365                                        # day-ahead issue times in 2017 (one fit each)
ISSUES_H1 = 8760                                       # h = 1: one decomposition per issue hour (forward() refits)
for k, d in SERIES.items():
    for lvl in ("building", "aggregate"):
        n = d[lvl]
        for label, mean_fit in (("MSTL+AutoETS (D38 grid)", mean_all), ("MSTL+AutoETS ((24,168) only)", mean_daily_weekly)):
            da = (20 * n_sub(n) * ISSUES_DA * mean_fit + n * ISSUES_DA * mean_fit) * VERSIONS
            h1 = (20 * n_sub(n) * ISSUES_H1 * mean_fit + n * ISSUES_H1 * mean_fit) * VERSIONS
            rows.append(dict(family=label, variable=k, level=lvl, dev_h=(da + h1) / 3600, dev_day_ahead_h=da / 3600,
                             test_h=5 * n * (ISSUES_DA + ISSUES_H1) * mean_fit * VERSIONS / 3600))
res["families"]["MSTL+AutoETS"] = dict(
    measured=f"statsforecast {statsforecast.__version__}, BN002 Electricity V0, one series",
    fits=MT.to_dict("records"), mean_fit_s_d38_grid=mean_all, mean_fit_s_24_168=mean_daily_weekly,
    note="one fit per series and issue time; forward() costs as much as a fit, so h = 1 needs one per hour")

# ------------------------------------------------------------------------------------------------- Chronos (measured)
ch = {}
for f in sorted(O.glob("chronos_timing_sample7*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    ch[f.stem] = dict(model=d["model"], context=d["context_length"], ms_per_context=1000 * d["predict_s_total"] / d["contexts_total"],
                      dev_day_ahead_one_version_h=d["projection_365_days_one_version_s"] / 3600,
                      dev_h1_one_version_h=d["projection_h1_one_version_s"] / 3600,
                      dev_both_horizons_three_versions_h=d["projection_both_horizons_three_versions_h"],
                      test_both_horizons_three_versions_h=5 * d["projection_both_horizons_three_versions_h"])
res["families"]["Chronos-Bolt"] = dict(measured="tools/chronos_timing.py, 7 issue days, Tier A (E, C)", options=ch)

# ------------------------------------------------------------------------------------------------ deep (counts only)
deep_fits = {}
for k in ("E", "C"):                                   # Tier A only (guide §8)
    deep_fits[k] = dict(dev_fits_per_model=(20 + 5) * 2 * VERSIONS * HORIZONS,
                        test_fits_per_model=5 * 5 * 2 * VERSIONS * HORIZONS)
res["families"]["N-HiTS, PatchTST"] = dict(measured=None, note="not timed (Colab GPU); fits per model and variable "
                                           "for 2 levels: 20 search fits on the 30 % subset + 5 refits per "
                                           "level-horizon-version (dev); 5 folds x 5 seeds (test)", fits=deep_fits)
res["families"]["Seasonal naive"] = dict(note="no fitting; seconds")

E = pd.DataFrame(rows)
E.to_csv(O / "compute_estimate.csv", index=False)
res["totals_h"] = {fam: dict(dev=float(g.dev_h.sum()), test=float(g.test_h.sum())) for fam, g in E.groupby("family")}
(O / "compute_estimate.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
print(MT.to_string())
print(json.dumps(res["totals_h"], indent=1))
print(json.dumps({k: {kk: round(vv, 2) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in ch.items()}, indent=1))
