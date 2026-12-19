"""NB4 smoke test, diagnostics from the saved files (D38 review; no model is refitted).

Reads results/nb4_forecast/smoke_per_series.csv.gz and smoke_search.csv, the version flags and the raw HEEW values.
Writes results/nb4_forecast/smoke_diagnostics.json:
  - per set and version: series-mean MASE (seed 0; the per-series file holds seed 0 only) with and without the building that contributes most
    to the V1 - V0 difference on E_all, and the share of that difference it carries;
  - E_meas: the number of buildings where V1 < V0;
  - that building's 2017 code-3 (E^rep) cells: count, raw value / scoring scale (min, median, max), and the 2017 cells
    of E^meas that follow a code-3 cell within 24 h, and its 2017 R5 (HEEW-R outlier) cells;
  - the search: configurations whose early stopping did not stop before 2,900 of 3,000 rounds (all; learning rate
    >= 0.08).
Run from the repo root: python -E -P -X utf8 tools/nb4_smoke_diag.py   (a few seconds)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import load_energy, BN, BN_ROWS, YEAR          # noqa: E402
import versions as vs                                         # noqa: E402
import forecast as fc                                         # noqa: E402

OUT = REPO / "results" / "nb4_forecast"
K = "E"
TRAIN = (YEAR >= 2014) & (YEAR <= 2016)
VAL = YEAR == 2017

d = pd.read_csv(OUT / "smoke_per_series.csv.gz")
m = d.set_index(["set", "building", "version"]).MASE.unstack("version")           # seed 0 (one row per building)
res = {"source": "smoke_per_series.csv.gz (seed 0 only, one row per version x set x building)"}

a = m.loc["E_all"].copy()
a["diff"] = a.V1 - a.V0
top = a["diff"].idxmax()
res["top_building"] = top
res["E_all_diff_sum"] = float(a["diff"].sum())
res["E_all_top_share_of_diff"] = float(a.loc[top, "diff"] / a["diff"].sum())
res["sets"] = {}
for s in ["E_all", "E_meas", "E_rep"]:
    t = m.loc[s]
    res["sets"][s] = {
        "series": int(len(t)),
        "V0": float(t.V0.mean()), "V1": float(t.V1.mean()),
        "V0_without_top": float(t.drop(top, errors="ignore").V0.mean()),
        "V1_without_top": float(t.drop(top, errors="ignore").V1.mean()),
        "top_V0": float(t.V0.get(top, np.nan)), "top_V1": float(t.V1.get(top, np.nan)),
        "buildings_V1_lower": int((t.V1 < t.V0).sum()),
    }

# the top building's 2017 code-3 cells (E^rep), against the scoring scale (M = 1 weekly pairs in 2014-2016)
RAW_B = load_energy("raw")[K][BN_ROWS]
FL = vs.load_version("flags", K)
R5 = vs.load_version("V2", K)["r5_outlier"]
REP = vs.rep_cells(FL["m"], R5)
SCALE = fc.weekly_scale(RAW_B, FL["M"], TRAIN)
i = list(BN).index(top)
rep_t = np.flatnonzero(REP[i] & VAL)
ratio = RAW_B[i, rep_t] / SCALE[i]
after = np.zeros(REP.shape[1], bool)
for t in rep_t:
    after[t + 1:t + 25] = True
after &= FL["M"][i] & VAL
res["top_building_2017"] = {
    "rep_cells": int(len(rep_t)),
    "rep_raw_over_scale_min": float(ratio.min()), "rep_raw_over_scale_median": float(np.median(ratio)),
    "rep_raw_over_scale_max": float(ratio.max()),
    "meas_cells_2017": int((FL["M"][i] & VAL).sum()),
    "meas_cells_within_24h_after_rep": int(after.sum()),
    "scoring_scale": float(SCALE[i]),
    "r5_cells_2017": int((R5[i] & VAL).sum()),
}

S = pd.read_csv(OUT / "smoke_search.csv")
res["search_not_stopped_before_2900"] = {V: int((g.best_iteration >= 2900).sum()) for V, g in S.groupby("version")}
res["search_configs"] = {V: int(len(g)) for V, g in S.groupby("version")}
C = pd.read_csv(OUT / "smoke_configs.csv")
S = S.merge(C[["config", "learning_rate"]], on="config")
res["search_lr_ge_0.08"] = {V: dict(configs=int((g.learning_rate >= 0.08).sum()),
                                   not_stopped_before_2900=int(((g.learning_rate >= 0.08) & (g.best_iteration >= 2900)).sum()))
                            for V, g in S.groupby("version")}

res["checks"] = {
    "top_building_has_rep_cells_2017": len(rep_t) > 0,
    "r5_shape_equals_rep_shape": R5.shape == REP.shape,
    "one_row_per_version_set_building": bool((d.groupby(["version", "set", "building"]).size() == 1).all()),
    "seed0_E_all_matches_smoke_scores": bool(np.isclose(
        m.loc["E_all"].V0.mean(), pd.read_csv(OUT / "smoke_scores.csv").query("version == 'V0' and seed == 0 and set == 'E_all'")
        .MASE_series_mean.iloc[0], rtol=1e-12)),
}
(OUT / "smoke_diagnostics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
