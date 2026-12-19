"""Why the LightGBM V3 control leaves out series that V1 and V2 keep (training-data diagnostics, NO SCORE; D60 allows
it: only training-year inputs are read).

The fold run (tools/nb4_fold_run.py::unit_data) keeps a series when its own-version weekly scale on the fold's training
years is finite and > 0 (forecast.weekly_scale) and it has a valid training target. V3 = V1 with C-BDG2's S-H-ESD
removals set to NaN (D22, D23, D28). For every series in a fold's V3 'dropped' list but not in V1's, per fold (dev,
A, B), this writes:
  readings     V1 valid training readings (PRESENT), of them positive; C-BDG2 removals among them (all, positive);
               what remains in V3 (all, positive)
  scale        weekly-scale pairs and value in V1 and V3 (forecast.weekly_scale_parts)
  reason       'no valid training reading' | 'no weekly pair' | 'scale 0 after C-BDG2' (every remaining pair equal)
  collapse     True when C-BDG2 removed every positive training reading of a series that had some (the F29 mechanism)
Output: results/nb4_forecast/v3_dropped.csv and v3_dropped.json. Run: python -E -P -X utf8 tools/v3_dropped_diag.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import BN, ENTITIES, YEAR  # noqa: E402
import forecast as fc  # noqa: E402
import versions as vs  # noqa: E402

RUNS = REPO / "results" / "nb4_forecast" / "folds" / "runs"
OUT = REPO / "results" / "nb4_forecast"
FOLD_TRAIN_END = {"dev": 2016, "A": 2017, "B": 2019}          # D58

rows = []
for k in ("C", "H"):
    x1, ok1 = fc.version_series("V1", k)
    x3, ok3 = fc.version_series("V3", k)
    rem = np.asarray(vs.load_version("V3", k)["removed_shesd"], bool)      # (147, NT), building order (BN)
    for fold, te in FOLD_TRAIN_END.items():
        TR = (YEAR >= 2014) & (YEAR <= te)
        dropped = {V: set(json.loads((RUNS / f"lgbm_{k}_building_h1_{V}_{fold}.json").read_text(encoding="utf-8"))
                          .get("dropped", [])) for V in ("V1", "V2", "V3")}
        for n in sorted(dropped["V3"] - (dropped["V1"] | dropped["V2"])):
            i, ib = ENTITIES.index(n), BN.index(n)
            a1, a3 = ok1[i] & TR, ok3[i] & TR
            s1, p1 = fc.weekly_scale_parts(x1[i:i + 1], ok1[i:i + 1], TR)
            s3, p3 = fc.weekly_scale_parts(x3[i:i + 1], ok3[i:i + 1], TR)
            v1, v3 = x1[i][a1], x3[i][a3]
            removed = a1 & ~a3
            if not a3.any():
                reason = "no valid training reading"
            elif p3[0] == 0:
                reason = "no weekly pair"
            elif not s3[0] > 0:
                reason = "scale 0 after C-BDG2"
            else:
                reason = "kept?"
            pos1 = int((v1 > 0).sum())
            pos3 = int((v3 > 0).sum())
            rows.append(dict(
                variable=k, fold=fold, series=n, train_years=f"2014-{te}",
                v1_valid=int(a1.sum()), v1_positive=pos1, v1_max=float(v1.max()) if len(v1) else np.nan,
                v1_distinct=int(len(np.unique(v1))),
                cbdg2_removed=int(removed.sum()), cbdg2_removed_positive=int((removed & (x1[i] > 0)).sum()),
                cbdg2_removed_zero=int((removed & (x1[i] == 0)).sum()),
                shesd_flag_train=int((rem[ib] & TR).sum()),
                v3_valid=int(a3.sum()), v3_positive=pos3, v3_distinct=int(len(np.unique(v3))),
                v1_pairs=int(p1[0]), v1_scale=float(s1[0]), v3_pairs=int(p3[0]), v3_scale=float(s3[0]),
                reason=reason, collapse=bool(pos1 > 0 and pos3 == 0)))
df = pd.DataFrame(rows)
assert (df.reason != "kept?").all(), df[df.reason == "kept?"]
df.to_csv(OUT / "v3_dropped.csv", index=False, float_format="%.6g")
summ = dict(
    rule="tools/nb4_fold_run.py::unit_data: keep = isfinite(own weekly scale) & any valid training target; "
         "forecast.weekly_scale is NaN when the mean |y_t - y_{t-168}| over training pairs is 0 or has no pair",
    series={f"{k}": sorted(set(df[df.variable == k].series)) for k in ("C", "H")},
    reasons=df.groupby(["variable", "reason"]).size().rename("units").reset_index().to_dict("records"),
    collapse_all=bool(df.collapse.all()), scored=False,
    note="V1 and V2 also drop Cooling BN055 in every fold, before any cleaning: its training years hold one positive "
         "reading (37.78 Ton) and every weekly pair it could enter is 0-0 or incomplete, so its V1/V2 scale is 0; "
         "not a V3 effect, not listed above")
(OUT / "v3_dropped.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
pd.set_option("display.width", 250)
print(df.to_string(index=False))
print(json.dumps(summ, indent=1, default=str))
