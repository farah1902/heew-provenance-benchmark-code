"""D45 a: N-HiTS scaler check on CPU (separate environment with neuralforecast 3.0.2; about 5 min).

6 Electricity buildings (the first 6 of the bundle), V0, day-ahead, development fold, 30 training steps, seed 0, the
timing configuration of src/deep.py with the scaler and the exogenous columns varied. Reports the 2017 E^meas MASE
median (guide scale) and the validation trajectory. A code check, not a result: it shows whether neuralforecast's
per-window scaling of the exogenous columns breaks N-HiTS.
Run from the repo root after tools/nb4_deep_bundle.py: <env>/Scripts/python -X utf8 tools/nb4_deep_scaler_check.py
Writes results/nb4_forecast/deep_timing/scaler_check.csv.
"""
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data" / "interim" / "nb4_deep"
sys.path.insert(0, str(REPO / "src"))
import deep  # noqa: E402

B = np.load(ROOT / "bundle_E_V0_dev.npz")
META = json.loads((ROOT / "bundle_E_V0_dev.json").read_text(encoding="utf-8"))
DS = pd.date_range(META["first_hour"], META["last_hour"], freq="h")
TRAIN = np.asarray(DS.year <= 2016)
rows = list(range(6))
names = META["names"][:6]
Y, FILL = deep.snaive_fill(B["x"][rows] / B["own_scale"][rows][:, None])
FUTR = pd.concat([deep.calendar_features(DS, B["holiday"]),
                  deep.weather_features(B["weather"], TRAIN, META["weather_columns"])], axis=1)
out = []
for scaler, exog in [("robust", True), ("robust", False), ("standard", True), ("identity", True)]:
    df = deep.long_frame(names, DS, Y, B["target"][rows], FUTR if exog else None, FILL if exog else None)
    cfg = dict(deep.TIMING_CONFIGS["NHITS"], scaler_type=scaler)
    m = deep.make_model("NHITS", "da", cfg, 0, list(FUTR.columns) if exog else [], ["filled"] if exog else [],
                        30, 10, -1, "cpu")
    r = deep.fit_predict(m, df, names, META["val_hours"], META["val_hours"])
    mm = deep.mase(r["pred"] * B["own_scale"][rows][:, None], B["raw_2017"][rows], B["meas_2017"][rows],
                   B["score_scale"][rows])
    out.append(dict(scaler=scaler, exogenous=exog, steps=30, buildings=len(names),
                    E_meas_MASE_median=float(np.nanmedian(mm)),
                    valid_trajectory=json.dumps([round(v, 3) for _, v in r["valid_traj"]])))
    print(out[-1], flush=True)
dst = REPO / "results" / "nb4_forecast" / "deep_timing"
dst.mkdir(parents=True, exist_ok=True)
pd.DataFrame(out).to_csv(dst / "scaler_check.csv", index=False)
