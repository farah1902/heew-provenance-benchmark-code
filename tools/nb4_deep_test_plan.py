"""D59 item 2 (as amended: all training years, 3,000 steps, no validation, final weights; seeds 0-2): projection of the
deep test folds (GPU hours per fold and model, Colab T4), Drive storage (outputs + weights) and the session plan of
notebooks/NB4_deep_test.ipynb.

Basis (measured, Colab T4): every test unit has a development-fold refit with the same model, variable, level, horizon,
version, seed and configuration (results/nb4_forecast/dev_deep/units/, parts refit and aggregate_refit; 1,000 steps;
validation on 2017 every 100 steps; prediction of 2017). Per test unit:
  fit      R x training part of fit_s(dev), R = median of fit_s(3,000) / fit_s(1,000) over the 18 pairs of the D55
           budget check (results/nb4_forecast/deep_budget/fits.csv; N-HiTS; PatchTST assumed the same).
           Lower: the validation passes removed with the timing model of D45/F37 (b x series per 1,000-step fit,
           results/nb4_forecast/deep_timing/timing_fits.csv, per model and horizon), and a step cost independent of the
           series length (fold A's fit frame, 2014-2017, has the development frame's hours). Upper: the whole dev fit
           time (validation passes counted as training) x the fit frame's hours / 35,064 (fold B 2014-2019: x 1.5), as
           when every step moves whole series to the GPU.
  predict  predict_s(dev) x test hours / 8,760 x series(fold) / series(dev); upper also x frame hours / 35,064.
  frame    frame_s(dev) x frame hours / 35,064 x series(fold) / series(dev).
Session plan: units in the notebook's order (fold A, then B; Electricity, Cooling; buildings, aggregates; V0-V2;
N-HiTS h = 1, N-HiTS day-ahead, PatchTST day-ahead; seeds 0-4); a unit starts while the session is under STOP_AFTER_H
(5.0 h); upper times. Colab bills connected time, which adds the setup (installs, Drive) of every session.
Storage: weights = parameters x 4 bytes (float32 state_dict; parameters counted on the selected configurations with
deep.make_model) + the measured torch.save overhead; predictions = series x test hours x 4 bytes (float32, before
compression); the bundle as built.
Needs neuralforecast (the separate environment): <env>/Scripts/python -X utf8 tools/nb4_deep_test_plan.py
Outputs: results/nb4_forecast/deep_test/plan_units.csv, plan.json.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import deep  # noqa: E402

TIMING = pd.read_csv(REPO / "results" / "nb4_forecast" / "deep_timing" / "timing_fits.csv").set_index(["model", "horizon"])
SEEDS = [0, 1, 2]                                                               # D59 as amended

BUNDLE = REPO / "data" / "interim" / "nb4_deep_test"
RES = REPO / "results" / "nb4_forecast" / "deep_test"
RES.mkdir(parents=True, exist_ok=True)
META = json.loads((BUNDLE / "test_meta.json").read_text(encoding="utf-8"))
SELECTED = json.loads((BUNDLE / "selected.json").read_text(encoding="utf-8"))
STOP_AFTER_H, DEV_FRAME_H, DEV_FIT_H, DEV_PRED_H = 5.0, 35064, 35064, 8760
SCOPE = [("NHITS", "h1"), ("NHITS", "da"), ("PatchTST", "da")]

dev = {}
for p in glob.glob(str(REPO / "results" / "nb4_forecast" / "dev_deep" / "units" / "*.json")):
    if p.endswith("_selected.json"):
        continue
    u = json.loads(Path(p).read_text(encoding="utf-8"))
    s = u["settings"]
    if s["part"] in ("refit", "aggregate_refit"):
        dev[(s["family"], s["variable"], s["level"], s["horizon"], s["version"], s["seed"])] = u
B = pd.read_csv(REPO / "results" / "nb4_forecast" / "deep_budget" / "fits.csv")
pairs = B.pivot_table(index=["variable", "version", "seed"], columns="steps", values="fit_s")
ratios = pairs[3000] / pairs[1000]
R = float(ratios.median())

# parameters of the selected configurations (weights file size)
params = {}
for (m, hz) in SCOPE:
    for k in ("E", "C"):
        for V in ("V0", "V1", "V2"):
            ci = SELECTED[f"{m.lower()}_{k}_{hz}_{V}"]
            cfg = deep.dev_configs(m)[ci]
            fc_ = list(deep.CAL_COLS) + [f"w_{c}" for c in range(7)] if m == "NHITS" else []
            mdl = deep.make_model(m, hz, cfg, 0, fc_, ["filled"] if m == "NHITS" else [], 10, 5, -1, "cpu")
            params[(m, hz, k, V)] = int(sum(p.numel() for p in mdl.state_dict().values()))
smoke = sorted((BUNDLE / "out_smoke" / "units").glob("*.pt"))
overhead = [f.stat().st_size - 4 * json.loads(f.with_suffix(".json").read_text())["pipeline"]["n_params"] for f in smoke]
OVH = float(np.median(overhead)) if overhead else 0.0

rows = []
for fold in ("A", "B"):
    M = META["folds"][fold]
    for k in ("E", "C"):
        for level in ("building", "aggregate"):
            for V in ("V0", "V1", "V2"):
                n_f = M["groups"][f"test_{fold}_{k}_{level}_{V}.npz"]["n_series"]
                for m, hz in SCOPE:
                    for seed in SEEDS:
                        u = dev[(m.lower(), k, level, hz, V, seed)]
                        assert u["settings"]["config"] == SELECTED[f"{m.lower()}_{k}_{hz}_{V}"]
                        n_d = len(u["names"])
                        val_s = TIMING.loc[(m, hz), "b_s_per_series"] * n_d               # dev validation passes
                        fit_lo = R * max(u["fit_s"] - val_s, 0.0)
                        fit_hi = R * u["fit_s"] * M["fit_hours"] / DEV_FIT_H
                        pred_lo = u["predict_s"] * M["test_hours"] / DEV_PRED_H * n_f / n_d
                        pred_hi = pred_lo * M["hours"] / DEV_FRAME_H
                        frame = u["frame_s"] * M["hours"] / DEV_FRAME_H * n_f / n_d
                        rows.append(dict(fold=fold, variable=k, level=level, version=V, model=m, horizon=hz, seed=seed,
                                         n_series=n_f, n_series_dev=n_d, dev_fit_s=u["fit_s"], dev_val_s_est=val_s,
                                         gpu_s_lo=fit_lo + pred_lo + frame, gpu_s_hi=fit_hi + pred_hi + frame,
                                         weights_mb=(4 * params[(m, hz, k, V)] + OVH) / 1e6,
                                         pred_mb=n_f * M["test_hours"] * 4 / 1e6))
P = pd.DataFrame(rows)
cum, session, sess = 0.0, 1, []
for t in P.gpu_s_hi / 3600:
    if cum > STOP_AFTER_H:
        session, cum = session + 1, 0.0
    sess.append(session)
    cum += t
P["session_hi"] = sess
P.to_csv(RES / "plan_units.csv", index=False)

bundle_mb = sum(f.stat().st_size for f in BUNDLE.iterdir() if f.is_file()) / 1e6
S = P.groupby("session_hi").agg(units=("seed", "size"), gpu_h_hi=("gpu_s_hi", lambda s: s.sum() / 3600),
                                first=("fold", "first"), last=("fold", "last"))
out = dict(decision="D59 (amended)", basis="development-fold refits (Colab T4, 1,000 steps) x the D55 fit ratio; "
           "lower without the validation passes (timing model), upper with them and x fit-frame hours",
           seeds=SEEDS, validation_share_of_dev_fit=dict(median=float((P.dev_val_s_est / P.dev_fit_s).median()),
                                                         max=float((P.dev_val_s_est / P.dev_fit_s).max())),
           fit_ratio_3000_1000=dict(median=R, min=float(ratios.min()), max=float(ratios.max()), pairs=int(len(ratios))),
           units=len(P), gpu_h=dict(lo=float(P.gpu_s_lo.sum() / 3600), hi=float(P.gpu_s_hi.sum() / 3600)),
           by_fold={f: dict(lo=float(g.gpu_s_lo.sum() / 3600), hi=float(g.gpu_s_hi.sum() / 3600))
                    for f, g in P.groupby("fold")},
           by_model_horizon={f"{m}_{h}": dict(lo=float(g.gpu_s_lo.sum() / 3600), hi=float(g.gpu_s_hi.sum() / 3600))
                             for (m, h), g in P.groupby(["model", "horizon"])},
           longest_unit_min_hi=float(P.gpu_s_hi.max() / 60),
           storage_gb=dict(weights=float(P.weights_mb.sum() / 1e3), predictions_uncompressed=float(P.pred_mb.sum() / 1e3),
                           bundle=bundle_mb / 1e3, total=float((P.weights_mb.sum() + P.pred_mb.sum() + bundle_mb) / 1e3)),
           weights_mb_per_unit=dict(min=float(P.weights_mb.min()), max=float(P.weights_mb.max())),
           torch_save_overhead_bytes=OVH, stop_after_h=STOP_AFTER_H,
           sessions_hi=[dict(session=int(i), units=int(r.units), gpu_h=float(r.gpu_h_hi), folds=f"{r['first']}-{r['last']}")
                        for i, r in S.iterrows()],
           note="GPU time = frame + fit + prediction (as the development loop's records); connected session time adds "
                "the setup of every session and the Drive writes")
(RES / "plan.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
pd.set_option("display.width", 200)
print(json.dumps({k: v for k, v in out.items() if k != "sessions_hi"}, indent=1))
print(S.round(2).to_string())
