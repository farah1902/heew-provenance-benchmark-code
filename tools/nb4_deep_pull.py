"""D45: pull the Colab GPU timing outputs of NB4_deep_timing and project the deep-model compute.

Copies <drive>/heew-nb4-deep/out/run_*.json and summary.json to results/nb4_forecast/deep_timing/ (after checking the
bundle hash against the local manifest and that the backend was a GPU), the 2017 predictions (.npz) to
data/interim/nb4_deep/pulled/ (git-ignored), and the executed notebook to notebooks/NB4_deep_timing.ipynb.
Then projects the hours per model and horizon (a linear fit in the number of series of the two measured fits):
  fit(n) = a + b n (a: the training steps and fixed overhead; b n: the validation passes),
  predict(n) = p0 + p1 n.
  Development fold, per variable (E, C) x level x horizon x version (V0, V1, V2): 20 search fits on the search subset
  (D40 b, D44) + 5 refits on all series (seeds 0-4), each with a 2017 prediction.
  Test folds 2018-2022, per variable x level x horizon x version: 5 seeds x (a + predict(n_fold)) (no validation).
Series counts from results/nb4_forecast/universe_counts.csv (D43) and the effective subsets (D44).
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_pull.py [--drive "<Google Drive folder>"] [--smoke]
(--smoke projects from data/interim/nb4_deep/out_smoke/ without copying anything; CPU, a code check only.)
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--drive", default=None)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

LOCAL = REPO / "data" / "interim" / "nb4_deep"
RES = REPO / "results" / "nb4_forecast" / "deep_timing"
manifest = json.loads((LOCAL / "manifest.json").read_text(encoding="utf-8"))
bundle_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()

if args.smoke:
    src = LOCAL / "out_smoke"
    res = LOCAL / "out_smoke_projection"
else:
    roots = [Path(args.drive)] if args.drive else [Path("<Google Drive folder>"), Path.home() / "My Drive"]
    root = next(r / "heew-nb4-deep" for r in roots if (r / "heew-nb4-deep" / "out" / "summary.json").exists())
    src = root / "out"
    res = RES
res.mkdir(parents=True, exist_ok=True)
summary = json.loads((src / "summary.json").read_text(encoding="utf-8"))
assert summary["bundle_sha"] == bundle_sha, "outputs are from another bundle"
if not args.smoke:
    assert summary["backend"] == "gpu" and summary["gpu"], summary["backend"]
    pulled = LOCAL / "pulled"
    pulled.mkdir(exist_ok=True)
    for p in sorted(src.glob("run_*.json")) + [src / "summary.json"]:
        shutil.copyfile(p, res / p.name)
    for p in sorted(src.glob("run_*.npz")):
        shutil.copyfile(p, pulled / p.name)
    nb = src.parent / "NB4_deep_timing.ipynb"
    if nb.exists():
        # Colab adds per-cell metadata with the account's display name and user id (personal data):
        # keep the outputs, drop Colab's cell metadata (deep.clean_colab_notebook)
        sys.path.insert(0, str(REPO / "src"))
        import deep
        txt = deep.clean_colab_notebook(nb.read_text(encoding="utf-8"))
        (REPO / "notebooks" / nb.name).write_bytes(txt.encode("utf-8"))

runs = {json.loads(p.read_text(encoding="utf-8"))["key"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(src.glob("run_*.json"))}
U = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_counts.csv", dtype={"fold": str})
SUB_EFF = {("E", "building"): 42, ("C", "building"): 28}          # D44 effective subsets (dev fold)
MODELS, HZ = ["NHITS", "PatchTST"], ["h1", "da"]

fits, rows = [], []
for m in MODELS:
    for hz in HZ:
        s, a_ = runs.get(f"{m}_{hz}_subset"), runs.get(f"{m}_{hz}_all")
        if not (s and a_):
            continue
        n1, n2 = s["settings"]["n_series"], a_["settings"]["n_series"]
        b = (a_["fit_s"] - s["fit_s"]) / (n2 - n1)
        a = s["fit_s"] - b * n1
        p1 = (a_["predict_s"] - s["predict_s"]) / (n2 - n1)
        p0 = s["predict_s"] - p1 * n1
        a_train = max(a, 0.0)
        fits.append(dict(model=m, horizon=hz, n_subset=n1, n_all=n2, fit_subset_s=s["fit_s"], fit_all_s=a_["fit_s"],
                         predict_subset_s=s["predict_s"], predict_all_s=a_["predict_s"], a_s=a, b_s_per_series=b,
                         p0_s=p0, p1_s_per_series=p1, a_negative_set_to_0=bool(a < 0), steps=a_["steps"],
                         validation_checks=len(a_["valid_traj"]),
                         sanity_E_meas_MASE_median=a_["sanity"]["E_meas_MASE_median"],
                         sanity_naive_daily_MASE_median=a_["sanity"]["naive_daily_MASE_median"]))

        def fit(n):
            return a + b * n

        def pred(n):
            return max(p0 + p1 * n, 0.0)

        for k in ("E", "C"):
            for lvl in ("building", "aggregate"):
                for V in ("V0", "V1", "V2"):
                    dev = U.query("fold == 'dev' and variable == @k and level == @lvl").iloc[0]
                    n_all = int(dev[f"present_{V}"])
                    n_sub = SUB_EFF.get((k, lvl), n_all)
                    dev_s = 20 * (fit(n_sub) + pred(n_sub)) + 5 * (fit(n_all) + pred(n_all))
                    test_s = 0.0
                    for y in range(2018, 2023):
                        fy = str(y)
                        n_y = int(U.query("fold == @fy and variable == @k and level == @lvl").iloc[0][f"present_{V}"])
                        test_s += 5 * (a_train + pred(n_y))
                    rows.append(dict(model=m, horizon=hz, variable=k, level=lvl, version=V, n_dev=n_all,
                                     n_search=n_sub, dev_h=dev_s / 3600, test_h=test_s / 3600))
F = pd.DataFrame(fits)
P = pd.DataFrame(rows)
F.to_csv(res / "timing_fits.csv", index=False)
P.to_csv(res / "projection.csv", index=False)
tot = P.groupby("model")[["dev_h", "test_h"]].sum()
by_hz = P.groupby(["model", "horizon"])[["dev_h", "test_h"]].sum()
out = dict(backend=summary["backend"], gpu=summary["gpu"], versions=summary["versions"], smoke=args.smoke,
           max_steps=summary["max_steps"], val_check_steps=summary["val_check_steps"],
           totals_h={m: dict(dev=float(r.dev_h), test=float(r.test_h)) for m, r in tot.iterrows()},
           by_horizon_h={f"{m}_{h}": dict(dev=float(r.dev_h), test=float(r.test_h)) for (m, h), r in by_hz.iterrows()},
           all_models_h=dict(dev=float(P.dev_h.sum()), test=float(P.test_h.sum())),
           assumptions=["fixed 1,000 training steps, no early stopping (worst case of the step budget)",
                        "fit(n) = a + b n and predict(n) = p0 + p1 n from the subset and all-series fits",
                        "test folds: training cost a (no validation), the same steps as the development fold",
                        "aggregates and Cooling use the Electricity-building timing with their series counts",
                        "one configuration per model; other configurations of the Auto space cost more or less"])
(res / "projection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
pd.set_option("display.width", 200)
print(F.round(3).to_string(index=False))
print(by_hz.round(2))
print(json.dumps(out["totals_h"], indent=1), out["all_models_h"])
