"""D55: pull and report the deep-model budget check (notebooks/NB4_deep_budget.ipynb; a control on the development fold).

Copies <drive>/heew-nb4-deep-dev/out_budget/units/*.json and summary.json to results/nb4_forecast/deep_budget/, the
3,000-step predictions (*.npz, 2017, kW) to data/interim/nb4_deep_budget/pred/ (git-ignored), and the executed notebook
to notebooks/NB4_deep_budget.ipynb without Colab's user metadata (deep.clean_colab_notebook). Checks: bundle-file hash
= local manifest, deep.py = the development loop's, a Tesla T4 was used, no test year, the configuration = the loop's
selection, 3,000 steps.
Report, 1,000 vs 3,000 steps (the 1,000-step arm = the development loop's refits of seeds 0-2, data/interim/
nb4_dev_deep/pred/; the same configuration, seeds, inputs, code and GPU type): per group (N-HiTS Cooling buildings
day-ahead; N-HiTS Electricity buildings h = 1) x version x set (E^meas, E^all; subset all, MASE, guide scale; D48),
on the series present in all three versions (scope V0V1V2, as tools/nb4_dev_report.py): the median over series per
seed, then the mean (and s.d.) over seeds 0-2; the V1 - V0 and V2 - V0 gaps of those means; per fit: GPU seconds,
best step, still improving at the last check (slope over the last 100 steps < 0, deep.budget_stats). The 1,000-step
medians are checked against the development report (results/nb4_forecast/dev/scores_seed.csv). 2017 is the selection
year, not out-of-sample.
Outputs (results/nb4_forecast/deep_budget/): units/, summary.json (notebook), fits.csv, scores.csv, gaps.csv,
report.json.
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_budget_pull.py [--drive "<Google Drive folder>" | --zip <zip>]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import deep  # noqa: E402
from nb4_scoring import eval_sets, per_series  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--drive", default=None)
ap.add_argument("--zip", default=None, help="a zip of the Drive folder out_budget/ (only out_budget/units/ files and "
                                            "out_budget/summary.json accepted)")
ap.add_argument("--notebook", default=None, help="the executed notebook downloaded from Colab")
ap.add_argument("--smoke", action="store_true", help="code check on data/interim/nb4_deep_dev/out_budget_smoke; "
                                                     "writes to data/interim/nb4_deep_dev/budget_smoke/ only")
args = ap.parse_args()

LOCAL = REPO / "data" / "interim" / "nb4_deep_dev"
DEV_UNITS = REPO / "results" / "nb4_forecast" / "dev_deep" / "units"
PRED_DEV = REPO / "data" / "interim" / "nb4_dev_deep" / "pred"
RES = (LOCAL / "budget_smoke") if args.smoke else (REPO / "results" / "nb4_forecast" / "deep_budget")
PRED = (LOCAL / "budget_smoke" / "pred") if args.smoke else (REPO / "data" / "interim" / "nb4_deep_budget" / "pred")
for d in (RES / "units", PRED):
    d.mkdir(parents=True, exist_ok=True)
manifest = json.loads((LOCAL / "manifest.json").read_text(encoding="utf-8"))
if args.smoke:
    root, src = LOCAL, LOCAL / "out_budget_smoke"
elif args.zip:
    import zipfile
    root = LOCAL / "from_zip_budget" / "heew-nb4-deep-dev"
    shutil.rmtree(root.parent, ignore_errors=True)
    with zipfile.ZipFile(args.zip) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        bad = [n for n in names if n != "out_budget/summary.json" and (
            not n.startswith("out_budget/units/") or ".." in n or n.count("/") != 2
            or not n.endswith((".json", ".npz")))]
        assert names and not bad, f"unexpected entries in the zip: {bad[:5]}"
        z.extractall(root)
    src = root / "out_budget"
else:
    roots = [Path(args.drive)] if args.drive else [Path("<Google Drive folder>"), Path.home() / "My Drive"]
    root = next(r / "heew-nb4-deep-dev" for r in roots if (r / "heew-nb4-deep-dev" / "out_budget" / "units").exists())
    src = root / "out_budget"

dev_sha = json.loads((DEV_UNITS / "nhits_E_building_h1_V0_s0.json").read_text(encoding="utf-8"))["deep_sha"]
fits = []
for p in sorted((src / "units").glob("*.json")):
    u = json.loads(p.read_text(encoding="utf-8"))
    s = u["settings"]
    fam, k, hz, V, seed = s["family"], s["variable"], s["horizon"], s["version"], s["seed"]
    sel = json.loads((DEV_UNITS / f"{fam}_{k}_building_{hz}_{V}_selected.json").read_text(encoding="utf-8"))
    assert u["group_sha"] == manifest[u["group_file"]], f"{p.name}: from another bundle"
    assert u["deep_sha"] == dev_sha, f"{p.name}: deep.py differs from the development loop's"
    assert s["config"] == sel["selected"] and s["part"] == "budget_check", p.name
    assert u["test_years_used"] == [] and s["smoke"] == args.smoke, p.name
    assert args.smoke or (s["max_steps"] == 3000 and "T4" in str(u["gpu"])), f"{p.name}: not 3,000 steps on a T4"
    z = src / "units" / f"{u['key']}.npz"
    assert z.exists(), f"{p.name}: prediction missing"
    shutil.copyfile(z, PRED / z.name)
    shutil.copyfile(p, RES / "units" / p.name)
    d = json.loads((DEV_UNITS / f"{fam}_{k}_building_{hz}_{V}_s{seed}.json").read_text(encoding="utf-8"))
    assert d["settings"]["config"] == s["config"] and d["settings"]["max_steps"] == 1000
    for steps, uu, f, folder in ((1000, d, f"{fam}_{k}_building_{hz}_{V}_s{seed}", PRED_DEV),
                                 (s["max_steps"], u, u["key"], PRED)):
        fits.append(dict(family=fam, variable=k, horizon=hz, version=V, seed=seed, steps=steps, config=s["config"],
                         n_series=len(np.load(folder / f"{f}.npz")["names"]),
                         gpu_s=uu["frame_s"] + uu["fit_s"] + uu["predict_s"], fit_s=uu["fit_s"],
                         best_restored_step=uu["best_restored_step"], slope_last=uu["budget"]["slope_last"],
                         improving=bool(uu["budget"]["improving"]), own_val_MASE=uu["own_val_MASE"],
                         gpu=str(uu["gpu"]), file=f, folder=str(folder)))
if (src / "summary.json").exists():
    shutil.copyfile(src / "summary.json", RES / "summary.json")
nb = Path(args.notebook) if args.notebook else root / "NB4_deep_budget.ipynb"
if nb.exists() and not args.smoke:
    (REPO / "notebooks" / "NB4_deep_budget.ipynb").write_bytes(
        deep.clean_colab_notebook(nb.read_text(encoding="utf-8")).encode("utf-8"))
F = pd.DataFrame(fits)
assert len(F), "no budget-check fit found"

# scores: per (group, steps, version, seed) the median over the scope's series; scope = series present in every
# version of the group that both arms have (V0V1V2 when complete)
rows = []
for (fam, k, hz), g in F.groupby(["family", "variable", "horizon"]):
    E = eval_sets(k, "building")
    loaded = {(r.steps, r.version, r.seed): np.load(Path(r.folder) / f"{r.file}.npz") for r in g.itertuples()}
    vers = sorted(g.version.unique())
    scope = set.intersection(*[set(z["names"].astype(str)) for z in loaded.values()])
    for (steps, V, seed), z in loaded.items():
        names = [str(n) for n in z["names"]]
        sel = [i for i, n in enumerate(names) if n in scope]
        res = per_series(z["pred"].astype(float)[sel], E, np.array([E["row"][names[i]] for i in sel]), k)
        for st in ("E_meas", "E_all"):
            vals = res[(st, "all", "MASE", "headline")][0]
            ok = np.isfinite(vals)
            rows.append(dict(family=fam, variable=k, horizon=hz, steps=steps, version=V, seed=seed, set=st,
                             scope="".join(vers), series=int(ok.sum()), median=float(np.median(vals[ok]))))
SS = pd.DataFrame(rows)
S = SS.groupby(["family", "variable", "horizon", "set", "steps", "version", "scope"]).agg(
    seeds=("seed", "nunique"), series=("series", "first"), median=("median", "mean"),
    median_sd=("median", "std")).reset_index()
S.to_csv(RES / "scores.csv", index=False)

# check: the 1,000-step medians equal the development report's (same scope, seeds 0-2)
check = None
dev_ss = REPO / "results" / "nb4_forecast" / "dev" / "scores_seed.csv"
if not args.smoke and dev_ss.exists():
    D = pd.read_csv(dev_ss).query("level == 'building' and subset == 'all' and metric == 'MASE' and scope == 'V0V1V2'")
    m = SS[SS.steps == 1000].merge(D.rename(columns={"model": "family"}),
                                   on=["family", "variable", "horizon", "version", "seed", "set"], suffixes=("", "_dev"))
    check = dict(rows=len(m), expected=int((SS.steps == 1000).sum()),
                 max_abs_diff=float((m["median"] - m["median_dev"]).abs().max()) if len(m) else None)
    assert check["rows"] == check["expected"] and check["max_abs_diff"] < 1e-12, check

gaps = []
for (fam, k, hz, st, steps), g in S.groupby(["family", "variable", "horizon", "set", "steps"]):
    med = g.set_index("version")["median"]
    gaps.append(dict(family=fam, variable=k, horizon=hz, set=st, steps=steps, median_V0=med.get("V0"),
                     median_V1=med.get("V1"), median_V2=med.get("V2"),
                     gap_V1_V0=med.get("V1", np.nan) - med.get("V0", np.nan),
                     gap_V2_V0=med.get("V2", np.nan) - med.get("V0", np.nan)))
GP = pd.DataFrame(gaps)
GP.to_csv(RES / "gaps.csv", index=False)
F.drop(columns=["folder"]).to_csv(RES / "fits.csv", index=False)
arms = {}
for steps, g in F.groupby("steps"):
    arms[str(steps)] = dict(fits=len(g), gpu_h=float(g.gpu_s.sum() / 3600), improving_at_last_check=int(g.improving.sum()),
                            best_at_last_check=int((g.best_restored_step == steps).sum()),
                            gpus=sorted(g.gpu.unique().tolist()))
report = dict(decision="D55", fits_3000=int((F.steps != 1000).sum()), expected_3000=18, arms=arms,
              check_1000_vs_dev_report=check, smoke=args.smoke,
              note="development fold; 2017 is the selection year, not out-of-sample; seeds 0-2")
(RES / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
pd.set_option("display.width", 200)
print(S.round(4).to_string(index=False))
print(GP.round(4).to_string(index=False))
print(json.dumps(report))
