"""D49/D50: pull the outputs of the Colab deep-model development-fold loop (notebooks/NB4_deep_dev.ipynb).

After each Colab session: copies <drive>/heew-nb4-deep-dev/out/units/*.json (units and _selected) and summary.json to
results/nb4_forecast/dev_deep/units/ and results/nb4_forecast/dev_deep/, the refit predictions (*.npz, 2017, kW) to
data/interim/nb4_dev_deep/pred/ (git-ignored), and the executed notebook to notebooks/NB4_deep_dev.ipynb without
Colab's per-cell user metadata (deep.clean_colab_notebook). Checks: every unit's bundle-file hash equals the local
manifest, a GPU was used, no test year was used, refits have their predictions.
Writes results/nb4_forecast/dev_deep/status.csv (per group: search configurations done, selected configuration, refits
and aggregate refits done, GPU hours, fits still improving at the last check) and status.json (totals).
The deep units join the development-fold report (tools/nb4_dev_report.py) once all 540 are pulled.
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_dev_pull.py [--drive "<Google Drive folder>" | --zip <out-...zip>]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import deep  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--drive", default=None)
ap.add_argument("--zip", default=None,
                help="a zip of the Drive folder out/ (drive.google.com download, when Drive for desktop has not synced); "
                     "extracted to data/interim/nb4_deep_dev/from_zip/ (only out/units/ files and out/summary.json "
                     "accepted), then pulled")
ap.add_argument("--notebook", default=None,
                help="the executed notebook downloaded from Colab (with --zip); cleaned of Colab user metadata")
ap.add_argument("--smoke", action="store_true",
                help="code check: read data/interim/nb4_deep_dev/out_smoke (CPU, smoke units), write to "
                     "data/interim/nb4_deep_dev/pull_smoke/; copies nothing into results/ or notebooks/")
args = ap.parse_args()

LOCAL = REPO / "data" / "interim" / "nb4_deep_dev"
RES = (LOCAL / "pull_smoke") if args.smoke else (REPO / "results" / "nb4_forecast" / "dev_deep")
PRED = (LOCAL / "pull_smoke" / "pred") if args.smoke else (REPO / "data" / "interim" / "nb4_dev_deep" / "pred")
for d in (RES / "units", PRED):
    d.mkdir(parents=True, exist_ok=True)
manifest = json.loads((LOCAL / "manifest.json").read_text(encoding="utf-8"))
if args.smoke:
    root, src = LOCAL, LOCAL / "out_smoke"
elif args.zip:
    import zipfile
    root = LOCAL / "from_zip" / "heew-nb4-deep-dev"
    shutil.rmtree(root.parent, ignore_errors=True)
    with zipfile.ZipFile(args.zip) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        bad = [n for n in names if n != "out/summary.json" and (not n.startswith("out/units/") or ".." in n
               or n.count("/") != 2 or not n.endswith((".json", ".npz")))]
        assert names and not bad, f"unexpected entries in the zip: {bad[:5]}"
        z.extractall(root)
    src = root / "out"
else:
    roots = [Path(args.drive)] if args.drive else [Path("<Google Drive folder>"), Path.home() / "My Drive"]
    root = next(r / "heew-nb4-deep-dev" for r in roots if (r / "heew-nb4-deep-dev" / "out" / "units").exists())
    src = root / "out"

units, n_pred = [], 0
for p in sorted((src / "units").glob("*.json")):
    u = json.loads(p.read_text(encoding="utf-8"))
    if p.name.endswith("_selected.json"):
        assert u["group_sha"] == manifest[f"dev_{u['group'].split('_')[1]}_building_{u['group'].split('_')[3]}.npz"]
        shutil.copyfile(p, RES / "units" / p.name)
        continue
    s = u["settings"]
    assert u["group_sha"] == manifest[u["group_file"]], f"{p.name}: from another bundle"
    assert args.smoke or (u["backend"] == "gpu" and u["gpu"]), f"{p.name}: not a GPU run"
    assert u["test_years_used"] == [] and s["smoke"] == args.smoke, p.name
    if s["part"] != "search":
        z = src / "units" / f"{u['key']}.npz"
        assert z.exists(), f"{p.name}: prediction missing"
        shutil.copyfile(z, PRED / z.name)
        n_pred += 1
    shutil.copyfile(p, RES / "units" / p.name)
    units.append(dict(key=u["key"], family=s["family"], variable=s["variable"], level=s["level"],
                      horizon=s["horizon"], version=s["version"], part=s["part"], config=s["config"], seed=s["seed"],
                      n_series=s["n_series"], gpu_s=u["frame_s"] + u["fit_s"] + u["predict_s"],
                      best_restored_step=u["best_restored_step"], slope_last=u["budget"]["slope_last"],
                      improving=bool(u["budget"]["improving"]), own_val_MASE=u["own_val_MASE"], gpu=str(u["gpu"]),
                      software=json.dumps(u["versions"], sort_keys=True)))
if (src / "summary.json").exists():
    shutil.copyfile(src / "summary.json", RES / "summary.json")
nb = Path(args.notebook) if args.notebook else root / "NB4_deep_dev.ipynb"
if nb.exists() and not args.smoke:
    (REPO / "notebooks" / nb.name).write_bytes(deep.clean_colab_notebook(nb.read_text(encoding="utf-8")).encode("utf-8"))

T = pd.DataFrame(units)
# pace against the D49 projection (results/nb4_forecast/deep_timing/projection_d49.csv, plan d49): projected hours of
# each finished unit (search = dev_search_h / 20, refit = dev_refit_h / 5 at its level); remaining = (projected
# development total - projected hours of the finished units) x (observed / projected of the finished units)
P = pd.read_csv(REPO / "results" / "nb4_forecast" / "deep_timing" / "projection_d49.csv")
P = P[P.plan == "d49"].assign(family=lambda d: d.model.str.lower())
if len(T):
    key = ["family", "horizon", "variable", "level", "version"]
    T = T.merge(P[key + ["search_fits", "refits", "dev_search_h", "dev_refit_h"]], on=key, how="left")
    assert T.dev_refit_h.notna().all(), "unit outside the D49 projection"
    T["projected_s"] = 3600 * T.dev_refit_h / T.refits
    T.loc[T.part == "search", "projected_s"] = 3600 * T.dev_search_h / T.search_fits
rows = []
if len(T):
    for (fam, k, hz, V), g in T.groupby(["family", "variable", "horizon", "version"]):
        sel = RES / "units" / f"{fam}_{k}_building_{hz}_{V}_selected.json"
        rows.append(dict(family=fam, variable=k, horizon=hz, version=V,
                         search_done=int((g.part == "search").sum()), refits_done=int((g.part == "refit").sum()),
                         aggregate_refits_done=int((g.part == "aggregate_refit").sum()),
                         selected=json.loads(sel.read_text())["selected"] if sel.exists() else None,
                         gpu_h=g.gpu_s.sum() / 3600, projected_h=g.projected_s.sum() / 3600,
                         improving=int(g.improving.sum()), fits=len(g)))
S = pd.DataFrame(rows)
S.to_csv(RES / "status.csv", index=False)
proj_total = float(P.dev_h.sum())
proj_done = float(T.projected_s.sum() / 3600) if len(T) else 0.0
pace = float(T.gpu_s.sum() / T.projected_s.sum()) if len(T) else None
status = dict(units=len(T), expected=540, predictions=n_pred, gpu_h=float(T.gpu_s.sum() / 3600) if len(T) else 0.0,
              projected_h_done=proj_done, projected_h_total=proj_total, pace_vs_projection=pace,
              remaining_h_at_pace=(proj_total - proj_done) * pace if pace else None,
              improving_at_last_check=int(T.improving.sum()) if len(T) else 0,
              best_at_last_check=int((T.best_restored_step == 1000).sum()) if len(T) else 0,
              gpus=sorted(T.gpu.unique().tolist()) if len(T) else [],
              software={s: int(n) for s, n in T.software.value_counts().items()} if len(T) else {}, smoke=args.smoke)
(RES / "status.json").write_text(json.dumps(status, indent=1) + "\n", encoding="utf-8")
pd.set_option("display.width", 200)
print(S.round(3).to_string(index=False) if len(S) else "no unit yet")
print(json.dumps(status))
