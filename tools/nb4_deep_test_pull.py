"""D59 (amended): pull the outputs of the Colab deep test-fold loop (notebooks/NB4_deep_test.ipynb) after each session.

Reads <drive>/heew-nb4-deep-test/out/ (or a zip of out/, or the local smoke output) and copies, per finished unit:
<key>.json to results/nb4_forecast/deep_test/units/, <key>.npz (test predictions, kW) to
data/interim/nb4_deep_test_out/pred/ and <key>.pt (final weights) to data/interim/nb4_deep_test_out/weights/
(both git-ignored); each session's summary.json to results/nb4_forecast/deep_test/sessions/; the executed notebook to
notebooks/NB4_deep_test.ipynb without Colab's user metadata (deep.clean_colab_notebook). No score is computed here.

Checks per unit (a failed check stops the pull; nothing is copied for that unit):
  - settings = the plan's (D59 amended: configuration selected on the development fold, 3,000 steps, no validation,
    final weights, seeds 0-2, the fold's training and test years); steps = 3,000; a Tesla T4
  - bundle-file hash = the local manifest; deep.py = the bundle's
  - no test year in the fit: the fit's last hour = the fold's last training hour; test_values_used_for_fit is False
  - predictions: names = the bundle file's, shape (series, test hours), all finite; own scale = the bundle file's;
    weather z-score parameters = deep.weather_params recomputed here on the fold's training years only
  - weights: SHA-256 of the .pt = the one recorded in the unit's JSON
Per group: the bundle's input hash = the CPU units' (results/nb4_forecast/folds/runs/*_<fold>.json) for every CPU
unit finished now (fold B was pending when the bundle was built).
Outputs (results/nb4_forecast/deep_test/): units/, sessions/, status.csv (all 216 planned units, done or pending;
GPU seconds against the projection of plan_units.csv), pull_report.json.
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_test_pull.py [--drive "<Google Drive folder>" | --zip <zip of out/>
[<more parts> ...] [--notebook <ipynb>]]; --smoke checks the code on data/interim/nb4_deep_test/out_smoke (writes to
data/interim/nb4_deep_test/pull_smoke/ only).
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import deep  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--drive", default=None)
ap.add_argument("--zip", default=None, nargs="+", help="a zip of the Drive folder out/, or the parts Drive's download "
                                                       "splits it into (only out/summary.json and "
                                                       "out/units/<key>.json|npz|pt accepted)")
ap.add_argument("--notebook", default=None, help="the executed notebook downloaded from Colab")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

BUNDLE = REPO / "data" / "interim" / "nb4_deep_test"
RUNS = REPO / "results" / "nb4_forecast" / "folds" / "runs"
PLAN_UNITS = REPO / "results" / "nb4_forecast" / "deep_test" / "plan_units.csv"
if args.smoke:
    RES = BUNDLE / "pull_smoke"
    PRED, WEIGHTS = RES / "pred", RES / "weights"
else:
    RES = REPO / "results" / "nb4_forecast" / "deep_test"
    PRED = REPO / "data" / "interim" / "nb4_deep_test_out" / "pred"
    WEIGHTS = REPO / "data" / "interim" / "nb4_deep_test_out" / "weights"
for d in (RES / "units", RES / "sessions", PRED, WEIGHTS):
    d.mkdir(parents=True, exist_ok=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
bad = [f for f, h in manifest.items() if sha(BUNDLE / f) != h]
assert not bad, f"local bundle files differ from the manifest: {bad}"
META = json.loads((BUNDLE / "test_meta.json").read_text(encoding="utf-8"))
SELECTED = json.loads((BUNDLE / "selected.json").read_text(encoding="utf-8"))
COMMON = np.load(BUNDLE / "test_common.npz")

# the notebook's plan (tools/make_nb4_deep_test.py)
FOLDS, VARS, LEVELS, VERSIONS, SEEDS = ["A", "B"], ["E", "C"], ["building", "aggregate"], ["V0", "V1", "V2"], [0, 1, 2]
SCOPE = [("NHITS", "h1"), ("NHITS", "da"), ("PatchTST", "da")]
MAX_STEPS, N_SERIES_SMOKE = 3000, None
if args.smoke:
    VARS, VERSIONS, SEEDS, MAX_STEPS, N_SERIES_SMOKE = ["E"], ["V0"], [0], 4, 6
CONFIGS = {m: deep.dev_configs(m) for m in ("NHITS", "PatchTST")}
PLAN = [(fold, k, level, V, model, hz, seed) for fold in FOLDS for k in VARS for level in LEVELS for V in VERSIONS
        for model, hz in SCOPE for seed in SEEDS]


def key_of(fold, k, level, V, model, hz, seed):
    return f"{model.lower()}_{k}_{level}_{hz}_{V}_s{seed}_{fold}"


def expected_settings(fold, k, level, V, model, hz, seed):
    M, ci = META["folds"][fold], SELECTED[f"{model.lower()}_{k}_{hz}_{V}"]
    s = dict(design="D59 amended", family=model.lower(), variable=k, level=level, horizon=hz, version=V, fold=fold,
             part="test_fold", config=ci, cfg=CONFIGS[model][ci], seed=seed, max_steps=MAX_STEPS, validation=None,
             weights="final", train_years=M["train_years"], test_years=M["test_years"], smoke=args.smoke,
             n_series_smoke=N_SERIES_SMOKE)
    return json.loads(json.dumps(s))                               # as the notebook's JSON stores it


# source
if args.smoke:
    root, src = BUNDLE, BUNDLE / "out_smoke"
elif args.zip:
    root = REPO / "data" / "interim" / "nb4_deep_test_out" / "from_zip" / "heew-nb4-deep-test"
    shutil.rmtree(root.parent, ignore_errors=True)
    seen = {}
    for zp in args.zip:                       # Drive splits a large download into parts -001, -002, ...
        with zipfile.ZipFile(zp) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            badz = [n for n in names if n != "out/summary.json" and (
                not n.startswith("out/units/") or ".." in n or "\\" in n or n.count("/") != 2
                or not n.endswith((".json", ".npz", ".pt")))]
            assert names and not badz, f"unexpected entries in {Path(zp).name}: {badz[:5]}"
            dup = [n for n in names if n in seen and n != "out/summary.json"]
            assert not dup, f"{Path(zp).name} repeats files of {seen[dup[0]]}: {dup[:5]}"
            seen.update({n: Path(zp).name for n in names})
            z.extractall(root)
    print(f"zip parts: {len(args.zip)}, files: {len(seen)}")
    src = root / "out"
else:
    roots = [Path(args.drive)] if args.drive else [Path("<Google Drive folder>"), Path.home() / "My Drive"]
    found = [r / "heew-nb4-deep-test" for r in roots if (r / "heew-nb4-deep-test" / "out" / "units").exists()]
    assert found, f"no heew-nb4-deep-test/out/units under {[str(r) for r in roots]}"
    root = found[0]
    src = root / "out"

# CPU input hashes (fold B units finish after the bundle was built)
cpu = dict(matched=0, pending=0)
for fold in FOLDS:
    for f, g in META["folds"][fold]["groups"].items():
        for fam in ("naive", "ridge", "lgbm"):
            for hz in ("h1", "da"):
                p = RUNS / f"{fam}_{g['variable']}_{g['level']}_{hz}_{g['version']}_{fold}.json"
                if not p.exists():
                    cpu["pending"] += 1
                    continue
                rec = json.loads(p.read_text(encoding="utf-8")).get("input_hash")
                assert rec == g["input_hash"], f"{f}: input hash {g['input_hash']} differs from {p.name} ({rec})"
                cpu["matched"] += 1

planned = {key_of(*u): u for u in PLAN}
found_keys = sorted(p.stem for p in (src / "units").glob("*.json"))
extra = [k for k in found_keys if k not in planned]
assert not extra, f"units not in the plan: {extra[:5]}"
rows, checks = [], dict(units=0, max_weather_param_diff=0.0)
for key, (fold, k, level, V, model, hz, seed) in planned.items():
    row = dict(key=key, fold=fold, variable=k, level=level, version=V, model=model, horizon=hz, seed=seed,
               status="pending")
    js = src / "units" / f"{key}.json"
    if js.exists():
        u = json.loads(js.read_text(encoding="utf-8"))
        M = META["folds"][fold]
        f = f"test_{fold}_{k}_{level}_{V}.npz"
        assert u["settings"] == expected_settings(fold, k, level, V, model, hz, seed), f"{key}: settings differ"
        assert u["group_file"] == f and u["group_sha"] == manifest[f], f"{key}: from another bundle"
        assert u["deep_sha"] == manifest["deep.py"], f"{key}: deep.py differs from the bundle's"
        assert args.smoke or "T4" in str(u["gpu"]), f"{key}: GPU {u['gpu']}"
        assert u["steps"] == MAX_STEPS, f"{key}: {u['steps']} steps"
        assert u["fit_last_hour"] == M["last_fit_hour"] and u["test_values_used_for_fit"] is False, key
        assert u["test_years_predicted"] == M["test_years"], key
        z_p, w_p = src / "units" / f"{key}.npz", src / "units" / f"{key}.pt"
        assert z_p.exists() and w_p.exists(), f"{key}: prediction or weights missing"
        assert sha(w_p) == u["pipeline"]["weights_sha256"], f"{key}: weights differ from the recorded SHA-256"
        z, b = np.load(z_p), np.load(BUNDLE / f)
        n = len(b["names"][:N_SERIES_SMOKE])                     # the notebook keeps names[:N] in the smoke run
        assert [str(x) for x in z["names"]] == [str(x) for x in b["names"][:n]], f"{key}: series names"
        assert z["pred"].shape == (n, M["test_hours"]) and np.isfinite(z["pred"]).all(), f"{key}: predictions"
        assert np.array_equal(z["own"], b["own"][:n]), f"{key}: own scale differs from the bundle's"
        ds = pd.date_range(M["first_hour"], M["last_hour"], freq="h")
        mu, sd = deep.weather_params(COMMON[f"weather_{V}"][:M["hours"]], np.asarray(ds.year <= M["train_years"][1]))
        dw = float(max(np.abs(z["w_mu"] - mu).max(), np.abs(z["w_sd"] - sd).max()))
        assert dw < 1e-9, f"{key}: weather z-score parameters differ from the training years' ({dw})"
        checks["max_weather_param_diff"] = max(checks["max_weather_param_diff"], dw)
        for s_, d_ in ((js, RES / "units" / js.name), (z_p, PRED / z_p.name), (w_p, WEIGHTS / w_p.name)):
            if not (d_.exists() and sha(d_) == sha(s_)):
                shutil.copyfile(s_, d_)
        tb = u["train_loss_blocks"]
        row.update(status="done", n_series=n, gpu=str(u["gpu"]), gpu_s=u["frame_s"] + u["fit_s"] + u["predict_s"]
                   + u["save_s"], fit_s=u["fit_s"], n_params=u["pipeline"]["n_params"], train_loss_first=tb[0][1],
                   train_loss_last=tb[-1][1], finished=u["finished"])
        checks["units"] += 1
    rows.append(row)
S = pd.DataFrame(rows)

# sessions: keep every summary.json (the notebook rewrites it each session)
if (src / "summary.json").exists():
    sm = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    dst = RES / "sessions" / f"summary_{sm['written'].replace(':', '').replace(' ', '_')}.json"
    shutil.copyfile(src / "summary.json", dst)

# notebook: cleaned copy; report code cells that differ from the generated one (e.g. an edited setting)
nb_changes = None
nb = Path(args.notebook) if args.notebook else root / "NB4_deep_test.ipynb"
if not args.smoke and nb.exists():
    def code_cells(text):
        return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
                for c in json.loads(text)["cells"] if c["cell_type"] == "code"]
    ran = deep.clean_colab_notebook(nb.read_text(encoding="utf-8"))
    gen = code_cells((BUNDLE / "NB4_deep_test.ipynb").read_text(encoding="utf-8"))
    got = code_cells(ran)
    nb_changes = [i for i in range(max(len(gen), len(got))) if i >= len(gen) or i >= len(got) or gen[i] != got[i]]
    (REPO / "notebooks" / "NB4_deep_test.ipynb").write_bytes(ran.encode("utf-8"))

# GPU time against the projection (plan_units.csv: lower / upper estimate per unit)
P = pd.read_csv(PLAN_UNITS)
S = S.merge(P[["fold", "variable", "level", "version", "model", "horizon", "seed", "gpu_s_lo", "gpu_s_hi"]],
            on=["fold", "variable", "level", "version", "model", "horizon", "seed"], how="left")
S.to_csv(RES / "status.csv", index=False)
D, R = S[S.status == "done"], S[S.status != "done"]
by_mh = {}
for (m, hz), g in S.groupby(["model", "horizon"]):
    d = g[g.status == "done"]
    by_mh[f"{m}_{hz}"] = dict(done=len(d), planned=len(g), gpu_h=float(d.gpu_s.sum() / 3600) if len(d) else 0.0,
                              ratio_to_hi=float(d.gpu_s.sum() / d.gpu_s_hi.sum()) if len(d) else None)
ratio = {mh: v["ratio_to_hi"] for mh, v in by_mh.items()}
overall = float(D.gpu_s.sum() / D.gpu_s_hi.sum()) if len(D) else None
rem_obs = sum(r.gpu_s_hi * (ratio.get(f"{r.model}_{r.horizon}") or overall or 1.0) for r in R.itertuples()) / 3600
report = dict(decision="D59 (amended)", smoke=args.smoke, source=("zip" if args.zip else "smoke" if args.smoke else
              "drive"), units_done=int(len(D)), units_planned=len(S),
              done_by_fold={f: int((D.fold == f).sum()) for f in FOLDS}, gpu_h_done=float(D.gpu_s.sum() / 3600),
              projection_done_units_h=[float(D.gpu_s_lo.sum() / 3600), float(D.gpu_s_hi.sum() / 3600)],
              remaining_projection_h=[float(R.gpu_s_lo.sum() / 3600), float(R.gpu_s_hi.sum() / 3600)],
              remaining_at_observed_ratio_h=float(rem_obs) if len(D) else None, observed_ratio_to_hi=overall,
              by_model_horizon=by_mh, gpus=sorted(D.gpu.unique().tolist()) if len(D) else [],
              checks=dict(checks, cpu_input_hashes=cpu), notebook_code_cells_changed=nb_changes,
              sessions=sorted(p.name for p in (RES / "sessions").glob("summary_*.json")),
              note="no score here; test folds are run once (D08); scores after all 216 units")
(RES / "pull_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
print(S.groupby(["fold", "model", "horizon", "status"]).size().unstack(fill_value=0).to_string())
print(json.dumps({k: v for k, v in report.items() if k != "by_model_horizon"}, indent=1))
