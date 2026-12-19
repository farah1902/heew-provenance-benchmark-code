"""Generate notebooks/NB4_deep_test.ipynb: N-HiTS and PatchTST on the TEST FOLDS A and B (D58, D59; Colab T4; RUN
ONCE). Edit this file, never the notebook.

Scope (D49, D59 as amended): N-HiTS at h = 1 and day-ahead, PatchTST day-ahead only; Electricity and Cooling; buildings
and aggregates (the aggregates reuse the building configuration); versions V0, V1, V2; seeds 0-2; folds A (train
2014-2017, test 2018-2019) and B (train 2014-2019, test 2020-2022). Configuration per (model, variable, horizon,
version): the one selected on the development fold at 1,000 steps (D49/D50; no new search; a limitation, D59).
Every fit (D59 as amended: the training rule of LightGBM's fold refits): exactly 3,000 steps on ALL training years of
the fold (the frame given to the fit ends at the last training hour; no validation, no checkpoint selection), and the
FINAL weights predict every test hour (deep.fit_predict_fold with val_size 0; h = 1 windows at every hour, day-ahead at
23:00; a test value enters only as an input before its window's issue hour). Lightning's validation check is set to
step 3,000 (neuralforecast skips the step with no validation data). Inputs as the development loop (deep.py; D06, D38 item 3): the version's values
over the own-version scale of the fold's training years (bundle), seasonal-naive fill + mask channel (N-HiTS),
calendar, the version's weather z-scored on the fold's training years (deep.weather_params). No test-year value is
used for fitting, stopping, selection or scaling.
Saved per unit (D56: swapped-input predictions later): the test predictions (kW), the final weights (state_dict,
torch.save) and the input pipeline (series names and order, own scale, weather z-score parameters, configuration,
model class, columns). One unit = (fold, model, variable, level, horizon, version, seed): 2 x 18 x 2 x 3 = 216.
A unit is skipped when its three files exist with the same settings, bundle-file hash and deep.py hash (resumable); a
session starts no unit after STOP_AFTER_H hours, then writes out/summary.json, flushes Drive and (AUTO_SHUTDOWN)
releases the runtime. Stops on a GPU other than a Tesla T4 and on any file that differs from the manifest.
Run on Colab after `python -E -P -X utf8 tools/nb4_deep_test_bundle.py --sync "<Drive root>"`; outputs go to
<Drive>/heew-nb4-deep-test/out/units/; pull them with tools/nb4_deep_test_pull.py.
Local CPU check of the code path (the neuralforecast environment; 6 series, Electricity, V0, seed 0, 4 steps):
  HEEW_NB4_DEEP_SMOKE=1 HEEW_NB4_DEEP_TEST_ROOT=data/interim/nb4_deep_test <env>/Scripts/python -X utf8 <notebook as script>
Run: python -E -P -X utf8 tools/make_nb4_deep_test.py [--sync "<Google Drive folder>"]   (copies the notebook to Drive)
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO / "data" / "interim" / "nb4_deep_test"
SELECTED = json.loads((BUNDLE / "selected.json").read_text(encoding="utf-8"))
DEEP_SHA12 = hashlib.sha256((REPO / "src" / "deep.py").read_bytes()).hexdigest()[:12]
assert hashlib.sha256((BUNDLE / "deep.py").read_bytes()).hexdigest()[:12] == DEEP_SHA12, \
    "the bundle's deep.py differs from src/deep.py: run tools/nb4_deep_test_bundle.py first"

ap = argparse.ArgumentParser()
ap.add_argument("--sync", default=None, help="Google Drive root, e.g. '<Google Drive folder>'")
args = ap.parse_args()

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# NB4 — N-HiTS and PatchTST on the test folds A and B (Colab T4; D58, D59) — RUN ONCE

**Scope:** N-HiTS at h = 1 and day-ahead, PatchTST day-ahead; Electricity and Cooling; buildings and aggregates; trained
on V0, V1 and V2; seeds 0–2. **Fold A:** train 2014–2017, test 2018–2019. **Fold B:** train 2014–2019, test 2020–2022.
Each group uses the configuration selected on the development fold (no new search). Every fit trains on **all training
years** of its fold for exactly **3,000 steps**, with no validation, and its **final weights** predict every test hour
(the training rule of LightGBM's fold refits). No test-year value is used for fitting, stopping or selection.

**How to run:** Runtime → Change runtime type → **T4 GPU**. Runtime → Run all; allow Drive access. Keep the tab open.
A session starts no new unit after `STOP_AFTER_H` hours (cell 4), writes `out/summary.json`, flushes Drive and, with
`AUTO_SHUTDOWN = True`, releases the runtime. Then open the notebook again and Run all: finished units are skipped.
Press Ctrl+S before Run all.

**Outputs** (`MyDrive/heew-nb4-deep-test/out/units/`), per unit: `<key>.json` (settings, times, training-loss
trajectory, input pipeline), `<key>.npz` (test predictions in kW, series names, own scale, weather z-score parameters),
`<key>.pt` (the final weights); `out/summary.json` per session.
""")

code(r"""
import hashlib, io, json, os, platform, subprocess, sys, time
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
SMOKE = os.environ.get("HEEW_NB4_DEEP_SMOKE") == "1"           # local CPU check of the code path only
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/heew-nb4-deep-test")
    # as NB4_deep_dev: neuralforecast 3.0.2 without its torch pin; ray 2.45.0 (first build for Python 3.13)
    for cmd in (["neuralforecast==3.0.2", "--no-deps"],
                ["coreforecast", "utilsforecast", "pytorch-lightning", "ray[tune]==2.45.0", "optuna"]):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *cmd], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"pip install {' '.join(cmd)} failed (Python {platform.python_version()}):\n"
                             f"{r.stderr[-3000:]}")
    import neuralforecast, pytorch_lightning, ray
    print("installed: neuralforecast", neuralforecast.__version__, "| pytorch_lightning", pytorch_lightning.__version__,
          "| ray", ray.__version__, "| Python", platform.python_version())
else:
    ROOT = Path(os.environ.get("HEEW_NB4_DEEP_TEST_ROOT", "data/interim/nb4_deep_test"))
OUT = ROOT / ("out_smoke" if SMOKE else "out")
UNITS = OUT / "units"
UNITS.mkdir(parents=True, exist_ok=True)
print("root", ROOT, "| out", OUT.name, "| colab", IN_COLAB, "| smoke", SMOKE)
""")

code(r"""
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

MANIFEST = json.loads((ROOT / "manifest.json").read_text())
bad = {f: (sha(ROOT / f)[:12], h[:12]) for f, h in MANIFEST.items() if sha(ROOT / f) != h}
assert not bad, f"files differ from the manifest (re-sync with tools/nb4_deep_test_bundle.py --sync): {bad}"
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
import neuralforecast, pytorch_lightning, ray
import deep
assert neuralforecast.__version__ == deep.NF_VERSION, neuralforecast.__version__
DEEP_SHA = MANIFEST["deep.py"]
assert DEEP_SHA.startswith("__DEEP_SHA12__"), f"deep.py differs from the one this notebook was made for ({DEEP_SHA[:12]})"
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
ACCEL = "gpu" if GPU else "cpu"
VERSIONS = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, neuralforecast=neuralforecast.__version__,
                pytorch_lightning=pytorch_lightning.__version__, ray=ray.__version__)
print("deep.py", DEEP_SHA[:12], "| backend", ACCEL, GPU, "|", VERSIONS)
if IN_COLAB and not (GPU and "T4" in GPU):
    raise SystemExit(f"GPU is {GPU}: the development fold and the projection ran on a Tesla T4. "
                     "Runtime -> Change runtime type -> T4 GPU, then run again.")
""".replace("__DEEP_SHA12__", DEEP_SHA12))

md(r"""
## Settings
`STOP_AFTER_H`: no new unit starts after this many hours of the session (one unit takes about 1–25 minutes).
`AUTO_SHUTDOWN`: release the Colab runtime after the summary (saves compute units).
""")

code(r"""
AUTO_SHUTDOWN = True
STOP_AFTER_H = 5.0
FOLDS = ["A", "B"]                                                     # D58; this order
VARS, LEVELS, VERSION_LIST, SEEDS = ["E", "C"], ["building", "aggregate"], ["V0", "V1", "V2"], [0, 1, 2]   # D59
SCOPE = [("NHITS", "h1"), ("NHITS", "da"), ("PatchTST", "da")]         # D49 item 1
MAX_STEPS = 3000                                                       # D59: no validation, final weights
SELECTED = __SELECTED__                                                # development fold, 1,000 steps (D49/D50)
assert SELECTED == json.loads((ROOT / "selected.json").read_text()), "selected.json differs from the embedded selection"
CONFIGS = {m: deep.dev_configs(m) for m in ("NHITS", "PatchTST")}
N_SERIES_SMOKE = None
if SMOKE:
    VARS, VERSION_LIST, SEEDS, MAX_STEPS, N_SERIES_SMOKE = ["E"], ["V0"], [0], 4, 6
VAL_CHECK = MAX_STEPS                       # Lightning's check at the last step only; no validation data (val_size 0)
META = json.loads((ROOT / "test_meta.json").read_text())
PLAN = [(fold, k, level, V, model, hz, seed) for fold in FOLDS for k in VARS for level in LEVELS for V in VERSION_LIST
        for model, hz in SCOPE for seed in SEEDS]
print(f"{len(PLAN)} units; {MAX_STEPS} steps on all training years, no validation, final weights; "
      f"stop starting units after {STOP_AFTER_H} h; auto shutdown {AUTO_SHUTDOWN}")
""".replace("__SELECTED__", json.dumps(SELECTED)))

md(r"""
## Inputs (as the development loop; the fold's own scale and weather z-score)
""")

code(r"""
COMMON = np.load(ROOT / "test_common.npz")

def fold_info(fold):
    M = META["folds"][fold]
    ds = pd.date_range(M["first_hour"], M["last_hour"], freq="h")
    assert len(ds) == M["hours"] and M["test_hours"] % 24 == 0
    assert ds[M["fit_hours"] - 1] == pd.Timestamp(M["last_fit_hour"])
    assert (ds[M["fit_hours"]:].year.min(), ds[-1].year) == (M["test_years"][0], M["test_years"][-1])
    train = np.asarray(ds.year <= M["train_years"][1])                 # the fold's training years
    return dict(M=M, ds=ds, train=train, cal=deep.calendar_features(ds, COMMON["holiday"][:M["hours"]]))

def group(fold, k, level, V):
    FI = fold_info(fold)
    M = FI["M"]
    f = f"test_{fold}_{k}_{level}_{V}.npz"
    z = np.load(ROOT / f)
    names = [str(n) for n in z["names"]]
    x, ok, own = z["x"], z["ok"], z["own"]
    assert x.shape[1] == M["hours"] and len(names) == M["groups"][f]["n_series"]
    if N_SERIES_SMOKE:
        names, x, ok, own = names[:N_SERIES_SMOKE], x[:N_SERIES_SMOKE], ok[:N_SERIES_SMOKE], own[:N_SERIES_SMOKE]
    y_in, filled = deep.snaive_fill(x / own[:, None])
    w = COMMON[f"weather_{V}"][:M["hours"]]
    w_mu, w_sd = deep.weather_params(w, FI["train"])
    futr = pd.concat([FI["cal"], deep.weather_apply(w, w_mu, w_sd, META["weather_columns"])], axis=1)
    return dict(file=f, sha=MANIFEST[f], names=names, own=own, y_in=y_in, ok=ok, filled=filled, futr=futr,
                w_mu=w_mu, w_sd=w_sd, FI=FI, frames={})

def frames(G, exog):
    # df_all: every hour up to the last test hour; df_fit: its hours up to the last training hour (the fit sees no more)
    if exog not in G["frames"]:
        G["frames"].clear()
        FI = G["FI"]
        df_all = deep.long_frame(G["names"], FI["ds"], G["y_in"], G["ok"], G["futr"] if exog else None,
                                 G["filled"] if exog else None)
        df_fit = df_all[df_all["ds"] <= pd.Timestamp(FI["M"]["last_fit_hour"])].reset_index(drop=True)
        assert len(df_fit) == len(G["names"]) * FI["M"]["fit_hours"]
        assert len(df_all) - len(df_fit) == len(G["names"]) * FI["M"]["test_hours"]
        G["frames"][exog] = (df_fit, df_all)
    return G["frames"][exog]
""")

md(r"""
## Loop (resumable)
""")

code(r"""
class StopSession(Exception):
    pass

def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)

def train_blocks(traj, block=100):
    # mean training loss per block of 100 steps (end step, mean); the fit's only loss record (no validation)
    a = np.array(traj, float)
    return [(int(a[i:i + block, 0].max()) + 1, float(a[i:i + block, 1].mean())) for i in range(0, len(a), block)] if len(a) else []

T0 = time.perf_counter()
STATS = dict(ran=0, skipped=0)
STOPPED = False
G, GKEY = None, None
try:
    for fold, k, level, V, model, hz, seed in PLAN:
        M = META["folds"][fold]
        ci = SELECTED[f"{model.lower()}_{k}_{hz}_{V}"]
        key = f"{model.lower()}_{k}_{level}_{hz}_{V}_s{seed}_{fold}"
        f = f"test_{fold}_{k}_{level}_{V}.npz"
        settings = dict(design="D59 amended", family=model.lower(), variable=k, level=level, horizon=hz, version=V,
                        fold=fold, part="test_fold", config=ci, cfg=CONFIGS[model][ci], seed=seed, max_steps=MAX_STEPS,
                        validation=None, weights="final", train_years=M["train_years"], test_years=M["test_years"],
                        smoke=SMOKE, n_series_smoke=N_SERIES_SMOKE)
        js = UNITS / f"{key}.json"
        if js.exists() and (UNITS / f"{key}.npz").exists() and (UNITS / f"{key}.pt").exists():
            try:
                old = json.loads(js.read_text())
            except ValueError:
                old = {}
            if old.get("settings") == settings and old.get("deep_sha") == DEEP_SHA and old.get("group_sha") == MANIFEST[f]:
                STATS["skipped"] += 1
                continue
        if time.perf_counter() - T0 > STOP_AFTER_H * 3600:
            raise StopSession
        if GKEY != (fold, k, level, V):
            G, GKEY = None, None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            G, GKEY = group(fold, k, level, V), (fold, k, level, V)
        t0 = time.perf_counter()
        exog = model == "NHITS"                                        # PatchTST takes no exogenous column
        df_fit, df_all = frames(G, exog)
        frame_s = time.perf_counter() - t0
        futr_cols = list(G["futr"].columns) if exog else []
        hist_cols = ["filled"] if exog else []
        m = deep.make_model(model, hz, CONFIGS[model][ci], seed, futr_cols, hist_cols, MAX_STEPS, VAL_CHECK, -1, ACCEL,
                            keep_best=False)
        r = deep.fit_predict_fold(m, df_fit, df_all, G["names"], val_size=0, pred_hours=M["test_hours"])
        assert r["valid_traj"] == [] and r["best_restored_step"] is None and r["steps"] == MAX_STEPS - 1
        t0 = time.perf_counter()
        state = {kk: v.detach().to("cpu") for kk, v in r["model"].state_dict().items()}
        wbuf = io.BytesIO()
        torch.save(state, wbuf)
        n_params = int(sum(v.numel() for v in state.values()))
        write_atomic(UNITS / f"{key}.pt", wbuf.getvalue())
        buf = io.BytesIO()
        np.savez_compressed(buf, pred=(r["pred"] * G["own"][:, None]).astype(np.float32), names=np.array(G["names"]),
                            own=G["own"], w_mu=G["w_mu"], w_sd=G["w_sd"])
        write_atomic(UNITS / f"{key}.npz", buf.getvalue())
        save_s = time.perf_counter() - t0
        pipeline = dict(model_class=model, h=deep.H[hz], step_size=deep.STEP[hz], input_size=CONFIGS[model][ci]["input_size"],
                        futr_exog=futr_cols, hist_exog=hist_cols, inputs="deep.snaive_fill(x / own) with the version's "
                        "values x of the bundle file; mask channel 'filled' (N-HiTS)", calendar="deep.calendar_features",
                        weather="deep.weather_apply(weather_<V>, w_mu, w_sd) (w_mu, w_sd in the .npz)",
                        own_scale="own in the .npz (= the bundle file's)", weights=f"{key}.pt",
                        weights_sha256=hashlib.sha256(wbuf.getvalue()).hexdigest(), n_params=n_params,
                        series_order="names in the .npz (sorted; neuralforecast's order)")
        out = dict(key=key, settings=settings, group_file=f, group_sha=MANIFEST[f], deep_sha=DEEP_SHA, backend=ACCEL,
                   gpu=GPU, versions=VERSIONS, n_series=len(G["names"]), frame_s=frame_s, fit_s=r["fit_s"],
                   predict_s=r["predict_s"], save_s=save_s, steps=r["steps"] + 1,
                   train_loss_blocks=train_blocks(r["train_traj"]), train_traj_last=r["train_traj"][-5:],
                   pred_finite_share=float(np.isfinite(r["pred"]).mean()), fit_last_hour=M["last_fit_hour"],
                   test_years_predicted=M["test_years"], test_values_used_for_fit=False, pipeline=pipeline,
                   finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_atomic(js, json.dumps(out, indent=1, default=float).encode())
        STATS["ran"] += 1
        tb = out["train_loss_blocks"]
        print(f"{key}: n={len(G['names'])} fit {r['fit_s']:.0f} s, predict {r['predict_s']:.0f} s, training loss "
              f"{tb[0][1]:.4f} -> {tb[-1][1]:.4f}; session {(time.perf_counter() - T0) / 3600:.2f} h", flush=True)
        del m, r, state, wbuf, buf
except StopSession:
    STOPPED = True
    print(f"STOP_AFTER_H = {STOP_AFTER_H} reached: no new unit started. Run the notebook again in a new session.")
G = None
print(f"session: {STATS['ran']} units run, {STATS['skipped']} skipped, {(time.perf_counter() - T0) / 3600:.2f} h")
""")

md(r"""
## Summary
""")

code(r"""
rows = []
for p in sorted(UNITS.glob("*.json")):
    u = json.loads(p.read_text())
    rows.append(dict(key=u["key"], fold=u["settings"]["fold"], gpu_s=u["frame_s"] + u["fit_s"] + u["predict_s"] + u["save_s"]))
T = pd.DataFrame(rows)
done_n, gpu_h = len(T), float(T.gpu_s.sum() / 3600) if len(T) else 0.0
if len(T):
    print(T.groupby("fold").agg(units=("key", "size"), gpu_h=("gpu_s", lambda s: s.sum() / 3600)).round(2).to_string())
print(f"\n{done_n} of {len(PLAN)} units finished; {gpu_h:.2f} GPU-hours")
summary = dict(notebook="NB4_deep_test", decisions=["D58", "D59"], backend=ACCEL, gpu=GPU, versions=VERSIONS,
               smoke=SMOKE, units_finished=done_n, units_expected=len(PLAN), gpu_h=gpu_h, stopped_for_time=STOPPED,
               session_ran=STATS["ran"], session_h=(time.perf_counter() - T0) / 3600, deep_sha=DEEP_SHA,
               max_steps=MAX_STEPS, validation=None, weights="final", seeds=SEEDS, selected=SELECTED,
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
if IN_COLAB:
    drive.flush_and_unmount()
    print("Drive flushed.")
    if AUTO_SHUTDOWN:
        from google.colab import runtime
        print("AUTO_SHUTDOWN: releasing the runtime.")
        runtime.unassign()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
out = REPO / "notebooks" / "NB4_deep_test.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(REPO), "| deep.py", DEEP_SHA12)
if args.sync:
    dst = Path(args.sync) / "heew-nb4-deep-test" / out.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() != hashlib.sha256(out.read_bytes()).hexdigest():
        print(f"kept {dst} (Drive copy differs; delete it there first to replace it)")
    elif not dst.exists():
        shutil.copyfile(out, dst)
        print("synced to", dst)
    else:
        print("Drive copy is current:", dst)
