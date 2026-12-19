"""Generate notebooks/NB4_deep_timing.ipynb: the Colab GPU timing check for N-HiTS and PatchTST (D45). Edit this file,
never the notebook.

Scope (author, 2026-12-06): one N-HiTS and one PatchTST configuration (src/deep.py TIMING_CONFIGS); Electricity
buildings; development fold (train 2014-2016, early stopping and prediction on 2017); h = 1 and day-ahead; V0 only.
Each (model, horizon) is fitted twice, seed 0, on the D40 b search subset and on all series in scope, so the
projection can separate the per-fit cost from the per-series cost. 1,000 training steps with a validation check every
100 steps and early stopping off (the worst case of a fixed step budget). No test year is in the bundle.
Run on Colab (GPU runtime) after `python -E -P -X utf8 tools/nb4_deep_bundle.py --sync "<Drive root>"`; outputs go to
<Drive>/heew-nb4-deep/out/; pull them with tools/nb4_deep_pull.py.
Local CPU check of the code path (the neuralforecast environment; 6 series, 4 steps):
  HEEW_NB4_DEEP_SMOKE=1 HEEW_NB4_DEEP_ROOT=data/interim/nb4_deep <env>/Scripts/python -X utf8 <notebook as script>
"""
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# NB4 — N-HiTS and PatchTST timing check on a Colab GPU (D45)

**Scope:** one N-HiTS and one PatchTST configuration; Electricity buildings; **development fold only** (train
2014–2016; early stopping and prediction on 2017); h = 1 and day-ahead (24 steps issued at 23:00); trained on **V0**.
The bundle holds no hour after 2017-12-31 23:00, so no test year can enter.

**Runs:** for each model × horizon, seed 0, two fits: on the fixed search subset (D40 b) and on all series in scope.
1,000 training steps, a validation check every 100 steps, early stopping off (the worst case of the step budget).

**How to run:** Runtime → Change runtime type → GPU. Then Runtime → Run all. The notebook skips finished runs, so it
can be re-run after a disconnect. At the end it writes `out/summary.json` and flushes Drive. Then press Ctrl+S.

**Outputs** (`/content/drive/MyDrive/heew-nb4-deep/out/`): `run_<model>_<horizon>_<scope>.json` (times, steps,
validation trajectory, sanity score) and `.npz` (2017 predictions, kW), `summary.json` (backend, GPU, versions).
""")

code(r"""
import hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
SMOKE = os.environ.get("HEEW_NB4_DEEP_SMOKE") == "1"           # local CPU check of the code path only
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/heew-nb4-deep")
    # neuralforecast 3.0.2 pins torch <= 2.6.0: install it without its pins, so Colab's torch stays (recorded below).
    # ray: neuralforecast imports it (for its Auto models; not used here). 2.45.0 is the first ray release with a
    # Python 3.13 build (Colab's Python on 2026-12-07; 2.38.0 failed there); the local environment has 2.38.0 on 3.12.
    for cmd in (["neuralforecast==3.0.2", "--no-deps"],
                ["coreforecast", "utilsforecast", "pytorch-lightning", "ray[tune]==2.45.0", "optuna"]):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *cmd], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"pip install {' '.join(cmd)} failed (Python {platform.python_version()}):\n"
                             f"{r.stderr[-3000:]}")
    import neuralforecast, pytorch_lightning, ray                   # fail here, not in the next cell
    print("installed: neuralforecast", neuralforecast.__version__, "| pytorch_lightning", pytorch_lightning.__version__,
          "| ray", ray.__version__, "| Python", platform.python_version())
else:
    ROOT = Path(os.environ.get("HEEW_NB4_DEEP_ROOT", "data/interim/nb4_deep"))
OUT = ROOT / ("out_smoke" if SMOKE else "out"); OUT.mkdir(parents=True, exist_ok=True)
print("root", ROOT, "| out", OUT.name, "| colab", IN_COLAB, "| smoke", SMOKE)
""")

code(r"""
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

MANIFEST = json.loads((ROOT / "manifest.json").read_text())
bad = {f: (sha(ROOT / f)[:12], h[:12]) for f, h in MANIFEST.items() if sha(ROOT / f) != h}
assert not bad, f"files differ from the manifest (re-sync with tools/nb4_deep_bundle.py --sync): {bad}"
BUNDLE_SHA = hashlib.sha256(json.dumps(MANIFEST, sort_keys=True).encode()).hexdigest()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
import neuralforecast, pytorch_lightning, ray
import deep
assert neuralforecast.__version__ == deep.NF_VERSION, neuralforecast.__version__
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
ACCEL = "gpu" if GPU else "cpu"
VERSIONS = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, neuralforecast=neuralforecast.__version__,
                pytorch_lightning=pytorch_lightning.__version__, ray=ray.__version__)
print("bundle", BUNDLE_SHA[:12], "| backend", ACCEL, GPU, "|", VERSIONS)
if IN_COLAB and not GPU:
    raise SystemExit("No GPU: Runtime -> Change runtime type -> GPU, then run again.")
""")

md(r"""
## 1. Inputs (D06, D38 items 2–3; `deep.py`)
V0 values scaled by each building's own V0 scale; missing inputs filled seasonal-naive (168 h, else 24 h, else 0) and
flagged in the `filled` channel (N-HiTS); `available_mask` = V0 targets, so the losses skip non-target cells. Future
exogenous columns (N-HiTS): calendar (sine/cosine of hour, weekday, month; holiday) and V0 weather (z-scored on
2014–2016). neuralforecast's PatchTST takes no exogenous columns.
""")

code(r"""
B = np.load(ROOT / "bundle_E_V0_dev.npz"); META = json.loads((ROOT / "bundle_E_V0_dev.json").read_text())
NAMES = META["names"]; SUBSET = META["search_subset"]; NV = META["val_hours"]
DS = pd.date_range(META["first_hour"], META["last_hour"], freq="h")
assert len(DS) == META["hours"] == B["x"].shape[1] and DS[-1] == pd.Timestamp("2017-12-31 23:00")
TRAIN = np.asarray(DS.year <= 2016)
t0 = time.perf_counter()
Y_IN, FILLED = deep.snaive_fill(B["x"] / B["own_scale"][:, None])
FUTR = pd.concat([deep.calendar_features(DS, B["holiday"]),
                  deep.weather_features(B["weather"], TRAIN, META["weather_columns"])], axis=1)
PREP_S = time.perf_counter() - t0
if SMOKE:
    NAMES, SUBSET = NAMES[:6], NAMES[:3]
IDX = {n: i for i, n in enumerate(META["names"])}
print(f"{len(NAMES)} series, subset {len(SUBSET)}; hours {len(DS)}; filled input share "
      f"{FILLED.mean():.4f}; target share {B['target'].mean():.4f}; prep {PREP_S:.1f} s")

def frame(model, names):
    rows = [IDX[n] for n in names]
    futr = FUTR if model == "NHITS" else None
    filled = FILLED[rows] if model == "NHITS" else None
    return deep.long_frame(names, DS, Y_IN[rows], B["target"][rows], futr, filled)
""")

md(r"""
## 2. Runs (resumable)
A run is skipped when its JSON exists for the same bundle and settings.
""")

code(r"""
MODELS, HORIZONS, SCOPES, SEED = ["NHITS", "PatchTST"], ["h1", "da"], ["subset", "all"], 0
MAX_STEPS, VAL_CHECK, PATIENCE = (4, 2, -1) if SMOKE else (1000, 100, -1)
T_ALL = time.perf_counter()
for model in MODELS:
    cfg = dict(deep.TIMING_CONFIGS[model])
    for hz in HORIZONS:
        for scope in SCOPES:
            key = f"{model}_{hz}_{scope}"
            names = SUBSET if scope == "subset" else NAMES
            settings = dict(model=model, horizon=hz, scope=scope, seed=SEED, cfg=cfg, max_steps=MAX_STEPS,
                            val_check_steps=VAL_CHECK, patience=PATIENCE, n_series=len(names), smoke=SMOKE)
            js = OUT / f"run_{key}.json"
            if js.exists():
                old = json.loads(js.read_text())
                if old.get("bundle_sha") == BUNDLE_SHA and old.get("settings") == settings:
                    print(f"skip {key} (done: fit {old['fit_s']:.0f} s, predict {old['predict_s']:.0f} s)")
                    continue
            t0 = time.perf_counter()
            df = frame(model, names)
            futr_cols = list(FUTR.columns) if model == "NHITS" else []
            hist_cols = ["filled"] if model == "NHITS" else []
            frame_s = time.perf_counter() - t0
            m = deep.make_model(model, hz, cfg, SEED, futr_cols, hist_cols, MAX_STEPS, VAL_CHECK, PATIENCE, ACCEL)
            r = deep.fit_predict(m, df, names, val_size=NV, pred_hours=NV)
            rows = [IDX[n] for n in names]
            pred_kw = r["pred"] * B["own_scale"][rows][:, None]
            x_prev = B["x"][rows][:, -NV - 24:-24]                      # daily naive: V0 value 24 h earlier
            mm = deep.mase(pred_kw, B["raw_2017"][rows], B["meas_2017"][rows], B["score_scale"][rows])
            mn = deep.mase(x_prev, B["raw_2017"][rows], B["meas_2017"][rows], B["score_scale"][rows])
            out = dict(key=key, settings=settings, bundle_sha=BUNDLE_SHA, backend=ACCEL, gpu=GPU,
                       frame_s=frame_s, fit_s=r["fit_s"], predict_s=r["predict_s"], steps=r["steps"],
                       valid_traj=r["valid_traj"], train_traj_last=r["train_traj"][-5:],
                       pred_finite_share=float(np.isfinite(pred_kw).mean()),
                       sanity=dict(E_meas_MASE_median=float(np.nanmedian(mm)), E_meas_MASE_mean=float(np.nanmean(mm)),
                                   naive_daily_MASE_median=float(np.nanmedian(mn)),
                                   series_scored=int(np.isfinite(mm).sum())))
            np.savez_compressed(OUT / f"run_{key}.npz", pred_kw=pred_kw.astype(np.float32), names=np.array(names))
            js.write_text(json.dumps(out, indent=1))
            print(f"{key}: n={len(names)} fit {r['fit_s']:.1f} s, predict {r['predict_s']:.1f} s, steps {r['steps']}, "
                  f"E^meas MASE median {out['sanity']['E_meas_MASE_median']:.3f} (daily naive "
                  f"{out['sanity']['naive_daily_MASE_median']:.3f})")
            del df, m, r
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
print(f"loop {time.perf_counter() - T_ALL:.0f} s")
""")

md(r"""
## 3. Summary
The sanity score is the 2017 E^meas MASE (median over buildings; guide scale) of the seed-0 fit: the selection year,
not out-of-sample, and only a check that the model learned something (compare the daily naive).
""")

code(r"""
runs = sorted(json.loads(p.read_text())["key"] for p in OUT.glob("run_*.json"))
tab = pd.DataFrame([{k: v for k, v in json.loads((OUT / f"run_{k}.json").read_text()).items()
                     if k in ("key", "fit_s", "predict_s", "steps", "frame_s")} for k in runs])
print(tab.to_string(index=False))
summary = dict(notebook="NB4_deep_timing", decision="D45", bundle_sha=BUNDLE_SHA, backend=ACCEL, gpu=GPU,
               versions=VERSIONS, smoke=SMOKE, runs=runs, prep_s=PREP_S, max_steps=MAX_STEPS,
               val_check_steps=VAL_CHECK, patience=PATIENCE, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
if IN_COLAB:
    drive.flush_and_unmount()
    print("Drive flushed. Press Ctrl+S to save this notebook.")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
out = REPO / "notebooks" / "NB4_deep_timing.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(REPO))
