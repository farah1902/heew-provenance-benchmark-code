"""Generate notebooks/NB4_deep_dev.ipynb: the Colab resumable loop of the deep models on the DEVELOPMENT FOLD (D49, D50).
Edit this file, never the notebook.

Scope (D49): N-HiTS at h = 1 and day-ahead, PatchTST day-ahead only; Electricity and Cooling; buildings and
aggregates; versions V0, V1, V2; train 2014-2016, validation and prediction on 2017. No test year is in the bundle.
Per (model, variable, horizon, version) = a group:
  search   20 configurations (deep.dev_configs; seed 0) on the fixed building subset (D40 b, D44); the selected one has
           the lowest series-mean MASE on the version's own 2017 targets (own scale), as LightGBM's (D38 item 8);
  refits   seeds 0-4 of the selected configuration on all buildings;
  aggregate refits  seeds 0-4 of the same configuration on the variable's aggregates (no aggregate search, D49 item 2).
One unit = (model, variable, level, horizon, version, configuration or seed); 30 units per group, 540 in all. Every fit:
1,000 steps, a validation check every 100 steps on 2017, the weights of the best check restored before the 2017
prediction (D50); best step and the last-100-step slope recorded (D49 item 3). A unit is skipped when its JSON exists
with the same settings and the same bundle-file hash (resumable); a session stops starting units after STOP_AFTER_H.
Run on Colab (GPU) after `python -E -P -X utf8 tools/nb4_deep_dev_bundle.py --sync "<Drive root>"`; outputs go to
<Drive>/heew-nb4-deep-dev/out/units/; pull them with tools/nb4_deep_dev_pull.py.
Local CPU check of the code path (the neuralforecast environment; 2 groups, 6 series, 2 configurations, 4 steps):
  HEEW_NB4_DEEP_SMOKE=1 HEEW_NB4_DEEP_DEV_ROOT=data/interim/nb4_deep_dev <env>/Scripts/python -X utf8 <notebook as script>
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
# NB4 — N-HiTS and PatchTST on the development fold (Colab GPU; D49, D50)

**Scope (D49):** N-HiTS at h = 1 and day-ahead, PatchTST day-ahead only; Electricity and Cooling; buildings and
aggregates; trained on V0, V1 and V2. **Development fold only:** train 2014–2016, validation and prediction on 2017
(the selection year). The bundle holds no hour after 2017-12-31 23:00, so no test year can enter.

**Per model × variable × horizon × version (a group):** 20 configurations on the fixed building subset (seed 0) →
the configuration with the lowest series-mean MASE on the version's own 2017 targets → seeds 0–4 on all buildings →
seeds 0–4 of the same configuration on the aggregates (no aggregate search, D49). 18 groups, 540 units. Every fit runs
1,000 steps, checks the 2017 validation loss every 100 steps and keeps the weights of the best check (D50).

**How to run (one session):** Runtime → Change runtime type → GPU (T4). Runtime → Run all. Keep the tab open. The
loop skips every finished unit, so each session continues where the last one stopped. A session starts no new unit
after `STOP_AFTER_H` hours (cell 3), then writes `out/summary.json` and flushes Drive. Press Ctrl+S at the end. Repeat
until the summary says 540 of 540.

**Order:** N-HiTS day-ahead → N-HiTS h = 1 → PatchTST day-ahead; within each, Electricity then Cooling, V0, V1, V2.
Projection on a T4 (D49): about 3.1 h, 5.9 h and 7.2 h, 16.1 h in all.

**Outputs** (`/content/drive/MyDrive/heew-nb4-deep-dev/out/units/`): one JSON per unit (times, steps, validation
trajectory, best step, slope, own-target MASE), one `.npz` per refit (2017 predictions), one `_selected.json` per
group; `out/summary.json`.
""")

code(r"""
import hashlib, io, json, os, platform, subprocess, sys, time
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
SMOKE = os.environ.get("HEEW_NB4_DEEP_SMOKE") == "1"           # local CPU check of the code path only
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/heew-nb4-deep-dev")
    # neuralforecast 3.0.2 pins torch <= 2.6.0: install it without its pins, so Colab's torch stays (recorded below).
    # ray: neuralforecast imports it (Auto models; not used here); 2.45.0 is the first ray with a Python 3.13 build.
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
    ROOT = Path(os.environ.get("HEEW_NB4_DEEP_DEV_ROOT", "data/interim/nb4_deep_dev"))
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
assert not bad, f"files differ from the manifest (re-sync with tools/nb4_deep_dev_bundle.py --sync): {bad}"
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
DEEP_SHA = MANIFEST["deep.py"]
print("deep.py", DEEP_SHA[:12], "| backend", ACCEL, GPU, "|", VERSIONS)
if IN_COLAB and not GPU:
    raise SystemExit("No GPU: Runtime -> Change runtime type -> GPU, then run again.")
""")

md(r"""
## Settings
`STOP_AFTER_H`: no new unit starts after this many hours of the session (a unit takes about 1–12 minutes). Set it a
little below the time you expect the session to last. `ONLY`: run one model × horizon, e.g. `"NHITS_da"` (None: all,
in the order above).
""")

code(r"""
STOP_AFTER_H = 5.5
ONLY = None
SCOPE = [("NHITS", "da"), ("NHITS", "h1"), ("PatchTST", "da")]       # D49; this order
VARS, VERSION_LIST, SEEDS = ["E", "C"], ["V0", "V1", "V2"], [0, 1, 2, 3, 4]
CONFIGS = {m: deep.dev_configs(m) for m in ("NHITS", "PatchTST")}     # 20 each; configuration 0 = the timing check's
MAX_STEPS, VAL_CHECK = 1000, 100                                      # D49 item 3
GROUPS = [(m, hz, k, V) for m, hz in SCOPE for k in VARS for V in VERSION_LIST]
if SMOKE:
    GROUPS = [("NHITS", "h1", "E", "V0"), ("PatchTST", "da", "C", "V1")]
    CONFIGS = {m: c[:2] for m, c in CONFIGS.items()}
    SEEDS, MAX_STEPS, VAL_CHECK = [0, 1], 4, 2
if ONLY:
    GROUPS = [g for g in GROUPS if f"{g[0]}_{g[1]}" == ONLY]
N_EXPECTED = sum(len(CONFIGS[m]) + 2 * len(SEEDS) for m, _, _, _ in GROUPS)
print(f"{len(GROUPS)} groups, {N_EXPECTED} units; {MAX_STEPS} steps, validation every {VAL_CHECK}; "
      f"stop starting units after {STOP_AFTER_H} h")
""")

md(r"""
## Inputs (as `tools/nb4_dev_run.py`; D06, D38 item 3; `deep.py`)
The version's values divided by the series' own-version scale; missing inputs filled seasonal-naive and flagged in
the `filled` channel (N-HiTS); `available_mask` = the version's targets. Future exogenous columns (N-HiTS): calendar
and the version's weather (z-scored on 2014–2016). PatchTST is univariate (D45 b).
""")

code(r"""
META = json.loads((ROOT / "dev_meta.json").read_text())
COMMON = np.load(ROOT / "dev_common.npz")
DS = pd.date_range(META["first_hour"], META["last_hour"], freq="h")
NV = META["val_hours"]
assert len(DS) == META["hours"] and DS[-1] == pd.Timestamp("2017-12-31 23:00") and NV == 8760
TRAIN = np.asarray(DS.year <= 2016)
CAL = deep.calendar_features(DS, COMMON["holiday"])
_CACHE = {}

def group(k, level, V):
    f = f"dev_{k}_{level}_{V}.npz"
    if f not in _CACHE:
        if len(_CACHE) >= 2:
            _CACHE.clear()
        z = np.load(ROOT / f)
        names = [str(n) for n in z["names"]]
        x, ok, own, sub = z["x"], z["ok"], z["own"], z["sub"]
        if SMOKE:
            names, x, ok, own = names[:6], x[:6], ok[:6], own[:6]
            sub = np.arange(len(names)) < 3
        y_in, filled = deep.snaive_fill(x / own[:, None])
        futr = pd.concat([CAL, deep.weather_features(COMMON[f"weather_{V}"], TRAIN, META["weather_columns"])], axis=1)
        _CACHE[f] = dict(file=f, sha=MANIFEST[f], names=names, sub=np.flatnonzero(sub), x=x, ok=ok, own=own,
                         y_in=y_in, filled=filled, futr=futr)
    return _CACHE[f]

def frame(model, G, idx):
    names = [G["names"][i] for i in idx]
    return deep.long_frame(names, DS, G["y_in"][idx], G["ok"][idx], G["futr"] if model == "NHITS" else None,
                           G["filled"][idx] if model == "NHITS" else None)

def own_val_mase(pred_scaled, G, idx):
    # tools/nb4_dev_run.py::own_val_mase: series-mean MASE (own scale) on the version's own 2017 targets
    ys, okv = G["x"][idx, -NV:] / G["own"][idx, None], G["ok"][idx, -NV:]
    e = np.where(okv, np.abs(pred_scaled - ys), 0.0)
    n = okv.sum(1)
    per = np.where(n > 0, e.sum(1) / np.maximum(n, 1), np.nan)
    return float(np.nanmean(per)) if np.isfinite(per).any() else float("nan")

G0 = group("E", "building", "V0")
print(f"E building V0: {len(G0['names'])} series, search {len(G0['sub'])}; hours {len(DS)}; "
      f"filled input share {G0['filled'].mean():.4f}")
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

def finished(key, settings, G, needs_pred):
    js = UNITS / f"{key}.json"
    if not js.exists() or (needs_pred and not (UNITS / f"{key}.npz").exists()):
        return None
    try:
        old = json.loads(js.read_text())
    except ValueError:
        return None
    return old if old.get("settings") == settings and old.get("group_sha") == G["sha"] else None

T0 = time.perf_counter()
STATS = dict(ran=0, skipped=0)

def run_unit(key, part, model, hz, k, level, V, ci, seed, idx, G):
    cfg = CONFIGS[model][ci]
    settings = dict(family=model.lower(), variable=k, level=level, horizon=hz, version=V, part=part, config=ci,
                    cfg=cfg, seed=seed, max_steps=MAX_STEPS, val_check_steps=VAL_CHECK, keep_best=True,
                    n_series=len(idx), smoke=SMOKE)
    old = finished(key, settings, G, needs_pred=part != "search")
    if old:
        STATS["skipped"] += 1
        return old
    if time.perf_counter() - T0 > STOP_AFTER_H * 3600:
        raise StopSession
    t0 = time.perf_counter()
    names = [G["names"][i] for i in idx]
    df = frame(model, G, idx)
    frame_s = time.perf_counter() - t0
    m = deep.make_model(model, hz, cfg, seed, list(G["futr"].columns) if model == "NHITS" else [],
                        ["filled"] if model == "NHITS" else [], MAX_STEPS, VAL_CHECK, -1, ACCEL, keep_best=True)
    r = deep.fit_predict(m, df, names, val_size=NV, pred_hours=NV)
    mval = own_val_mase(r["pred"], G, idx)
    if part != "search":
        buf = io.BytesIO()
        np.savez_compressed(buf, pred=(r["pred"] * G["own"][idx, None]).astype(np.float32), names=np.array(names))
        write_atomic(UNITS / f"{key}.npz", buf.getvalue())
    out = dict(key=key, settings=settings, group_file=G["file"], group_sha=G["sha"], deep_sha=DEEP_SHA,
               backend=ACCEL, gpu=GPU, versions=VERSIONS, names=names if part != "search" else None,
               frame_s=frame_s, fit_s=r["fit_s"], predict_s=r["predict_s"], steps=r["steps"],
               valid_traj=r["valid_traj"], train_traj_last=r["train_traj"][-5:],
               best_restored_step=r["best_restored_step"], best_restored_loss=r["best_restored_loss"],
               budget=deep.budget_stats(r["valid_traj"]), own_val_MASE=mval,
               pred_finite_share=float(np.isfinite(r["pred"]).mean()), test_years_used=[],
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_atomic(UNITS / f"{key}.json", json.dumps(out, indent=1, default=float).encode())
    STATS["ran"] += 1
    b = out["budget"]
    print(f"{key}: n={len(idx)} fit {r['fit_s']:.0f} s, predict {r['predict_s']:.0f} s, best step "
          f"{r['best_restored_step']}, slope {b['slope_last']:+.2e}, own MASE {mval:.4f}", flush=True)
    del df, m, r
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out

STOPPED = False
try:
    for model, hz, k, V in GROUPS:
        fam = model.lower()
        GB = group(k, "building", V)
        S = {}
        for ci in range(len(CONFIGS[model])):
            out = run_unit(f"{fam}_{k}_building_{hz}_{V}_cfg{ci:02d}", "search", model, hz, k, "building", V, ci, 0,
                           GB["sub"], GB)
            S[ci] = out["own_val_MASE"]
        ok_cfg = {ci: v for ci, v in S.items() if np.isfinite(v)}
        assert ok_cfg, f"no configuration with a finite score: {fam} {k} {hz} {V}"
        best = min(ok_cfg, key=lambda ci: (ok_cfg[ci], ci))                 # ties: the lowest index
        sel = dict(group=f"{fam}_{k}_{hz}_{V}", selected=best, search_own_val_MASE=S, group_sha=GB["sha"])
        write_atomic(UNITS / f"{fam}_{k}_building_{hz}_{V}_selected.json", json.dumps(sel, indent=1).encode())
        for seed in SEEDS:
            run_unit(f"{fam}_{k}_building_{hz}_{V}_s{seed}", "refit", model, hz, k, "building", V, best, seed,
                     np.arange(len(GB["names"])), GB)
        GA = group(k, "aggregate", V)
        for seed in SEEDS:
            run_unit(f"{fam}_{k}_aggregate_{hz}_{V}_s{seed}", "aggregate_refit", model, hz, k, "aggregate", V, best,
                     seed, np.arange(len(GA["names"])), GA)
        print(f"== {fam} {k} {hz} {V}: selected configuration {best} ({S[best]:.4f}); "
              f"session {(time.perf_counter() - T0) / 3600:.2f} h", flush=True)
except StopSession:
    STOPPED = True
    print(f"STOP_AFTER_H = {STOP_AFTER_H} reached: no new unit started. Run the notebook again in a new session.")
print(f"session: {STATS['ran']} units run, {STATS['skipped']} skipped (finished before), "
      f"{(time.perf_counter() - T0) / 3600:.2f} h")
""")

md(r"""
## Summary
Units finished so far (all sessions), GPU time, and how many fits were still improving at step 1,000 (D49 item 3).
The own-target MASE is the selection score: 2017 is the selection year, not out-of-sample.
""")

code(r"""
rows = []
for p in sorted(UNITS.glob("*.json")):
    if p.name.endswith("_selected.json"):
        continue
    u = json.loads(p.read_text())
    s = u["settings"]
    rows.append(dict(key=u["key"], family=s["family"], horizon=s["horizon"], variable=s["variable"],
                     version=s["version"], part=s["part"], gpu_s=u["frame_s"] + u["fit_s"] + u["predict_s"],
                     improving=bool(u["budget"]["improving"]), best_step=u["best_restored_step"]))
T = pd.DataFrame(rows)
if len(T):
    by = T.groupby(["family", "horizon", "part"]).agg(units=("key", "size"), gpu_h=("gpu_s", lambda v: v.sum() / 3600),
                                                       improving=("improving", "sum"))
    print(by.round(2).to_string())
done_n, gpu_h = len(T), float(T.gpu_s.sum() / 3600) if len(T) else 0.0
print(f"\n{done_n} of {N_EXPECTED} units finished; {gpu_h:.2f} GPU-hours in all; "
      f"still improving at the last check: {int(T.improving.sum()) if len(T) else 0} of {done_n}")
summary = dict(notebook="NB4_deep_dev", decisions=["D49", "D50"], backend=ACCEL, gpu=GPU, versions=VERSIONS,
               smoke=SMOKE, units_finished=done_n, units_expected=N_EXPECTED, gpu_h=gpu_h,
               improving_at_last_check=int(T.improving.sum()) if len(T) else 0,
               stopped_for_time=STOPPED, session_ran=STATS["ran"], deep_sha=DEEP_SHA,
               max_steps=MAX_STEPS, val_check_steps=VAL_CHECK, written=time.strftime("%Y-%m-%d %H:%M:%S"))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
if IN_COLAB:
    drive.flush_and_unmount()
    print("Drive flushed. Press Ctrl+S to save this notebook.")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
out = REPO / "notebooks" / "NB4_deep_dev.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(REPO))
