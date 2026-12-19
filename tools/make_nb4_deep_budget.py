"""Generate notebooks/NB4_deep_budget.ipynb: the deep-model budget check on the DEVELOPMENT FOLD (D55; a control, not
a design change). Edit this file, never the notebook.

Scope (D55, the author's item 5 of 2026-12-12): N-HiTS, Cooling buildings, day-ahead, and N-HiTS, Electricity
buildings, h = 1; versions V0, V1, V2; seeds 0-2; each group's configuration selected in the development loop (D49,
results/nb4_forecast/dev_deep/units/*_selected.json, embedded below and checked against the Drive copy); 3,000 steps
with the same validation checks as the loop (2017 validation loss every 100 steps, the weights of the best check
restored before the 2017 prediction, D50). Everything else as tools/make_nb4_deep_dev.py: the same input bundle and
manifest (<Drive>/heew-nb4-deep-dev/, no hour after 2017-12-31 23:00), the same deep.py. The 1,000-step arm is the
loop's own refits of seeds 0-2 (same configuration, seeds, inputs, code and GPU type); this notebook runs only the
3,000-step fits: 18 in all. neuralforecast's N-HiTS halves the learning rate max_steps // 3 steps apart (library
default num_lr_decays = 3): at 3,000 steps after steps 1,000 and 2,000, at 1,000 after 333 and 666. That is the
library's behaviour at a 3,000-step budget and is kept.
Safeguards: T4 check (the 1,000-step arm ran on a Tesla T4; another GPU stops the run), manifest hash check,
resumable units, STOP_AFTER_H, AUTO_SHUTDOWN (the runtime is released after the summary), notebook metadata stripped
on pull (tools/nb4_deep_budget_pull.py).
Outputs: <Drive>/heew-nb4-deep-dev/out_budget/units/ (one JSON + one .npz per fit), out_budget/summary.json.
Run: python -E -P -X utf8 tools/make_nb4_deep_budget.py [--sync "<Google Drive folder>"]   (copies the notebook to Drive)
Local CPU check of the code path (the neuralforecast environment; 6 series, 4 steps):
  HEEW_NB4_DEEP_SMOKE=1 HEEW_NB4_DEEP_DEV_ROOT=data/interim/nb4_deep_dev <env>/Scripts/python -X utf8 <notebook as script>
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
UNITS_DEV = REPO / "results" / "nb4_forecast" / "dev_deep" / "units"
GROUPS = [("NHITS", "da", "C"), ("NHITS", "h1", "E")]            # D55; this order
VERSION_LIST = ["V0", "V1", "V2"]
SELECTED = {}
for m, hz, k in GROUPS:
    for V in VERSION_LIST:
        s = json.loads((UNITS_DEV / f"{m.lower()}_{k}_building_{hz}_{V}_selected.json").read_text(encoding="utf-8"))
        SELECTED[f"{m.lower()}_{k}_{hz}_{V}"] = int(s["selected"])

ap = argparse.ArgumentParser()
ap.add_argument("--sync", default=None, help="Google Drive root, e.g. '<Google Drive folder>'")
args = ap.parse_args()

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# NB4 — deep-model budget check: N-HiTS at 3,000 steps on the development fold (Colab T4; D55)

**A control, not a design change.** N-HiTS, Cooling buildings, day-ahead, and N-HiTS, Electricity buildings, h = 1;
trained on V0, V1 and V2; seeds 0–2; each group's configuration selected in the development loop (D49). Every fit runs
**3,000 steps**, checks the 2017 validation loss every 100 steps and keeps the weights of the best check (as D50).
The 1,000-step arm is the development loop's own fits (seeds 0–2), so this notebook runs 18 fits.
**Development fold only:** train 2014–2016, validation and prediction on 2017; the bundle holds no later hour.

**How to run:** Runtime → Change runtime type → GPU (**T4**). Runtime → Run all. Keep the tab open. Projection: about
2.8 GPU-hours (one session). The loop skips finished fits, so a second session continues where the first stopped.
With `AUTO_SHUTDOWN = True` (cell 3) the runtime is released after the summary is written and Drive is flushed;
the notebook is then saved by Colab's autosave (press Ctrl+S before Run all to be safe).

**Outputs** (`/content/drive/MyDrive/heew-nb4-deep-dev/out_budget/units/`): one JSON per fit (times, steps,
validation trajectory, best step, slope over the last 100 steps, own-target MASE) and one `.npz` (2017 predictions);
`out_budget/summary.json`.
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
    ROOT = Path(os.environ.get("HEEW_NB4_DEEP_DEV_ROOT", "data/interim/nb4_deep_dev"))
OUT = ROOT / ("out_budget_smoke" if SMOKE else "out_budget")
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
DEEP_SHA = MANIFEST["deep.py"]
assert DEEP_SHA.startswith("__DEEP_SHA12__"), f"deep.py differs from the development loop's ({DEEP_SHA[:12]})"
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
ACCEL = "gpu" if GPU else "cpu"
VERSIONS = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, neuralforecast=neuralforecast.__version__,
                pytorch_lightning=pytorch_lightning.__version__, ray=ray.__version__)
print("deep.py", DEEP_SHA[:12], "| backend", ACCEL, GPU, "|", VERSIONS)
if IN_COLAB and not (GPU and "T4" in GPU):
    raise SystemExit(f"GPU is {GPU}: the 1,000-step arm ran on a Tesla T4, so the GPU times would not compare. "
                     "Runtime -> Change runtime type -> T4 GPU, then run again.")
""".replace("__DEEP_SHA12__", json.loads((REPO / "results" / "nb4_forecast" / "dev_deep" / "units" /
                                           "nhits_E_building_h1_V0_s0.json").read_text(encoding="utf-8"))
            ["deep_sha"][:12]))

md(r"""
## Settings
`AUTO_SHUTDOWN`: release the Colab runtime after the summary (saves compute units). `STOP_AFTER_H`: no new fit starts
after this many hours of the session. The selected configurations come from the development loop and are checked
against `out/units/*_selected.json` on Drive.
""")

code(r"""
AUTO_SHUTDOWN = True
STOP_AFTER_H = 5.0
GROUPS = __GROUPS__                                                    # D55; this order
VERSION_LIST, SEEDS = __VERSIONS__, [0, 1, 2]
SELECTED = __SELECTED__                                                # D49 selection (development loop)
CONFIGS = {"NHITS": deep.dev_configs("NHITS")}
MAX_STEPS, VAL_CHECK = 3000, 100                                       # D55; checks as D49 item 3, D50
for g, ci in SELECTED.items():
    p = ROOT / "out" / "units" / f"{g.split('_')[0]}_{g.split('_')[1]}_building_{'_'.join(g.split('_')[2:])}_selected.json"
    if p.exists():
        assert json.loads(p.read_text())["selected"] == ci, (g, ci, p)
if SMOKE:
    SEEDS, MAX_STEPS, VAL_CHECK, VERSION_LIST = [0], 4, 2, ["V0"]
N_EXPECTED = len(GROUPS) * len(VERSION_LIST) * len(SEEDS)
print(f"{N_EXPECTED} fits; {MAX_STEPS} steps, validation every {VAL_CHECK}; selected {SELECTED}; "
      f"stop starting fits after {STOP_AFTER_H} h; auto shutdown {AUTO_SHUTDOWN}")
""".replace("__GROUPS__", repr(GROUPS)).replace("__VERSIONS__", repr(VERSION_LIST))
     .replace("__SELECTED__", json.dumps(SELECTED)))

md(r"""
## Inputs (as `NB4_deep_dev`)
""")

code(r"""
META = json.loads((ROOT / "dev_meta.json").read_text())
COMMON = np.load(ROOT / "dev_common.npz")
DS = pd.date_range(META["first_hour"], META["last_hour"], freq="h")
NV = META["val_hours"]
assert len(DS) == META["hours"] and DS[-1] == pd.Timestamp("2017-12-31 23:00") and NV == 8760
TRAIN = np.asarray(DS.year <= 2016)
CAL = deep.calendar_features(DS, COMMON["holiday"])

def group(k, V):
    f = f"dev_{k}_building_{V}.npz"
    z = np.load(ROOT / f)
    names = [str(n) for n in z["names"]]
    x, ok, own = z["x"], z["ok"], z["own"]
    if SMOKE:
        names, x, ok, own = names[:6], x[:6], ok[:6], own[:6]
    y_in, filled = deep.snaive_fill(x / own[:, None])
    futr = pd.concat([CAL, deep.weather_features(COMMON[f"weather_{V}"], TRAIN, META["weather_columns"])], axis=1)
    return dict(file=f, sha=MANIFEST[f], names=names, x=x, ok=ok, own=own, y_in=y_in, filled=filled, futr=futr)

def own_val_mase(pred_scaled, G):
    ys, okv = G["x"][:, -NV:] / G["own"][:, None], G["ok"][:, -NV:]
    e = np.where(okv, np.abs(pred_scaled - ys), 0.0)
    n = okv.sum(1)
    per = np.where(n > 0, e.sum(1) / np.maximum(n, 1), np.nan)
    return float(np.nanmean(per)) if np.isfinite(per).any() else float("nan")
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

T0 = time.perf_counter()
STATS = dict(ran=0, skipped=0)
STOPPED = False
try:
    for model, hz, k in GROUPS:
        for V in VERSION_LIST:
            G = None
            ci = SELECTED[f"{model.lower()}_{k}_{hz}_{V}"]
            for seed in SEEDS:
                key = f"{model.lower()}_{k}_building_{hz}_{V}_s{seed}_steps{MAX_STEPS}"
                settings = dict(family=model.lower(), variable=k, level="building", horizon=hz, version=V,
                                part="budget_check", config=ci, cfg=CONFIGS[model][ci], seed=seed,
                                max_steps=MAX_STEPS, val_check_steps=VAL_CHECK, keep_best=True, smoke=SMOKE)
                js = UNITS / f"{key}.json"
                if js.exists() and (UNITS / f"{key}.npz").exists():
                    try:
                        old = json.loads(js.read_text())
                    except ValueError:
                        old = {}
                    if old.get("settings") == settings and old.get("deep_sha") == DEEP_SHA:
                        STATS["skipped"] += 1
                        continue
                if time.perf_counter() - T0 > STOP_AFTER_H * 3600:
                    raise StopSession
                G = G or group(k, V)
                t0 = time.perf_counter()
                df = deep.long_frame(G["names"], DS, G["y_in"], G["ok"], G["futr"], G["filled"])
                frame_s = time.perf_counter() - t0
                m = deep.make_model(model, hz, CONFIGS[model][ci], seed, list(G["futr"].columns), ["filled"],
                                    MAX_STEPS, VAL_CHECK, -1, ACCEL, keep_best=True)
                r = deep.fit_predict(m, df, G["names"], val_size=NV, pred_hours=NV)
                mval = own_val_mase(r["pred"], G)
                buf = io.BytesIO()
                np.savez_compressed(buf, pred=(r["pred"] * G["own"][:, None]).astype(np.float32),
                                    names=np.array(G["names"]))
                write_atomic(UNITS / f"{key}.npz", buf.getvalue())
                out = dict(key=key, settings=settings, group_file=G["file"], group_sha=G["sha"], deep_sha=DEEP_SHA,
                           backend=ACCEL, gpu=GPU, versions=VERSIONS, n_series=len(G["names"]), frame_s=frame_s,
                           fit_s=r["fit_s"], predict_s=r["predict_s"], steps=r["steps"], valid_traj=r["valid_traj"],
                           train_traj_last=r["train_traj"][-5:], best_restored_step=r["best_restored_step"],
                           best_restored_loss=r["best_restored_loss"], budget=deep.budget_stats(r["valid_traj"]),
                           own_val_MASE=mval, pred_finite_share=float(np.isfinite(r["pred"]).mean()),
                           test_years_used=[], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
                write_atomic(js, json.dumps(out, indent=1, default=float).encode())
                STATS["ran"] += 1
                b = out["budget"]
                print(f"{key}: n={len(G['names'])} fit {r['fit_s']:.0f} s, best step {r['best_restored_step']}, "
                      f"slope {b['slope_last']:+.2e}, own MASE {mval:.4f}; session "
                      f"{(time.perf_counter() - T0) / 3600:.2f} h", flush=True)
                del df, m, r
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
except StopSession:
    STOPPED = True
    print(f"STOP_AFTER_H = {STOP_AFTER_H} reached: no new fit started. Run the notebook again in a new session.")
print(f"session: {STATS['ran']} fits run, {STATS['skipped']} skipped, {(time.perf_counter() - T0) / 3600:.2f} h")
""")

md(r"""
## Summary
""")

code(r"""
rows = []
for p in sorted(UNITS.glob("*.json")):
    u = json.loads(p.read_text())
    rows.append(dict(key=u["key"], gpu_s=u["frame_s"] + u["fit_s"] + u["predict_s"], best_step=u["best_restored_step"],
                     improving=bool(u["budget"]["improving"]), own_val_MASE=u["own_val_MASE"]))
T = pd.DataFrame(rows)
if len(T):
    print(T.round(4).to_string(index=False))
done_n, gpu_h = len(T), float(T.gpu_s.sum() / 3600) if len(T) else 0.0
print(f"\n{done_n} of {N_EXPECTED} fits finished; {gpu_h:.2f} GPU-hours; still improving at the last check: "
      f"{int(T.improving.sum()) if len(T) else 0} of {done_n}")
summary = dict(notebook="NB4_deep_budget", decisions=["D55"], backend=ACCEL, gpu=GPU, versions=VERSIONS, smoke=SMOKE,
               units_finished=done_n, units_expected=N_EXPECTED, gpu_h=gpu_h,
               improving_at_last_check=int(T.improving.sum()) if len(T) else 0, stopped_for_time=STOPPED,
               session_ran=STATS["ran"], deep_sha=DEEP_SHA, max_steps=MAX_STEPS, val_check_steps=VAL_CHECK,
               selected=SELECTED, written=time.strftime("%Y-%m-%d %H:%M:%S"))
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
out = REPO / "notebooks" / "NB4_deep_budget.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(REPO), "| selected", SELECTED)
if args.sync:
    dst = Path(args.sync) / "heew-nb4-deep-dev" / out.name
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() != hashlib.sha256(out.read_bytes()).hexdigest():
        print(f"kept {dst} (Drive copy differs; delete it there first to replace it)")
    elif not dst.exists():
        shutil.copyfile(out, dst)
        print("synced to", dst)
    else:
        print("Drive copy is current:", dst)
