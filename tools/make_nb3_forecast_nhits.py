"""Generate notebooks/NB3_forecast_nhits.ipynb: the N-HiTS part of the D61 predictions (seed 0; D61 item 4, D64;
Colab T4; PREDICTION ONLY, NO SCORE). Edit this file, never the notebook.

The 8 N-HiTS units of D59 trained on V2 (buildings; Electricity, Cooling; h = 1, day-ahead; folds A, B; seed 0) are
rebuilt from their saved final weights (deep.make_model + load_state_dict; no fit) and predict the fold's test hours
(deep.predict_frame, as the D59 notebook) from these inputs (D61 item 3):
  V2                   the gate: the D59 frame itself (available_mask = the bundle's ok); the prediction must equal the
                       saved D59 prediction within GATE_TOL x the series' own scale (exact equality is recorded), else
                       the session stops;
  ref                  the valid raw values without injection;
  s<seed>_<cleaner>    test seeds 0-9 x the five NB3 cleaners, each cleaner's whole output series.
Input rule (D64 Outcome item 5 m, the author's decision of 2026-12-14: each model family keeps the input rule it was
trained with; only the injected cells change): seasonal-naive input fill of x / own (deep.snaive_fill), the 'filled'
channel = the cells without a value (D59), and available_mask = D59's mask (V2's ok: 0 at the cells with a value that
are not targets, V2's R6 fills) AND 0 wherever the input has no value. A cleaner's value at an injected cell counts as
available (every injected cell is a V2 target); C0 leaves it missing, so 0. For V2 this is D59's mask itself.
Calendar, weather (V2, z-scored with the unit's saved w_mu, w_sd) and own scale are the unit's (D59). Every input
series is rebuilt from the bundle (reference + the cells where the cleaner differs) and its hash must equal the one the
CPU models of tools/nb3_forecast_run.py were fed (expected.json), else the session stops.
Saved per (variable, fold, input) in out/pred/<k>_<fold>_<input>.npz: h1__nhits_s0, da__nhits_s0 (float32 kW at the
unit's eligible test-year cells, the order of cells_<k>_<fold>.npz, as the D61 CPU files), and a .json record (input
hash, gate, times, weights' SHA-256, GPU, versions). Resumable: a file whose record has the same settings and input hash
is skipped; no new input starts after STOP_AFTER_H hours. Nothing is scored here (D64): the measures come in the D60 pass.
Run on Colab after `python -E -P -X utf8 tools/nb3_forecast_nhits_bundle.py --sync "<Drive root>"`; pull with
tools/nb3_forecast_nhits_pull.py.
Part 2, D65 (the author's decision of 2026-12-14, the same session): swapped-input predictions S(A, B) of the test
folds from the 72 seed-0 D59 units (N-HiTS h = 1 and day-ahead, PatchTST day-ahead; E and C; buildings and aggregates;
A, B in V0-V2, A != B). Model A keeps its pipeline (D53 b: A's own scale, A's weather z-score); B gives the values, the
weather and the mask (B's ok, the rule the model was trained with). Series: those in both A and B. Gate: S(A, A) =
the saved D59 prediction within GATE_TOL x own scale; a failure is recorded and the session goes on (the pull keeps that
model's swaps out of the analysis). Saved: out/swap/<model>_<k>_<level>_<hz>_<A>_in<B>_s0_<fold>.npz (pred float32 kW,
series x test hours; names) + .json, and <key>_gate.json per model (the file names of tools/nb4_version_effect.py).
Local CPU check of the code path (the neuralforecast environment; Electricity, fold A, 6 series, 4 inputs; part 2:
buildings, V0 and V2, the three model/horizon pairs):
  HEEW_NB3_NHITS_SMOKE=1 <env>/Scripts/python -X utf8 <notebook as script>   (root data/interim/nb3_forecast_nhits)
Run: python -E -P -X utf8 tools/make_nb3_forecast_nhits.py
"""
import hashlib
import json
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
B59 = REPO / "data" / "interim" / "nb4_deep_test"
SELECTED = json.loads((B59 / "selected.json").read_text(encoding="utf-8"))
SELECTED_ALL = dict(SELECTED)
SELECTED = {k: v for k, v in SELECTED.items() if k.startswith("nhits_") and k.endswith("_V2")}
DEEP_SHA12 = hashlib.sha256((REPO / "src" / "deep.py").read_bytes()).hexdigest()[:12]
assert hashlib.sha256((B59 / "deep.py").read_bytes()).hexdigest()[:12] == DEEP_SHA12, "src/deep.py changed since D59"

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Deep-model predictions from the saved D59 weights — prediction only, no score
**Part 1 (D61 item 4, D64):** N-HiTS on NB3's injected test seeds. **Part 2 (D65):** swapped-input predictions of the
test folds (N-HiTS and PatchTST).


The N-HiTS models trained on V2 in the test folds (D59: seed 0, buildings, Electricity and Cooling, h = 1 and
day-ahead, folds A and B) are rebuilt from their saved final weights (**no fit**) and predict the test hours from
other inputs: V2 itself (the gate: it must reproduce the saved D59 prediction), the valid raw values without injection
(`ref`), and the whole output series of the five NB3 cleaners for test seeds 0–9. Every input is checked against the
hash of the input the CPU models were fed. **Nothing is scored here** (D64: the measures come in the one D60 pass).

**How to run:** Runtime → Change runtime type → **T4 GPU**. Runtime → Run all; allow Drive access. Keep the tab open.
About 2 GPU-hours for both parts. A session starts no new input after `STOP_AFTER_H` hours; open the notebook again and Run all to
resume. Press Ctrl+S before Run all.

**Outputs** (`MyDrive/heew-nb3-forecast-nhits/out/`): `pred/<k>_<fold>_<input>.npz` (float32 predictions in kW at the
unit's eligible test-year cells) and `.json` (input hash, gate, times); `summary.json` per session.
""")

code(r"""
import hashlib, io, json, os, platform, subprocess, sys, time
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
SMOKE = os.environ.get("HEEW_NB3_NHITS_SMOKE") == "1"           # local CPU check of the code path only
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/heew-nb3-forecast-nhits")
    # as NB4_deep_test: neuralforecast 3.0.2 without its torch pin; ray 2.45.0 (first build for Python 3.13)
    for cmd in (["neuralforecast==3.0.2", "--no-deps"],
                ["coreforecast", "utilsforecast", "pytorch-lightning", "ray[tune]==2.45.0", "optuna"]):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *cmd], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"pip install {' '.join(cmd)} failed (Python {platform.python_version()}):\n"
                             f"{r.stderr[-3000:]}")
else:
    ROOT = Path(os.environ.get("HEEW_NB3_NHITS_ROOT", "data/interim/nb3_forecast_nhits"))
OUT = ROOT / ("out_smoke" if SMOKE else "out")
PRED = OUT / "pred"
PRED.mkdir(parents=True, exist_ok=True)
print("root", ROOT, "| out", OUT.name, "| colab", IN_COLAB, "| smoke", SMOKE)
""")

code(r"""
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

MANIFEST = json.loads((ROOT / "manifest.json").read_text())
bad = {f: (sha(ROOT / f)[:12], h[:12]) for f, h in MANIFEST.items() if sha(ROOT / f) != h}
assert not bad, f"files differ from the manifest (re-sync with tools/nb3_forecast_nhits_bundle.py --sync): {bad}"
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
import neuralforecast, pytorch_lightning, ray
import deep
assert neuralforecast.__version__ == deep.NF_VERSION, neuralforecast.__version__
DEEP_SHA = MANIFEST["deep.py"]
assert DEEP_SHA.startswith("__DEEP_SHA12__"), f"deep.py differs from the D59 one ({DEEP_SHA[:12]})"
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
ACCEL = "gpu" if GPU else "cpu"
VERSIONS = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, neuralforecast=neuralforecast.__version__,
                pytorch_lightning=pytorch_lightning.__version__, ray=ray.__version__)
print("deep.py", DEEP_SHA[:12], "| backend", ACCEL, GPU, "|", VERSIONS)
if IN_COLAB and not (GPU and "T4" in GPU):
    raise SystemExit(f"GPU is {GPU}: the D59 test folds ran on a Tesla T4. Runtime -> Change runtime type -> T4 GPU.")
""".replace("__DEEP_SHA12__", DEEP_SHA12))

md(r"""
## Settings
""")

code(r"""
AUTO_SHUTDOWN = True
STOP_AFTER_H = 4.0
GATE_TOL = 1e-4     # V2 gate: |new - saved D59 prediction| <= GATE_TOL x own scale (exact recorded); float32
#                   rounding: a CPU check of the loaded weights differed from the T4 prediction by up to 8.2e-6
EXP = json.loads((ROOT / "expected.json").read_text())
EXPECTED = EXP["inputs"]
VARS, FOLDS, HZ = ["E", "C"], ["A", "B"], ["h1", "da"]
INPUTS = ["V2", "ref"] + [f"s{s}_{c}" for s in EXP["seeds"] for c in EXP["cleaners"]]
MAX_STEPS = VAL_CHECK = 3000                                          # as the D59 models (no fit here)
SELECTED = __SELECTED__                                               # development fold (D49/D50), as D59
sel59 = json.loads((ROOT / "selected.json").read_text())
assert all(sel59[k] == v for k, v in SELECTED.items()), "selected.json differs from the embedded selection"
CONFIGS = deep.dev_configs("NHITS")
N_SERIES_SMOKE = None
if SMOKE:
    VARS, FOLDS, INPUTS, N_SERIES_SMOKE = ["E"], ["A"], ["V2", "ref", "s0_C-lin", "s0_C-HEEW"], 6
assert len(EXPECTED) == 2 * 2 * len(["V2", "ref"] + [f"s{s}_{c}" for s in EXP["seeds"] for c in EXP["cleaners"]])
PLAN = [(k, fold, inp) for k in VARS for fold in FOLDS for inp in INPUTS]
print(f"{len(PLAN)} inputs x 2 horizons; gate tolerance {GATE_TOL} x own scale; stop after {STOP_AFTER_H} h")
""".replace("__SELECTED__", json.dumps(SELECTED)))

md(r"""
## Inputs and models
""")

code(r"""
COMMON = np.load(ROOT / "test_common.npz")
META = json.loads((ROOT / "test_meta.json").read_text())
_REF, _DIFF = {}, {}

def arr_hash(a):                    # tools/nb3_forecast_run.py::arr_hash
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes()).hexdigest()[:16]

def fold_info(fold):                # as NB4_deep_test
    M = META["folds"][fold]
    ds = pd.date_range(M["first_hour"], M["last_hour"], freq="h")
    assert len(ds) == M["hours"] and M["test_hours"] % 24 == 0
    train = np.asarray(ds.year <= M["train_years"][1])
    return dict(M=M, ds=ds, train=train, cal=deep.calendar_features(ds, COMMON["holiday"][:M["hours"]]))

def unit(k, fold):
    FI = fold_info(fold)
    M = FI["M"]
    z = np.load(ROOT / f"test_{fold}_{k}_building_V2.npz")
    C = np.load(ROOT / f"cells_{k}_{fold}.npz")
    names = [str(n) for n in z["names"]]
    assert names == [str(n) for n in C["names"]] and int(C["NCUT"]) == M["hours"]
    assert int(C["T0"]) == M["fit_hours"] and int(C["NE"]) == M["test_hours"]
    U = dict(k=k, fold=fold, FI=FI, names=names, x=z["x"], ok=z["ok"], own=z["own"], rows=C["rows"].astype(int),
             sel=C["sel"], models={}, frames={})
    w = COMMON["weather_V2"][:M["hours"]]
    for hz in HZ:
        key = f"nhits_{k}_building_{hz}_V2_s0_{fold}"
        rec = json.loads((ROOT / "units" / f"{key}.json").read_text())
        s = np.load(ROOT / "units" / f"{key}.npz")
        assert [str(n) for n in s["names"]] == names and np.array_equal(s["own"], U["own"]), key
        assert rec["settings"]["seed"] == 0 and rec["settings"]["max_steps"] == MAX_STEPS and rec["steps"] == MAX_STEPS
        ci = SELECTED[f"nhits_{k}_{hz}_V2"]
        assert rec["settings"]["config"] == ci and rec["settings"]["cfg"] == CONFIGS[ci], key
        futr = pd.concat([FI["cal"], deep.weather_apply(w, s["w_mu"], s["w_sd"], META["weather_columns"])], axis=1)
        wb = (ROOT / "units" / f"{key}.pt").read_bytes()
        assert hashlib.sha256(wb).hexdigest() == rec["pipeline"]["weights_sha256"], f"{key}: weights differ"
        m = deep.make_model("NHITS", hz, CONFIGS[ci], 0, list(futr.columns), ["filled"], MAX_STEPS, VAL_CHECK, -1,
                            ACCEL, keep_best=False)
        m.load_state_dict(torch.load(io.BytesIO(wb), map_location="cpu"))
        wkey = hashlib.sha256(np.ascontiguousarray(s["w_mu"]).tobytes() + np.ascontiguousarray(s["w_sd"]).tobytes()).hexdigest()
        U["models"][hz] = dict(key=key, model=m, saved=s["pred"], weights_sha=rec["pipeline"]["weights_sha256"],
                               wkey=wkey, futr=futr)
    return U

def input_series(U, inp):
    # the input series (n, hours), float64, NaN = no value; its hash must equal the CPU models' input
    k, M = U["k"], U["FI"]["M"]
    if inp == "V2":
        x = U["x"]
    else:
        if k not in _REF:
            _REF.clear(); _DIFF.clear()
            _REF[k] = np.load(ROOT / f"ref_{k}.npz")["x"]
        Y = _REF[k]
        if inp != "ref":
            seed, c = inp.split("_", 1)
            if (k, seed) not in _DIFF:
                _DIFF.clear()
                _DIFF[(k, seed)] = np.load(ROOT / f"diffs_{k}_{seed}.npz")
            D = _DIFF[(k, seed)]
            Y = Y.copy()
            Y[D[f"r_{c}"].astype(int), D[f"t_{c}"]] = D[f"v_{c}"]
        x = Y[U["rows"]][:, :M["hours"]]
    h = arr_hash(x)
    if h != EXPECTED[f"{k}_{U['fold']}_{inp}"]:
        raise SystemExit(f"STOP: input {k} {U['fold']} {inp}: hash {h} differs from the CPU models' input")
    return x, h

def frame_for(U, hz, x, avail):
    # the long frame of the D59 notebook (deep.long_frame) with this input's y, available_mask and 'filled'
    n = N_SERIES_SMOKE or len(U["names"])
    own = U["own"][:n]
    y_in, filled = deep.snaive_fill(x[:n] / own[:, None])
    wk = U["models"][hz]["wkey"]
    if wk not in U["frames"]:
        U["frames"][wk] = deep.long_frame(U["names"][:n], U["FI"]["ds"], y_in, avail[:n], U["models"][hz]["futr"], filled)
    else:
        df = U["frames"][wk]
        df["y"] = y_in.ravel().astype(np.float32)
        df["available_mask"] = avail[:n].ravel().astype(np.float32)
        df["filled"] = filled.ravel().astype(np.float32)
    return U["frames"][wk]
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
U, UKEY = None, None
try:
    for k, fold, inp in PLAN:
        name = f"{k}_{fold}_{inp}"
        settings = dict(decision="D61 item 4, D64", model="nhits", seed=0, version_trained="V2", variable=k, fold=fold,
                        input=inp, horizons=HZ, gate_tol=GATE_TOL, smoke=SMOKE, n_series_smoke=N_SERIES_SMOKE,
                        mask_rule="D59 ok AND the input has a value (D64 item 5 m)")
        js, npz = PRED / f"{name}.json", PRED / f"{name}.npz"
        if js.exists() and npz.exists():
            try:
                old = json.loads(js.read_text())
            except ValueError:
                old = {}
            if old.get("settings") == settings and old.get("input_hash") == EXPECTED[name] and old.get("deep_sha") == DEEP_SHA:
                STATS["skipped"] += 1
                continue
        if time.perf_counter() - T0 > STOP_AFTER_H * 3600:
            raise StopSession
        if UKEY != (k, fold):
            U, UKEY = None, None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t0 = time.perf_counter()
            U, UKEY = unit(k, fold), (k, fold)
            print(f"unit {k} {fold}: {len(U['names'])} series, {int(U['sel'].sum())} eligible test-year cells; "
                  f"models loaded ({time.perf_counter() - t0:.0f} s)", flush=True)
        n = N_SERIES_SMOKE or len(U["names"])
        sel = U["sel"][:n]
        t0 = time.perf_counter()
        x, h = input_series(U, inp)
        avail = U["ok"] & np.isfinite(x)                               # D64 item 5 m
        assert inp != "V2" or np.array_equal(avail, U["ok"]), "V2: a target without a value"
        input_s = time.perf_counter() - t0
        arrays, times, gate = {}, {}, {}
        for hz in HZ:
            t0 = time.perf_counter()
            df = frame_for(U, hz, x, avail)
            frame_s = time.perf_counter() - t0
            mm = U["models"][hz]
            p, predict_s = deep.predict_frame(mm["model"], df, U["names"][:n], U["FI"]["M"]["test_hours"])
            P = (p * U["own"][:n, None]).astype(np.float32)
            times[hz] = dict(frame_s=frame_s, predict_s=predict_s)
            if inp == "V2":
                ref = mm["saved"][:n]
                d = np.abs(P.astype(np.float64) - ref) / U["own"][:n, None]
                same_nan = bool(np.array_equal(np.isnan(P), np.isnan(ref)))
                rel = np.abs(P.astype(np.float64) - ref) / np.maximum(np.abs(ref), U["own"][:n, None])
                gate[hz] = dict(exact=bool(same_nan and np.array_equal(np.nan_to_num(P), np.nan_to_num(ref))),
                                max_abs_over_own=float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                                max_rel=float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0, same_nan=same_nan)
                gate[hz]["passed"] = bool(same_nan and gate[hz]["max_abs_over_own"] <= GATE_TOL)
                print(f"GATE {k} {fold} {hz}: {gate[hz]}", flush=True)
                if not gate[hz]["passed"] and not SMOKE:
                    raise SystemExit(f"STOP: the loaded weights do not reproduce the D59 prediction ({k} {fold} {hz})")
            arrays[f"{hz}__nhits_s0"] = P[sel]
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        write_atomic(npz, buf.getvalue())
        out = dict(name=name, settings=settings, input_hash=h, n_cells=int(sel.sum()), input_s=input_s, times=times,
                   gate=gate or None, weights_sha256={hz: U["models"][hz]["weights_sha"] for hz in HZ},
                   d59_units={hz: U["models"][hz]["key"] for hz in HZ}, deep_sha=DEEP_SHA, backend=ACCEL, gpu=GPU,
                   versions=VERSIONS, bytes=len(buf.getvalue()), scored=False, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_atomic(js, json.dumps(out, indent=1, default=float).encode())
        STATS["ran"] += 1
        print(f"{name}: predict {sum(t['predict_s'] for t in times.values()):.0f} s, frames "
              f"{sum(t['frame_s'] for t in times.values()):.0f} s; session {(time.perf_counter() - T0) / 3600:.2f} h", flush=True)
except StopSession:
    STOPPED = True
    print(f"STOP_AFTER_H = {STOP_AFTER_H} reached: no new input started. Run the notebook again in a new session.")
U = None
print(f"session: {STATS['ran']} inputs run, {STATS['skipped']} skipped, {(time.perf_counter() - T0) / 3600:.2f} h")
""")

md(r"""
## Part 2 (D65): swapped-input predictions of the test folds, from the saved seed-0 weights

For every seed-0 model of the D59 test folds (N-HiTS h = 1 and day-ahead, PatchTST day-ahead; Electricity and Cooling;
buildings and aggregates; trained on A in V0, V1, V2), the prediction of the test hours from the inputs of each version
B: S(A, B) of D53/D56. Model A keeps its pipeline (D53 b: A's own scale divides B's values and multiplies the
prediction back, A's weather z-score on B's weather); B gives the values, the weather and the mask (B's own targets,
the rule the model was trained with). Series: those in both A and B. Gate: S(A, A) reproduces the saved D59 prediction
within GATE_TOL x own scale (exact equality and the largest relative difference recorded). A model whose gate fails
is recorded and the session goes on; the pull keeps its swapped predictions out of the analysis (the author decides).
""")

code(r"""
SCOPE65 = [("NHITS", "h1"), ("NHITS", "da"), ("PatchTST", "da")]           # D49 item 1, as D59
FOLDS65, VARS65, LEVELS65, VERSIONS65 = ["A", "B"], ["E", "C"], ["building", "aggregate"], ["V0", "V1", "V2"]
SELECTED_ALL = __SELECTED_ALL__                                           # D49/D50 selections, as D59
assert SELECTED_ALL == json.loads((ROOT / "selected.json").read_text()), "selected.json differs from the embedded one"
CONFIGS65 = {m: deep.dev_configs(m) for m in ("NHITS", "PatchTST")}
if SMOKE:
    FOLDS65, VARS65, LEVELS65, VERSIONS65 = ["A"], ["E"], ["building"], ["V0", "V2"]
PLAN65 = [(fold, k, level, model, hz, A) for fold in FOLDS65 for k in VARS65 for level in LEVELS65
          for model, hz in SCOPE65 for A in VERSIONS65]
SWAP = OUT / "swap"
SWAP.mkdir(parents=True, exist_ok=True)
RULE65 = "model A's pipeline (own scale, weather z-score; D53 b); B's values, weather and mask (B's ok)"
print(f"D65: {len(PLAN65)} seed-0 models x (1 gate + {len(VERSIONS65) - 1} swapped inputs)")

def load_group(fold, k, level, V):
    z = np.load(ROOT / f"test_{fold}_{k}_{level}_{V}.npz")
    return dict(names=[str(n) for n in z["names"]], x=z["x"], ok=z["ok"], own=z["own"])

T65 = time.perf_counter()
STATS65 = dict(ran=0, skipped=0)
GK, GG = None, None
try:
    if STOPPED:
        raise StopSession
    for fold, k, level, model, hz, A in PLAN65:
        key = f"{model.lower()}_{k}_{level}_{hz}_{A}_s0_{fold}"
        Bs = [b for b in VERSIONS65 if b != A]
        stem = {b: f"{model.lower()}_{k}_{level}_{hz}_{A}_in{b}_s0_{fold}" for b in Bs}
        gate_js = SWAP / f"{key}_gate.json"
        settings = dict(decision="D65", model=model.lower(), variable=k, level=level, horizon=hz, fold=fold, trained=A,
                        inputs=Bs, seed=0, gate_tol=GATE_TOL, rule=RULE65, smoke=SMOKE, n_series_smoke=N_SERIES_SMOKE)
        if gate_js.exists() and all((SWAP / f"{stem[b]}.npz").exists() and (SWAP / f"{stem[b]}.json").exists() for b in Bs):
            try:
                old = json.loads(gate_js.read_text())
            except ValueError:
                old = {}
            if old.get("settings") == settings and old.get("deep_sha") == DEEP_SHA:
                STATS65["skipped"] += 1
                continue
        if time.perf_counter() - T0 > STOP_AFTER_H * 3600:
            raise StopSession
        M = META["folds"][fold]
        FI = fold_info(fold)
        if GK != (fold, k, level):
            GG, GK = {V: load_group(fold, k, level, V) for V in ["V0", "V1", "V2"]}, (fold, k, level)
        GA = GG[A]
        rec = json.loads((ROOT / "units" / f"{key}.json").read_text())
        sv = np.load(ROOT / "units" / f"{key}.npz")
        ci = SELECTED_ALL[f"{model.lower()}_{k}_{hz}_{A}"]
        assert rec["settings"]["config"] == ci and rec["settings"]["cfg"] == CONFIGS65[model][ci], key
        assert rec["settings"]["seed"] == 0 and rec["steps"] == MAX_STEPS, key
        assert [str(n) for n in sv["names"]] == GA["names"] and np.array_equal(sv["own"], GA["own"]), key
        exog = model == "NHITS"
        wcols = list(deep.weather_apply(COMMON["weather_V0"][:48], sv["w_mu"], sv["w_sd"], META["weather_columns"]).columns)
        futr_cols = (list(FI["cal"].columns) + wcols) if exog else []
        wb = (ROOT / "units" / f"{key}.pt").read_bytes()
        assert hashlib.sha256(wb).hexdigest() == rec["pipeline"]["weights_sha256"], f"{key}: weights differ"
        m = deep.make_model(model, hz, CONFIGS65[model][ci], 0, futr_cols, ["filled"] if exog else [], MAX_STEPS,
                            VAL_CHECK, -1, ACCEL, keep_best=False)
        m.load_state_dict(torch.load(io.BytesIO(wb), map_location="cpu"))
        gate, times = None, {}
        for B in [A] + Bs:
            GB = GG[B]
            names = sorted(set(GA["names"]) & set(GB["names"]))
            if N_SERIES_SMOKE:
                names = names[:N_SERIES_SMOKE]
            ia = [GA["names"].index(n) for n in names]
            ib = [GB["names"].index(n) for n in names]
            own, x, okB = GA["own"][ia], GB["x"][ib], GB["ok"][ib]
            t0 = time.perf_counter()
            y_in, filled = deep.snaive_fill(x / own[:, None])
            futr = pd.concat([FI["cal"], deep.weather_apply(COMMON[f"weather_{B}"][:M["hours"]], sv["w_mu"], sv["w_sd"],
                                                            META["weather_columns"])], axis=1) if exog else None
            df = deep.long_frame(names, FI["ds"], y_in, okB & np.isfinite(x), futr, filled if exog else None)
            frame_s = time.perf_counter() - t0
            p, predict_s = deep.predict_frame(m, df, names, M["test_hours"])
            del df
            P = (p * own[:, None]).astype(np.float32)
            times[B] = dict(frame_s=frame_s, predict_s=predict_s, series=len(names))
            if B == A:
                ref = sv["pred"][ia]
                d = np.abs(P.astype(np.float64) - ref) / own[:, None]
                same_nan = bool(np.array_equal(np.isnan(P), np.isnan(ref)))
                rel = np.abs(P.astype(np.float64) - ref) / np.maximum(np.abs(ref), own[:, None])
                gate = dict(exact=bool(same_nan and np.array_equal(np.nan_to_num(P), np.nan_to_num(ref))),
                            max_abs_over_own=float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                            max_rel=float(np.nanmax(rel)) if np.isfinite(rel).any() else 0.0, same_nan=same_nan)
                gate["passed"] = bool(same_nan and gate["max_abs_over_own"] <= GATE_TOL)
                if not gate["passed"]:            # recorded; its swapped files are written but the pull keeps them out
                    print(f"GATE FAILED {key}: {gate} (recorded; continuing)", flush=True)
            else:
                buf = io.BytesIO()
                np.savez_compressed(buf, pred=P, names=np.array(names))
                write_atomic(SWAP / f"{stem[B]}.npz", buf.getvalue())
                write_atomic(SWAP / f"{stem[B]}.json", json.dumps(dict(
                    name=stem[B], settings=settings, inputs=B, series=len(names), times=times[B], bytes=len(buf.getvalue()),
                    finite_share=float(np.isfinite(P).mean()), weights_sha256=rec["pipeline"]["weights_sha256"],
                    deep_sha=DEEP_SHA, gpu=GPU, versions=VERSIONS, scored=False,
                    finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, default=float).encode())
        write_atomic(gate_js, json.dumps(dict(key=key, settings=settings, gate=gate, times=times, deep_sha=DEEP_SHA,
                                              gpu=GPU, versions=VERSIONS, finished=time.strftime("%Y-%m-%d %H:%M:%S")),
                                         indent=1, default=float).encode())
        STATS65["ran"] += 1
        print(f"{key}: gate {gate}; predict {sum(t['predict_s'] for t in times.values()):.0f} s; "
              f"session {(time.perf_counter() - T0) / 3600:.2f} h", flush=True)
        del m
except StopSession:
    STOPPED = True
    print(f"STOP_AFTER_H = {STOP_AFTER_H} reached (or part 1 stopped): part 2 not finished. Run the notebook again.")
GG = None
print(f"D65: {STATS65['ran']} models run, {STATS65['skipped']} skipped, {(time.perf_counter() - T65) / 3600:.2f} h")
""".replace("__SELECTED_ALL__", json.dumps(SELECTED_ALL)))

md(r"""
## Summary
""")

code(r"""
recs = [json.loads(p.read_text()) for p in sorted(PRED.glob("*.json"))]
gpu_h = sum(r["input_s"] + sum(t["frame_s"] + t["predict_s"] for t in r["times"].values()) for r in recs) / 3600
print(f"{len(recs)} of {len(PLAN)} inputs finished; {gpu_h:.2f} GPU-hours; "
      f"{sum(r['bytes'] for r in recs) / 1e6:.0f} MB")
g65 = [json.loads(p.read_text()) for p in sorted(SWAP.glob("*_gate.json"))]
s65 = [json.loads(p.read_text()) for p in sorted(SWAP.glob("*.json")) if not p.name.endswith("_gate.json")]
gpu65 = sum(t["frame_s"] + t["predict_s"] for g in g65 for t in g["times"].values()) / 3600
print(f"D65: {len(g65)} of {len(PLAN65)} models, {len(s65)} swapped predictions; gates passed "
      f"{sum(bool(g['gate'] and g['gate']['passed']) for g in g65)}, exact {sum(bool(g['gate'] and g['gate']['exact']) for g in g65)}; "
      f"{gpu65:.2f} GPU-hours")
summary = dict(notebook="NB3_forecast_nhits", decisions=["D61", "D64", "D65"], backend=ACCEL, gpu=GPU, versions=VERSIONS,
               d65=dict(models_finished=len(g65), models_expected=len(PLAN65), swapped_files=len(s65), gpu_h=gpu65,
                        gates={g["key"]: g["gate"] for g in g65}),
               smoke=SMOKE, inputs_finished=len(recs), inputs_expected=len(PLAN), gpu_h=gpu_h,
               stopped_for_time=STOPPED, session_ran=STATS["ran"], session_h=(time.perf_counter() - T0) / 3600,
               deep_sha=DEEP_SHA, gate={r["name"]: r["gate"] for r in recs if r["gate"]}, scored=False,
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
out = REPO / "notebooks" / "NB3_forecast_nhits.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(REPO), "| deep.py", DEEP_SHA12, "| selected", SELECTED)
