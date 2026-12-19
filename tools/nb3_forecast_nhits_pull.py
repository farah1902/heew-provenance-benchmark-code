"""D61 / D64: pull the N-HiTS predictions of notebooks/NB3_forecast_nhits.ipynb (Colab) and check them. NO SCORE.

Source: <Drive>/heew-nb3-forecast-nhits/out/ (Drive for desktop), or --zip <part 1> [<part 2> ...] of that out/ folder
(only out/summary.json and out/pred/<k>_<fold>_<input>.json|npz accepted; extracted to their own folder), or --smoke
(the local CPU check, out_smoke/; nothing is copied). Checks per file:
  - a planned input (V2, ref, s<seed>_<cleaner> for E/C x A/B), the notebook's settings (seed 0, not a smoke run);
  - input hash = the bundle's expected hash = the D61 CPU file's input hash in results/nb3_forecast/
    predictions_manifest.json (pending while that file is not written yet);
  - deep.py = the bundle's, the D59 weights' SHA-256, a Tesla T4;
  - arrays h1__nhits_s0 and da__nhits_s0: float32, one value per eligible test-year cell of the unit (cells file),
    finite share recorded;
  - the V2 gate passed for every (variable, fold, horizon).
Copies the arrays to data/interim/nb3_forecast/pred_nhits/ (git-ignored) and writes results/nb3_forecast/
nhits_manifest.json (records, GPU time, storage, completeness) and results/nb3_forecast/nhits_sessions/ (summaries).
D65 (part 2 of the same notebook): out/swap/<model>_<k>_<level>_<hz>_<A>_in<B>_s0_<fold>.npz|json and <key>_gate.json.
Checks the settings, deep.py, T4, the D59 weights' SHA-256, the series (those in both A and B, sorted), shapes (series x
the fold's test hours, float32). Swapped predictions of models whose gate passed go to data/interim/nb4_version_effect/
pred/ (the folder and names of tools/nb4_version_effect.py, read by tools/nb5_analysis.py); a failed gate's go to
pred_gate_failed/ and are listed (the author decides). Record: results/nb4_forecast/version_effect/deep_swap_manifest.json.
--notebook <ipynb>: the executed notebook, cleaned of Colab metadata, to notebooks/.
Run from the repo root: python -E -P -X utf8 tools/nb3_forecast_nhits_pull.py [--zip <zip> ...] [--notebook <ipynb>]
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import deep  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--drive", default=None)
ap.add_argument("--zip", default=None, nargs="+")
ap.add_argument("--notebook", default=None)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

BUNDLE = REPO / "data" / "interim" / "nb3_forecast_nhits"
RES = REPO / "results" / "nb3_forecast"
DEST = REPO / "data" / "interim" / "nb3_forecast" / "pred_nhits"
U59 = REPO / "results" / "nb4_forecast" / "deep_test" / "units"
HZ, GATE_TOL = ("h1", "da"), 1e-4


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
bad = [f for f, h in manifest.items() if sha(BUNDLE / f) != h]
assert not bad, f"local bundle files differ from the manifest: {bad}"
EXP = json.loads((BUNDLE / "expected.json").read_text(encoding="utf-8"))
EXPECTED = EXP["inputs"]
man61_p = RES / "predictions_manifest.json"
MAN61 = json.loads(man61_p.read_text(encoding="utf-8")).get("files", {}) if man61_p.exists() else {}
PLAN = list(EXPECTED)
if args.smoke:
    PLAN = [f"E_A_{i}" for i in ("V2", "ref", "s0_C-lin", "s0_C-HEEW")]

if args.smoke:
    src = BUNDLE / "out_smoke"
elif args.zip:
    root = REPO / "data" / "interim" / "nb3_forecast_nhits_out" / "from_zip"
    shutil.rmtree(root, ignore_errors=True)
    seen = {}
    for zp in args.zip:
        with zipfile.ZipFile(zp) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            badz = [n for n in names if n != "out/summary.json" and (
                not n.startswith(("out/pred/", "out/swap/")) or ".." in n or "\\" in n or n.count("/") != 2
                or not n.endswith((".json", ".npz")))]
            assert names and not badz, f"unexpected entries in {Path(zp).name}: {badz[:5]}"
            dup = [n for n in names if n in seen and n != "out/summary.json"]
            assert not dup, f"{Path(zp).name} repeats files of {seen[dup[0]]}: {dup[:5]}"
            seen.update({n: Path(zp).name for n in names})
            z.extractall(root)
    src = root / "out"
else:
    roots = [Path(args.drive)] if args.drive else [Path("<Google Drive folder>"), Path.home() / "My Drive"]
    found = [r / "heew-nb3-forecast-nhits" / "out" for r in roots if (r / "heew-nb3-forecast-nhits" / "out" / "pred").exists()]
    assert found, f"no heew-nb3-forecast-nhits/out/pred under {[str(r) for r in roots]}"
    src = found[0]

found_names = sorted(p.stem for p in (src / "pred").glob("*.json"))
extra = [n for n in found_names if n not in PLAN]
assert not extra, f"inputs not in the plan: {extra[:5]}"
cells = {}
records, cpu, gates = {}, dict(matched=0, pending=0), {}
for name in PLAN:
    js, npz = src / "pred" / f"{name}.json", src / "pred" / f"{name}.npz"
    if not js.exists():
        continue
    assert npz.exists(), f"{name}: .npz missing"
    u = json.loads(js.read_text(encoding="utf-8"))
    k, fold, inp = name.split("_", 2)
    s = u["settings"]
    assert (s["variable"], s["fold"], s["input"], s["seed"], s["model"]) == (k, fold, inp, 0, "nhits"), name
    assert s["smoke"] == args.smoke and s["gate_tol"] == GATE_TOL and s["horizons"] == list(HZ), f"{name}: settings"
    assert s["mask_rule"] == "D59 ok AND the input has a value (D64 item 5 m)", f"{name}: mask rule {s['mask_rule']}"
    assert u["input_hash"] == EXPECTED[name], f"{name}: input hash differs from the bundle's"
    rec61 = MAN61.get(f"{name}.npz", {}).get("input_hash")
    assert rec61 in (None, u["input_hash"]), f"{name}: input hash differs from the D61 CPU file ({rec61})"
    cpu["matched" if rec61 else "pending"] += 1
    assert u["deep_sha"] == manifest["deep.py"], f"{name}: deep.py differs"
    assert args.smoke or "T4" in str(u["gpu"]), f"{name}: GPU {u['gpu']}"
    for hz in HZ:
        rec59 = json.loads((U59 / f"nhits_{k}_building_{hz}_V2_s0_{fold}.json").read_text(encoding="utf-8"))
        assert u["weights_sha256"][hz] == rec59["pipeline"]["weights_sha256"], f"{name} {hz}: weights differ"
    if (k, fold) not in cells:
        cells[(k, fold)] = np.load(BUNDLE / f"cells_{k}_{fold}.npz")["sel"]
    n_sel = cells[(k, fold)][:s["n_series_smoke"]].sum() if args.smoke else cells[(k, fold)].sum()
    z = np.load(npz)                                              # allow_pickle False (default)
    assert sorted(z.files) == sorted(f"{hz}__nhits_s0" for hz in HZ), f"{name}: keys {z.files}"
    fin = {}
    for hz in HZ:
        a = z[f"{hz}__nhits_s0"]
        assert a.dtype == np.float32 and a.shape == (int(n_sel),) == (u["n_cells"],), f"{name} {hz}: {a.shape}"
        fin[hz] = float(np.isfinite(a).mean())
    if inp == "V2":
        for hz in HZ:
            g = u["gate"][hz]
            gates[f"{k}_{fold}_{hz}"] = g
            assert args.smoke or g["passed"], f"{name} {hz}: V2 gate failed {g}"
    records[name] = dict(input_hash=u["input_hash"], n_cells=u["n_cells"], finite_share=fin, bytes=u["bytes"],
                         sha256=sha(npz), input_s=u["input_s"], times=u["times"], gpu=u["gpu"],
                         finished=u["finished"], gate=u["gate"])
    if not args.smoke:
        DEST.mkdir(parents=True, exist_ok=True)
        for p in (js, npz):
            d = DEST / p.name
            if not (d.exists() and sha(d) == sha(p)):
                shutil.copyfile(p, d)

gpu_h = sum(r["input_s"] + sum(t["frame_s"] + t["predict_s"] for t in r["times"].values()) for r in records.values()) / 3600
out = dict(decision="D61 item 4 (N-HiTS seed 0), D64: predictions before D60, no score", scored=False,
           files_found=len(records), files_expected=len(PLAN), complete=len(records) == len(PLAN),
           gates=gates, gates_passed=bool(gates) and all(g["passed"] for g in gates.values()),
           gates_exact=bool(gates) and all(g["exact"] for g in gates.values()),
           d61_cpu_input_hash=cpu, gpu_h=gpu_h, storage_bytes=sum(r["bytes"] for r in records.values()),
           layout="data/interim/nb3_forecast/pred_nhits/<k>_<fold>_<input>.npz: h1__nhits_s0, da__nhits_s0, float32 kW "
                  "at the unit's eligible test-year cells (the order of data/interim/nb3_forecast/cells/<k>_<fold>.npz)",
           files=records, smoke=args.smoke)
target = (BUNDLE / "pull_smoke.json") if args.smoke else (RES / "nhits_manifest.json")
target.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
if not args.smoke and (src / "summary.json").exists():
    sdir = RES / "nhits_sessions"
    sdir.mkdir(exist_ok=True)
    sm = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    (sdir / f"summary_{sm['written'].replace(':', '').replace(' ', '_')}.json").write_text(
        json.dumps(sm, indent=1), encoding="utf-8")
# ------------------------------------------------------------------ D65: deep swapped-input predictions
SCOPE65 = (("nhits", "h1"), ("nhits", "da"), ("patchtst", "da"))
F65, K65, L65, V65 = ("A", "B"), ("E", "C"), ("building", "aggregate"), ("V0", "V1", "V2")
if args.smoke:
    F65, K65, L65, V65 = ("A",), ("E",), ("building",), ("V0", "V2")
META = json.loads((BUNDLE / "test_meta.json").read_text(encoding="utf-8"))
SW_OK = REPO / "data" / "interim" / "nb4_version_effect" / "pred"
SW_BAD = REPO / "data" / "interim" / "nb4_version_effect" / "pred_gate_failed"
plan65 = [(f, k, lv, m, hz, A_) for f in F65 for k in K65 for lv in L65 for m, hz in SCOPE65 for A_ in V65]
g65, sw65, failed65 = {}, {}, []
for f, k, lv, m, hz, A_ in plan65:
    key = f"{m}_{k}_{lv}_{hz}_{A_}_s0_{f}"
    gj = src / "swap" / f"{key}_gate.json"
    if not gj.exists():
        continue
    g = json.loads(gj.read_text(encoding="utf-8"))
    st = g["settings"]
    assert (st["decision"], st["model"], st["variable"], st["level"], st["horizon"], st["fold"], st["trained"],
            st["seed"]) == ("D65", m, k, lv, hz, f, A_, 0), key
    assert st["smoke"] == args.smoke and st["gate_tol"] == GATE_TOL and g["deep_sha"] == manifest["deep.py"], key
    assert args.smoke or "T4" in str(g["gpu"]), f"{key}: GPU {g['gpu']}"
    rec59 = json.loads((U59 / f"{key}.json").read_text(encoding="utf-8"))
    g65[key] = g["gate"]
    if not g["gate"]["passed"]:
        failed65.append(key)
    nA = [str(x) for x in np.load(BUNDLE / f"test_{f}_{k}_{lv}_{A_}.npz")["names"]]
    for B_ in st["inputs"]:
        stem = f"{m}_{k}_{lv}_{hz}_{A_}_in{B_}_s0_{f}"
        js, npz = src / "swap" / f"{stem}.json", src / "swap" / f"{stem}.npz"
        assert js.exists() and npz.exists(), f"{stem}: missing"
        r = json.loads(js.read_text(encoding="utf-8"))
        assert r["weights_sha256"] == rec59["pipeline"]["weights_sha256"] and r["deep_sha"] == manifest["deep.py"], stem
        nB = [str(x) for x in np.load(BUNDLE / f"test_{f}_{k}_{lv}_{B_}.npz")["names"]]
        exp_names = sorted(set(nA) & set(nB))[:st["n_series_smoke"]] if args.smoke else sorted(set(nA) & set(nB))
        z = np.load(npz)
        P = z["pred"]
        assert [str(x) for x in z["names"]] == exp_names, f"{stem}: series"
        assert P.dtype == np.float32 and P.shape == (len(exp_names), META["folds"][f]["test_hours"]), f"{stem}: {P.shape}"
        sw65[stem] = dict(series=len(exp_names), finite_share=float(np.isfinite(P).mean()), bytes=r["bytes"],
                          sha256=sha(npz), times=r["times"], gate_passed=g["gate"]["passed"])
        if not args.smoke:
            d = (SW_OK if g["gate"]["passed"] else SW_BAD) / npz.name
            d.parent.mkdir(parents=True, exist_ok=True)
            if not (d.exists() and sha(d) == sha(npz)):
                shutil.copyfile(npz, d)
gpu65 = sum(t["frame_s"] + t["predict_s"] for k_ in g65 for t in
            json.loads((src / "swap" / f"{k_}_gate.json").read_text(encoding="utf-8"))["times"].values()) / 3600
n_sw = len(plan65) * (len(V65) - 1)
out65 = dict(decision="D65: deep swapped-input predictions of the test folds (seed 0), no score", scored=False,
             models_found=len(g65), models_expected=len(plan65), swapped_found=len(sw65), swapped_expected=n_sw,
             gates_passed=sum(bool(v["passed"]) for v in g65.values()), gates_exact=sum(bool(v["exact"]) for v in g65.values()),
             gates_failed=failed65, gates=g65,
             complete=len(g65) == len(plan65) and len(sw65) == n_sw and not failed65, gpu_h=gpu65,
             storage_bytes=sum(v["bytes"] for v in sw65.values()), files=sw65, smoke=args.smoke)
t65 = (BUNDLE / "pull_smoke_d65.json") if args.smoke else (REPO / "results" / "nb4_forecast" / "version_effect" /
                                                         "deep_swap_manifest.json")
t65.write_text(json.dumps(out65, indent=1, default=float), encoding="utf-8")
print(f"D65 swapped: {len(g65)} of {len(plan65)} models, {len(sw65)} of {n_sw} files; gates passed "
      f"{out65['gates_passed']} (exact {out65['gates_exact']}), failed {failed65}; {gpu65:.2f} GPU-h -> {t65.relative_to(REPO)}")

if args.notebook:
    nb = Path(args.notebook)
    (REPO / "notebooks" / "NB3_forecast_nhits.ipynb").write_text(
        deep.clean_colab_notebook(nb.read_text(encoding="utf-8")), encoding="utf-8")
print(f"N-HiTS D61 predictions: {len(records)} of {len(PLAN)} files; gates passed {out['gates_passed']} "
      f"(exact {out['gates_exact']}); CPU input hashes matched {cpu['matched']}, pending {cpu['pending']}; "
      f"{gpu_h:.2f} GPU-h; {out['storage_bytes'] / 1e6:.0f} MB -> {target.relative_to(REPO)}")
