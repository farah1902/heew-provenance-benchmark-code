"""D60 fix (2026-12-16): the D61 scorer's input checks, run before its scoring step, without a score.

The D60 pass stopped at the D61 step (tools/nb3_forecast_score.py, 2.5 s, KeyError: 6 Cooling files missing from the
prediction manifest; no output written). After the manifest repair (tools/nb3_forecast_run.py --repair-manifest), this
repeats every check the scorer makes before its first measure, and the file structure its loop reads, so the resumed
step does not stop on the next bookkeeping fault. It reads manifests, the N-HiTS bundle (hashes), the cell files, the
fill files' keys and the prediction files' keys and lengths. It reads no truth and computes no measure.

    python -E -P -X utf8 tools/d61_precheck.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import cell_sample as cs  # noqa: E402
from cleaners import CLEANERS  # noqa: E402

WORK = REPO / "data" / "interim" / "nb3_forecast"
RES = REPO / "results" / "nb3_forecast"
BUNDLE = REPO / "data" / "interim" / "nb3_forecast_nhits"
FOLDS = ("A", "B")
NH_COVER = {("E", "A"): range(10), ("E", "B"): range(10), ("C", "A"): range(9)}   # as the scorer (D67)

out = {}
MAN = json.loads((RES / "predictions_manifest.json").read_text(encoding="utf-8"))
NH = json.loads((RES / "nhits_manifest.json").read_text(encoding="utf-8"))
out["manifest_complete"] = bool(MAN.get("complete")) and len(MAN["files"]) == MAN["n_pred_files"] == 208
out["nhits_gates"] = bool(NH.get("gates_passed")) and not NH.get("smoke")
miss = []
for (k, f), seeds in NH_COVER.items():
    need = [f"{k}_{f}_V2", f"{k}_{f}_ref"] + [f"{k}_{f}_s{s}_{c}" for s in seeds for c in CLEANERS]
    miss += [nm for nm in need if nm not in NH["files"]]
    for hz in ("h1", "da"):
        assert NH["gates"][f"{k}_{f}_{hz}"]["passed"], (k, f, hz)
out["nhits_files_missing"] = miss
bad = [nm for nm, r in NH["files"].items()
       if f"{nm}.npz" not in MAN["files"] or r["input_hash"] != MAN["files"][f"{nm}.npz"]["input_hash"]]
out["nhits_input_hash_mismatch"] = bad
out["gates_cpu"] = {k: all(v.values()) for k, v in MAN["gate"].items()}

BMAN = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
hashed = {}


def bfile(name):
    if name not in hashed:
        hashed[name] = hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == BMAN[name]
    return np.load(BUNDLE / name)


probs = []
models = list(MAN["models"])
for k in ("E", "C"):
    bfile(f"ref_{k}.npz")
    for fold in FOLDS:
        cz = np.load(WORK / "cells" / f"{k}_{fold}.npz")
        names, sel = [str(x) for x in cz["names"]], cz["sel"]
        n = int(sel.sum())
        bc = bfile(f"cells_{k}_{fold}.npz")
        if not ([str(x) for x in bc["names"]] == names and int(bc["T0"]) == int(cz["T0"])
                and int(bc["NE"]) == int(cz["NE"]) and np.array_equal(bc["sel"], sel)):
            probs.append(f"{k} {fold}: bundle cells differ")
        if cs.rows_for(fold, k, "building", names).shape != sel.shape:
            probs.append(f"{k} {fold}: sample shape")
        g2 = bfile(f"test_{fold}_{k}_building_V2.npz")
        if [str(x) for x in g2["names"]] != names:
            probs.append(f"{k} {fold}: V2 group names")
        cov = NH_COVER.get((k, fold), ())
        inputs = [("V2", True), ("ref", True)] + [(f"s{s}_{c}", s in cov) for s in MAN["seeds"] for c in CLEANERS]
        for inp, nh in inputs:
            nh = nh and (k, fold) in NH_COVER
            z = np.load(WORK / "pred" / f"{k}_{fold}_{inp}.npz")
            for hz in ("h1", "da"):
                for m in models:
                    key = f"{hz}__{m}"
                    if key not in z.files or z[key].shape != (n,):
                        probs.append(f"{k}_{fold}_{inp} {key}")
            if nh:
                zn = np.load(WORK / "pred_nhits" / f"{k}_{fold}_{inp}.npz")
                for hz in ("h1", "da"):
                    if f"{hz}__nhits_s0" not in zn.files or zn[f"{hz}__nhits_s0"].shape != (n,):
                        probs.append(f"{k}_{fold}_{inp} nhits {hz}")
    for s in MAN["seeds"]:
        bfile(f"diffs_{k}_s{s}.npz")
        fz = np.load(WORK / "fills" / f"{k}_s{s}.npz")
        want = {"bn_row", "t", "heew_method"} | {f"value_{c}" for c in CLEANERS}
        if not want <= set(fz.files):
            probs.append(f"fills {k} s{s}: {sorted(want - set(fz.files))}")
out["bundle_files_hashed"] = len(hashed)
out["bundle_hash_mismatch"] = [n for n, ok in hashed.items() if not ok]
out["structure_problems"] = probs
out["ok"] = (out["manifest_complete"] and out["nhits_gates"] and not miss and not bad and all(out["gates_cpu"].values())
             and len(out["gates_cpu"]) == 8 and not out["bundle_hash_mismatch"] and not probs)
print(json.dumps(out, indent=1))
sys.exit(0 if out["ok"] else 1)
