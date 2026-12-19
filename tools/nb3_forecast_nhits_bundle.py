"""D61 / D64: the input bundle of the Colab N-HiTS step of the D61 predictions (seed 0; prediction only, no score), and
its sync to Drive.

D61 item 4 runs N-HiTS from the weights saved by the D59 test-fold notebook (seed 0, V2-trained, buildings,
Electricity and Cooling, h = 1 and day-ahead, folds A and B: 8 units), fed the same inputs as the CPU models of
tools/nb3_forecast_run.py --predict: V2 (the gate: it must reproduce the saved D59 prediction), "ref" (the valid raw
values without injection) and the whole output series of the five NB3 cleaners for test seeds 0-9 (D61 item 3).

The cleaner outputs are rebuilt here with the frozen code (src/cleaners.py through tools/nb3_forecast_run.py:
mask_for, cleaner_series) and stored compactly: per variable, the reference as a dense float64 array over the
building rows of the two folds' units (2014-2022), and per (seed, cleaner) only the cells whose bits differ from it
(row, hour, float64 value). Every input's hash (tools/nb3_forecast_run.py::arr_hash of the unit's input, as recorded in
results/nb3_forecast/predictions_manifest.json) is computed from the rebuilt series, checked against the series
rebuilt from the compact form, and against the D61 CPU manifest where that file exists already (the rest is checked by
tools/nb3_forecast_nhits_pull.py when the CPU run has finished).

Files (data/interim/nb3_forecast_nhits/, git-ignored; the Colab folder MyDrive/heew-nb3-forecast-nhits/):
  ref_<k>.npz             bn_pos (rows of heew_io.BN), x (float64, rows x 2014-2022 hours): the reference input
  diffs_<k>_s<seed>.npz   r_<cleaner> (int16, index into ref's rows), t_<cleaner> (int32), v_<cleaner> (float64)
  cells_<k>_<fold>.npz    names, rows (index into ref's rows, the unit's series order), NCUT, T0, NE, sel (bool, the
                          unit's eligible test-year cells; the D61 CPU cells file)
  expected.json           input hash per <k>_<fold>_<input>; D61 CPU manifest matched / pending
  test_<fold>_<k>_building_V2.npz, test_common.npz, test_meta.json, selected.json, deep.py
                          copies of the D59 bundle (SHA-256 checked against its manifest)
  units/nhits_<k>_building_<hz>_V2_s0_<fold>.{pt,npz,json}   the D59 weights, prediction and record (pulled; the
                          weights' SHA-256 checked against the record)
  manifest.json           SHA-256 of every file above; the notebook checks them before it runs
  NB3_forecast_nhits.ipynb  the notebook (tools/make_nb3_forecast_nhits.py)
D65 (the author's decision of 2026-12-14; the same Colab session): the deep-model swapped-input predictions of the test
folds (S(A, B), D53/D56) from the saved D59 seed-0 weights. Added: the D59 group files of every fold x variable x level
x version (V0-V2; test_<fold>_<k>_<level>_<V>.npz) and units/<key>.{pt,npz,json} of the 72 seed-0 units (N-HiTS h = 1
and day-ahead, PatchTST day-ahead; SHA-256 checked against the D59 manifest and each unit's record).
Resumable per (variable, seed): a diffs file with its sidecar .json is not rebuilt (the hashes are kept in the sidecar).
--low-priority: the process (and the C-BDG2 process pool it starts) runs at Windows below-normal priority, beside
the D61 and NB6 runs. --sync <Drive root> copies the files whose SHA-256 differs; a notebook already on Drive that
differs is kept (delete it there first).
--reuse-d61: keep the D61 files already built (checked against the manifest) and add the D65 files only.
Run from the repo root: python -E -P -X utf8 -W ignore tools/nb3_forecast_nhits_bundle.py [--low-priority] [--reuse-d61] [--sync "<Google Drive folder>"]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
import nb3_forecast_run as R  # noqa: E402  (importable: masks, cleaners, the D61 unit)
from heew_io import BN_ROWS, load_energy  # noqa: E402
import cleaners as cl  # noqa: E402

OUT = REPO / "data" / "interim" / "nb3_forecast_nhits"
B59 = REPO / "data" / "interim" / "nb4_deep_test"
W59 = REPO / "data" / "interim" / "nb4_deep_test_out"
U59 = REPO / "results" / "nb4_forecast" / "deep_test" / "units"
NB = REPO / "notebooks" / "NB3_forecast_nhits.ipynb"
DRIVE_DIR = "heew-nb3-forecast-nhits"
KEYS = [f"nhits_{k}_building_{hz}_V2_s0_{f}" for k in R.VARS for f in R.FOLD_SPEC for hz in R.HZ]
SCOPE65 = (("nhits", "h1"), ("nhits", "da"), ("patchtst", "da"))                       # D49 item 1, as D59
LEVELS65, VERSIONS65 = ("building", "aggregate"), ("V0", "V1", "V2")
GROUPS65 = [f"test_{f}_{k}_{lv}_{V}.npz" for f in R.FOLD_SPEC for k in R.VARS for lv in LEVELS65 for V in VERSIONS65]
KEYS65 = [f"{m}_{k}_{lv}_{hz}_{V}_s0_{f}" for f in R.FOLD_SPEC for k in R.VARS for lv in LEVELS65 for m, hz in SCOPE65
          for V in VERSIONS65]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def low_priority():
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE                    # 64-bit pseudo-handle, not a C int
    k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    k32.SetPriorityClass.restype = wintypes.BOOL
    assert k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000), f"SetPriorityClass: {ctypes.get_last_error()}"


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "units").mkdir(exist_ok=True)
    summ = json.loads((R.NB3 / "test_summary.json").read_text(encoding="utf-8"))
    import pandas as pd
    EV = pd.read_csv(R.NB3 / "test_events.csv.gz")
    man_path = R.OUT / "predictions_manifest.json"
    man61 = json.loads(man_path.read_text(encoding="utf-8")).get("files", {}) if man_path.exists() else {}
    m59 = json.loads((B59 / "manifest.json").read_text(encoding="utf-8"))
    expected, files = {}, []

    def check61(key: str, h: str):                     # fail early: the D61 CPU file's input hash, where it exists
        rec = man61.get(f"{key}.npz", {}).get("input_hash")
        assert rec is None or rec == h, f"{key}: input hash {h} differs from the D61 CPU manifest ({rec})"
    for k in R.VARS:
        t0 = time.perf_counter()
        RAW_B = load_energy("raw")[k][BN_ROWS]
        el_all, groups = R.nb3_eligible(k)
        U = {f: R.Unit(k, f, el_all) for f in R.FOLD_SPEC}
        rpos = np.union1d(U["A"].bnpos, U["B"].bnpos)
        NC = max(u.NCUT for u in U.values())
        fidx = {}
        for f, u in U.items():                         # the D59 group file = the D61 unit (names, values, targets, scale)
            g = f"test_{f}_{k}_building_V2.npz"
            assert sha(B59 / g) == m59[g], f"{g} differs from the D59 manifest"
            z = np.load(B59 / g)
            assert [str(s) for s in z["names"]] == u.names, f"{g}: series differ from the D61 unit"
            assert np.array_equal(z["x"], u.x_v2, equal_nan=True) and np.array_equal(z["ok"], u.ok), g
            assert np.array_equal(z["own"], u.own), g
            fidx[f] = np.searchsorted(rpos, u.bnpos)
            assert np.array_equal(rpos[fidx[f]], u.bnpos)
            c61 = R.CELLS / f"{k}_{f}.npz"
            if c61.exists():
                assert np.array_equal(np.load(c61)["sel"], u.sel), f"{c61.name} differs from the unit's cells"
            np.savez_compressed(OUT / f"cells_{k}_{f}.npz", names=np.array(u.names), rows=fidx[f].astype(np.int16),
                                NCUT=u.NCUT, T0=u.T0, NE=u.NE, sel=u.sel)
            files.append(f"cells_{k}_{f}.npz")
            expected[f"{k}_{f}_V2"] = R.arr_hash(u.x_v2)
            check61(f"{k}_{f}_V2", expected[f"{k}_{f}_V2"])
        ref_full = R.cleaner_series("ref", RAW_B, None, k)
        ref = np.ascontiguousarray(ref_full[rpos][:, :NC])
        np.savez_compressed(OUT / f"ref_{k}.npz", bn_pos=rpos.astype(np.int16), x=ref)
        files.append(f"ref_{k}.npz")
        for f, u in U.items():
            h = R.arr_hash(ref_full[u.bnpos][:, :u.NCUT])
            assert R.arr_hash(ref[fidx[f]][:, :u.NCUT]) == h
            expected[f"{k}_{f}_ref"] = h
            check61(f"{k}_{f}_ref", h)
        refbits = ref.view(np.int64)
        log(f"{k}: {len(rpos)} building rows, {NC} hours; units A {len(U['A'].names)}, B {len(U['B'].names)} series; "
            f"reference built ({time.perf_counter() - t0:.0f} s)")
        for seed in R.SEEDS:
            p = OUT / f"diffs_{k}_s{seed}.npz"
            side = p.with_suffix(".json")
            if p.exists() and side.exists():
                expected.update(json.loads(side.read_text(encoding="utf-8"))["expected"])
                files.append(p.name)
                continue
            t1 = time.perf_counter()
            mask = R.mask_for(seed, k, EV, groups, summ["mask_sha256"])
            arrays, exp_s, n_diff = {}, {}, {}
            for c in cl.CLEANERS:
                xs = R.cleaner_series(c, RAW_B, mask, k)
                xr = np.ascontiguousarray(xs[rpos][:, :NC])
                r, t = np.nonzero(xr.view(np.int64) != refbits)            # every bit difference, NaN payloads too
                arrays[f"r_{c}"], arrays[f"t_{c}"], arrays[f"v_{c}"] = r.astype(np.int16), t.astype(np.int32), xr[r, t]
                y = ref.copy()
                y[r, t] = xr[r, t]
                for f, u in U.items():
                    h = R.arr_hash(xs[u.bnpos][:, :u.NCUT])
                    assert R.arr_hash(y[fidx[f]][:, :u.NCUT]) == h, f"{k} s{seed} {c} {f}: compact form differs"
                    exp_s[f"{k}_{f}_s{seed}_{c}"] = h
                    check61(f"{k}_{f}_s{seed}_{c}", h)
                n_diff[c] = int(len(r))
                del xs, xr, y
            tmp = p.with_name(p.stem + ".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(p)
            side.write_text(json.dumps(dict(expected=exp_s, cells_differing=n_diff, bytes=p.stat().st_size,
                                            build_s=round(time.perf_counter() - t1, 1)), indent=1), encoding="utf-8")
            expected.update(exp_s)
            files.append(p.name)
            log(f"{p.name}: cells differing from the reference {n_diff}; {p.stat().st_size / 1e6:.1f} MB; "
                f"{time.perf_counter() - t1:.0f} s")
        del RAW_B, ref, ref_full, refbits
    # the D61 CPU manifest: the same input hashes where the CPU file exists already
    matched, pending, differ = [], [], {}
    for key, h in expected.items():
        rec = man61.get(f"{key}.npz", {}).get("input_hash")
        if rec is None:
            pending.append(key)
        elif rec == h:
            matched.append(key)
        else:
            differ[key] = (rec, h)
    assert not differ, f"input hashes differ from the D61 CPU manifest: {differ}"
    n_exp = len(R.VARS) * len(R.FOLD_SPEC) * (2 + len(R.SEEDS) * len(cl.CLEANERS))
    assert len(expected) == n_exp, (len(expected), n_exp)
    (OUT / "expected.json").write_text(json.dumps(dict(
        decision="D61 item 4 (N-HiTS seed 0), D64 (predictions before D60, no score)", inputs=expected,
        hash="tools/nb3_forecast_run.py::arr_hash of the unit's input series (float64, series x hours to the fold's "
             "last test hour)", d61_cpu_manifest=dict(matched=len(matched), pending=len(pending)),
        seeds=R.SEEDS, cleaners=list(cl.CLEANERS)), indent=1), encoding="utf-8")
    files.append("expected.json")
    log(f"input hashes: {len(expected)}; D61 CPU manifest matched {len(matched)}, pending {len(pending)}")
    # the D59 parts the notebook needs
    for f in ["test_common.npz", "test_meta.json", "selected.json", "deep.py"] + \
             [f"test_{fo}_{k}_building_V2.npz" for k in R.VARS for fo in R.FOLD_SPEC]:
        shutil.copyfile(B59 / f, OUT / f)
        assert sha(OUT / f) == m59[f], f"{f} differs from the D59 manifest"
        files.append(f)
    assert sha(REPO / "src" / "deep.py") == m59["deep.py"], "src/deep.py changed since D59"
    for key in KEYS:
        rec = json.loads((U59 / f"{key}.json").read_text(encoding="utf-8"))
        for src, ext in ((W59 / "weights", ".pt"), (W59 / "pred", ".npz"), (U59, ".json")):
            shutil.copyfile(src / f"{key}{ext}", OUT / "units" / f"{key}{ext}")
            files.append(f"units/{key}{ext}")
        assert sha(OUT / "units" / f"{key}.pt") == rec["pipeline"]["weights_sha256"], f"{key}: weights differ"
    manifest = {f: sha(OUT / f) for f in files}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    size = sum((OUT / f).stat().st_size for f in files)
    log(f"bundle: {len(files)} files, {size / 1e6:.0f} MB in {OUT.relative_to(REPO)}")
    return files


def build_d65() -> list[str]:
    """D65: the D59 group files of every version and the 72 seed-0 units (weights, prediction, record)."""
    m59 = json.loads((B59 / "manifest.json").read_text(encoding="utf-8"))
    (OUT / "units").mkdir(parents=True, exist_ok=True)
    files = []
    for g in GROUPS65:
        if not (OUT / g).exists() or sha(OUT / g) != m59[g]:
            shutil.copyfile(B59 / g, OUT / g)
        assert sha(OUT / g) == m59[g], f"{g} differs from the D59 manifest"
        files.append(g)
    for key in KEYS65:
        rec = json.loads((U59 / f"{key}.json").read_text(encoding="utf-8"))
        st = rec["settings"]
        assert st["seed"] == 0 and rec["steps"] == st["max_steps"] == 3000 and rec["group_sha"] == m59[rec["group_file"]], key
        for src, ext in ((W59 / "weights", ".pt"), (W59 / "pred", ".npz"), (U59, ".json")):
            d = OUT / "units" / f"{key}{ext}"
            if not d.exists() or sha(d) != sha(src / f"{key}{ext}"):
                shutil.copyfile(src / f"{key}{ext}", d)
            files.append(f"units/{key}{ext}")
        assert sha(OUT / "units" / f"{key}.pt") == rec["pipeline"]["weights_sha256"], f"{key}: weights differ"
    log(f"D65: {len(GROUPS65)} group files, {len(KEYS65)} seed-0 units")
    return files


def sync(root: str, files: list[str]):
    dst = Path(root) / DRIVE_DIR
    (dst / "units").mkdir(parents=True, exist_ok=True)
    nbf = OUT / NB.name
    if NB.exists():
        shutil.copyfile(NB, nbf)
    for f in files + ["manifest.json"] + ([NB.name] if nbf.exists() else []):
        s, d = OUT / f, dst / f
        if d.exists() and sha(d) == sha(s):
            print(f"  same      {f}")
            continue
        if f == NB.name and d.exists():
            print(f"  kept      {f} (Drive copy differs; delete it there first to replace it)")
            continue
        shutil.copyfile(s, d)
        assert sha(d) == sha(s)
        print(f"  copied    {f}")
    print(f"synced to {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low-priority", action="store_true")
    ap.add_argument("--reuse-d61", action="store_true", help="keep the D61 files already built; add the D65 files")
    ap.add_argument("--sync", default=None, help="Google Drive root, e.g. '<Google Drive folder>'")
    ap.add_argument("--sync-only", default=None, help="Drive root: copy the files already built (checked against the "
                                                       "local manifest), without rebuilding")
    a = ap.parse_args()
    if a.low_priority:
        low_priority()
    if a.sync_only:
        manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        bad = [f for f, h in manifest.items() if sha(OUT / f) != h]
        assert not bad, f"local files differ from the manifest: {bad}"
        sync(a.sync_only, list(manifest))
        return
    if a.reuse_d61:
        old = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        d65 = set(GROUPS65) | {f"units/{k}{e}" for k in KEYS65 for e in (".pt", ".npz", ".json")}
        files = [f for f in old if f not in d65]
        bad = [f for f in files if sha(OUT / f) != old[f]]
        assert not bad, f"D61 files differ from the manifest: {bad}"
    else:
        files = build()
    files = list(dict.fromkeys(files + build_d65()))
    manifest = {f: sha(OUT / f) for f in files}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"bundle with D65: {len(files)} files, {sum((OUT / f).stat().st_size for f in files) / 1e6:.0f} MB")
    if a.sync:
        sync(a.sync, files)


if __name__ == "__main__":                 # C-BDG2 uses a process pool (spawn on Windows)
    main()
