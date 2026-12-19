"""D59: the input bundle of the Colab deep-model TEST-FOLD notebook (N-HiTS, PatchTST; folds A and B of D58), and its
sync to Drive.

One file per fold (A, B) x variable (E, C) x level (building, aggregate) x version (V0, V1, V2), built exactly as
tools/nb4_fold_run.py builds a unit's inputs (unit_data): the fold's universe present in the version
(universe_series.csv.gz, D43 on the fold's training years) with an own-version scale on the fold's training years and a
training target. Every file's input hash (nb4_fold_run.input_hash: names, values, targets, weather, own scale) must equal
the one recorded by every finished CPU unit (naive, Ridge, LightGBM; both horizons) of the same fold, variable, level
and version; units not run yet are listed in test_meta.json and checked again by tools/nb4_deep_test_pull.py. Arrays
end at the fold's last test hour (A: 2019-12-31 23:00, B: 2022-12-31 23:00): the notebook fits on the hours up to the
last training hour only (A: 2017-12-31 23:00, B: 2019-12-31 23:00; every training year, no validation, D59 as amended)
and uses the test hours as inputs before each window's issue hour (deep.fit_predict_fold).

Files (data/interim/nb4_deep_test/, git-ignored):
  test_<fold>_<k>_<level>_<V>.npz  names, x (version values, NaN missing; float64), ok (targets), own (scale)
  test_common.npz                  holiday flag; weather_<V> (7 columns) for V0, V1, V2; 2014-01-01 to 2022-12-31
  test_meta.json                   per fold: years and hours; per file: series, input hash, CPU units matched/pending;
                                   archive hash
  deep.py                          src/deep.py
  selected.json                    the configuration selected per (model, variable, horizon, version) on the
                                   development fold (D49/D50, results/nb4_forecast/dev_deep/units/*_selected.json)
  NB4_deep_test.ipynb              the notebook (tools/make_nb4_deep_test.py)
  manifest.json                    SHA-256 of every file above but the notebook; the notebook checks them before it runs
With --sync <Drive root>, the files whose SHA-256 differs are copied to <Drive>/heew-nb4-deep-test/ (a notebook already
on Drive that differs is kept: delete it there first to replace it). --sync-only <Drive root> copies the files already
built without rebuilding them (they must match the local manifest).
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_test_bundle.py [--sync "<Google Drive folder>" | --sync-only "<Google Drive folder>"]
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import ARCHIVE_SHA256, ENTITIES, GRID, YEAR   # noqa: E402
import forecast as fc                                       # noqa: E402
import injection as inj                                     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sync", default=None, help="Google Drive root, e.g. '<Google Drive folder>'")
ap.add_argument("--sync-only", default=None, help="Drive root: copy the files already built (checked against the local "
                                                 "manifest), without rebuilding")
args = ap.parse_args()

OUT = REPO / "data" / "interim" / "nb4_deep_test"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = REPO / "results" / "nb4_forecast" / "folds" / "runs"
UNITS_DEV = REPO / "results" / "nb4_forecast" / "dev_deep" / "units"
FOLD_SPEC = {"A": (2017, (2018, 2019)), "B": (2019, (2020, 2021, 2022))}      # D58 (as tools/nb4_fold_run.py)
VARS, LEVELS, VERSIONS = ["E", "C"], ["building", "aggregate"], ["V0", "V1", "V2"]
SCOPE = [("NHITS", "h1"), ("NHITS", "da"), ("PatchTST", "da")]                # D49 item 1
NALL = int((YEAR <= 2022).sum())
assert str(GRID[NALL - 1]) == "2022-12-31 23:00:00"
U_ALL = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz", dtype={"fold": str})


class Fold:
    """The parts of tools/nb4_fold_run.py::Fold that unit_data uses."""
    def __init__(self, fold):
        self.fold = fold
        self.train_end, self.years = FOLD_SPEC[fold]
        self.TRAIN = (YEAR >= 2014) & (YEAR <= self.train_end)
        self.NCUT = int((YEAR <= self.years[-1]).sum())
        self.NFIT = int((YEAR <= self.train_end).sum())
        assert np.flatnonzero(YEAR <= self.years[-1])[-1] == self.NCUT - 1
        assert np.flatnonzero(YEAR <= self.train_end)[-1] == self.NFIT - 1
        self.U = U_ALL[U_ALL.fold == fold]


def unit_data(F, k, level, V):
    """Copy of tools/nb4_fold_run.py::unit_data (same rules, same order)."""
    x, ok = fc.version_series(V, k)
    w = fc.version_weather(V)
    x, ok, w = x[:, :F.NCUT], ok[:, :F.NCUT], w[:F.NCUT]
    u = F.U[(F.U.variable == k) & (F.U.level == level) & F.U[f"in_{V}"]]
    names = sorted(u.series)
    rows = np.array([ENTITIES.index(n) for n in names], dtype=int)
    own = fc.weekly_scale(x[rows], ok[rows], F.TRAIN[:F.NCUT])
    keep = np.isfinite(own) & (ok[rows] & F.TRAIN[None, :F.NCUT]).any(1)
    names = [n for n, kp in zip(names, keep) if kp]
    rows, own = rows[keep], own[keep]
    return dict(names=names, rows=rows, own=own, x=x[rows], ok=ok[rows], w=w)


def input_hash(D) -> str:
    """Copy of tools/nb4_fold_run.py::input_hash."""
    h = hashlib.sha256(json.dumps(list(D["names"])).encode())
    for a in (D["x"], D["ok"], D["w"], D["own"]):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


if args.sync_only:                                            # the files already built (and smoke-tested)
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    bad = [f for f, h in manifest.items() if sha(OUT / f) != h]
    assert not bad, f"local files differ from the manifest: {bad}"
    nb = REPO / "notebooks" / "NB4_deep_test.ipynb"
    def code_cells(path):                                    # notebooks/ may hold the executed copy (the pull)
        return [c["source"] for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert code_cells(nb) == code_cells(OUT / nb.name), "the bundle's notebook code differs from notebooks/: rebuild"
    files = list(manifest) + [nb.name]
    args.sync = args.sync_only
else:
    files, folds_meta = [], {}
    for fold in FOLD_SPEC:
        F = Fold(fold)
        groups = {}
        for V in VERSIONS:
            for k in VARS:
                for level in LEVELS:
                    D = unit_data(F, k, level, V)
                    ih = input_hash(D)
                    matched, pending, differ = [], [], {}
                    for fam in ("naive", "ridge", "lgbm"):
                        for hz in ("h1", "da"):
                            p = RUNS / f"{fam}_{k}_{level}_{hz}_{V}_{fold}.json"
                            if not p.exists():
                                pending.append(p.stem)
                                continue
                            rec = json.loads(p.read_text(encoding="utf-8")).get("input_hash")
                            (matched.append(p.stem) if rec == ih else differ.update({p.stem: rec}))
                    assert not differ, (fold, k, level, V, ih, differ)
                    f = f"test_{fold}_{k}_{level}_{V}.npz"
                    np.savez_compressed(OUT / f, names=np.array(D["names"]), x=D["x"].astype(np.float64), ok=D["ok"],
                                        own=D["own"].astype(np.float64))
                    files.append(f)
                    groups[f] = dict(fold=fold, variable=k, level=level, version=V, n_series=len(D["names"]),
                                     input_hash=ih, cpu_units_matched=matched, cpu_units_pending=pending)
                    print(f"{f}: {len(D['names'])} series, input hash {ih}; CPU units matched {len(matched)}, "
                          f"pending {len(pending)}", flush=True)
        folds_meta[fold] = dict(train_years=[2014, F.train_end], test_years=list(F.years),
                                first_hour=str(GRID[0]), last_fit_hour=str(GRID[F.NFIT - 1]),
                                last_hour=str(GRID[F.NCUT - 1]), hours=F.NCUT, fit_hours=F.NFIT,
                                test_hours=F.NCUT - F.NFIT,
                                groups=groups)
    np.savez_compressed(OUT / "test_common.npz", holiday=inj.holiday_hours()[:NALL],
                        **{f"weather_{V}": fc.version_weather(V)[:NALL] for V in VERSIONS})
    files.append("test_common.npz")
    sel = {}
    for m, hz in SCOPE:
        for k in VARS:
            for V in VERSIONS:
                s = json.loads((UNITS_DEV / f"{m.lower()}_{k}_building_{hz}_{V}_selected.json").read_text(encoding="utf-8"))
                sel[f"{m.lower()}_{k}_{hz}_{V}"] = int(s["selected"])
    (OUT / "selected.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    files.append("selected.json")
    meta = dict(decision="D59 (amended: all training years, no validation, final weights)", folds=folds_meta, weather_columns=list(fc.WVARS), archive_sha256=ARCHIVE_SHA256,
                note="x: the version's values (NaN where missing); ok: the version's target cells; own: the own-version "
                     "weekly scale on the fold's training years (tools/nb4_fold_run.py); arrays end at the fold's last "
                     "test hour; test_common.npz runs to 2022-12-31 23:00 and is cut to the fold's hours by the notebook")
    (OUT / "test_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    files.append("test_meta.json")
    shutil.copyfile(REPO / "src" / "deep.py", OUT / "deep.py")
    files.append("deep.py")
    nb = REPO / "notebooks" / "NB4_deep_test.ipynb"
    manifest = {f: sha(OUT / f) for f in files}                  # the notebook is not checked by itself
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if nb.exists():
        shutil.copyfile(nb, OUT / nb.name)
        files.append(nb.name)
    print(f"bundle: {sum(len(v['groups']) for v in folds_meta.values())} files; "
          f"{sum((OUT / f).stat().st_size for f in files) / 1e6:.1f} MB in {OUT.relative_to(REPO)}; selected {sel}")

if args.sync:
    dst = Path(args.sync) / "heew-nb4-deep-test"
    dst.mkdir(parents=True, exist_ok=True)
    for f in files + ["manifest.json"]:
        s, d = OUT / f, dst / f
        if d.exists() and sha(d) == sha(s):
            print(f"  same      {f}")
            continue
        if f == nb.name and d.exists():
            print(f"  kept      {f} (Drive copy differs; delete it there first to replace it)")
            continue
        shutil.copyfile(s, d)
        assert sha(d) == sha(s)
        print(f"  copied    {f}")
    print(f"synced to {dst}")
