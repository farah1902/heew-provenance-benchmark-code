"""D49/D50: the input bundle of the Colab deep-model development-fold loop (N-HiTS, PatchTST), and its sync to Drive.

One file per variable (E, C) x level (building, aggregate) x version (V0, V1, V2), built exactly as
tools/nb4_dev_run.py builds a unit's inputs (unit_data): the fold's universe present in the version
(universe_series.csv.gz) with an own-version scale and a training target; the search subset (D40 b, D44). The input
hash of every file's arrays (nb4_dev_run.input_hash: names, search names, values, targets, weather, own scale) must
equal the one recorded by the LightGBM, Ridge and naive units of the same variable, level and version, so the deep
models see the same series and inputs. Every array is cut at 2017-12-31 23:00: no value of 2018-2022 can enter.

Files (data/interim/nb4_deep_dev/, git-ignored):
  dev_<k>_<level>_<V>.npz  names, sub (bool), x (version values, NaN missing; float64), ok (targets), own (scale)
  dev_common.npz           holiday flag; weather_<V> (the version's weather, 7 columns) for V0, V1, V2
  dev_meta.json            hours, first/last hour, validation hours, weather columns, per file: series, search
                           series, input hash; archive hash
  deep.py                  src/deep.py
  NB4_deep_dev.ipynb       the notebook (tools/make_nb4_deep_dev.py)
  manifest.json            SHA-256 of every file above but the notebook; the notebook checks them before it runs
With --sync <Drive root>, the files whose SHA-256 differs are copied to <Drive>/heew-nb4-deep-dev/ (a notebook already
on Drive that differs is kept: delete it there first to replace it).
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_dev_bundle.py [--sync "<Google Drive folder>"]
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
args = ap.parse_args()

OUT = REPO / "data" / "interim" / "nb4_deep_dev"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = REPO / "results" / "nb4_forecast" / "dev" / "runs"
VARS, LEVELS, VERSIONS = ["E", "C"], ["building", "aggregate"], ["V0", "V1", "V2"]
TRAIN = (YEAR >= 2014) & (YEAR <= 2016)
VAL = YEAR == 2017
NDEV = int((YEAR <= 2017).sum())
assert np.flatnonzero(YEAR <= 2017)[-1] == NDEV - 1 and str(GRID[NDEV - 1]) == "2017-12-31 23:00:00"
U = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz").query("fold == 'dev'")
SUB = pd.read_csv(REPO / "results" / "nb4_forecast" / "search_subsets.csv")


def unit_data(k, level, V, x, ok, w):
    """Copy of tools/nb4_dev_run.py::unit_data (same rules, same order)."""
    u = U[(U.variable == k) & (U.level == level) & U[f"in_{V}"]]
    names = sorted(u.series)
    rows = np.array([ENTITIES.index(n) for n in names])
    own = fc.weekly_scale(x[rows], ok[rows], TRAIN[:NDEV])
    keep = np.isfinite(own) & (ok[rows] & TRAIN[None, :NDEV]).any(1)
    names = [n for n, kp in zip(names, keep) if kp]
    rows, own = rows[keep], own[keep]
    if level == "building":
        s = set(SUB.query("variable == @k and level == 'building' and in_subset").series)
        sub = [n for n in names if n in s]
    else:
        sub = list(names)                                                  # D44
    return dict(names=names, rows=rows, own=own, x=x[rows], ok=ok[rows], w=w, sub=sub)


def input_hash(D) -> str:
    """Copy of tools/nb4_dev_run.py::input_hash (D47)."""
    h = hashlib.sha256(json.dumps([list(D["names"]), list(D["sub"])]).encode())
    for a in (D["x"], D["ok"], D["w"], D["own"]):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


files, groups, weather = [], {}, {}
for V in VERSIONS:
    w = fc.version_weather(V)[:NDEV]
    weather[f"weather_{V}"] = w
    for k in VARS:
        x, ok = fc.version_series(V, k)
        x, ok = x[:, :NDEV], ok[:, :NDEV]
        for level in LEVELS:
            D = unit_data(k, level, V, x, ok, w)
            ih = input_hash(D)
            recorded = {}
            for fam in ("lgbm", "ridge", "naive"):
                for hz in ("h1", "da"):
                    p = RUNS / f"{fam}_{k}_{level}_{hz}_{V}.json"
                    if p.exists():
                        recorded[p.stem] = json.loads(p.read_text(encoding="utf-8")).get("input_hash")
            assert recorded and all(v == ih for v in recorded.values()), (k, level, V, ih, recorded)
            f = f"dev_{k}_{level}_{V}.npz"
            np.savez_compressed(OUT / f, names=np.array(D["names"]), sub=np.isin(D["names"], D["sub"]),
                                x=D["x"].astype(np.float64), ok=D["ok"], own=D["own"].astype(np.float64))
            files.append(f)
            groups[f] = dict(variable=k, level=level, version=V, n_series=len(D["names"]), n_search=len(D["sub"]),
                             input_hash=ih, input_hash_matches=sorted(recorded))
            print(f"{f}: {len(D['names'])} series, search {len(D['sub'])}, input hash {ih} = "
                  f"{len(recorded)} CPU units", flush=True)
np.savez_compressed(OUT / "dev_common.npz", holiday=inj.holiday_hours()[:NDEV], **weather)
files.append("dev_common.npz")
meta = dict(fold="dev", train_years="2014-2016", val_year=2017, first_hour=str(GRID[0]),
            last_hour=str(GRID[NDEV - 1]), hours=NDEV, val_hours=int(VAL[:NDEV].sum()),
            weather_columns=list(fc.WVARS), groups=groups, archive_sha256=ARCHIVE_SHA256,
            note="x: the version's values (NaN where missing); ok: the version's target cells; own: the own-version "
                 "weekly scale on 2014-2016 (tools/nb4_dev_run.py)")
(OUT / "dev_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
files.append("dev_meta.json")
shutil.copyfile(REPO / "src" / "deep.py", OUT / "deep.py")
files.append("deep.py")
nb = REPO / "notebooks" / "NB4_deep_dev.ipynb"
manifest = {f: sha(OUT / f) for f in files}                  # the notebook is not checked by itself
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
if nb.exists():
    shutil.copyfile(nb, OUT / nb.name)
    files.append(nb.name)
print(f"bundle: {len(groups)} groups; {sum((OUT / f).stat().st_size for f in files) / 1e6:.1f} MB in "
      f"{OUT.relative_to(REPO)}")

if args.sync:
    dst = Path(args.sync) / "heew-nb4-deep-dev"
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
