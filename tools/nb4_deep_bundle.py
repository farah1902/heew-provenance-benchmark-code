"""D45: the input bundle of the Colab GPU timing check for N-HiTS and PatchTST, and its sync to Google Drive.

The bundle holds what the notebook needs, so Colab needs neither the HEEW archive nor data/versions/:
  bundle_E_V0_dev.npz  Electricity buildings in scope (D43 universe, present in V0, with an own V0 scale), hours
                       2014-01-01 00:00 ... 2017-12-31 23:00: V0 values (-1 -> NaN), V0 targets, V0 own scale,
                       V0 weather, US federal holiday flag; for the 2017 sanity score: M (E^meas), raw values and the
                       guide's scale (M = 1 pairs, 2014-2016).
  bundle_E_V0_dev.json series names, the D40 b search subset (intersected with the scope), columns, grid.
  deep.py              src/deep.py (the notebook imports it).
  NB4_deep_timing.ipynb the generated notebook (tools/make_nb4_deep_timing.py).
  manifest.json        SHA-256 of every file above; the notebook checks them before it runs.
The bundle is written to data/interim/nb4_deep/ (git-ignored). With --sync, the files whose SHA-256 differs are
copied to <drive>/heew-nb4-deep/ (Google Drive for desktop; Colab sees /content/drive/MyDrive/heew-nb4-deep/).
Run from the repo root: python -E -P -X utf8 tools/nb4_deep_bundle.py [--sync "<Google Drive folder>"]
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
from heew_io import ARCHIVE_SHA256, BN, BN_ROWS, GRID, YEAR, load_energy   # noqa: E402
import forecast as fc                                                       # noqa: E402
import injection as inj                                                     # noqa: E402
import versions as vs                                                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sync", default=None, help="Google Drive root, e.g. '<Google Drive folder>'")
args = ap.parse_args()

OUT = REPO / "data" / "interim" / "nb4_deep"
OUT.mkdir(parents=True, exist_ok=True)
K, V = "E", "V0"
DEV = YEAR <= 2017
TRAIN = (YEAR >= 2014) & (YEAR <= 2016)
VAL = YEAR == 2017

x, ok = fc.version_series(V, K)
xb, okb = x[vs.N_AGG:], ok[vs.N_AGG:]
own = fc.weekly_scale(xb, okb, TRAIN)
raw = load_energy("raw")[K][BN_ROWS]
FL = vs.load_version("flags", K)
score_scale = fc.weekly_scale(raw, FL["M"], TRAIN)
with np.errstate(invalid="ignore"):
    universe = (raw > -0.01) & (raw < 1e7) & (raw > 0) & TRAIN[None, :]
scope = universe.any(1) & (okb & TRAIN[None, :]).any(1) & np.isfinite(own)
rows = np.flatnonzero(scope)
names = [BN[i] for i in rows]
sub = pd.read_csv(REPO / "results" / "nb4_forecast" / "search_subsets.csv")
subset = sorted(set(sub.query("variable == @K and level == 'building' and in_subset").series) & set(names))

w = fc.version_weather(V)[DEV]
hol = inj.holiday_hours()[DEV]
xv = xb[rows][:, DEV]                                  # V0: -1 and NaN are already NaN (fc.version_series)
np.savez_compressed(OUT / "bundle_E_V0_dev.npz",
                    x=xv.astype(np.float32), target=okb[rows][:, DEV], own_scale=own[rows].astype(np.float64),
                    weather=w.astype(np.float32), holiday=hol,
                    meas_2017=FL["M"][rows][:, VAL], raw_2017=raw[rows][:, VAL].astype(np.float32),
                    score_scale=score_scale[rows].astype(np.float64))
meta = dict(variable=K, version=V, level="building", fold="dev", train_years="2014-2016", val_year=2017,
            first_hour=str(GRID[DEV][0]), last_hour=str(GRID[DEV][-1]), hours=int(DEV.sum()),
            val_hours=int(VAL.sum()), names=names, search_subset=subset, weather_columns=list(fc.WVARS),
            archive_sha256=ARCHIVE_SHA256,
            note="x: V0 published values with -1 and NaN as NaN; target: V0 target cells (D38 item 2)")
(OUT / "bundle_E_V0_dev.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
shutil.copyfile(REPO / "src" / "deep.py", OUT / "deep.py")
nb = REPO / "notebooks" / "NB4_deep_timing.ipynb"
if nb.exists():
    shutil.copyfile(nb, OUT / nb.name)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


files = ["bundle_E_V0_dev.npz", "bundle_E_V0_dev.json", "deep.py"] + ([nb.name] if nb.exists() else [])
manifest = {f: sha(OUT / f) for f in files if f != nb.name}     # the notebook is not checked by itself
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
print(f"bundle: {len(names)} series, subset {len(subset)}, hours {int(DEV.sum())}; files in {OUT.relative_to(REPO)}")
for f, h in manifest.items():
    print(f"  {f}  {h[:12]}  {(OUT / f).stat().st_size / 1e6:.1f} MB")

if args.sync:
    dst = Path(args.sync) / "heew-nb4-deep"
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
