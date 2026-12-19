"""Run the authors' GitHub cleaning code, unmodified, on the released raw data and
compare its output with the released cleaned files.

Usage: python -E -P a05b_run_authors_code.py <work_dir>

The authors' scripts use relative paths ('raw data/*.csv', '处理后的文件', '最终文件',
'kmeans和倍比法修正后的文件'), so each pipeline runs with cwd = a fresh copy in <work_dir>.
Deviations needed to make the code run at all (recorded in results/audit/out/sec5_repro.json):
  1. energy and weather raw files are put in separate 'raw data' folders: the energy
     script drops a 'Total Energy' column and the weather script drops 'Wind'/'Condition',
     so each crashes on the other's file.
  2. the folder 'kmeans和倍比法修正后的文件' (output of the k-means/ratio CRAC stage) is
     read by both *_aggregation.py scripts but no script in the repo creates it. A copy
     of the TCCA output ('处理后的文件') is supplied as a stand-in. In
     energy_data_aggregation.py the only line that uses it is guarded by
     `index[0] == -1`, which a RangeIndex never satisfies; in weather_data_aggregation.py
     it is guarded by `index[0] == 0` (column starts with NaN), checked below.
Original data folders are only read.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import shutil
import subprocess
import time

import numpy as np
import pandas as pd

from common import GH, OUT, REPO, SETS, ENERGY_FILES, WEATHER_FILE, save_json

work = os.path.abspath(sys.argv[1])
CLEAN_DIR = "处理后的文件"
FINAL_DIR = "最终文件"
KM_DIR = "kmeans和倍比法修正后的文件"
def rel(p):
    """Path relative to the repository when inside it (keeps local paths out of committed results)."""
    try:
        r = os.path.relpath(p, REPO)
    except ValueError:
        return p
    return p if r.startswith('..') else r.replace(os.sep, '/')


log = {"work_dir": rel(work), "python": sys.version.split()[0], "pandas": pd.__version__,
       "numpy": np.__version__, "steps": []}


def run(script, cwd):
    t = time.time()
    p = subprocess.run([sys.executable, "-E", "-P", script], cwd=cwd,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log["steps"].append(dict(script=script, cwd=rel(cwd), returncode=p.returncode,
                             seconds=round(time.time() - t, 1),
                             stderr_tail=p.stderr[-1500:], stdout_lines=len(p.stdout.splitlines())))
    print(script, "rc", p.returncode, f"{time.time() - t:.0f}s", flush=True)
    if p.returncode != 0:
        print(p.stderr[-3000:])
    return p.returncode


def setup(sub, files, scripts):
    d = os.path.join(work, sub)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "raw data"))
    for f in files:
        shutil.copy2(SETS["raw"] / f, os.path.join(d, "raw data", f))
    for s in scripts:
        shutil.copy2(GH / s, os.path.join(d, s))
    return d


def compare(final_dir, files, kind):
    rows = []
    for f in files:
        pub = pd.read_csv(SETS["cleaned"] / f)
        p = os.path.join(final_dir, f)
        if not os.path.exists(p):
            rows.append(dict(file=f, produced=False))
            continue
        rep = pd.read_csv(p)
        r = dict(file=f, produced=True, same_header=list(pub.columns) == list(rep.columns),
                 same_shape=pub.shape == rep.shape)
        for c in pub.columns[5:]:
            if c not in rep.columns:
                r[f"{c}|n_diff"] = -1
                continue
            a, b = pub[c].to_numpy(float), rep[c].to_numpy(float)
            d = np.abs(a - b)
            r[f"{c}|n_diff"] = int((d > 1e-9).sum())
            r[f"{c}|n_diff_gt_0.0015"] = int((d > 0.0015).sum())
            r[f"{c}|max_abs_diff"] = float(np.nanmax(d)) if len(d) else 0.0
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"sec5_repro_{kind}.csv", index=False)
    return df


t0 = time.time()
# ---------------- energy ----------------
ed = setup("energy", ENERGY_FILES, ["energy_data_cleaning.py", "energy_data_aggregation.py"])
rc1 = run("energy_data_cleaning.py", ed)
if rc1 == 0:
    shutil.copytree(os.path.join(ed, CLEAN_DIR), os.path.join(ed, KM_DIR))
    rc2 = run("energy_data_aggregation.py", ed)
    # TCCA-stage output (before aggregation script) also compared, for building files
    compare(os.path.join(ed, CLEAN_DIR), ENERGY_FILES, "energy_tcca_stage")
    if rc2 == 0:
        compare(os.path.join(ed, FINAL_DIR), ENERGY_FILES, "energy_final")

# ---------------- weather ----------------
wd = setup("weather", [WEATHER_FILE], ["weather_data_cleaning.py", "weather_data_aggregation.py"])
raw_w = pd.read_csv(os.path.join(wd, "raw data", WEATHER_FILE))
log["weather_first_row_nan_cols"] = [c for c in raw_w.columns if pd.isna(raw_w[c].iloc[0])]
rc3 = run("weather_data_cleaning.py", wd)
if rc3 == 0:
    shutil.copytree(os.path.join(wd, CLEAN_DIR), os.path.join(wd, KM_DIR))
    rc4 = run("weather_data_aggregation.py", wd)
    if rc4 == 0:
        compare(os.path.join(wd, FINAL_DIR), [WEATHER_FILE], "weather_final")
log["total_seconds"] = round(time.time() - t0, 1)
save_json("sec5_repro", log)
print("done", log["total_seconds"])
