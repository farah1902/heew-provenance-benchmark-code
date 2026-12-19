"""Merge all per-file metrics into results/audit/per_building_summary.csv (one row per energy file + weather)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import AUDIT, BN, CACHE, ENTITIES, EVARS, IDX, OUT, WEATHER_FILE, load

t0 = time.time()
key = lambda f: f.replace("_energy.csv", "").replace(".csv", "")
fc = pd.read_csv(CACHE / "files_cleaned.csv").assign(entity=lambda d: d.file.map(key))
fr = pd.read_csv(CACHE / "files_raw.csv").assign(entity=lambda d: d.file.map(key))
base = fc[["entity", "file", "size_bytes", "n_rows", "n_cols", "dtypes"]].rename(
    columns={"size_bytes": "cleaned_bytes", "n_cols": "cleaned_n_cols", "dtypes": "cleaned_dtypes"}).merge(
    fr[["entity", "size_bytes", "n_cols", "dtypes"]].rename(
        columns={"size_bytes": "raw_bytes", "n_cols": "raw_n_cols", "dtypes": "raw_dtypes"}), on="entity")
base["level"] = base.entity.map(lambda e: "weather" if e == "Total_weather" else
                                ("region" if e == "Total" else ("community" if e.startswith("CN") else "building")))
base["community"] = base.entity.map(lambda e: next((c for c, m in __import__("common").CN_MEMBERS.items() if e in m), ""))

counts = pd.read_csv(OUT / "sec3_counts_per_file.csv").rename(columns={"entity": "entity"})
avail = pd.read_csv(OUT / "sec3_availability.csv")
imp = pd.read_csv(AUDIT / "imputation_mask_summary.csv")
iw = imp.pivot(index="file", columns="variable",
               values=["filled_from_empty", "filled_from_code", "replaced_value", "deleted_to_minus1",
                       "deleted_positive_cells", "filled_total", "filled_share_of_active"])
iw.columns = [f"imp|{v}|{m}" for m, v in iw.columns]
iw = iw.reset_index().rename(columns={"file": "entity"})
pvn = pd.read_csv(OUT / "sec4_pv_night.csv").rename(columns={"file": "entity"})
pvn = pvn[["entity", "night_cells_gt0", "night_share_pct", "deep_night_share_pct"]].add_prefix("pv_").rename(
    columns={"pv_entity": "entity"})
neg = pd.read_csv(OUT / "sec4_negative_emissions.csv").rename(columns={"file": "entity"})[
    ["entity", "negative_GHG_hours"]]
fl = pd.read_csv(OUT / "sec3_flatlines_nonzero.csv")
flc = fl.groupby(["file", "variable"]).hours.agg(["size", "max"]).unstack()
flc.columns = [f"flatline_nonzero|{v}|{'n_runs' if s == 'size' else 'longest_h'}" for s, v in flc.columns]
flc = flc.reset_index().rename(columns={"file": "entity"})
zr = pd.read_csv(OUT / "sec3_zero_runs.csv")
zrc = zr.groupby(["file", "variable"]).hours.agg(["size", "sum", "max"]).unstack()
zrc.columns = [f"zero_run|{v}|{dict(size='n_runs', sum='hours', max='longest_h')[s]}" for s, v in zrc.columns]
zrc = zrc.reset_index().rename(columns={"file": "entity"})

# formula residuals per file (code formulas)
TE = np.asarray(load("cleaned", "TE"), float)
G = np.asarray(load("cleaned", "GHG"), float)
Ep, Cp, Hp, PVp = (np.clip(np.asarray(load("cleaned", v), float), 0, None) for v in ["E", "C", "H", "PV"])
F = Ep * 3.41 / 1000 + Cp * 3.41 / 0.284 / 1000 + Hp
f_t = (1191.35 + 0.01913 * 21 + 0.01558 * 310) / 2204.62
Gf = (TE * 1000 / 3.41 - PVp) / 1000 * f_t
res = pd.DataFrame(dict(entity=ENTITIES, TE_resid_code_max=np.abs(TE - F).max(1),
                        GHG_resid_code_max=np.abs(G - Gf).max(1),
                        GHG_negative_cells=(G < 0).sum(1), TE_zero_cells=(TE == 0).sum(1)))
del TE, G, Ep, Cp, Hp, PVp, F, Gf

out = base
for d in (counts, avail, iw, pvn, neg, flc, zrc, res):
    out = out.merge(d, on="entity", how="left")
rep = OUT / "sec5_repro_energy_final.csv"
if rep.exists():
    r = pd.read_csv(rep)
    r["entity"] = r.file.map(key)
    keep = ["entity"] + [c for c in r.columns if c.endswith("|n_diff") or c.endswith("|max_abs_diff")]
    r = r[keep].rename(columns={c: "rerun|" + c for c in keep if c != "entity"})
    out = out.merge(r, on="entity", how="left")
order = {e: i for i, e in enumerate(ENTITIES + ["Total_weather"])}
out = out.sort_values("entity", key=lambda s: s.map(order))
out.to_csv(AUDIT / "per_building_summary.csv", index=False)
(OUT / "runtime_a10.txt").write_text(f"{time.time() - t0:.1f}\n")
print(out.shape)
print(list(out.columns)[:40])
