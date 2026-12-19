"""Section 5.8 - summarise the run of the authors' code (a05b) against the published files."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import json
import time

import numpy as np
import pandas as pd

from common import BN, ENTITIES, EVARS, GRID, IDX, MD, OUT, REPO, SETS, load, load_json, save_json, ts

t0 = time.time()
md = MD("sec5b")
J = {}
md.h(3, "5.8 Running the authors' code on the released raw data")
if not (OUT / "sec5_repro.json").exists():
    md.p("Not run: `a05b_run_authors_code.py` has not produced `out/sec5_repro.json`.")
    md.save()
    sys.exit(0)
log = load_json("sec5_repro")
steps = pd.DataFrame(log["steps"])[["script", "returncode", "seconds", "stdout_lines"]]
md.p(f"`a05b_run_authors_code.py` copies `energy_data_cleaning.py`, `energy_data_aggregation.py`, "
     f"`weather_data_cleaning.py` and `weather_data_aggregation.py` unmodified into a scratch folder with a copy of "
     f"the raw files, and runs them with Python {log['python']}, pandas {log['pandas']}, numpy {log['numpy']} "
     "(the paper used Python 3.11, pandas 2.1.4, numpy 1.24.3). Two set-up deviations were needed to run them at "
     "all: (1) energy and weather raw files go in separate `raw data` folders, because each cleaning script "
     "crashes on the other's columns; (2) the CRAC output folder `kmeans和倍比法修正后的文件`, which both "
     "aggregation scripts read but no script creates, is supplied as a copy of the TCCA output. In "
     "`energy_data_aggregation.py` the only use of that folder sits under `if ...index[0] == -1`, which a "
     f"0-based RangeIndex never satisfies. In the weather run, raw columns whose first value is empty (the other "
     f"branch condition): {log.get('weather_first_row_nan_cols') or 'none'}.")
md.table(steps)

res = {}
for kind in ("energy_tcca_stage", "energy_final", "weather_final"):
    p = OUT / f"sec5_repro_{kind}.csv"
    if not p.exists():
        continue
    d = pd.read_csv(p)
    cols = [c for c in d.columns if c.endswith("|n_diff")]
    rows = []
    for c in cols:
        var = c.split("|")[0]
        rows.append(dict(stage=kind, column=var, files_compared=int(d.produced.sum()),
                         files_identical=int((d[c] == 0).sum()), cells_differing=int(d[c].clip(lower=0).sum()),
                         cells_differing_gt_0p0015=int(d[f"{var}|n_diff_gt_0.0015"].sum()) if f"{var}|n_diff_gt_0.0015" in d else np.nan,
                         max_abs_diff=float(d[f"{var}|max_abs_diff"].max())))
    res[kind] = pd.DataFrame(rows)
    J[kind] = res[kind].to_dict("records")
    J[kind + "_files_not_identical"] = {r["column"]: d.loc[d[r["column"] + "|n_diff"] > 0, "file"].tolist()[:20]
                                        for r in rows}
if res:
    md.p("Comparison with the published cleaned files (cells differing by more than 1e-9, and by more than 0.0015). "
         "`energy_tcca_stage` = output of `energy_data_cleaning.py` alone (values there are rounded to 2 "
         "decimals for Total Energy and Emission); `energy_final` = after `energy_data_aggregation.py`:")
    md.table(pd.concat(res.values()))
    exact_e = "energy_final" in res and int(res["energy_final"].cells_differing.sum()) == 0
    exact_w = "weather_final" in res and int(res["weather_final"].cells_differing.sum()) == 0
    J["exact_energy"], J["exact_weather"] = bool(exact_e), bool(exact_w)
    if "energy_tcca_stage" in res:
        tc = res["energy_tcca_stage"].set_index("column")
        J["tcca_metered_bn_identical"] = {c: int(tc.loc[c, "files_identical"]) for c in ["Electricity", "PV", "Cooling", "Heat"]}
        md.p("At the `energy_tcca_stage` the files that differ in Electricity, PV, Cooling and Heat are only the five "
             "aggregate files (" + ", ".join(sorted({f.replace('_energy.csv', '') for v in ['Electricity', 'PV', 'Cooling', 'Heat']
                                                     for f in J['energy_tcca_stage_files_not_identical'][v]})) +
             "); Total Energy and Emission differ in every file. `energy_data_aggregation.py` then recomputes "
             "Total Energy and Emission and rebuilds the aggregate files as sums of the building files.")
    md.p(f"Result: energy files {'identical in every cell' if exact_e else 'not identical'} "
         f"({int(res['energy_final'].files_identical.min()) if 'energy_final' in res else 0} of 152 files identical in "
         f"every column); weather file {'identical in every cell' if exact_w else 'not identical'}. In both aggregation runs the branch that "
         "copies values from the CRAC folder was not taken (energy: unreachable condition; weather: no raw column "
         "starts with an empty value), so the stand-in folder's content did not enter the output. The published "
         "files are therefore the output of the repository's TCCA cleaning and aggregation code with no k-means or "
         "ratio correction applied.")

# authors' own missing/outlier statistics file
work = str(REPO / log["work_dir"])   # relative to the repository, or absolute
stat = os.path.join(work, "energy", "空值异常值统计.csv")
if os.path.exists(stat):
    s = pd.read_csv(stat, keep_default_na=False)  # the type label "NA" must stay a string
    s["group"] = s.file.map(lambda f: "BN" if f.startswith("BN") else "aggregate")
    agg = s.groupby(["type", "group"])[["Electricity", "PV", "Cooling", "Heat", "Emission"]].sum()
    tot = s.groupby("type")[["Electricity", "PV", "Cooling", "Heat", "Emission"]].sum()
    J["authors_stats"] = {f"{t}|{g}": r for (t, g), r in agg.to_dict("index").items()}
    J["authors_stats_total"] = tot.to_dict("index")
    cand = {}
    for t in tot.index:
        for scope, df in (("all files", tot.loc[[t]]), ("BN only", agg.xs(t, level="type").loc[["BN"]] if "BN" in agg.xs(t, level="type").index else None)):
            if df is None:
                continue
            r = df.iloc[0]
            cand[f"{t}|{scope}|E+C+H"] = int(r.Electricity + r.Cooling + r.Heat)
            cand[f"{t}|{scope}|PV"] = int(r.PV)
            cand[f"{t}|{scope}|Emission"] = int(r.Emission)
    for scope in ("all files",):
        cand[f"NA+outlier|{scope}|E+C+H"] = sum(cand[f"{t}|{scope}|E+C+H"] for t in tot.index)
        cand[f"NA+outlier|{scope}|PV"] = sum(cand[f"{t}|{scope}|PV"] for t in tot.index)
        cand[f"NA+outlier|{scope}|Emission"] = sum(cand[f"{t}|{scope}|Emission"] for t in tot.index)
    PAPER = {"energy consumption": 795852, "PV": 12625, "GHG": 50364}
    J["authors_stats_candidates"] = cand
    J["authors_stats_matches"] = {k: [n for n, v in cand.items() if v == t] for k, t in PAPER.items()}
    md.p("The cleaning script writes its own count of missing (`NA`) and outlier cells per file and column "
         "(`空值异常值统计.csv`, after its leading-gap and whole-column rules). Totals over the 152 energy files:")
    md.table(tot, index=True)
    mt_txt = "; ".join(f"{k}: {', '.join(v)}" for k, v in J["authors_stats_matches"].items() if v) or "none"
    md.p(f"Paper: energy consumption 795,852, PV 12,625, GHG 50,364. Exact matches among NA, outlier and NA+outlier "
         f"sums (E+C+H, PV, Emission; all files or BN only): {mt_txt}.")

# where do the interior -1 cells come from: reproduced?
fin = os.path.join(work, "energy", "最终文件")
if os.path.isdir(fin):
    rows = []
    for e in ["BN018", "BN048", "BN053", "BN142"]:
        rep = pd.read_csv(os.path.join(fin, f"{e}_energy.csv"))
        pub = np.asarray(load("cleaned", "E")[IDX[e]])
        nz = np.flatnonzero(pub != -1)
        a, b = nz[0], nz[-1]
        inner = np.flatnonzero(pub[a:b + 1] == -1) + a
        rows.append(dict(file=e, interior_minus1_published=len(inner),
                         same_cells_minus1_in_rerun=int((rep.Electricity.values[inner] == -1).sum())))
    it = pd.DataFrame(rows)
    J["interior_minus1_rerun"] = it.to_dict("records")
    md.p("Interior -1 Electricity cells (Section 3.2) in the published files and in the re-run:")
    md.table(it)
md.save()
save_json("sec5b", J)
(OUT / "runtime_a05c.txt").write_text(f"{time.time() - t0:.1f}\n")
print(json.dumps(J, indent=1, default=str)[:4000])
