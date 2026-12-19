"""D43: the NB4 series universe per fold, its presence in each version, and the E^del split counts.

Universe per fold and variable (D43): the buildings with at least one positive valid raw reading (v = 1, > 0) in the
fold's training years. It is the same for every version. A comparison uses the universe series present in every
compared version (at least one usable training target: V0 not -1 / NaN; V1-V3 status PRESENT). Since D47, V1-V3 keep
the valid raw readings of code 4 cells, so the EX buildings of the universe are present in V1-V3 and absent from V0.
Aggregates: the guide's list (§8); V1 and V3 use the D20 fold rule (>= 50 % of training hours present).
Also: the guide's 89-91 / 45 / 46 counts against the published and raw files, and E^del-col (EX columns) and
E^del-cell (code 4 cells in columns that keep other readings) per evaluation year, with the cells whose raw reading is
0 and the EX columns that read 0 in the whole evaluation year (D47), and the cells with a positive raw reading (the
cells E^del-col is scored on, D48).
D48: the evaluation (MASE) scale of every universe series per fold, from the fold's training years only (buildings:
M = 1 pairs; EX columns: valid raw pairs, D47 e; aggregates: Magg = 1 pairs of the non-EX members' raw sum). A series
whose scale is 0 (every training pair equal) is left out of MASE and counted; so is one without a pair.
Also the year range of the positive valid raw readings of every EX column (F35).
Folds (D58): "dev" (train 2014-2016, evaluate 2017), the test folds "A" (train 2014-2017, evaluate 2018-2019) and "B"
(train 2014-2019, evaluate 2020-2022). The yearly folds "2018" ... "2022" of D07/D43 (train 2014 .. Y-1) are kept as
rows (superseded for the runs by A and B; their counts are cited in results_summary). E^del counts are per evaluation
year, for A and B with the fold's universe.
Run from the repo root: python -E -P -X utf8 tools/nb4_universe.py   (about 1 min)
Writes results/nb4_forecast/universe_counts.csv, universe_series.csv.gz, guide_count_check.csv,
edel_split_counts.csv, eval_scale_status.csv, ex_column_positive_years.csv and universe_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import BN, BN_ROWS, ENTITIES, YEAR, load_energy   # noqa: E402
from provenance import valid_raw                                # noqa: E402
import forecast as fc                                           # noqa: E402
import versions as vs                                           # noqa: E402

OUT = REPO / "results" / "nb4_forecast"
AGG = {"E": ["Total", "CN01", "CN02", "CN03", "CN04"], "C": ["Total", "CN01", "CN02", "CN03", "CN04"],
       "H": ["CN03", "Total"], "PV": ["CN03"]}
FOLDS = {"dev": (2014, 2016, (2017,)), **{str(y): (2014, y - 1, (y,)) for y in range(2018, 2023)},
         "A": (2014, 2017, (2018, 2019)), "B": (2014, 2019, (2020, 2021, 2022))}          # D58: A, B
VERS = ["V0", "V1", "V2", "V3"]
N_AGG = 5
raw = load_energy("raw")
pub = load_energy("published")

rows, series_rows, guide_rows, edel_rows, scale_rows, ex_rows = [], [], [], [], [], []


def scale_counts(fold, k, level, y, ok, tr, keep, names, ex_b) -> dict:
    """D48: the evaluation scale of the kept series in the fold's training years; non-ok series are listed."""
    s, n = fc.weekly_scale_parts(y, ok, tr)
    st = fc.scale_status(s, n)
    for i in np.flatnonzero(keep & (st != "ok")):
        scale_rows.append(dict(fold=fold, variable=k, level=level, series=names[i], ex=bool(ex_b[i]),
                               status=str(st[i]), pairs=int(n[i])))
    return dict(eval_scale_zero=int((keep & (st == "zero")).sum()),
                eval_scale_no_pairs=int((keep & (st == "no_pairs")).sum()))
YEARS = sorted(set(int(y) for y in YEAR))
for k in AGG:
    rb = raw[k][BN_ROWS]
    pb = pub[k][BN_ROWS]
    v = valid_raw(rb)
    with np.errstate(invalid="ignore"):
        pos_raw = v & (rb > 0)
        pos_pub = (pb > 0)
    fl = np.load(REPO / "data" / "versions" / "flags" / f"{k}.npz")
    m, ex = fl["m"], fl["EX"]
    ok = {}
    for V in VERS:
        d = vs.load_version(V, k)
        x = np.asarray(d["value"], float)
        if V == "V0":
            ok[V] = ~np.isnan(x) & (x != -1)
        else:
            ok[V] = (d["status"] == vs.PRESENT) & ~np.isnan(x)
    # guide count check (whole period and the first fold's training years)
    for span, sel in (("2014-2022", np.ones_like(YEAR, bool)), ("2014-2016", (YEAR >= 2014) & (YEAR <= 2016))):
        guide_rows.append(dict(variable=k, years=span,
                               raw_valid_any=int((v & sel).any(1).sum()),
                               raw_positive_valid=int((pos_raw & sel).any(1).sum()),
                               published_not_minus1=int(((pb != -1) & ~np.isnan(pb) & sel).any(1).sum()),
                               published_positive=int((pos_pub & sel).any(1).sum()),
                               ex_columns=int(ex.sum())))
    ex_b = ex.astype(bool)
    del4 = (m == 4)
    M, Magg = fl["M"], fl["Magg"]
    ok_eval = M.copy()
    ok_eval[ex_b] = v[ex_b]                                    # D47 e: an EX column has no M = 1 cell
    aidx = [vs.AGGS.index(a) for a in AGG[k]]
    asum = np.zeros((len(aidx), rb.shape[1]))
    for j, a in enumerate(AGG[k]):
        r_ = vs.aggregate_rows(a, ex_b)
        asum[j] = np.where(v[r_], rb[r_], 0.0).sum(0)
    # F35 / D48: year range of the positive valid raw readings of every EX column
    for i in np.flatnonzero(ex_b):
        yrs = YEAR[pos_raw[i]]
        ex_rows.append(dict(variable=k, series=BN[i],
                            first_positive_year=int(yrs.min()) if len(yrs) else None,
                            last_positive_year=int(yrs.max()) if len(yrs) else None,
                            positive_hours=int(pos_raw[i].sum()),
                            max_raw=float(np.nanmax(np.where(v[i], rb[i], np.nan))) if v[i].any() else np.nan,
                            q75_valid_raw=float(np.quantile(rb[i][v[i]], 0.75)) if v[i].any() else np.nan,
                            **{f"positive_hours_{y}": int((pos_raw[i] & (YEAR == y)).sum()) for y in YEARS}))
    for fold, (y0, y1, eys) in FOLDS.items():
        tr = (YEAR >= y0) & (YEAR <= y1)
        ye = eys[0] if len(eys) == 1 else f"{eys[0]}-{eys[-1]}"
        uni = (pos_raw & tr).any(1)
        pres = {V: (ok[V][N_AGG:] & tr).any(1) & uni for V in VERS}
        rows.append(dict(fold=fold, train_years=f"{y0}-{y1}", eval_year=ye, variable=k, level="building",
                         universe=int(uni.sum()), ex_in_universe=int((uni & ex_b).sum()),
                         **{f"present_{V}": int(pres[V].sum()) for V in VERS},
                         common_V0_V1=int((pres["V0"] & pres["V1"]).sum()),
                         common_V0_V1_V2=int((pres["V0"] & pres["V1"] & pres["V2"]).sum()),
                         common_V0_V1_V2_V3=int(np.logical_and.reduce([pres[V] for V in VERS]).sum()),
                         common_V1_V2=int((pres["V1"] & pres["V2"]).sum()),
                         ex_present_V0=int((pres["V0"] & ex_b).sum()), ex_present_V1=int((pres["V1"] & ex_b).sum()),
                         ex_present_V2=int((pres["V2"] & ex_b).sum()), ex_present_V3=int((pres["V3"] & ex_b).sum()),
                         **scale_counts(fold, k, "building", rb, ok_eval, tr, uni, list(BN), ex_b)))
        for i in np.flatnonzero(uni):
            series_rows.append(dict(fold=fold, variable=k, level="building", series=BN[i], ex=bool(ex_b[i]),
                                    **{f"in_{V}": bool(pres[V][i]) for V in VERS}))
        # aggregates
        names = AGG[k]
        idx = [ENTITIES.index(a) for a in names]
        n_tr = int(tr.sum())
        apres = {}
        for V in VERS:
            cnt = ok[V][idx][:, tr].sum(1)
            apres[V] = (cnt >= 0.5 * n_tr) if V in ("V1", "V3") else (cnt > 0)
        rows.append(dict(fold=fold, train_years=f"{y0}-{y1}", eval_year=ye, variable=k, level="aggregate",
                         universe=len(names), ex_in_universe=0,
                         **{f"present_{V}": int(apres[V].sum()) for V in VERS},
                         common_V0_V1=int((apres["V0"] & apres["V1"]).sum()),
                         common_V0_V1_V2=int((apres["V0"] & apres["V1"] & apres["V2"]).sum()),
                         common_V0_V1_V2_V3=int(np.logical_and.reduce([apres[V] for V in VERS]).sum()),
                         common_V1_V2=int((apres["V1"] & apres["V2"]).sum()),
                         **scale_counts(fold, k, "aggregate", asum, Magg[aidx], tr, np.ones(len(names), bool), names,
                                        np.zeros(len(names), bool))))
        for j, a in enumerate(names):
            series_rows.append(dict(fold=fold, variable=k, level="aggregate", series=a, ex=False,
                                    **{f"in_{V}": bool(apres[V][j]) for V in VERS}))
        # E^del split per evaluation year (truth = valid raw reading)
        for ye1 in eys:
            ev = YEAR == ye1
            col = del4 & ev[None, :] & v & ex_b[:, None]
            cell = del4 & ev[None, :] & v & ~ex_b[:, None]
            edel_rows.append(dict(fold=fold, eval_year=ye1, variable=k,
                                  del_col_cells=int(col.sum()), del_col_buildings=int(col.any(1).sum()),
                                  del_col_cells_in_universe=int((col & uni[:, None]).sum()),
                                  del_col_buildings_in_universe=int((col & uni[:, None]).any(1).sum()),
                                  del_col_cells_in_universe_zero=int((col & uni[:, None] & (rb == 0)).sum()),
                                  del_col_cells_in_universe_positive=int((col & uni[:, None] & (rb > 0)).sum()),
                                  del_col_buildings_in_universe_positive=int((col & uni[:, None] & (rb > 0)).any(1).sum()),
                                  del_col_buildings_in_universe_all_zero=int(
                                      ((col & uni[:, None]).any(1) & ~(col & uni[:, None] & (rb != 0)).any(1)).sum()),
                                  del_col_max_in_universe=float(np.nanmax(np.where(col & uni[:, None], rb, np.nan)))
                                  if (col & uni[:, None]).any() else np.nan,
                                  del_cell_cells=int(cell.sum()), del_cell_buildings=int(cell.any(1).sum()),
                                  del_cell_in_universe=int((cell & uni[:, None]).sum()),
                                  del_cell_buildings_in_universe=int((cell & uni[:, None]).any(1).sum()),
                                  del_cell_in_universe_zero=int((cell & uni[:, None] & (rb == 0)).sum()),
                                  **{f"ex_columns_with_value_{V}": int((ok[V][N_AGG:][ex_b] & ev).any(1).sum())
                                     for V in VERS}))

U = pd.DataFrame(rows)
pd.DataFrame(scale_rows).to_csv(OUT / "eval_scale_status.csv", index=False)
EXY = pd.DataFrame(ex_rows).astype({"first_positive_year": "Int64", "last_positive_year": "Int64"})
EXY.to_csv(OUT / "ex_column_positive_years.csv", index=False)
U.to_csv(OUT / "universe_counts.csv", index=False)
pd.DataFrame(series_rows).to_csv(OUT / "universe_series.csv.gz", index=False,
                                    compression={"method": "gzip", "mtime": 0})   # same bytes on re-run
GC = pd.DataFrame(guide_rows)
GC.to_csv(OUT / "guide_count_check.csv", index=False)
ED = pd.DataFrame(edel_rows)
ED.to_csv(OUT / "edel_split_counts.csv", index=False)
checks = dict(
    ex_absent_from_V0=bool((ED.ex_columns_with_value_V0 == 0).all()),                  # D47
    ex_in_universe_present_in_V1_V2_V3=bool(all(
        (U.query("level == 'building'")[f"ex_present_{V}"] == U.query("level == 'building'").ex_in_universe).all()
        for V in ("V1", "V2", "V3"))),
    universe_contains_present=bool((U[[f"present_{V}" for V in VERS]].max(1) <= U.universe).all()),
    del_col_zero_plus_positive_equals_cells=bool((ED.del_col_cells_in_universe_zero
                                                  + ED.del_col_cells_in_universe_positive
                                                  == ED.del_col_cells_in_universe).all()),            # D48
    ex_positive_hours_add_up=bool((EXY[[c for c in EXY if c.startswith("positive_hours_")]].sum(1)
                                   == EXY.positive_hours).all()),
)
summary = dict(definition="D43: buildings with a positive valid raw reading in the fold's training years; same for "
                          "every version; comparisons use the series present in all compared versions; D47: EX "
                          "buildings present in V1-V3 (code 4 readings kept), absent from V0",
               aggregate_rule="V1 and V3: the D20 fold rule (>= 50 % of training hours present); V0 and V2: any",
               eval_scale_rule="D48: the MASE scale from the fold's training years (M = 1 pairs; EX: valid raw pairs, "
                               "D47 e; aggregates: Magg = 1 pairs); a series with scale 0 or no pair is left out of "
                               "MASE and counted (eval_scale_status.csv)",
               checks=checks)
(OUT / "universe_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
pd.set_option("display.width", 200)
print(U.to_string(index=False))
print(GC.to_string(index=False))
print(ED.to_string(index=False))
print(checks)
