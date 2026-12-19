"""D77 / F60: H2b and the training/input split per plausibility class of the replaced readings, from stored outputs only.

Inputs: results/nb5/test/plausibility/<class>/{A,B}/ (tools/nb5_analysis.py --rep-class <class> --levels building
--parts peaks,versions,decomposition; run by results/nb5/test/plausibility/run_classes.sh) and, as the reference "all"
(every scored replaced reading), the D60 files results/nb5/test/{A,B}/ restricted to buildings.
Writes results/nb5/test/plausibility/scores/:
  pe_by_class.csv       median PE on E^rep per class, fold, variable and version (building rows: model x horizon);
                        V0/V1 ratio; series (buildings) and cells
  pe_pooled.csv         per class and fold: median over building rows per version, V0/V1 ratio, rows where V0's PE is
                        more negative than V1's, buildings with cells
  h2b_by_class.csv      Wilcoxon V1-V0 and V2-V0 on PE, E^rep, buildings, whole fold: Holm re-applied within this row
                        set (class runs and the D60 reference alike, so the counts compare); expected / opposite / not
                        significant
  input_share_by_class.csv  LightGBM and Ridge: training and input parts of the E^rep effect (headline metric), median
                        input share
  reading.json          the reading fixed in advance in D77 (i)-(iii), per class and fold, and the numbers above

Run from the repository root (seconds):  python -E -P -X utf8 tools/d77_class_scores.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from nb4_scoring import holm  # noqa: E402

T5 = REPO / "results" / "nb5" / "test"
PL = T5 / "plausibility"
OUT = PL / "scores"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["all", "plausible", "implausible", "undetermined"]
FOLDS = ["A", "B"]
V3 = ["V0", "V1", "V2"]


def src(c: str, f: str) -> Path:
    return T5 / f if c == "all" else PL / c / f


def r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# cells per class (D77 classification; scored replaced readings of the fold) for the counts in reading (i)
cells = pd.read_csv(PL / "cells.csv.gz", usecols=["variable", "building", "cls", "scored", "fold"])
cells = cells[cells.scored & cells.fold.isin(FOLDS)]

pe_rows, pool_rows, h2b_rows, dec_rows, J = [], [], [], [], {}
for c in CLASSES:
    for f in FOLDS:
        d = src(c, f)
        pk = pd.read_csv(d / "peaks.csv")
        pk = pk[(pk.period == "fold") & (pk.set == "E_rep") & (pk.level == "building") & pk.version.isin(V3)]
        pk = pk[pk.cells > 0] if "cells" in pk else pk
        # by variable
        t = pk.pivot_table(index="variable", columns="version", values="PE_median", aggfunc="median")
        for v, x in t.iterrows():
            q = pk[pk.variable == v]
            pe_rows.append(dict(cls=c, fold=f, variable=v, **{ver: x.get(ver, np.nan) for ver in V3},
                                ratio_V0_V1=x.get("V0", np.nan) / x.get("V1", np.nan),
                                series=int(q.series.max()), cells=int(q.cells.max())))
        # pooled, and the row-wise comparison of reading (ii): rows = model x variable x horizon
        w = pk.pivot_table(index=["model", "variable", "horizon"], columns="version", values="PE_median")
        w = w.dropna(subset=["V0", "V1"]) if {"V0", "V1"} <= set(w.columns) else w.iloc[0:0]
        med = pk.groupby("version").PE_median.median()
        bld = (cells[(cells.cls == c) & (cells.fold == f)] if c != "all" else cells[cells.fold == f])
        pool_rows.append(dict(cls=c, fold=f, **{ver: med.get(ver, np.nan) for ver in V3},
                              ratio_V0_V1=med.get("V0", np.nan) / med.get("V1", np.nan),
                              rows=len(w), rows_V0_more_negative=int((w.V0 < w.V1).sum()) if len(w) else 0,
                              buildings=int(bld.building.nunique()),
                              series=int(bld.groupby("variable").building.nunique().sum()), readings=len(bld)))
        # H2b: Wilcoxon on PE, Holm re-applied within the same row set for every class
        vt = pd.read_csv(d / "version_tests.csv")
        vt = vt[(vt.period == "fold") & (vt.set == "E_rep") & (vt.metric == "PE") & (vt.level == "building")
                & vt.contrast.isin(["V1-V0", "V2-V0"]) & vt.p.notna()].copy()
        vt["p_holm_here"] = holm(vt.p.values) if len(vt) else []
        exp = vt.series_a_lower < vt.series / 2          # the reference-trained model's PE closer to 0 in most series
        sig = vt.p_holm_here < 0.05
        # per-series DM on MAE (Holm across the series of a row): the only test left when a row has <= 5 series (the
        # Wilcoxon needs more than 5); a = the reference-trained model (V1 or V2), b = V0
        dm = pd.read_csv(d / "version_tests.csv")
        dm = dm[(dm.period == "fold") & (dm.set == "E_rep") & (dm.metric == "MAE") & (dm.level == "building")
                & dm.contrast.isin(["V1-V0", "V2-V0"]) & (dm.series > 0)]
        h2b_rows.append(dict(cls=c, fold=f, rows=len(vt), expected=int((sig & exp).sum()),
                             opposite=int((sig & ~exp).sum()), not_significant=int((~sig).sum()),
                             same_sign_rows=int(exp.sum()), series_median=r(vt.series.median(), 1),
                             rows_with_series=len(dm), dm_series_tested=int(dm.dm_series_tested.sum()),
                             dm_reference_better=int(dm.dm_series_a_better.sum()),
                             dm_published_better=int(dm.dm_series_b_better.sum())))
        # training / input split (headline metric: MASE; PV daytime nMAE), LightGBM and Ridge
        fn = d / "decomposition.csv"
        if fn.exists():
            dc = pd.read_csv(fn)
            pv = (dc.variable == "PV") & (dc.subset == "daytime") & (dc.metric == "nMAE")
            ot = (dc.variable != "PV") & (dc.subset == "all") & (dc.metric == "MASE")
            dc = dc[(pv | ot) & (dc.period == "fold") & (dc.set == "E_rep") & (dc.level == "building")
                    & dc.model.isin(["lgbm", "ridge"])].copy()
            with np.errstate(invalid="ignore", divide="ignore"):
                dc["input_share"] = dc.input / dc.total
            for m, x in dc.groupby("model"):
                big = x[x.total.abs() > 0.05]
                dec_rows.append(dict(cls=c, fold=f, model=m, rows=len(x), total_median=r(x.total.median()),
                                     training_median=r(x.training.median()), input_median=r(x.input.median()),
                                     share_rows=len(big), input_share_median=r(big.input_share.median()),
                                     input_share_min=r(big.input_share.min()), input_share_max=r(big.input_share.max())))

PE, PO, H2, DE = (pd.DataFrame(x) for x in (pe_rows, pool_rows, h2b_rows, dec_rows))
PE.to_csv(OUT / "pe_by_class.csv", index=False)
PO.to_csv(OUT / "pe_pooled.csv", index=False)
H2.to_csv(OUT / "h2b_by_class.csv", index=False)
DE.to_csv(OUT / "input_share_by_class.csv", index=False)

# check: the "all" rows reproduce the D72 building medians (Fig 5 / Table 2)
a = PO[PO.cls == "all"].set_index("fold")
J["check_all_reproduces_D72"] = bool(np.allclose([a.V0.A, a.V1.A, a.V0.B, a.V1.B], [-19.20, -8.27, -17.01, -6.93],
                                                 atol=0.005))
assert J["check_all_reproduces_D72"], a

# the reading fixed in advance (D77): (i) >= 5 buildings with the class's scored replaced readings; (ii) V0's PE more
# negative than V1's in most rows; (iii) pooled V0/V1 ratio >= 1.4. Both folds must hold; (i) failing = cannot be told
J["reading"] = {}
for c in CLASSES[1:]:
    per = {}
    for f in FOLDS:
        p = PO[(PO.cls == c) & (PO.fold == f)].iloc[0]
        i_ = p.buildings >= 5
        ii = p.rows > 0 and p.rows_V0_more_negative > p.rows / 2
        iii = bool(np.isfinite(p.ratio_V0_V1) and p.ratio_V0_V1 >= 1.4)
        per[f] = dict(buildings=int(p.buildings), readings=int(p.readings), rows=int(p.rows),
                      rows_V0_more_negative=int(p.rows_V0_more_negative), ratio=r(p.ratio_V0_V1, 2),
                      i=bool(i_), ii=bool(ii), iii=iii,
                      answer=("cannot be told" if not i_ else "holds" if (ii and iii) else "does not hold"))
    ans = [per[f]["answer"] for f in FOLDS]
    per["overall"] = ("holds" if all(a_ == "holds" for a_ in ans) else
                      "does not hold" if "does not hold" in ans else "cannot be told")
    J["reading"][c] = per
J["pooled"] = PO.round(3).to_dict("records")
J["h2b"] = H2.to_dict("records")
J["input_share"] = DE.to_dict("records")
(OUT / "reading.json").write_text(json.dumps(J, indent=1, default=str), encoding="utf-8")
pd.set_option("display.width", 250)
print(PO.round(2).to_string()); print(H2.to_string()); print(DE.to_string())
print(json.dumps(J["reading"], indent=1))
