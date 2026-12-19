"""D40 b, D44: the fixed search subsets, written once before the NB4 grid. Buildings: a fixed 30 % subset per variable
(NumPy seed 38). Aggregates: every aggregate series of the variable (D44).

Universe per variable (guide §8, Tier A/B): buildings with at least one positive valid raw reading (v = 1, > 0) in the
development training years 2014-2016 (a series without one cannot be trained on the development fold; a column of
zeros has no load to forecast), and the aggregate series
of guide §8 (Electricity and Cooling: Total, CN01-CN04; Heat: CN03, Total; PV: CN03). Raw-based, so the subset is the
same for every training version; at run time it is intersected with each comparison's scope (members outside the
scope are dropped, not replaced, and counted).
Run from the repo root: python -E -P -X utf8 tools/nb4_search_subsets.py   (a few seconds)
Writes results/nb4_forecast/search_subsets.csv (variable, level, universe, subset_size, series, in_subset).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import load_energy, BN, BN_ROWS, YEAR      # noqa: E402
from provenance import valid_raw                         # noqa: E402
import forecast as fc                                    # noqa: E402

AGG = {"E": ["Total", "CN01", "CN02", "CN03", "CN04"], "C": ["Total", "CN01", "CN02", "CN03", "CN04"],
       "H": ["CN03", "Total"], "PV": ["CN03"]}
TRAIN = (YEAR >= 2014) & (YEAR <= 2016)
raw = load_energy("raw")
rows = []
for k, aggs in AGG.items():
    rb = raw[k][BN_ROWS]
    with np.errstate(invalid="ignore"):
        pos = valid_raw(rb) & (rb > 0) & TRAIN[None, :]
    bld = [b for b, ok in zip(BN, pos.any(1)) if ok]
    for lvl, names in (("building", bld), ("aggregate", aggs)):
        sub = set(fc.search_subset(names)) if lvl == "building" else set(names)   # D44: aggregates use all
        rows += [dict(variable=k, level=lvl, universe=len(names), subset_size=len(sub), series=s, in_subset=s in sub)
                 for s in sorted(names)]
out = pd.DataFrame(rows)
out.to_csv(REPO / "results" / "nb4_forecast" / "search_subsets.csv", index=False)
print(out.groupby(["variable", "level"]).agg(universe=("universe", "first"), subset=("in_subset", "sum")))
