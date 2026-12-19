"""Counts of the evaluation set E^rep (D30) and of the VRR reference cells (D31) (run after NB2; reads data/versions/).

E^rep (building level) = code-3 cells (valid raw readings that HEEW replaced) minus the cells R5 removes; scored against
the raw value, reported apart from E^meas. Aggregate level, through the members (D30, our reading, like Magg of D20):
hours where every non-EX member is M = 1, E^rep or not installed, at least one member is E^rep, and the hour is not
G, B or C. Code: src/versions.py (rep_cells, rep_aggregate_hours).

Outputs (results/evaluation_sets/):
  erep_counts.csv   one row per variable x level (buildings; Total, CN01-CN04): code-3 cells, removed by R5, E^rep
                    cells or hours, and for information the overlaps with G/B/C hours and Z
  erep_by_year.csv  E^rep cells (buildings) and hours (aggregates) per year
  vrr_reference_counts.csv  VRR reference cells (D31: M = 1 or code 3, minus R5, minus G/B/C hours) per variable,
                    split into M = 1 and code 3; all years and 2014-2017
  summary.json
Run from the repository root (about 1 min):  python -E -P -X utf8 tools/evaluation_sets.py
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import versions as vs  # noqa: E402
from heew_io import YEAR  # noqa: E402

OUT = REPO / "results" / "evaluation_sets"
NAMES = {"E": "Electricity", "PV": "PV", "C": "Cooling", "H": "Heat"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hr = vs.load_version("flags", "hourly")
    gbc = hr["G"] | hr["B"] | hr["C"]
    rows, rows_y, rows_r = [], [], []
    for k in vs.METERED:
        f = vs.load_version("flags", k)
        r5 = vs.load_version("V2", k)["r5_outlier"]
        m, M, ni, ex = f["m"], f["M"], f["NI"], f["EX"]
        z = f["Z"][vs.N_AGG:]
        c3 = m == 3
        rep = vs.rep_cells(m, r5)
        agg = vs.rep_aggregate_hours(M, rep, ni, ex, gbc)
        rows.append(dict(variable=NAMES[k], level="buildings", code3_cells=int(c3.sum()), removed_by_R5=int((c3 & r5).sum()),
                         Erep=int(rep.sum()), buildings_with_Erep=int(rep.any(1).sum()),
                         Erep_at_GBC_hours=int((rep & gbc[None, :]).sum()), Erep_in_Z=int((rep & z).sum()),
                         Erep_EX_buildings=int(rep[ex].sum())))
        for j, a in enumerate(vs.AGGS):
            rows.append(dict(variable=NAMES[k], level=a, Erep=int(agg[j].sum()), Magg_hours=int(f["Magg"][j].sum())))
        ref = vs.reference_cells(M, m, r5, gbc)
        for years, sel in (("2014-2022", np.ones(len(YEAR), bool)), ("2014-2017", (YEAR >= 2014) & (YEAR <= 2017))):
            rr = ref[:, sel]
            rows_r.append(dict(variable=NAMES[k], years=years, reference_cells=int(rr.sum()),
                               M1_cells=int((rr & M[:, sel]).sum()), code3_cells=int((rr & (m[:, sel] == 3)).sum())))
        for y in range(2014, 2023):
            sel = YEAR == y
            rows_y.append(dict(variable=NAMES[k], year=y, buildings_cells=int(rep[:, sel].sum()),
                               **{f"{a}_hours": int(agg[j, sel].sum()) for j, a in enumerate(vs.AGGS)}))
    C = pd.DataFrame(rows)
    C = C.astype({c: "Int64" for c in C.columns if c not in ("variable", "level")})
    C.to_csv(OUT / "erep_counts.csv", index=False)
    Y = pd.DataFrame(rows_y)
    Y.to_csv(OUT / "erep_by_year.csv", index=False)
    R = pd.DataFrame(rows_r)
    R.to_csv(OUT / "vrr_reference_counts.csv", index=False)
    b = C[C.level == "buildings"]
    checks = dict(erep_inside_code3=bool((b.Erep == b.code3_cells - b.removed_by_R5).all()),
                  erep_not_in_EX_buildings=bool((b.Erep_EX_buildings == 0).all()),
                  by_year_sums_to_total=bool(Y.groupby("variable").buildings_cells.sum().reindex(b.variable).values.tolist()
                                             == b.Erep.tolist()),
                  reference_is_M1_plus_code3=bool((R.reference_cells == R.M1_cells + R.code3_cells).all()))
    S = dict(tool="tools/evaluation_sets.py", python=platform.python_version(), numpy=np.__version__,
             pandas=pd.__version__, definition="D30", checks=checks,
             erep_buildings=b.drop(columns="level").to_dict("records"),
             erep_aggregates=C[C.level != "buildings"][["variable", "level", "Erep", "Magg_hours"]].to_dict("records"),
             vrr_reference=R.to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=int), encoding="utf-8")
    print(C.to_string())
    print(Y.to_string())
    print(R.to_string())
    assert all(checks.values()), checks


if __name__ == "__main__":
    main()
