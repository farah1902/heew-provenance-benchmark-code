"""Causes of the differences between our C-BDG2 and BDG2's released cleaned meters (D22 gate; run after
tools/check_cbdg2.py).

Each column listed in results/cbdg2_check/column_mismatch.csv (C-BDG2 vs the release) gets one cause:
  release_uncleaned  : one of the 140 columns the release left uncleaned (D25; excluded from the gate);
  rounding_level     : the residual's MAD is 0 at the column's reading precision (the former D24 condition; D28 keeps
                       the column cleaned as in R, so rounding decides which cells the ESD removes);
  degenerate_mad     : the residual's MAD is < 1e-6 x the series' standard deviation but not 0 at the reading
                       precision;
  margin             : an ordinary series; the two sets differ by a few cells at the edge of the detection.
Also, per site and meter: columns, columns with any release removal, columns of the first kind.

Output: results/cbdg2_check/mismatch_causes.csv, mismatch_sites.csv, release_columns.csv, mismatch_summary.json.
Run from the repository root (about 3 min):  python -E -P -X utf8 tools/diagnose_cbdg2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import cbdg2  # noqa: E402
from versions import stl_periodic  # noqa: E402

ROOT = REPO / "data" / "raw" / "bdg2" / "v1.0"
OUT = REPO / "results" / "cbdg2_check"
METERS = ["electricity", "chilledwater", "gas", "hotwater", "irrigation", "solar", "steam", "water"]
MAD_REL = 1e-6


def main() -> int:
    rel = [p for p in ROOT.iterdir() if p.is_dir()][0]
    cm = pd.read_csv(OUT / "column_mismatch.csv")
    cols, sites = [], []
    for meter in METERS:
        raw = pd.read_csv(rel / "data" / "meters" / "raw" / f"{meter}.csv")
        cln = pd.read_csv(rel / "data" / "meters" / "cleaned" / f"{meter}_cleaned.csv")
        t = pd.to_datetime(raw.timestamp, format="%Y-%m-%d %H:%M:%S").values.astype("datetime64[ns]").astype(np.int64)
        R, C = raw.iloc[:, 1:].to_numpy(float), cln.iloc[:, 1:].to_numpy(float)
        rel_removed = (~np.isnan(R) & np.isnan(C)).sum(0)
        names = list(raw.columns[1:])
        g = cm[cm.meter == meter].set_index("column")
        for j, col in enumerate(names):
            x = R[:, j]
            keep = ~np.isnan(x)
            row = dict(meter=meter, site=col.split("_")[0], column=col, release_removed=int(rel_removed[j]),
                       first_reading=raw.timestamp[np.flatnonzero(keep)[0]] if keep.any() else "")
            sites.append(dict(row, mismatch=col in g.index))
            if col not in g.index:
                continue
            xs = x[keep]
            s, _ = stl_periodic(xs, cbdg2._period(t[keep]))
            res = xs - s - np.median(xs)
            mad = 1.4826 * np.median(np.abs(res - np.median(res)))
            vals, cnts = np.unique(xs, return_counts=True)
            mad_rel = mad / np.std(xs) if np.std(xs) > 0 else 0.0
            cause = ("release_uncleaned" if not g.loc[col, "release_cleaned"] else
                     "rounding_level" if g.loc[col, "rounding_level"] else
                     "degenerate_mad" if mad_rel < MAD_REL else "margin")
            cols.append(dict(row, n=int(keep.sum()), ours_removed=int(g.loc[col, "ours_removed"]),
                             only_release=int(g.loc[col, "only_release"]), only_ours=int(g.loc[col, "only_ours"]),
                             ours_at_cap=bool(g.loc[col, "at_cap"]),
                             release_at_cap=bool(g.loc[col, "cap"] > 0 and rel_removed[j] >= g.loc[col, "cap"]),
                             mode_share=round(cnts.max() / len(xs), 6), mode_value=float(vals[cnts.argmax()]),
                             mad_rel=float(mad_rel), cause=cause))
        print(meter, flush=True)
    D, S = pd.DataFrame(cols), pd.DataFrame(sites)
    D.to_csv(OUT / "mismatch_causes.csv", index=False)
    none = set(zip(D.meter[D.cause == "release_uncleaned"], D.column[D.cause == "release_uncleaned"]))
    S["release_no_removal_ours_some"] = [(m, c) in none for m, c in zip(S.meter, S.column)]
    T = (S.groupby(["site", "meter"])
         .agg(columns=("column", "size"), columns_with_release_removals=("release_removed", lambda s: int((s > 0).sum())),
              columns_release_none_ours_some=("release_no_removal_ours_some", "sum"))
         .reset_index())
    T.to_csv(OUT / "mismatch_sites.csv", index=False)
    S.to_csv(OUT / "release_columns.csv", index=False)
    late = S.first_reading > "2016-01-01 00:00:00"
    S["with_release_removals"] = S.release_removed > 0
    start = (S.assign(starts_after_2016_01_01=late)
             .groupby("starts_after_2016_01_01")
             .agg(columns=("column", "size"), with_release_removals=("with_release_removals", "sum"),
                  release_none_ours_some=("release_no_removal_ours_some", "sum")).reset_index())
    by = D.groupby("cause").agg(columns=("column", "size"), only_ours_cells=("only_ours", "sum"),
                                only_release_cells=("only_release", "sum"))
    summ = dict(mad_rel_threshold=MAD_REL, by_cause=by.reset_index().to_dict("records"),
                sites_with_no_release_removal=T.groupby("site").filter(
                    lambda d: d.columns_with_release_removals.sum() == 0).site.unique().tolist(),
                site_meters_with_no_release_removal=T[T.columns_with_release_removals == 0][["site", "meter", "columns"]]
                .to_dict("records"),
                by_first_reading=start.to_dict("records"))
    (OUT / "mismatch_summary.json").write_text(json.dumps(summ, indent=1, default=int), encoding="utf-8")
    print(by.to_string())
    print(json.dumps(summ["site_meters_with_no_release_removal"]))
    print(start.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
