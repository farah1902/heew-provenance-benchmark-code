"""F29: both cleaning pipelines on HEEW's mostly-zero columns (run after NB2; reads data/versions/V3 and the raw data).

Per HEEW building column with valid raw values, for each metered variable:
  HEEW's cleaning (TCCA, F14): theta = 5 * Q75 of the column as TCCA computes it (values <= -0.01 empty; a leading
    empty run set to -1 first). theta = 0 means every positive reading is treated as an outlier.
  C-BDG2 (V3, D23, D28): rounding_level (the S-H-ESD residual has MAD 0 at the column's reading precision), at_cap
    (S-H-ESD returned trunc(n * 0.02) anomalies), and what it removed there: removed cells, of which equal to 0, and
    of which among the column's highest values (value >= the column's (1 - cap/n) quantile).

BDG2 (release, Zenodo v1.0): for every raw meter column more than 50 % one value, the S-H-ESD residual is computed
(no ESD) to find the rounding-level columns; for those, the release's removals: count, at the 2 % cap, equal to 0,
among the column's highest values. Columns at most 50 % one value are not checked (F28: every guarded differing column
was more than 50 % one value); the count found is compared with tools/check_cbdg2.py's.

Output: results/mostly_zero/columns.csv (one row per HEEW column with valid raw values), bdg2_columns.csv (BDG2 columns
more than 50 % one value), summary.json.
Run from the repository root (about 3 min):  python -E -P -X utf8 tools/mostly_zero_columns.py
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
import tcca  # noqa: E402
import versions as vs  # noqa: E402
from heew_io import BN, BN_ROWS, load_energy  # noqa: E402
from provenance import valid_raw  # noqa: E402

OUT = REPO / "results" / "mostly_zero"
BDG2 = REPO / "data" / "raw" / "bdg2" / "v1.0"
METERS = ["electricity", "chilledwater", "gas", "hotwater", "irrigation", "solar", "steam", "water"]
NAMES = {"E": "Electricity", "PV": "PV", "C": "Cooling", "H": "Heat"}


def tcca_theta(raw: np.ndarray) -> float:
    """theta as tcca_column computes it, without the fill loop."""
    x = np.array(raw, float)
    x[x <= -0.01] = np.nan
    nan = np.isnan(x)
    if nan.all():
        return np.nan
    if nan[0]:
        x[:int(np.flatnonzero(~nan)[0])] = -1.0
    return float(np.percentile(x[~np.isnan(x)], 75) * tcca.MU)


def bdg2_columns() -> pd.DataFrame:
    from versions import stl_periodic
    rel = [p for p in BDG2.iterdir() if p.is_dir()][0]
    unc = pd.read_csv(REPO / "results" / "cbdg2_check" / "release_uncleaned_columns.csv")
    rows = []
    for meter in METERS:
        raw = pd.read_csv(rel / "data" / "meters" / "raw" / f"{meter}.csv")
        cln = pd.read_csv(rel / "data" / "meters" / "cleaned" / f"{meter}_cleaned.csv")
        t = pd.to_datetime(raw.timestamp, format="%Y-%m-%d %H:%M:%S").values.astype("datetime64[ns]").astype(np.int64)
        R, C = raw.iloc[:, 1:].to_numpy(float), cln.iloc[:, 1:].to_numpy(float)
        unc_m = set(unc.column[unc.meter == meter])
        for j, col in enumerate(raw.columns[1:]):
            keep = ~np.isnan(R[:, j])
            xs = R[keep, j]
            n = len(xs)
            if n == 0:
                continue
            vals, cnt = np.unique(xs, return_counts=True)
            if cnt.max() / n <= 0.5:
                continue
            period = cbdg2._period(t[keep])
            cap = int(np.trunc(n * cbdg2.MAX_ANOMS)) if n > 2 * period else 0
            if cap == 0:
                rlev = False
            else:
                s_, _ = stl_periodic(xs, period)
                rlev = cbdg2.rounding_level(xs, xs - s_ - np.median(xs))
            rem = keep & np.isnan(C[:, j])
            rv = R[rem, j]
            top = np.quantile(xs, 1 - cap / n) if cap else np.inf
            rows.append(dict(meter=meter, column=col, release_cleaned=col not in unc_m, n=n, cap=cap,
                             mode_value=float(vals[cnt.argmax()]), mode_share=float(cnt.max() / n),
                             rounding_level=bool(rlev), release_removed=int(rem.sum()),
                             release_removed_zero=int((rv == 0).sum()), release_removed_in_top_cap=int((rv >= top).sum())))
        print(meter, flush=True)
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_energy("raw")
    rows = []
    for k in vs.METERED:
        rb = raw[k][BN_ROWS]
        v3 = vs.load_version("V3", k)
        rs, rl, ac = v3["removed_shesd"], v3["shesd_rounding_level"], v3["shesd_at_cap"]
        x = np.where(valid_raw(rb), rb, np.nan)
        for i in np.flatnonzero(~np.isnan(x).all(1)):
            xi = x[i][~np.isnan(x[i])]
            n = len(xi)
            cap = int(np.trunc(n * 0.02))
            vals, cnt = np.unique(xi, return_counts=True)
            rem = x[i][rs[i]]
            top = np.quantile(xi, 1 - cap / n) if cap else np.inf
            th = tcca_theta(rb[i])
            rows.append(dict(variable=NAMES[k], building=BN[i], n=n, zero_share=float(np.mean(xi == 0)),
                             mode_value=float(vals[cnt.argmax()]), mode_share=float(cnt.max() / n),
                             tcca_theta=th, tcca_theta_zero=bool(th == 0),
                             tcca_positive_readings=int((xi > 0).sum()),
                             shesd_rounding_level=bool(rl[i]), shesd_at_cap=bool(ac[i]), shesd_cap=cap,
                             shesd_removed=int(rs[i].sum()), shesd_removed_zero=int((rem == 0).sum()),
                             shesd_removed_in_top_cap=int((rem >= top).sum())))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "columns.csv", index=False)
    summ = []
    for var, d in D.groupby("variable", sort=False):
        rl, th = d.shesd_rounding_level, d.tcca_theta_zero
        r = d[rl]
        summ.append(dict(variable=var, columns_with_raw_values=len(d),
                         tcca_theta_zero_columns=int(th.sum()),
                         tcca_theta_zero_positive_readings=int(d.tcca_positive_readings[th].sum()),
                         shesd_rounding_level_columns=int(rl.sum()),
                         shesd_rounding_level_at_cap_columns=int((rl & d.shesd_at_cap).sum()),
                         both_theta_zero_and_rounding_level=int((rl & th).sum()),
                         shesd_removed_in_rounding_level_columns=int(r.shesd_removed.sum()),
                         shesd_removed_zero_in_rounding_level_columns=int(r.shesd_removed_zero.sum()),
                         shesd_removed_in_top_cap_in_rounding_level_columns=int(r.shesd_removed_in_top_cap.sum()),
                         rounding_level_median_zero_share=float(r.zero_share.median()) if len(r) else np.nan,
                         rounding_level_median_mode_share=float(r.mode_share.median()) if len(r) else np.nan))
    S = pd.DataFrame(summ)
    B = bdg2_columns()
    B.to_csv(OUT / "bdg2_columns.csv", index=False)
    rl = B[B.rounding_level]
    bsum = []
    for meter, d in rl.groupby("meter", sort=False):
        bsum.append(dict(meter=meter, rounding_level_columns=len(d), release_cleaned=int(d.release_cleaned.sum()),
                         release_at_cap=int((d.release_removed >= d.cap)[d.release_cleaned & (d.cap > 0)].sum()),
                         release_removed=int(d.release_removed.sum()),
                         release_removed_zero=int(d.release_removed_zero.sum()),
                         release_removed_in_top_cap=int(d.release_removed_in_top_cap.sum())))
    BS = pd.DataFrame(bsum)
    tot = BS.sum(numeric_only=True).astype(int).to_dict()
    (OUT / "summary.json").write_text(json.dumps(dict(heew_per_variable=S.to_dict("records"),
                                                      bdg2_rounding_level_per_meter=BS.to_dict("records"),
                                                      bdg2_rounding_level_total=tot,
                                                      bdg2_columns_checked_mode_share_gt_0_5=int(len(B))),
                                                 indent=1, default=float), encoding="utf-8")
    print(S.T.to_string())
    print(BS.to_string(index=False))
    print(tot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
