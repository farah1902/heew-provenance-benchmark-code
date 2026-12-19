"""C-BDG2 gate (D22, D25): run our C-BDG2 (`src/cbdg2.py`; S-H-ESD outliers only, D23; no guard, D28) on BDG2's
raw meters and compare with BDG2's released cleaned meters (Zenodo v1.0, D12).

Variants compared with the released `<meter>_cleaned.csv`:
  cbdg2            : C-BDG2 (the cleaner used for V3, NB3 and NB6)
  documented_zeros : BDG2's documented zero rules alone (notebook 10; every Electricity zero, other meters cnt > 24)
  documented_both  : documented zero rules + C-BDG2 (the procedure as notebook 10 describes it)
A cell agrees when both files are NaN, or both hold the same value (|diff| <= 1e-9 * max(1, |value|)).

Gate (D25, stated before the rerun): on the columns the release cleaned (every column except the 140 in
results/cbdg2_check/release_uncleaned_columns.csv), for the cbdg2 variant, >= 99.5 % of the cells with a raw value agree
and >= 97 % of the release's removals are found; per meter type and pooled; passes when every meter type passes.

Also, for information only (not the gate), the residual sensitivity of D28: the same table on the cleaned columns
whose S-H-ESD residual is at rounding level (MAD 0 at the reading precision; the former D24 condition) and on the
other cleaned columns (gate_by_column_kind.csv), with the columns, extra and missed cells of each kind.

Output: results/cbdg2_check/agreement.csv, gate.csv, gate_by_column_kind.csv, removed_cells.csv, column_mismatch.csv,
summary.json.
Run from the repository root (about 6 min with 7 workers):  python -E -P -X utf8 tools/check_cbdg2.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import cbdg2  # noqa: E402

ROOT = REPO / "data" / "raw" / "bdg2" / "v1.0"
OUT = REPO / "results" / "cbdg2_check"
METERS = ["electricity", "chilledwater", "gas", "hotwater", "irrigation", "solar", "steam", "water"]


def release_dir() -> Path:
    d = [p for p in ROOT.iterdir() if p.is_dir()]
    if len(d) != 1:
        sys.exit("expected one folder in data/raw/bdg2/v1.0 (run tools/get_data.py --bdg2-only)")
    return d[0]


def same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = np.isnan(a), np.isnan(b)
    with np.errstate(invalid="ignore"):
        eq = np.abs(a - b) <= 1e-9 * np.maximum(1.0, np.abs(b))
    return (na & nb) | (~na & ~nb & eq)


AGREE_MIN, FOUND_MIN = 99.5, 97.0


def row_stats(meter, variant, scope, R, Crel, mask, cols_sel):
    R, Crel, mask = R[cols_sel], Crel[cols_sel], mask[cols_sel]
    has = ~np.isnan(R)
    rel_removed = has & np.isnan(Crel)
    ours = R.copy()
    ours[mask] = np.nan
    ag = same(ours, Crel)
    our_removed = has & mask
    tp = int((our_removed & rel_removed).sum())
    return dict(meter=meter, variant=variant, scope=scope, columns=int(R.shape[0]), raw_values=int(has.sum()),
                agree_raw_value_cells=int(ag[has].sum()), agree_raw_value_cells_pct=100 * ag[has].mean(),
                release_removed=int(rel_removed.sum()), ours_removed=int(our_removed.sum()), removed_in_both=tp,
                release_removals_found_pct=100 * tp / rel_removed.sum() if rel_removed.sum() else 100.0,
                removed_only_release=int((rel_removed & ~our_removed).sum()),
                removed_only_ours=int((our_removed & ~rel_removed).sum()), columns_identical=int(ag.all(1).sum()))


def main() -> int:
    t0 = time.time()
    rel = release_dir()
    OUT.mkdir(parents=True, exist_ok=True)
    unc = pd.read_csv(OUT / "release_uncleaned_columns.csv")
    rows, rem_rows, col_rows, status_rows = [], [], [], []
    for meter in METERS:
        t1 = time.time()
        raw = pd.read_csv(rel / "data" / "meters" / "raw" / f"{meter}.csv")
        cln = pd.read_csv(rel / "data" / "meters" / "cleaned" / f"{meter}_cleaned.csv")
        assert list(raw.columns) == list(cln.columns) and (raw.timestamp == cln.timestamp).all()
        t_ns = pd.to_datetime(raw.timestamp, format="%Y-%m-%d %H:%M:%S").values.astype("datetime64[ns]").astype(np.int64)
        R = raw.iloc[:, 1:].to_numpy(float).T                     # (n_columns, n_hours)
        Crel = cln.iloc[:, 1:].to_numpy(float).T
        names = np.array(raw.columns[1:])
        res = cbdg2.clean_matrix(R, meter, t_ns)
        rs, rl, cap = res["removed"], res["rounding_level"], res["at_cap"]
        rz = cbdg2.documented_zero_rules(R, meter)
        cleaned = ~np.isin(names, unc.column[unc.meter == meter].values)
        every = np.ones(len(names), bool)
        for name, mask in {"cbdg2": rs, "documented_zeros": rz, "documented_both": rz | rs}.items():
            rows.append(row_stats(meter, name, "all_columns", R, Crel, mask, every))
            rows.append(row_stats(meter, name, "release_cleaned_columns", R, Crel, mask, cleaned))
            rows.append(row_stats(meter, name, "release_cleaned_rounding_level_columns", R, Crel, mask, cleaned & rl))
            rows.append(row_stats(meter, name, "release_cleaned_other_columns", R, Crel, mask, cleaned & ~rl))
        has = ~np.isnan(R)
        rel_removed = has & np.isnan(Crel)
        ours = R.copy()
        ours[rs] = np.nan
        ag = same(ours, Crel)
        for i in np.flatnonzero(~ag.all(1)):
            col_rows.append(dict(meter=meter, column=names[i], release_cleaned=bool(cleaned[i]),
                                 raw_values=int(has[i].sum()), release_removed=int(rel_removed[i].sum()),
                                 ours_removed=int((has[i] & rs[i]).sum()),
                                 only_release=int((rel_removed[i] & ~rs[i]).sum()),
                                 only_ours=int((has[i] & rs[i] & ~rel_removed[i]).sum()), shesd_status=res["status"][i],
                                 rounding_level=bool(rl[i]), at_cap=bool(cap[i]), cap=int(res["cap"][i])))
        rem_rows.append(dict(meter=meter, release_removed=int(rel_removed.sum()),
                             release_removed_zeros=int((rel_removed & (R == 0)).sum()),
                             release_zeros_kept=int((~np.isnan(Crel) & (Crel == 0)).sum()),
                             release_values_changed=int((has & ~np.isnan(Crel) & ~same(R, Crel)).sum()),
                             release_values_added=int((~has & ~np.isnan(Crel)).sum())))
        st = pd.Series(res["status"]).value_counts().to_dict()
        rel_at_cap = (rel_removed.sum(1) >= res["cap"]) & (res["cap"] > 0)
        status_rows.append(dict(meter=meter, columns=len(names), rounding_level_columns=int(rl.sum()),
                                rounding_level_columns_release_cleaned=int((rl & cleaned).sum()),
                                rounding_level_columns_ours_at_cap=int((rl & cap).sum()),
                                rounding_level_cleaned_columns_release_at_cap=int((rl & cleaned & rel_at_cap).sum()),
                                release_removals_in_rounding_level_cleaned_columns=int(rel_removed[rl & cleaned].sum()),
                                **{f"shesd_{k}": int(v) for k, v in st.items()}))
        print(f"{meter}: {R.shape[0]} columns, {round(time.time() - t1)} s", flush=True)
    A = pd.DataFrame(rows)
    A.round(4).to_csv(OUT / "agreement.csv", index=False)
    def gate_table(scope):
        g = A[(A.variant == "cbdg2") & (A.scope == scope)].copy()
        pooled = g.sum(numeric_only=True)
        pooled_row = dict(meter="all", columns=int(pooled.columns), raw_values=int(pooled.raw_values),
                          agree_raw_value_cells_pct=100 * pooled.agree_raw_value_cells / pooled.raw_values,
                          release_removed=int(pooled.release_removed), removed_in_both=int(pooled.removed_in_both),
                          release_removals_found_pct=100 * pooled.removed_in_both / pooled.release_removed,
                          ours_removed=int(pooled.ours_removed))
        G = pd.concat([g[list(pooled_row)], pd.DataFrame([pooled_row])], ignore_index=True)
        G["agree_ok"] = G.agree_raw_value_cells_pct >= AGREE_MIN
        G["found_ok"] = G.release_removals_found_pct >= FOUND_MIN
        G["passes"] = G.agree_ok & G.found_ok
        return G

    G = gate_table("release_cleaned_columns")
    G.round(4).to_csv(OUT / "gate.csv", index=False)
    GK = pd.concat([gate_table(sc).assign(kind=sc.replace("release_cleaned_", "").replace("_columns", ""))
                    for sc in ("release_cleaned_rounding_level_columns", "release_cleaned_other_columns")],
                   ignore_index=True)                            # informational, not the D25 gate (D28 residual)
    GK.round(4).to_csv(OUT / "gate_by_column_kind.csv", index=False)
    sub = A[(A.variant == "cbdg2")]
    CM = pd.DataFrame(col_rows)
    cmc = CM[CM.release_cleaned]
    residual = {}
    for kind in ("rounding_level", "other"):
        r = sub[sub.scope == f"release_cleaned_{kind}_columns"]
        residual[kind] = dict(columns=int(r["columns"].sum()),
                              columns_differing=int((cmc.rounding_level == (kind == "rounding_level")).sum()),
                              release_removed=int(r.release_removed.sum()), ours_removed=int(r.ours_removed.sum()),
                              extra_cells=int(r.removed_only_ours.sum()), missed_cells=int(r.removed_only_release.sum()))
    gate_pass = bool(G[G.meter != "all"].passes.all())
    pd.DataFrame(rem_rows).to_csv(OUT / "removed_cells.csv", index=False)
    CM.to_csv(OUT / "column_mismatch.csv", index=False)
    z = ROOT.parent / "building-data-genome-project-2-v1.0.zip"
    md5 = hashlib.md5(z.read_bytes()).hexdigest() if z.exists() else None
    best = A[A.scope == "all_columns"]
    best = best.loc[best.groupby("meter").agree_raw_value_cells_pct.idxmax(), ["meter", "variant"]]
    S = dict(release=rel.name, zip_md5=md5, zip_md5_ok=md5 == "44393dc4cf61e84dec105e955368c890",
             runtime_s=round(time.time() - t0, 1), gate=dict(agree_min_pct=AGREE_MIN, found_min_pct=FOUND_MIN,
                                                            excluded_columns=int(len(unc)), passes=gate_pass,
                                                            pooled_passes=bool(G[G.meter == "all"].passes.iloc[0])),
             numeric_path=dict(dtype="float64", stl="closed-form periodic robust STL (versions.stl_periodic)",
                               esd="numpy median/MAD, scipy.stats.t.ppf", numpy=np.__version__,
                               scipy=__import__("scipy").__version__, pandas=pd.__version__),
             shesd_status=status_rows, residual_D28_cleaned_columns=residual,
             best_variant_per_meter=dict(zip(best.meter, best.variant)),
             gate_table=G.round(4).to_dict("records"),
             by_column_kind_informational=GK.round(4).to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8")
    print(G.round(3).to_string(index=False))
    print("gate passes:", gate_pass)
    print("informational (D28 residual), by column kind:")
    print(GK.round(3).to_string(index=False))
    print(json.dumps(residual))
    print(pd.DataFrame(status_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
