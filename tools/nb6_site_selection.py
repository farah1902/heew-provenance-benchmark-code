"""Site and meter selection and projection for D62 (PROPOSED): NB6, BDG2 transfer (guide §11, §15).

Reads only BDG2's Zenodo v1.0 raw and released cleaned meter files (D12) for electricity and chilled water, and the
HEEW fold-run times of LightGBM; no injection, no cleaner, no fit, no score.

A meter qualifies when it has a valid raw reading (present and >= 0) in >= 90 % of the hours of 2016 AND of 2017, and
a positive reading in each year. A site is selected when it has >= 10 qualifying meters of BOTH types (guide §11:
"sites with >= 10 buildings and full coverage"; both types so that each selected site, like HEEW's campus, has
electricity and cooling). Also listed: every site with >= 10 qualifying electricity meters (the wider alternative).

Writes results/nb6_bdg2/site_selection.csv (one row per meter type and site) and results/nb6_bdg2/plan.json.
Usage: python -E -P -X utf8 tools/nb6_site_selection.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "data" / "raw" / "bdg2" / "v1.0" / "buds-lab-building-data-genome-project-2-3d0cbaf" / "data"
OUT = ROOT / "results" / "nb6_bdg2"
RUNS = ROOT / "results" / "nb4_forecast" / "folds" / "runs"
COV, MIN_METERS = 0.90, 10
METERS = {"electricity": "E", "chilledwater": "C"}

meta = pd.read_csv(B / "metadata" / "metadata.csv").groupby("site_id").timezone.first()
rows, qual = [], {}
for meter in METERS:
    r = pd.read_csv(B / "meters" / "raw" / f"{meter}.csv", index_col=0, parse_dates=True)
    c = pd.read_csv(B / "meters" / "cleaned" / f"{meter}_cleaned.csv", index_col=0, parse_dates=True)
    assert len(r) == 17544 and r.index.equals(c.index) and list(r.columns) == list(c.columns)
    y = r.index.year
    ok = r.notna() & (r >= 0)
    q = (ok[y == 2016].mean() >= COV) & (ok[y == 2017].mean() >= COV) & (r[y == 2016] > 0).any() & (r[y == 2017] > 0).any()
    qual[meter] = q
    site = r.columns.str.split("_").str[0]
    for s in sorted(set(site)):
        cols = r.columns[(site == s)]
        sel = cols[q[cols].values]
        both_ok = float(ok[sel].all(axis=1).mean()) if len(sel) else np.nan
        removed = int((r[sel].notna() & c[sel].isna()).sum().sum()) if len(sel) else 0
        rows.append(dict(meter=meter, site=s, timezone=meta.get(s, ""), meters=len(cols), qualifying=len(sel),
                         share_hours_all_qualifying_valid=round(both_ok, 4) if len(sel) else np.nan,
                         zero_share_median=round(float((r[sel] == 0).mean().median()), 4) if len(sel) else np.nan,
                         release_removed_cells=removed, valid_cells=int(ok[sel].sum().sum()) if len(sel) else 0))
t = pd.DataFrame(rows)
e = t[t.meter == "electricity"].set_index("site").qualifying
cw = t[t.meter == "chilledwater"].set_index("site").qualifying
both = sorted(s for s in e.index if e.get(s, 0) >= MIN_METERS and cw.get(s, 0) >= MIN_METERS)
wide_e = sorted(s for s in e.index if e[s] >= MIN_METERS)
t["selected_both"] = t.site.isin(both)
OUT.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT / "site_selection.csv", index=False)

# projection of NB6 (ii): LightGBM, train 2016 (8,784 h) -> test 2017 (8,760 h); 3 versions x 2 meter types x 2
# horizons x seeds 0-1; per-row fit and prediction times from HEEW's fold A V2 building runs (E for electricity,
# C for chilled water), x 3,000 rounds (upper; HEEW V1 rounds are <= 3,000)
def heew_rates(k):
    out = []
    for hz in ("h1", "da"):
        d = json.loads((RUNS / f"lgbm_{k}_building_{hz}_V2_A.json").read_text(encoding="utf-8"))
        fits = [r["fit_s"] / r["n_train_rows"] for r in d["refits"]]
        pred = (d["runtime_s"] - d["refits"][0]["build_s"] - sum(r["fit_s"] for r in d["refits"])) / len(d["refits"])
        out.append((np.mean(fits), pred / (d["n_series"] * 17520)))
    return np.mean([o[0] for o in out]), np.mean([o[1] for o in out])


def proj(sites):
    h = 0.0
    n = {}
    for meter, k in METERS.items():
        m = int(t[(t.meter == meter) & t.site.isin(sites)].qualifying.sum())
        n[meter] = m
        fit_row, pred_row = heew_rates(k)
        h += 3 * 2 * 2 * (fit_row * m * 8784 + pred_row * m * 8760) / 3600
    return n, round(h, 1)


n_both, h_both = proj(both)
n_wide = {"electricity": int(e[wide_e].sum()),
          "chilledwater": int(t[(t.meter == "chilledwater") & (t.qualifying >= MIN_METERS)].qualifying.sum())}
_, h_wide = proj(sorted(set(wide_e) | set(cw[cw >= MIN_METERS].index)))
md = pd.read_csv(B / "metadata" / "metadata.csv")
inventory = dict(buildings=int(md.building_id.nunique()), sites=int(md.site_id.nunique()),
                 meters_per_type={c: int((md[c] == "Yes").sum()) for c in ("electricity", "chilledwater", "steam",
                                  "hotwater", "gas", "water", "irrigation", "solar")})
inventory["meters"] = sum(inventory["meters_per_type"].values())
plan = dict(bdg2_inventory=inventory, decision="D62 (PROPOSED)", rule=dict(coverage=COV, min_meters_per_type=MIN_METERS),
            qualifying_meters={m: int(qual[m].sum()) for m in METERS},
            meters_total={m: int(len(qual[m])) for m in METERS},
            selected_sites_both_types=both, selected_meters=n_both,
            timezones={s: meta.get(s, "") for s in both},
            wider_alternative=dict(electricity_sites=wide_e, meters=n_wide),
            forecasting_cpu_h=dict(selected=h_both, wider=h_wide,
                                   basis="HEEW fold A V2 building LightGBM: fit s per training row (3,000 rounds) and "
                                         "prediction + saving s per predicted row, x 3 versions x 2 horizons x 2 seeds"),
            injection_cpu_h_range=[0.5, 2.0],
            injection_basis="NB3 test run 9,880 s for 10 seeds x 4 variables x 3 rates on HEEW; BDG2 has 2 meter types "
                            "and fewer cell-hours (assumed proportional; not timed)")
(OUT / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
print(t[t.selected_both].to_string())
print(json.dumps(plan, indent=1))
