"""Section 4 - physical plausibility of energy and weather values."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import (ENTITIES, EVARS, GRID, HOUR, IDX, MD, MONTH, OUT, load, load_weather, save_json, ts)

t0 = time.time()
md = MD("sec4")
J = {}
md.h(2, "4. Physical plausibility")
A = {v: np.asarray(load("cleaned", v), dtype=float) for v in ["E", "PV", "C", "H", "TE", "GHG"]}

# ---------------- 4.1 negatives -------------------------------------------------
rows, exs = [], []
for v, X in A.items():
    neg = (X < 0) & (X != -1)
    rows.append(dict(variable=EVARS[v], negative_cells=int(neg.sum()), files=int(neg.any(1).sum()),
                     building_files=int(neg[5:].any(1).sum()),
                     min_value=float(X[neg].min()) if neg.any() else np.nan,
                     cells_eq_minus0p01=int((X == -0.01).sum())))
    if v in ("E", "C", "PV", "H") and neg.any():
        fi, ti = np.nonzero(neg)
        for f, t in list(zip(fi, ti))[:5]:
            exs.append(dict(file=ENTITIES[f], variable=EVARS[v], timestamp=ts(t),
                            prev=X[f, t - 1], value=X[f, t], next=X[f, t + 1]))
nt = pd.DataFrame(rows)
J["negatives"] = nt.to_dict("records")
md.h(3, "4.1 Negative values other than the -1 placeholder (cleaned files)")
md.table(nt)
md.p("Examples (Electricity and Cooling):")
md.table(pd.DataFrame(exs))
neg_files_c = [ENTITIES[i] for i in np.flatnonzero(((A["C"] < 0) & (A["C"] != -1)).any(1))]
neg_files_e = [ENTITIES[i] for i in np.flatnonzero(((A["E"] < 0) & (A["E"] != -1)).any(1))]
md.p(f"Files with negative Cooling: {', '.join(neg_files_c) or 'none'}. Files with negative Electricity: {', '.join(neg_files_e) or 'none'}.")
J["neg_files"] = dict(C=neg_files_c, E=neg_files_e)

# ---------------- 4.2 PV at night -----------------------------------------------
NIGHT = np.isin(HOUR, [20, 21, 22, 23, 0, 1, 2, 3, 4, 5])
DEEP = np.isin(HOUR, [22, 23, 0, 1, 2, 3])
PV = np.where(A["PV"] < 0, 0, A["PV"])
prow = []
for i, e in enumerate(ENTITIES):
    tot = PV[i].sum()
    if tot <= 0:
        continue
    prow.append(dict(file=e, total_PV=tot, night_cells_gt0=int((PV[i][NIGHT] > 0).sum()),
                     night_share_pct=100 * PV[i][NIGHT].sum() / tot,
                     deep_night_cells_gt0=int((PV[i][DEEP] > 0).sum()),
                     deep_night_share_pct=100 * PV[i][DEEP].sum() / tot))
pvt = pd.DataFrame(prow).sort_values("night_share_pct", ascending=False)
pvt.to_csv(OUT / "sec4_pv_night.csv", index=False)
reg = pvt[pvt.file == "Total"].iloc[0].to_dict()
J["pv_night"] = dict(region=reg, n_files=len(pvt), n_buildings=int(pvt.file.str.startswith("BN").sum()),
                     buildings_night_share_gt1pct=int(((pvt.night_share_pct > 1) & pvt.file.str.startswith("BN")).sum()),
                     total_night_cells_buildings=int(pvt[pvt.file.str.startswith("BN")].night_cells_gt0.sum()))
md.h(3, "4.2 PV output at night")
md.p("Hour labels are local standard time (Section 2.2). Night = labels 20-23 and 0-5; deep night = labels "
     "22-23 and 0-3. Shares are of each file's total PV (negative values set to 0).")
md.p(f"Region (`Total_energy.csv`): {int(reg['night_cells_gt0']):,} night hours with PV > 0, "
     f"{reg['night_share_pct']:.3f} % of total PV energy at night; deep night {int(reg['deep_night_cells_gt0']):,} "
     f"hours, {reg['deep_night_share_pct']:.3f} %. {J['pv_night']['buildings_night_share_gt1pct']} of "
     f"{J['pv_night']['n_buildings']} buildings with PV have more than 1 % of their PV at night. "
     "Ten files with the highest night share:")
md.table(pvt.head(10))
# examples of deep-night PV in a building
bn_deep = [(i, e) for i, e in enumerate(ENTITIES) if e.startswith("BN") and (PV[i][DEEP] > 0).any()]
ex = []
for i, e in bn_deep[:5]:
    t = np.flatnonzero(DEEP & (PV[i] > 0))[0]
    ex.append(dict(file=e, timestamp=ts(t), PV=PV[i, t], PV_prev=PV[i, t - 1], PV_next=PV[i, t + 1]))
if ex:
    md.p("Examples of deep-night PV > 0 (first occurrence in the first five such buildings):")
    md.table(pd.DataFrame(ex))

# ---------------- 4.3 TE and emissions < 0 --------------------------------------
TE, G = A["TE"], A["GHG"]
gneg = G < 0
gfiles = pd.DataFrame(dict(file=ENTITIES, negative_GHG_hours=gneg.sum(1),
                           share_pct=100 * gneg.mean(1),
                           has_PV=(PV > 0).any(1),
                           min_GHG=np.where(gneg.any(1), np.where(gneg, G, np.inf).min(1), np.nan)))
gf = gfiles[gfiles.negative_GHG_hours > 0].sort_values("negative_GHG_hours", ascending=False)
gf.to_csv(OUT / "sec4_negative_emissions.csv", index=False)
J["te_ghg"] = dict(TE_negative=int((TE < 0).sum()), GHG_negative=int(gneg.sum()), GHG_negative_files=len(gf),
                   GHG_negative_files_with_PV=int(gf.has_PV.sum()),
                   GHG_negative_region=int(gneg[0].sum()), GHG_negative_CN=int(gneg[1:5].sum()),
                   GHG_negative_when_TE0=int((gneg & (TE == 0)).sum()))
md.h(3, "4.3 Total energy and emissions below zero")
md.p(f"Total Energy < 0: {J['te_ghg']['TE_negative']:,} cells. Emission < 0: {J['te_ghg']['GHG_negative']:,} cells in "
     f"{J['te_ghg']['GHG_negative_files']} files ({J['te_ghg']['GHG_negative_files_with_PV']} of them have PV > 0 at some "
     f"hour); region {J['te_ghg']['GHG_negative_region']:,}, communities {J['te_ghg']['GHG_negative_CN']:,}. "
     f"{J['te_ghg']['GHG_negative_when_TE0']:,} of the negative cells fall in hours where Total Energy = 0. "
     "Files with the most negative-emission hours:")
md.table(gf.head(10))

# ---------------- 4.4 seasonality -----------------------------------------------
reg = pd.DataFrame({EVARS[v]: A[v][IDX["Total"]] for v in ["E", "C", "H", "PV"]})
mm = reg.groupby(MONTH).mean()
mm.index.name = "month"
J["seasonality"] = dict(monthly=mm.round(2).to_dict("index"),
                        peak_month={c: int(mm[c].idxmax()) for c in mm}, low_month={c: int(mm[c].idxmin()) for c in mm})
md.h(3, "4.4 Seasonality at region level (cleaned `Total_energy.csv`, monthly means 2014-2022)")
md.table(mm, index=True)
md.p("Peak month: " + ", ".join(f"{k} {v}" for k, v in J['seasonality']['peak_month'].items()) + "; lowest month: "
     + ", ".join(f"{k} {v}" for k, v in J['seasonality']['low_month'].items()) + ".")

# ---------------- 4.5 weather ranges --------------------------------------------
wr = []
wex = []
for k in ("cleaned", "raw"):
    w = load_weather(k)
    checks = {
        "Temperature < 20 F or > 122 F": (w.Temperature < 20) | (w.Temperature > 122),
        "Humidity < 0 or > 100": (w.Humidity < 0) | (w.Humidity > 100),
        "Dew Point > Temperature": w["Dew Point"] > w.Temperature,
        "Dew Point exactly 0": w["Dew Point"] == 0,
        "Wind Gust > 0 and < Wind Speed": (w["Wind Gust"] > 0) & (w["Wind Gust"] < w["Wind Speed"]),
        "Wind Gust = 0 (no gust reported)": w["Wind Gust"] == 0,
        "Pressure < 29 or > 31 inHg": (w.Pressure < 29) | (w.Pressure > 31),
        "Pressure exactly 0": w.Pressure == 0,
        "Precip < 0": w.Precip < 0,
        "Wind Speed < 0": w["Wind Speed"] < 0,
        "Temperature exactly 0": w.Temperature == 0,
        "Humidity exactly 0": w.Humidity == 0,
    }
    for name, m in checks.items():
        wr.append(dict(set=k, check=name, violations=int(m.sum())))
        if k == "cleaned" and m.any() and name not in ("Wind Gust = 0 (no gust reported)",):
            for t in w.index[m][:3]:
                r = w.loc[t, ["Temperature", "Dew Point", "Humidity", "Wind Speed", "Wind Gust", "Pressure", "Precip"]]
                wex.append(dict(check=name, timestamp=str(t)[:16], **r.to_dict()))
wt = pd.DataFrame(wr).pivot(index="check", columns="set", values="violations").reset_index()
J["weather_ranges"] = wt.to_dict("records")
w = load_weather("cleaned")
pq = w.Pressure.quantile([0, 0.01, 0.5, 0.99, 1]).round(2).tolist()
J["pressure_quantiles"] = pq
md.h(3, "4.5 Weather ranges (`Total_weather.csv`)")
md.p("Counts of hours violating each check (78,888 hours):")
md.table(wt)
md.p(f"Pressure quantiles (min, p1, p50, p99, max) in the cleaned file: {pq} inHg.")
md.p("Examples (cleaned file, up to 3 per check):")
md.table(pd.DataFrame(wex))

# ---------------- 4.6 spikes ----------------------------------------------------
md.h(3, "4.6 Extreme values")
srows, top = [], []
for e in ["Total", "CN01", "CN02", "CN03", "CN04"]:
    for v in ["E", "PV", "C", "H", "TE", "GHG"]:
        x = A[v][IDX[e]]
        xv = x[x != -1]
        if len(xv) == 0:
            srows.append(dict(file=e, variable=EVARS[v], p50=np.nan, p99_99=np.nan, max=np.nan,
                              n_gt_p99_99=0, q75=np.nan, n_gt_5xQ75=np.nan, max_over_p50=np.nan))
            continue
        p9999 = np.percentile(xv, 99.99)
        q75 = np.percentile(xv, 75)
        srows.append(dict(file=e, variable=EVARS[v], p50=np.median(xv), p99_99=p9999, max=xv.max(),
                          n_gt_p99_99=int((x > p9999).sum()), q75=q75,
                          n_gt_5xQ75=int((x > 5 * q75).sum()) if q75 > 0 else np.nan,
                          max_over_p50=xv.max() / np.median(xv) if np.median(xv) > 0 else np.nan))
        if e == "Total":
            order = np.argsort(-x)[:10]
            for r, t in enumerate(order, 1):
                same = (HOUR == HOUR[t]) & (MONTH == MONTH[t])
                top.append(dict(variable=EVARS[v], rank=r, timestamp=ts(t), value=x[t],
                                median_same_month_hour=float(np.median(x[same])),
                                ratio=x[t] / np.median(x[same]) if np.median(x[same]) > 0 else np.nan))
stt = pd.DataFrame(srows)
J["spikes"] = stt.to_dict("records")
tt = pd.DataFrame(top)
tt.to_csv(OUT / "sec4_top10_region.csv", index=False)
md.p("Region and communities, per variable (placeholder -1 excluded from quantiles):")
md.table(stt)
md.p("Top 10 hours per variable at region level, with the median of the same calendar month and hour label "
     "over 2014-2022 for comparison:")
md.table(tt)
md.save()
save_json("sec4", J)
(OUT / "runtime_a04.txt").write_text(f"{time.time() - t0:.1f}\n")
print(nt); print(J["pv_night"]); print(J["te_ghg"]); print(mm); print(wt); print(pq); print(stt.to_string()); print(tt.to_string())
