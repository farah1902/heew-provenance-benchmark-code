"""Section 2 - time index, weekday, DST/time-zone diagnostics, energy-weather alignment."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import (CACHE, ENTITIES, GRID, HOUR, IDX, MD, MONTH, NT, OUT, load, load_weather,
                    save_json)

t0 = time.time()
md = MD("sec2")
J = {}
md.h(2, "2. Time index")

# ---------------- storage + per-file checks -------------------------------------
tt = {k: pd.read_csv(CACHE / f"time_{k}.csv") for k in ("cleaned", "raw")}
rows = []
for k, t in tt.items():
    rows.append(dict(
        set=k, n_files=len(t), first=";".join(t["first"].unique()), last=";".join(t["last"].unique()),
        rows=";".join(map(str, t.n_rows.unique())),
        files_identical_to_grid=int(t.identical_to_grid.sum()),
        duplicate_ts_total=int(t.n_duplicate_ts.sum()), missing_hours_total=int(t.n_missing_vs_grid.sum()),
        unparseable_ts=int(t.n_unparseable_ts.sum()),
        hour_range=f"{t.hour_min.min()}-{t.hour_max.max()}",
        weekday_values=";".join(t.weekday_values.unique()),
        wd_mismatch_Mon0=int(t.wd_mismatch_mon0.sum()), wd_mismatch_Sun0=int(t.wd_mismatch_sun0.sum()),
        wd_mismatch_Mon1=int(t.wd_mismatch_mon1.sum()),
        sorted=int(t.sorted_ascending.sum())))
st = pd.DataFrame(rows)
J["files"] = st.to_dict("records")
md.p("Each file stores time as separate integer columns `Year, Month, Day, Hour` plus `Weekday` "
     "(`DOW` in the weather file). No file has a datetime column. Summary of the per-file checks "
     "(each file's timestamps rebuilt from Year/Month/Day/Hour and compared with the hourly grid "
     "2014-01-01 00:00 to 2022-12-31 23:00, 78,888 hours):")
md.table(st)
md.p("Weekday is checked under three conventions: Monday=0 (pandas `dayofweek`), Sunday=0, and Monday=1. "
     "`wd_mismatch_*` is the total number of rows, over all files, whose weekday differs from the "
     "convention.")

# ---------------- DST ------------------------------------------------------------
dst = []
for y in range(2014, 2023):
    mar = pd.Timestamp(f"{y}-03-01") + pd.offsets.Week(weekday=6) * 2 - pd.offsets.Week(weekday=6) * 0
    # 2nd Sunday of March, 1st Sunday of November
    march = pd.date_range(f"{y}-03-01", f"{y}-03-31", freq="D")
    sun_m = march[march.dayofweek == 6][1]
    nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="D")
    sun_n = nov[nov.dayofweek == 6][0]
    dst.append((y, sun_m, sun_n))
raw_E = load("raw", "E")
raw_nan_any = np.isnan(raw_E[1:5]).mean(0)          # share of 4 communities with empty E
cnt = []
for y, sm, sn in dst:
    i2 = GRID.get_loc(sm + pd.Timedelta(hours=2))
    i1 = GRID.get_loc(sn + pd.Timedelta(hours=1))
    cnt.append(dict(year=y, spring_forward_day=str(sm.date()), rows_at_02h=int((GRID == sm + pd.Timedelta(hours=2)).sum()),
                    fall_back_day=str(sn.date()), rows_at_01h=int((GRID == sn + pd.Timedelta(hours=1)).sum())))
dstt = pd.DataFrame(cnt)
# raw empties at the DST hours vs all hours, over all 152 raw energy files (Electricity)
nanE = np.isnan(raw_E)
idx_sp = [GRID.get_loc(sm + pd.Timedelta(hours=2)) for _, sm, _ in dst]
idx_fb = [GRID.get_loc(sn + pd.Timedelta(hours=1)) for _, _, sn in dst]
J["dst"] = dict(table=dstt.to_dict("records"),
                raw_E_empty_share_all_hours=float(nanE.mean()),
                raw_E_empty_share_spring_02h=float(nanE[:, idx_sp].mean()),
                raw_E_empty_share_fall_01h=float(nanE[:, idx_fb].mean()))
md.h(3, "2.1 Daylight saving time")
md.p("US DST dates (2nd Sunday of March 02:00, 1st Sunday of November 01:00). Arizona does not observe DST, so "
     "each of these local hours should appear exactly once:")
md.table(dstt)
md.p(f"Share of empty Electricity cells in the 152 raw energy files: all hours {J['dst']['raw_E_empty_share_all_hours']:.4f}; "
     f"spring-forward 02:00 hours {J['dst']['raw_E_empty_share_spring_02h']:.4f}; "
     f"fall-back 01:00 hours {J['dst']['raw_E_empty_share_fall_01h']:.4f}.")


# ---------------- PV profile / solar noon ---------------------------------------
def solar_noon_hours(index, lon=-111.93, tz=-7):
    doy = index.dayofyear.values
    g = 2 * np.pi / 365 * (doy - 1)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    return (720 - 4 * lon - eot + 60 * tz) / 60.0


days = pd.date_range("2014-01-01", "2022-12-31", freq="D")
sn = pd.Series(solar_noon_hours(days), index=days)
pv = {k: np.where(load(k, "PV")[IDX["Total"]] < 0, np.nan, load(k, "PV")[IDX["Total"]]) for k in ("cleaned", "raw")}
prof = pd.DataFrame({f"{k}_Total_PV": pd.Series(pv[k]).groupby(HOUR).mean().values for k in pv})
prof.index.name = "hour"


def centroid(p):
    p = np.clip(np.nan_to_num(p), 0, None)
    return float((np.arange(24) * p).sum() / p.sum())


mrows = []
for m in range(1, 13):
    sel = MONTH == m
    for k in pv:
        pm = pd.Series(pv[k][sel]).groupby(HOUR[sel]).mean().values
        mrows.append(dict(month=m, set=k, peak_hour=int(np.nanargmax(pm)), centroid=centroid(pm)))
mt = pd.DataFrame(mrows).pivot(index="month", columns="set", values=["peak_hour", "centroid"])
mt.columns = [f"{a}_{b}" for a, b in mt.columns]
mt["solar_noon_MST"] = sn.groupby(sn.index.month).mean().values
mt["centroid_minus_noon_cleaned"] = mt.centroid_cleaned - mt.solar_noon_MST
mt = mt.reset_index()
J["pv_profile"] = dict(profile=prof.round(3).to_dict("list"),
                       peak_hour_cleaned=int(prof.iloc[:, 0].idxmax()),
                       peak_hour_raw=int(prof.iloc[:, 1].idxmax()),
                       centroid_cleaned=centroid(prof.iloc[:, 0].values),
                       centroid_raw=centroid(prof.iloc[:, 1].values),
                       solar_noon_mean=float(sn.mean()),
                       monthly=mt.round(3).to_dict("records"),
                       offset_range=[float(mt.centroid_minus_noon_cleaned.min()), float(mt.centroid_minus_noon_cleaned.max())],
                       offset_summer_minus_winter=float(mt.query("month in [4,5,6,7,8,9]").centroid_minus_noon_cleaned.mean()
                                                        - mt.query("month in [11,12,1,2]").centroid_minus_noon_cleaned.mean()))
# per-building PV centroid (cleaned, active non-negative hours)
PVc = load("cleaned", "PV")
brow = []
for e in ENTITIES:
    x = np.asarray(PVc[IDX[e]], dtype=float)
    x = np.where(x < 0, np.nan, x)
    if np.nansum(x) <= 0:
        continue
    p = pd.Series(x).groupby(HOUR).mean().values
    brow.append(dict(entity=e, peak_hour=int(np.nanargmax(p)), centroid=centroid(p),
                     night_share=float(np.nansum(p[[0, 1, 2, 3, 4, 5, 20, 21, 22, 23]]) / np.nansum(p))))
bt = pd.DataFrame(brow)
bt.to_csv(OUT / "sec2_pv_centroid_by_entity.csv", index=False)
J["pv_entities"] = dict(n=len(bt), centroid_min=float(bt.centroid.min()), centroid_max=float(bt.centroid.max()),
                        centroid_median=float(bt.centroid.median()),
                        peak_hours=bt.peak_hour.value_counts().sort_index().to_dict(),
                        outliers=bt[(bt.centroid - bt.centroid.median()).abs() > 0.75].round(3).to_dict("records"))

md.h(3, "2.2 Time zone and hour labelling: PV daily profile")
md.p("Region-level PV (`Total_energy.csv`, column PV), mean by hour label over 2014-2022 "
     "(negative raw codes excluded):")
pt = prof.T.copy()
pt.columns = [str(c) for c in pt.columns]
pt.insert(0, "series", pt.index)
md.table(pt.reset_index(drop=True), floatfmt=".1f")
md.p(f"Peak hour label: cleaned {J['pv_profile']['peak_hour_cleaned']}, raw {J['pv_profile']['peak_hour_raw']}. "
     f"Energy-weighted centroid of the profile: cleaned {J['pv_profile']['centroid_cleaned']:.2f}, raw "
     f"{J['pv_profile']['centroid_raw']:.2f} (hour-label units). Mean solar noon at Tempe (111.93 W) in MST "
     f"(UTC-7), from the NOAA equation-of-time approximation: {J['pv_profile']['solar_noon_mean']:.2f} h. "
     "A PV centroid near 19-20 would indicate UTC labels. If label h covers the interval [h, h+1), "
     "the centroid is expected about 0.5 below solar noon; if it covers [h-1, h), about 0.5 above it.")
md.p("By month (cleaned and raw region PV). If the data followed DST, the summer offset would be about one hour "
     "away from the winter offset:")
md.table(mt, floatfmt=".2f")
md.p(f"Centroid minus solar noon ranges from {J['pv_profile']['offset_range'][0]:.2f} to "
     f"{J['pv_profile']['offset_range'][1]:.2f} h across months; mean(Apr-Sep) - mean(Nov-Feb) = "
     f"{J['pv_profile']['offset_summer_minus_winter']:.2f} h.")
md.p(f"Per entity ({J['pv_entities']['n']} files with PV > 0): centroid min {J['pv_entities']['centroid_min']:.2f}, "
     f"median {J['pv_entities']['centroid_median']:.2f}, max {J['pv_entities']['centroid_max']:.2f}; "
     "files by peak hour label: " + ", ".join(f"{h}:00 {n}" for h, n in sorted(J['pv_entities']['peak_hours'].items(), key=lambda kv: int(kv[0])))
     + ". Files whose centroid is more than 0.75 h from the median: "
     + ("; ".join(f"{o['entity']} (peak hour {o['peak_hour']}:00, centroid {o['centroid']:.3f}, night share {o['night_share']:.3f})"
                  for o in J['pv_entities']['outliers']) or "none") + ".")

# ---------------- temperature profile -------------------------------------------
w = load_weather("cleaned")
tprof = w.Temperature.groupby(w.index.hour).mean()
tp_season = pd.DataFrame({
    "all": tprof,
    "Jun-Aug": w.Temperature[w.index.month.isin([6, 7, 8])].groupby(w.index.hour[w.index.month.isin([6, 7, 8])]).mean(),
    "Dec-Feb": w.Temperature[w.index.month.isin([12, 1, 2])].groupby(w.index.hour[w.index.month.isin([12, 1, 2])]).mean(),
})
J["temp_profile"] = dict(profile=tprof.round(2).tolist(), min_hour=int(tprof.idxmin()), max_hour=int(tprof.idxmax()),
                         min_hour_JJA=int(tp_season["Jun-Aug"].idxmin()), max_hour_JJA=int(tp_season["Jun-Aug"].idxmax()),
                         min_hour_DJF=int(tp_season["Dec-Feb"].idxmin()), max_hour_DJF=int(tp_season["Dec-Feb"].idxmax()))
md.h(3, "2.3 Temperature daily profile")
md.p("`Total_weather.csv` (cleaned) mean Temperature [F] by hour label. In `transform weather data.py` each "
     "Weather Underground KPHX observation stamped hh:51 is relabelled (hh+1):00, so label h holds the reading "
     "taken 9 minutes earlier.")
tpt = tp_season.T.copy()
tpt.columns = [str(c) for c in tpt.columns]
tpt.insert(0, "months", tpt.index)
md.table(tpt.reset_index(drop=True), floatfmt=".1f")
md.p(f"Minimum at hour label {J['temp_profile']['min_hour']} (Jun-Aug {J['temp_profile']['min_hour_JJA']}, "
     f"Dec-Feb {J['temp_profile']['min_hour_DJF']}); maximum at {J['temp_profile']['max_hour']} "
     f"(Jun-Aug {J['temp_profile']['max_hour_JJA']}, Dec-Feb {J['temp_profile']['max_hour_DJF']}).")

# ---------------- alignment energy vs weather -----------------------------------
same = bool((w.index == GRID).all())
E = np.asarray(load("cleaned", "E")[IDX["Total"]], float)
C = np.asarray(load("cleaned", "C")[IDX["Total"]], float)
T = w.Temperature.values
lag = []
for L in range(-4, 5):
    # corr(T[t], X[t+L])
    if L >= 0:
        a, bE, bC = T[:NT - L], E[L:], C[L:]
    else:
        a, bE, bC = T[-L:], E[:NT + L], C[:NT + L]
    lag.append(dict(lag_hours=L, corr_T_E=np.corrcoef(a, bE)[0, 1], corr_T_C=np.corrcoef(a, bC)[0, 1]))
lt = pd.DataFrame(lag)
J["align"] = dict(weather_index_equals_energy_grid=same,
                  best_lag_E=int(lt.loc[lt.corr_T_E.idxmax(), "lag_hours"]),
                  best_lag_C=int(lt.loc[lt.corr_T_C.idxmax(), "lag_hours"]), lags=lt.round(4).to_dict("records"))
md.h(3, "2.4 Energy-weather alignment")
md.p(f"The weather file's Year/Month/Day/Hour sequence is identical, row for row, to the energy files' sequence: "
     f"{same}. Correlation of temperature at t with region Electricity/Cooling at t+lag:")
md.table(lt, floatfmt=".4f")
md.save()
save_json("sec2", J)
(OUT / "runtime_a02.txt").write_text(f"{time.time() - t0:.1f}\n")
print(st.T); print(mt); print(J["pv_profile"]["centroid_cleaned"], J["pv_entities"]); print(J["temp_profile"]); print(lt)
