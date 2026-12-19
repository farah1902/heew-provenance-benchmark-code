"""Assemble HEEW_audit.md from the section outputs in results/audit/out (every number comes from those files)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import ast
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import AUDIT, CACHE, OUT, ROOT, SRC, MD, fmt

S = {}
for n in ["sec1", "sec2", "sec3", "sec4", "sec5", "sec5b", "sec6", "sec7", "sec8", "sec9"]:
    p = OUT / f"{n}.json"
    S[n] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
J1, J2, J3, J4, J5, J5b, J6, J7, J8, J9 = (S[k] for k in ["sec1", "sec2", "sec3", "sec4", "sec5", "sec5b", "sec6", "sec7", "sec8", "sec9"])


def rec(lst, **kw):
    for r in lst:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    raise KeyError(kw)


def n(x, d=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NaN"
    return f"{x:,.{d}f}"


# ---------------------------------------------------------------- header data
zsha = (CACHE / "zip_sha256.txt").read_text().split()
zip_path = ROOT / "HEEW-20250912.zip"
dl = time.strftime("%Y-%m-%d %H:%M", time.localtime(zip_path.stat().st_mtime))
zl = pd.read_csv(CACHE / "zip_listing.csv")
runtimes = {p.stem.replace("runtime_", ""): float(p.read_text().strip()) for p in OUT.glob("runtime_*.txt")}
runtimes["a00"] = float((CACHE / "runtime_a00.txt").read_text().strip())
if J5b or (OUT / "sec5_repro.json").exists():
    rj = json.loads((OUT / "sec5_repro.json").read_text(encoding="utf-8"))
    runtimes["a05b"] = rj["total_seconds"]
total_rt = sum(runtimes.values())
pyv = platform.python_version()
pdv = pd.__version__
npv = np.__version__

# ---------------------------------------------------------------- numbers used in claims / summary
c1, c3 = J1["claim1"], J1["claim3"]
tf = J2["files"]
cat = J5["categories"]
filled_total = sum(v["filled_from_empty"] + v["filled_from_code"] + v["replaced_value"] for v in cat.values())
replaced_total = sum(v["replaced_value"] for v in cat.values())
deleted_pos = {d["variable"]: d["deleted_positive"] for d in J5["deleted"]}
deleted_files = {d["variable"]: d["files"] for d in J5["deleted"]}
c7 = J3["claim7"]
neg = {r["variable"]: r for r in J4["negatives"]}
hier0 = rec(J6["rule_summary"], placeholder_rule="-1 treated as 0")
hier1 = rec(J6["rule_summary"], placeholder_rule="-1 included as -1")
rawh = {(r["variable"], r["aggregate"]): r for r in J6["raw_hierarchy"]}
te_code = rec(J7["te"], formula="code: E*3.41/1000 + C*3.41/0.284/1000 + H")
te_paper = rec(J7["te"], formula="paper: E*3412/1e6 + C*3.51685*3412/1e6 + H")
g_own = rec(J7["ghg"]["table"], formula="own-building PV (code)")
g_sh = rec(J7["ghg"]["table"], formula="region PV shared by consumption (paper text)")
ratio_raw = np.mean([r["raw_source_GHG_over_TE_pooled"] for r in J7["ghg_ratio"]])
zr = {r["variable"]: r for r in J3["zero_runs"]}
it = {r["variable"]: r for r in J3["interior_minus1"]}
reg_sh = {(r["scope"], r["variable"]): r for r in J5["region_share"]}
wrng = {r["check"]: r for r in J4["weather_ranges"]}
cov = J9["covid"]
brk = J9["breaks"]
ph = J3["placeholder_rows"]

# repro
rep_ok = bool(J5b.get("energy_final"))
if rep_ok:
    ef = pd.DataFrame(J5b["energy_final"])
    rep_cells = int(ef.cells_differing.sum())
    rep_cells_big = int(ef.cells_differing_gt_0p0015.sum())
    rep_ident = {r["column"]: r["files_identical"] for r in J5b["energy_final"]}
    rep_files = int(ef.files_compared.max())
    wf = pd.DataFrame(J5b.get("weather_final", []))
    rep_w = int(wf.cells_differing.sum()) if len(wf) else None
    rep_text = (f"energy: {rep_cells:,} published cells differ from the re-run by > 1e-9 "
                f"({rep_cells_big:,} by > 0.0015) over {rep_files} files x {len(ef)} columns; files identical in every "
                f"column: {min(rep_ident.values())} of {rep_files}"
                + (f"; weather: {rep_w:,} cells differ" if rep_w is not None else "")
                + "; scripts unmodified, two set-up deviations (Section 5.8)")
else:
    rep_text = "re-run not available"

top10 = pd.read_csv(OUT / "sec4_top10_region.csv")
max_spike_ratio = float(top10.ratio.max())
hz = [r for r in J5["heuristic"] if r["rule"].startswith("same, excluding")]
prec_lo, prec_hi = min(r["precision"] for r in hz), max(r["precision"] for r in hz)
rec_lo, rec_hi = min(r["recall"] for r in hz), max(r["recall"] for r in hz)
ims = pd.read_csv(AUDIT / "imputation_mask_summary.csv")
b144 = ims[(ims.file == "BN144") & (ims.variable == "PV")].iloc[0]
dread = pd.read_csv(OUT / "sec5_deleted_readings.csv")
b106 = dread[(dread.file == "BN106") & (dread.variable == "Cooling")].iloc[0]
zruns = pd.read_csv(OUT / "sec3_zero_runs.csv")
zE = zruns[zruns.variable == "Electricity"].sort_values("hours", ascending=False)
z4 = zE[zE.file.isin(["BN110", "BN111", "BN112", "BN113"])]
z4_files = ", ".join(sorted(z4.file.unique()))
z4_h, z4_s, z4_e = int(z4.hours.max()), z4.start.iloc[0], z4.end.iloc[0]
paper_n = {k: round(p / 100 * 147) for k, p in (("PV", 29.9), ("Cooling", 66.0), ("Heat", 37.4))}
from common import GRID, IDX, load
_t0, _t1 = GRID.get_loc(pd.Timestamp(z4_s)), GRID.get_loc(pd.Timestamp(z4_e))
_raw = np.asarray(load("raw", "E")[[IDX[f] for f in sorted(z4.file.unique())]][:, _t0:_t1 + 1], dtype=float)
z4_raw_zero, z4_raw_empty, z4_cells = int((_raw == 0).sum()), int(np.isnan(_raw).sum()), int(_raw.size)

# ---------------------------------------------------------------- claims table
claims = []
claims.append(("1", "152 files (Total_energy, Total_weather, CN01-04, BN001-147)",
               "CONTRADICTED",
               f"The listed names add up to {c1['n_claimed_names']}. Each folder holds {c1['n_cleaned']} files "
               f"({c1['n_energy_files']} energy + 1 weather), all names present, none extra; with the raw folder the "
               f"archive holds {c1['n_cleaned'] + c1['n_raw']} CSV files."))
claims.append(("2", "Hourly 2014-01-01 00:00 to 2022-12-31 23:00 = 78,888 h", "CONFIRMED",
               f"All {tf[0]['n_files'] + tf[1]['n_files']} CSV files (cleaned + raw) have 78,888 rows that match the "
               f"hourly grid exactly: 0 duplicated, 0 missing, 0 unparseable timestamps."))
claims.append(("3", "11,987,328 records", "CONTRADICTED",
               f"11,987,328 = 152 x 78,864, and 78,864 = (2022-12-31 - 2014-01-01) = {c3['days_diff']} days x 24, one "
               f"day short. The 152 energy files hold 152 x 78,888 = {c3['candidates']['152 files x 78,888 rows']:,} "
               f"rows ({c3['candidates']['153 files x 78,888 rows']:,} with the weather file). No other candidate "
               "(rows x variables, non-placeholder cells) matches."))
claims.append(("4", "CN01=BN001-011, CN02=BN012-036, CN03=BN037-136, CN04=BN137-147; CN = hourly sum of buildings; "
               "Total = sum of CN", "CONFIRMED (cleaned files)",
               f"With -1 counted as 0, every community and region series equals the sum of its members in every hour "
               f"(largest |difference| {hier0['max_of_max_abs_diff']:.1e}). A least-squares fit recovers the paper's "
               f"mapping for all {J6['mapping_agree']['E']['assigned']} buildings with Electricity. In the raw files the "
               f"community/region series are the source's measured totals, and the 147 buildings make up "
               f"{rawh[('PV', 'Total')]['pooled_sum_over_agg_pct']:.1f} % of measured region PV, "
               f"{rawh[('Cooling', 'Total')]['pooled_sum_over_agg_pct']:.1f} % of cooling, "
               f"{rawh[('Heat', 'Total')]['pooled_sum_over_agg_pct']:.1f} % of heat (Section 6.4)."))
c5 = {r["variable"]: r for r in J3["claim5"]}
claims.append(("5", "Missing rate 0 % and abnormal rate 0 % in every file after cleaning",
               "Missing: CONFIRMED. Abnormal: CONTRADICTED",
               f"0 NaN or empty cells in the cleaned files. Negative cells other than -1: Emission "
               f"{c5['Emission']['negative_not_minus1']:,}, Cooling {c5['Cooling']['negative_not_minus1']:,}, Electricity "
               f"{c5['Electricity']['negative_not_minus1']:,}. Cells above 5 x the column's upper quartile (the authors' own "
               f"outlier rule) remain: Cooling {c5['Cooling']['above_5xQ75']:,}, Heat {c5['Heat']['above_5xQ75']:,}, "
               f"Electricity {c5['Electricity']['above_5xQ75']:,}. Weather: {wrng['Temperature exactly 0']['cleaned']} hours "
               f"at 0 F, {wrng['Pressure exactly 0']['cleaned']} hours at 0 inHg."))
claims.append(("6", "'Not installed' coded as -1 (one place) or 0 (another)", "CONFIRMED: both codings occur, by column",
               f"Electricity, PV, Cooling and Heat use -1 (and so do aggregates when every member is -1). Total Energy and "
               f"Emission never contain -1: in the {ph['rows_E_C_H_all_minus1']:,} building rows where Electricity, "
               f"Cooling and Heat are all -1, Total Energy is 0 in {ph['of_which_TE_eq_0']:,} and Emission is 0 in "
               f"{ph['of_which_GHG_eq_0']:,}. The raw files use empty cells and -0.01."))
claims.append(("7", "Availability over buildings: E 99.3 %, PV 29.9 %, C 66.0 %, H 37.4 %, total energy 99.3 %",
               "E, TE: CONFIRMED. PV, C, H: CONTRADICTED",
               f"Buildings (of 147) with a value > 0: Electricity {c7['Electricity']['n_positive']} "
               f"({c7['Electricity']['pct_positive']:.1f} %), PV {c7['PV']['n_positive']} ({c7['PV']['pct_positive']:.1f} %), "
               f"Cooling {c7['Cooling']['n_positive']} ({c7['Cooling']['pct_positive']:.1f} %), Heat "
               f"{c7['Heat']['n_positive']} ({c7['Heat']['pct_positive']:.1f} %), Total Energy "
               f"{c7['Total Energy']['n_positive']} ({c7['Total Energy']['pct_positive']:.1f} %). The paper's shares correspond to PV "
               f"{paper_n['PV']}, Cooling {paper_n['Cooling']}, Heat {paper_n['Heat']} of 147; the paper's own Table 1 "
               f"implies PV {c7['PV']['n_table1']}, Cooling {c7['Cooling']['n_table1']}, Heat {c7['Heat']['n_table1']}. "
               f"Table 1 matches the data for {J3['table1_match_counts']['EC']} of 152 load codes and "
               f"{J3['table1_match_counts']['PV']} of 152 PV ticks."))
b75 = J3["claim8"]
claims.append(("8", "BN075 has PV only", "CONFIRMED",
               f"BN075 Electricity, Cooling and Heat are -1 in all 78,888 hours; PV > 0 from {b75['PV_first_positive']}."))
c9 = J3["claim9"]
claims.append(("9", "Late starts: BN001 2016, BN018 2018, BN043 2018, BN048 2015, BN053 2015, BN068 2019, "
               "BN122-124 2017, BN142 2017", "CONFIRMED",
               "First non-placeholder value: " + "; ".join(f"{r['entity']} {r['E_first']}" for r in c9)
               + ". No other file starts after 2014-01-01 00:00."))
claims.append(("10", "Total energy = E x 3412/1e6 + C x 3.51685 x 3412/1e6 + H", "CONTRADICTED (small)",
               f"The published Total Energy follows the code's factors (E x 3.41/1000 + C x 3.41/0.284/1000 + H, each "
               f"clipped at 0): largest |residual| {te_code['max_abs_resid']:.4f} mmBTU, all 147 buildings within "
               f"0.001. The paper's factors leave residuals up to {te_paper['max_abs_resid']:.3f} mmBTU "
               f"({te_paper['files_all_within_0p001']} of 147 buildings within 0.001). The source's own raw Total Energy "
               f"fits factors E {J7['raw_te_fit']['coef_E']:.6f}, C {J7['raw_te_fit']['coef_C']:.6f}, H "
               f"{J7['raw_te_fit']['coef_H']:.4f}, i.e. the paper's formula."))
claims.append(("11", "Weather: temperature, dew point, humidity, wind speed, gust, sea-level pressure, precipitation; "
               "'solar radiation' in Total_weather.csv; weather per community?",
               "7 variables: CONFIRMED. Solar radiation: CONTRADICTED. Region only: CONFIRMED",
               f"Columns: {', '.join(J8['header_cleaned'][5:])}. No radiation column. Only `Total_weather.csv` exists. "
               f"The scraper reads Weather Underground station KPHX for all four city names; the Pressure column has "
               f"median {J8['pressure']['median']:.2f} inHg, {100 * J8['pressure']['share_below_29']:.1f} % of hours below 29."))
claims.append(("12", "Emissions estimated: (2009 eGRID factors, GWP 21/310) minus a PV offset shared in proportion to "
               "consumption", "Estimated: CONFIRMED. Shared offset: CONTRADICTED. eGRID 2009 origin: CANNOT VERIFY",
               f"Emission = (TotalEnergy x 1000/3.41 - own PV) / 1000 x (1191.35 + 0.01913 x 21 + 0.01558 x 310) / 2204.62 "
               f"reproduces all 147 buildings within 0.001 t (max {g_own['max_abs_resid']:.4f}); the shared-offset version "
               f"matches {g_sh['files_all_within_0p001']} buildings (max residual {g_sh['max_abs_resid']:.3f} t). The source's own "
               f"emission series in the raw files has Emission/Total Energy = {ratio_raw:.4f} t/mmBTU every year vs "
               f"{J7['const_ratio_expected']:.4f} in the published files. The factor values were not checked against "
               "eGRID tables (no external lookup)."))
claims.append(("13", "Raw (uncleaned) data released for comparison", "CONFIRMED (figshare); not on GitHub",
               f"`raw data/` in the figshare archive: {c1['n_raw']} files, same names, zip dates 2023-10-03 to 2024-01-08. "
               f"The GitHub repository tracks {J1['repo']['n_data_files']} data files."))
ct = pd.DataFrame(claims, columns=["#", "Claim", "Verdict", "Evidence"])

# ---------------------------------------------------------------- summary table
E_reg = reg_sh[("Region", "Electricity")]
pv_cn4 = reg_sh[("CN04", "PV")]
summ = [
    ("File count", f"{c1['n_cleaned']} per folder vs 152 claimed", "minor", "152 energy + 1 weather per folder"),
    ("Hourly grid, duplicates, gaps", "complete", "none", "306 files x 78,888 rows, 0 duplicates, 0 gaps"),
    ("Record count 11,987,328", "one day short", "minor", "= 152 x 78,864; true 152 x 78,888 = 11,990,976"),
    ("Weekday column", "consistent", "none", f"{tf[0]['wd_mismatch_Mon0']} mismatches (Monday = 0) in cleaned and raw"),
    ("Time zone / DST", "local standard time, no DST", "none",
     f"PV centroid - solar noon {J2['pv_profile']['offset_range'][0]:.2f} to {J2['pv_profile']['offset_range'][1]:.2f} h in every month; "
     f"temperature min at {J2['temp_profile']['min_hour']}:00, max at {J2['temp_profile']['max_hour']}:00"),
    ("Energy-weather row alignment", "aligned", "none", "identical Year/Month/Day/Hour sequence"),
    ("Missing cells after cleaning", "none", "none", "0 NaN, 0 empty, 0 non-numeric"),
    ("Placeholder coding", "-1 in metered columns, 0 in Total Energy/Emission", "major",
     f"{ph['of_which_TE_eq_0']:,} placeholder rows carry Total Energy = 0, indistinguishable from a measured 0"),
    ("Real readings converted to -1 ('not installed')", "yes", "major",
     f"Cooling {deleted_pos.get('Cooling', 0):,} positive readings in {deleted_files.get('Cooling', 0)} buildings, Heat "
     f"{deleted_pos.get('Heat', 0):,} in {deleted_files.get('Heat', 0)}; {J5['deleted_detail']['n_columns_q75_zero']} of "
     f"{J5['deleted_detail']['n_columns']} affected columns have raw Q75 = 0"),
    ("Raw readings above 5 x Q75 replaced by imputed values", "yes", "major",
     f"{replaced_total:,} cells (E {cat['Electricity']['replaced_value']:,}, PV {cat['PV']['replaced_value']:,}, C "
     f"{cat['Cooling']['replaced_value']:,}, H {cat['Heat']['replaced_value']:,})"),
    ("Filled-in cells (empty, -0.01 or replaced)", "located exactly", "major",
     f"{filled_total:,} building cells; region Electricity {E_reg['energy_share_pct']:.2f} % of energy; CN04 PV "
     f"{pv_cn4['energy_share_pct']:.1f} %"),
    ("Fully synthetic aggregate hours", "present", "minor",
     f"{len(J5['hours_E_share_gt_50pct'])} hours with > 50 % of region Electricity filled (campus-wide raw gaps)"),
    ("-1 inside active periods", "present", "minor",
     f"Electricity {it['Electricity']['interior_minus1_cells']:,} cells in {it['Electricity']['files_with_interior_minus1']} files, "
     f"Cooling {it['Cooling']['interior_minus1_cells']:,} in {it['Cooling']['files_with_interior_minus1']}"),
    ("Zero runs >= 24 h inside active periods", "present", "major",
     f"Electricity {zr['Electricity']['n_runs']} runs, {zr['Electricity']['hours']:,} h, {zr['Electricity']['n_files']} files; "
     f"{z4_files} zero for {z4_h:,} h ({z4_s} to {z4_e}); {z4_raw_zero:,} of {z4_cells:,} raw cells are 0"),
    ("Non-zero flatlines >= 24 h", "present", "minor",
     f"Electricity {rec(J3['flatlines'], variable='Electricity', value_kind='nonzero')['n_runs']:,} runs "
     f"({100 * rec(J3['flatlines'], variable='Electricity', value_kind='nonzero')['share_of_active_hours']:.2f} % of active hours), "
     f"Heat {rec(J3['flatlines'], variable='Heat', value_kind='nonzero')['n_runs']:,} runs"),
    ("Negative loads", "present", "minor",
     f"Electricity {neg['Electricity']['negative_cells']} cells, Cooling {neg['Cooling']['negative_cells']} cells (min {min(neg['Electricity']['min_value'], neg['Cooling']['min_value'])})"),
    ("Negative emissions", "present", "minor",
     f"{J4['te_ghg']['GHG_negative']:,} cells in {J4['te_ghg']['GHG_negative_files']} buildings, all with PV; 0 at region level"),
    ("PV at night", "small", "minor",
     f"region {J4['pv_night']['region']['night_share_pct']:.2f} % of PV energy at 20:00-05:59; "
     f"{J4['pv_night']['buildings_night_share_gt1pct']} buildings > 1 %"),
    ("Seasonality", "as expected", "none",
     f"cooling peak month {J4['seasonality']['peak_month']['Cooling']}, heat peak month {J4['seasonality']['peak_month']['Heat']}"),
    ("Region-level spikes", "none extreme", "none", f"top-10 hours are <= {max_spike_ratio:.2f} x the same month-hour median"),
    ("Weather impossible values", "present", "minor",
     f"Temperature 0 F: {wrng['Temperature exactly 0']['cleaned']} h; Pressure 0: {wrng['Pressure exactly 0']['cleaned']} h; "
     f"Humidity 0: {wrng['Humidity exactly 0']['cleaned']} h; Dew Point 0: {wrng['Dew Point exactly 0']['cleaned']} h"),
    ("Pressure label", "station pressure, not sea level", "minor",
     f"median {J8['pressure']['median']:.2f} inHg; {100 * J8['pressure']['share_below_29']:.1f} % of hours < 29"),
    ("Weather source / solar radiation", "Weather Underground KPHX; no radiation", "minor",
     "scraper URL fixed to KPHX for all four cities; 0 radiation columns"),
    ("Hierarchy in cleaned files", "exact with -1 as 0", "none",
     f"max |diff| {hier0['max_of_max_abs_diff']:.1e}; with -1 kept, {hier1['n_checks'] - hier1['checks_with_share_gt_tol_0']} of "
     f"{hier1['n_checks']} checks fail"),
    ("Aggregates vs source's measured totals", "partial coverage", "major",
     f"147 buildings = {rawh[('PV', 'Total')]['pooled_sum_over_agg_pct']:.1f} % of measured region PV, "
     f"{rawh[('Cooling', 'Total')]['pooled_sum_over_agg_pct']:.1f} % cooling, {rawh[('Heat', 'Total')]['pooled_sum_over_agg_pct']:.1f} % heat, "
     f"{rawh[('Electricity', 'Total')]['pooled_sum_over_agg_pct']:.1f} % electricity; CN01 cooling "
     f"{rawh[('Cooling', 'CN01')]['pooled_sum_over_agg_pct']:.1f} %"),
    ("Availability claims and Table 1", "do not match the data", "major",
     f"Cooling {c7['Cooling']['n_positive']} vs {paper_n['Cooling']}, Heat {c7['Heat']['n_positive']} vs {paper_n['Heat']}, PV {c7['PV']['n_positive']} vs {paper_n['PV']} buildings implied by the paper's shares; "
     f"{152 - J3['table1_match_counts']['EC']} load-code mismatches with Table 1"),
    ("Total Energy formula", "code factors differ from paper", "minor",
     f"paper factors: max residual {te_paper['max_abs_resid']:.3f} mmBTU, mean relative {te_paper['mean_rel_resid_pct']:.2f} %"),
    ("Emission method", "own-building PV, not shared", "major",
     f"own-PV formula fits 147/147 buildings, shared formula {g_sh['files_all_within_0p001']}/147; source ratio "
     f"{ratio_raw:.4f} vs published {J7['const_ratio_expected']:.4f} t/mmBTU"),
    ("Paper's missing-point counts", "not reproduced", "minor",
     "795,852 / 12,625 / 50,364 / 8,356 match no count from the raw files"
     + (f" or from the authors' own statistics file" if J5b.get("authors_stats_total") else "")),
    ("CRAC (k-means + ratio) stage", "described in the paper, not applied to the published files", "major",
     "0 lines for KMeans / k=3 / epsilon=3000 / ratio correction; the folder it would write is read but never created"
     + ("; the published files are reproduced exactly without it (Section 5.8)" if J5b.get("exact_energy") else "")),
    ("Re-running the authors' code on raw data",
     ("reproduces the published files exactly" if (J5b.get("exact_energy") and J5b.get("exact_weather"))
      else ("differs, see Section 5.8" if rep_ok else "not run")),
     "none" if (J5b.get("exact_energy") and J5b.get("exact_weather")) else ("minor" if rep_ok else "none"),
     rep_text),
    ("Structural breaks > 20 % year to year", f"{len(brk)} at region/community level", "minor",
     "; ".join(f"{b['file']} {b['variable']} {b['from_year']}->{b['to_year']} {b['change_pct']:+.0f} %"
               for b in sorted(brk, key=lambda r: -abs(r["change_pct"]))[:3])),
    ("COVID-19 signal", "present", "none",
     f"region Electricity Mar-Dec 2020 vs 2019 {cov['region_Mar_Dec_2020_vs_2019']:+.1f} %, Apr-May {cov['region_Apr_May_2020_vs_2019']:+.1f} %"),
    ("Fingerprint-based imputation detection", "unreliable", "none",
     f"precision {prec_lo:.2f}-{prec_hi:.2f}, recall {rec_lo:.2f}-{rec_hi:.2f} after excluding constant triples (Section 5.7); the raw diff is exact"),
]
st = pd.DataFrame(summ, columns=["Check", "Result", "Severity", "Evidence"])
st.to_csv(OUT / "summary_table.csv", index=False)

# ---------------------------------------------------------------- write report
parts = []
P = parts.append
P("# HEEW dataset: data-quality audit\n")
P("Dataset: Dong et al., *Scientific Data* 12:1727 (2025), doi:10.1038/s41597-025-06010-8. Data: figshare "
  "doi:10.6084/m9.figshare.28425647. Code: github.com/hanjiang98/HEEW-dataset.\n")
P("| Item | Value |\n|---|---|")
P(f"| Archive audited | `HEEW-20250912.zip`, {int(zsha[2]):,} bytes, SHA-256 `{zsha[0]}` |")
P(f"| Download | file timestamp on the audit machine {dl} (local time); archive name gives version 2025-09-12 |")
fz = zl[~zl.name.str.endswith("/")].assign(folder=lambda d: d.name.str.split("/").str[0])
for fo, d in fz.groupby("folder"):
    P(f"| `{fo}/` | {len(d)} CSV files, {d['size'].sum():,} bytes, zip dates {d.date.min()[:10]} to {d.date.max()[:10]}: "
      f"`Total_energy.csv`, `Total_weather.csv`, `CN01_energy.csv`-`CN04_energy.csv`, `BN001_energy.csv`-`BN147_energy.csv` |")
P(f"| GitHub clone | commit {J1['repo']['commits'][0]} |")
P(f"| Environment | Python {pyv}, pandas {pdv}, numpy {npv}, Windows {platform.release()} ({platform.machine()}) |")
P(f"| Total runtime | {total_rt / 60:.1f} min (" + ", ".join(f"{k} {v:.0f} s" for k, v in sorted(runtimes.items())) + ") |")
P("")
P("**How to read this report.** Every number below was produced by the scripts in `src/audit/` (listed at the end) run on "
  "the files named above; nothing was edited by hand. The original files were only read. *cleaned* = the "
  "`cleaned data/` folder (the dataset the paper describes); *raw* = the `raw data/` folder released with it. "
  "*Placeholder* = the value -1 that marks 'not installed'. *Filled-in* = a cleaned cell whose value is not the "
  "raw measurement (the raw cell was empty, held the -0.01 code, or held a value the cleaning replaced). "
  "Severity: *blocking* = the affected data cannot be used as published; *major* = materially changes results "
  "for some variables, files or periods unless handled; *minor* = small effect or documentation only; *none* = "
  "check passed.\n")
P("## Claims in the paper\n")
md_ct = MD("tmp")
md_ct.table(ct)
P(md_ct.parts[0])
for n_ in ["sec1", "sec2", "sec3", "sec4", "sec5", "sec5b", "sec6", "sec7", "sec8", "sec9"]:
    p = OUT / f"{n_}.md"
    if p.exists():
        P(p.read_text(encoding="utf-8"))

P("## 10. Summary\n")
md_st = MD("tmp")
md_st.table(st)
P(md_st.parts[0])

# top 5 problems
P("### Top 5 problems\n")
top5 = [
    f"**Real heat and cooling readings were turned into 'not installed'.** {J5['deleted_detail']['n_columns']} building "
    f"columns lost raw readings to the -1 placeholder: Cooling {deleted_pos.get('Cooling', 0):,} positive hourly readings in "
    f"{deleted_files.get('Cooling', 0)} buildings, Heat {deleted_pos.get('Heat', 0):,} in {deleted_files.get('Heat', 0)} buildings "
    f"(e.g. BN106 Cooling: {int(b106.raw_positive_cells):,} positive raw hours up to {b106.raw_max:.1f} Ton, all -1 in the cleaned file). "
    f"{J5['deleted_detail']['n_columns_q75_zero']} of these columns have a raw upper quartile of 0, so the 5 x Q75 "
    f"outlier threshold is 0. As a result Cooling is present in {c7['Cooling']['n_positive']} buildings "
    f"(paper: 66.0 % = {paper_n['Cooling']}) and Heat in {c7['Heat']['n_positive']} (paper: 37.4 % = {paper_n['Heat']}).",
    f"**Raw readings above the outlier threshold were overwritten by imputed values.** {replaced_total:,} raw readings above 5 x Q75 of their "
    f"column were replaced (Electricity {cat['Electricity']['replaced_value']:,}, PV {cat['PV']['replaced_value']:,}, "
    f"Cooling {cat['Cooling']['replaced_value']:,}, Heat {cat['Heat']['replaced_value']:,}). BN144 PV: {int(b144.replaced_value):,} of {int(b144.active_cells):,} "
    f"hours replaced; {pv_cn4['energy_share_pct']:.1f} % of community CN04's PV energy comes from filled-in cells. In total "
    f"{filled_total:,} building cells are filled-in; their exact positions are in `results/audit/imputation_mask.npz`.",
    f"**The community and region series are sums of the building files, not the source's measured totals.** The cleaned CN01-CN04 and "
    f"Total files are the sums of the 147 building files. Against the source's own totals in the raw files, those "
    f"buildings make up {rawh[('PV', 'Total')]['pooled_sum_over_agg_pct']:.1f} % of region PV, "
    f"{rawh[('Cooling', 'Total')]['pooled_sum_over_agg_pct']:.1f} % of region cooling, "
    f"{rawh[('Heat', 'Total')]['pooled_sum_over_agg_pct']:.1f} % of region heat, "
    f"{rawh[('PV', 'CN02')]['pooled_sum_over_agg_pct']:.1f} % of CN02 PV and "
    f"{rawh[('Cooling', 'CN01')]['pooled_sum_over_agg_pct']:.1f} % of CN01 cooling.",
    f"**Emissions are not computed as the paper describes.** Each building's own PV is subtracted (147 of 147 "
    f"buildings reproduced within 0.001 t), not a share of regional PV ({g_sh['files_all_within_0p001']} of 147). This "
    f"gives {J4['te_ghg']['GHG_negative']:,} negative hourly emission values in {J4['te_ghg']['GHG_negative_files']} buildings. "
    f"The source's own emission series (raw files, Emission/Total Energy = {ratio_raw:.4f} t/mmBTU) was replaced by a "
    f"recomputed one ({J7['const_ratio_expected']:.4f} t/mmBTU for buildings without PV).",
    f"**Long zero stretches inside active electricity series.** {zr['Electricity']['n_runs']} runs of >= 24 h of exact "
    f"0 between a building's first and last positive reading, {zr['Electricity']['hours']:,} hours in "
    f"{zr['Electricity']['n_files']} buildings. {z4_files} read 0 for the same {z4_h:,} hours "
    f"({z4_s} to {z4_e}); in the raw files {z4_raw_zero:,} of these {z4_cells:,} cells are 0 and {z4_raw_empty:,} are empty. Zeros also stand for 'not installed' "
    "in Total Energy and Emission, so these cannot be told apart from outages without the metered columns.",
]
for i, t in enumerate(top5, 1):
    P(f"{i}. {t}")
P("")

# scripts list
P("## Scripts and outputs\n")
P("Run from the repository root in the order of the table with `python -E -P -X utf8 src/audit/<script>` (`a05b` takes a scratch folder as "
  "argument; `common.py` is imported by the others). "
  "`results/audit/cache/` (about 1.2 GB) is rebuilt by `a00` and can be deleted.\n")
scr = []
_order = lambda q: (q.name != "a00_build_cache.py", q.name != "a_paper_tables.py", q.name == "common.py", q.name)
for p in sorted(SRC.glob("*.py"), key=_order):
    src = p.read_text(encoding="utf-8")
    try:
        doc = ast.get_docstring(ast.parse(src)) or ""
    except SyntaxError:
        doc = ""
    scr.append(dict(script=f"`{p.name}`", lines=len(src.splitlines()), purpose=" ".join(doc.split("\n\n")[0].split())))
md_s = MD("tmp")
md_s.table(pd.DataFrame(scr))
P(md_s.parts[0])
P("Outputs: `results/audit/per_building_summary.csv` (one row per file, all per-file metrics); "
  "`results/audit/imputation_mask_summary.csv` (one row per building x metered variable: cell counts per category and "
  "filled-in cells per year); `results/audit/imputation_mask.npz` (exact cell categories, int8 arrays 147 x 78,888 per "
  "variable, codes in Section 5); `results/audit/region_filled_share_hourly.csv.gz` (hourly share of each region series that "
  "comes from filled-in cells); `results/audit/out/` (section tables in markdown/JSON/CSV); `results/audit/paper/` (paper text "
  "layer and the transcribed Tables 1 and 4).\n")
appA = OUT / "appA.md"
if appA.exists():
    P(appA.read_text(encoding="utf-8"))
report = "\n".join(parts)
(AUDIT / "HEEW_audit.md").write_text(report, encoding="utf-8")
print("written", len(report), "chars;", report.count("\n"), "lines")
