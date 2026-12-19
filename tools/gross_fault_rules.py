"""Gross-fault candidates before any R5 revision: rules A and B on every building and metered variable, and BN139.

Analysis only (author's request, 2026-12-06): no data version changes. V1 stays the raw arm.

Rules, on raw valid building cells (v = 1: numeric, > -0.01, < 1e7; guide Eq. 1):
  A  part > whole: the reading is greater than its community's raw measured total at the same hour, where that total
     is valid and > 0 (communities CN01-CN04, `heew_io.CN_MEMBERS`). Decision variables: Electricity and PV. Cooling
     and Heat: information only (the measured totals do not cover the metered buildings there, F07).
  B  robust scale: the reading is above median + k * IQR of the building's positive valid raw readings (2014-2022),
     k = 20 and 50. IQR = Q75 - Q25 (numpy linear percentiles).
Each rule is compared with HEEW's code 3 (valid raw readings TCCA replaced) and with the current R5 (sentinels and
> 10 x the column's p99.9 of positive valid raw readings; `versions.r5_gross_outliers`).

BN139 Electricity: its code-3 readings (kW), the CN04 raw total at the same hours, and the CN04 total's change at the
start and end of each run of code-3 hours against its usual change at the same hour of day.

Outputs in results/gross_faults/:
  rule_summary.csv, rule_top_buildings.csv, rule_cells.csv.gz, rule_iqr.csv, rule_a_character.csv, rule_b_iqr0.csv,
  bn139_code3_cells.csv.gz,
  bn139_summary.json, summary.json, figures/bn139_raw_vs_published.{png,pdf}
Run from the repo root: python -E -P -X utf8 tools/gross_fault_rules.py   (about 1 min)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import load_energy, BN, IDX, CN_MEMBERS, GRID, YEAR, METERED, UNITS, ARCHIVE_SHA256, runs_of  # noqa: E402
from provenance import valid_raw                                                           # noqa: E402
import versions as vs                                                                      # noqa: E402

T0 = time.time()
OUT = REPO / "results" / "gross_faults"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
KS = (20, 50)
ROLE = {"E": "decision", "PV": "decision", "C": "information", "H": "information"}
COMMUNITY = {b: c for c, members in CN_MEMBERS.items() for b in members}
CHECKS = {}

RAW = load_energy("raw")
PUB = load_energy("published")
BROWS = [IDX[b] for b in BN]

summary_rows, top_rows, cell_frames, iqr_rows = [], [], [], []
for k in METERED:
    rb = RAW[k][BROWS]
    v = valid_raw(rb)
    m = vs.load_version("flags", k)["m"]
    r5 = vs.load_version("V2", k)["r5_outlier"]
    r5_re, _ = vs.r5_gross_outliers(rb)
    CHECKS[f"{k}_r5_recomputed_equals_stored"] = bool((r5_re == r5).all())
    CHECKS[f"{k}_code3_is_raw_above_code_threshold"] = bool((rb[m == 3] > -0.01).all())   # code 3 = raw > -0.01
    code3_sentinels = int(((m == 3) & (rb >= vs.SENTINEL)).sum())                         # not valid (v = 0)

    # rule A
    tot = np.vstack([RAW[k][IDX[COMMUNITY[b]]] for b in BN])
    tv = valid_raw(tot) & (tot > 0)
    with np.errstate(invalid="ignore"):
        A = v & tv & (rb > tot)
    # rule B
    thr = {kk: np.full(len(BN), np.inf) for kk in KS}
    for i in range(len(BN)):
        pos = rb[i, v[i] & (rb[i] > 0)]
        if len(pos):
            q25, med, q75 = np.percentile(pos, [25, 50, 75])
            for kk in KS:
                thr[kk][i] = med + kk * (q75 - q25)
            iqr_rows.append(dict(variable=k, building=BN[i], positive_cells=len(pos), median=med, q25=q25, q75=q75,
                                 iqr=q75 - q25, thr_k20=thr[20][i], thr_k50=thr[50][i],
                                 flagged_k20=int((v[i] & (rb[i] > thr[20][i])).sum()),
                                 flagged_k50=int((v[i] & (rb[i] > thr[50][i])).sum())))
    with np.errstate(invalid="ignore"):
        B = {kk: v & (rb > thr[kk][:, None]) for kk in KS}
    CHECKS[f"{k}_B50_subset_of_B20"] = bool(not (B[50] & ~B[20]).any())

    rules = {"A": A, "B20": B[20], "B50": B[50], "B20_not_A": B[20] & ~A, "B50_not_A": B[50] & ~A,
             "A_and_B20": A & B[20]}
    code3_total = int((m == 3).sum())
    r5_valid_total = int((r5 & v).sum())
    for name, f in rules.items():
        per_b = f.sum(1)
        summary_rows.append(dict(
            rule=name, variable=k, role=ROLE[k] if name.startswith("A") else "decision",
            valid_cells=int(v.sum()), evaluable_cells=int((v & tv).sum()) if name == "A" else int(v.sum()),
            flagged_cells=int(f.sum()), flagged_share_of_valid=float(f.sum() / v.sum()),
            buildings_flagged=int((per_b > 0).sum()),
            flagged_code3=int((f & (m == 3)).sum()), flagged_code0=int((f & (m == 0)).sum()),
            flagged_code4=int((f & (m == 4)).sum()), flagged_r5=int((f & r5).sum()),
            code3_cells=code3_total, code3_sentinel_cells=code3_sentinels, code3_share_flagged=float((f & (m == 3)).sum() / max(code3_total, 1)),
            r5_cells=int(r5.sum()), r5_valid_cells=r5_valid_total,
            r5_share_flagged=float((f & r5).sum() / max(r5_valid_total, 1))))
        for rank, i in enumerate(np.argsort(-per_b, kind="stable")[:10], 1):
            if per_b[i] == 0:
                break
            top_rows.append(dict(rule=name, variable=k, rank=rank, building=BN[i], community=COMMUNITY[BN[i]],
                                 flagged_cells=int(per_b[i]), code3=int((f[i] & (m[i] == 3)).sum()),
                                 code0=int((f[i] & (m[i] == 0)).sum()), r5=int((f[i] & r5[i]).sum()),
                                 years=f"{YEAR[f[i]].min()}-{YEAR[f[i]].max()}"))
    anyf = A | B[20]
    ii, tt = np.nonzero(anyf)
    cell_frames.append(pd.DataFrame(dict(
        variable=k, building=np.array(BN)[ii], time=GRID[tt].strftime("%Y-%m-%d %H:%M"), raw=rb[ii, tt],
        published=PUB[k][BROWS][ii, tt], code=m[ii, tt], community_total_raw=np.where(tv[ii, tt], tot[ii, tt], np.nan),
        A=A[ii, tt], B20=B[20][ii, tt], B50=B[50][ii, tt], R5=r5[ii, tt],
        thr_B20=thr[20][ii], thr_B50=thr[50][ii])))

S = pd.DataFrame(summary_rows)
S.to_csv(OUT / "rule_summary.csv", index=False)
pd.DataFrame(top_rows).to_csv(OUT / "rule_top_buildings.csv", index=False)
pd.concat(cell_frames).to_csv(OUT / "rule_cells.csv.gz", index=False, compression="gzip")
IQ = pd.DataFrame(iqr_rows)
IQ.to_csv(OUT / "rule_iqr.csv", index=False)
CHECKS["rule_cells_rows_match_A_or_B20"] = bool(
    sum(len(f) for f in cell_frames) == int(S[S.rule == "A"].flagged_cells.sum() + S[S.rule == "B20_not_A"].flagged_cells.sum()))

# what rule A catches: the building reading against the total (ratio), and the total against its usual value at the
# same hour of day (median of the valid > 0 totals at the same hour on the 14 days before and after)
CELLS = pd.concat(cell_frames, ignore_index=True)
char_rows = []
for k in METERED:
    a = CELLS[(CELLS.variable == k) & CELLS.A]
    if not len(a):
        continue
    rel = np.full(len(a), np.nan)
    for j, (bld, tm, tv_) in enumerate(zip(a.building, a.time, a.community_total_raw)):
        s = RAW[k][IDX[COMMUNITY[bld]]]
        ti = GRID.get_loc(pd.Timestamp(tm))
        w = np.arange(ti - 24 * 14, ti + 24 * 14 + 1, 24)
        w = w[(w >= 0) & (w < len(s)) & (w != ti)]
        w = w[valid_raw(s[w]) & (s[w] > 0)]
        if len(w):
            rel[j] = tv_ / np.median(s[w])
    ratio = (a.raw / a.community_total_raw).to_numpy()
    char_rows.append(dict(variable=k, role=ROLE[k], cells=len(a), ratio_median=float(np.median(ratio)),
                          ratio_p90=float(np.percentile(ratio, 90)), share_ratio_le_1_05=float(np.mean(ratio <= 1.05)),
                          total_over_usual_median=float(np.nanmedian(rel)),
                          share_total_below_half_usual=float(np.nanmean(rel < 0.5)),
                          cells_without_usual=int(np.isnan(rel).sum())))
pd.DataFrame(char_rows).to_csv(OUT / "rule_a_character.csv", index=False)
# rule B flags that come from columns whose positive readings have IQR = 0 (the threshold falls to the median)
IQ0 = IQ[IQ.iqr == 0]
iqr0_rows = [dict(variable=k, columns_iqr0=int((IQ0.variable == k).sum()),
                  B20_cells_from_iqr0=int(IQ0[IQ0.variable == k].flagged_k20.sum()),
                  B50_cells_from_iqr0=int(IQ0[IQ0.variable == k].flagged_k50.sum()),
                  B20_cells=int(S.query("rule == 'B20' and variable == @k").flagged_cells.iloc[0]),
                  B50_cells=int(S.query("rule == 'B50' and variable == @k").flagged_cells.iloc[0])) for k in METERED]
pd.DataFrame(iqr0_rows).to_csv(OUT / "rule_b_iqr0.csv", index=False)

# ---------------------------------------------------------------------------------------------------------- BN139
k, b, cn = "E", "BN139", COMMUNITY["BN139"]
r = RAW[k][IDX[b]]
p = PUB[k][IDX[b]]
c = RAW[k][IDX[cn]]
m = vs.load_version("flags", k)["m"][BN.index(b)]
v, cv = valid_raw(r), valid_raw(c) & (c > 0)
c3 = m == 3
pos = r[v & (r > 0)]
q25, med, q75, p999 = np.percentile(pos, [25, 50, 75, 99.9])
theta = float(pd.read_csv(REPO / "results/nb1_provenance/tcca_columns.csv").query("file == @b and variable == 'Electricity'")
              .theta.iloc[0])
t3 = np.flatnonzero(c3)
pd.DataFrame(dict(time=GRID[t3].strftime("%Y-%m-%d %H:%M"), raw_kW=r[t3], published_kW=p[t3],
                  CN04_raw_total_kW=np.where(cv[t3], c[t3], np.nan))).to_csv(
    OUT / "bn139_code3_cells.csv.gz", index=False, compression="gzip")

st, ln = runs_of(c3)
hod = GRID.hour.values


def pair_ok(t):
    return v[t] & v[t - 1] & cv[t] & cv[t - 1]


base = np.arange(1, len(r))
base = base[pair_ok(base) & ~c3[base] & ~c3[base - 1]]
base_by_hour = pd.DataFrame(dict(h=hod[base], d=c[base] - c[base - 1])).groupby("h").d.mean()


def steps(t):
    w = pd.Series(hod[t]).value_counts(normalize=True)
    usual = float((base_by_hour.reindex(w.index) * w).sum())
    dB, dC = r[t] - r[t - 1], c[t] - c[t - 1]
    by_year = {int(y): dict(n=int((YEAR[t] == y).sum()), bn139_step=float(dB[YEAR[t] == y].mean()),
                            cn04_step=float(dC[YEAR[t] == y].mean()))
               for y in np.unique(YEAR[t])}
    return dict(n=int(len(t)), bn139_step_mean_kW=float(dB.mean()), cn04_step_mean_kW=float(dC.mean()),
                cn04_usual_step_same_hours_kW=usual, cn04_excess_step_kW=float(dC.mean() - usual),
                pearson_r_bn139_vs_cn04_step=float(np.corrcoef(dB, dC)[0, 1]),
                hours_of_day_top5={int(h): int(n) for h, n in pd.Series(hod[t]).value_counts().head(5).items()},
                by_year=by_year)


on = st[st > 0]
on = on[pair_ok(on) & ~c3[on - 1]]
en = st + ln
en = en[en < len(r)]
en = en[pair_ok(en) & ~c3[en]]
B139 = dict(
    building=b, community=cn, unit=UNITS[k],
    valid_cells=int(v.sum()), positive_median_kW=float(med), positive_q25_kW=float(q25), positive_q75_kW=float(q75),
    positive_p999_kW=float(p999), tcca_theta_kW=theta, r5_threshold_kW=float(10 * p999),
    rule_B_threshold_kW={kk: float(med + kk * (q75 - q25)) for kk in KS},
    code3_cells=int(c3.sum()), code3_by_year={int(y): int(n) for y, n in pd.Series(YEAR[c3]).value_counts().sort_index().items()},
    code3_raw_kW=dict(min=float(r[c3].min()), median=float(np.median(r[c3])), max=float(r[c3].max())),
    code3_published_kW=dict(min=float(p[c3].min()), median=float(np.median(p[c3])), max=float(p[c3].max())),
    non_code3_valid_median_kW=float(np.median(r[v & ~c3])),
    cn04_valid_at_code3=int((cv & c3).sum()),
    cn04_at_code3_kW=dict(min=float(c[cv & c3].min()), median=float(np.median(c[cv & c3])), max=float(c[cv & c3].max())),
    code3_cells_above_cn04_total=int((c3 & cv & (r > c)).sum()),
    code3_raw_over_cn04_median=float(np.median(r[c3 & cv] / c[c3 & cv])),
    runs=dict(n=int(len(st)), length_counts={int(L): int(n) for L, n in pd.Series(ln).value_counts().sort_index().items()}),
    run_start=steps(on), run_end=steps(en))
FLAG = pd.concat(cell_frames).query("variable == 'E' and building == @b")
B139["rule_flags"] = dict(A=int(FLAG.A.sum()), B20=int(FLAG.B20.sum()), B50=int(FLAG.B50.sum()),
                          B20_code3=int((FLAG.B20 & (FLAG.code == 3)).sum()), B50_code3=int((FLAG.B50 & (FLAG.code == 3)).sum()))
CHECKS["bn139_code3_equals_tcca_outliers"] = bool(int(c3.sum()) == int(
    pd.read_csv(REPO / "results/nb1_provenance/tcca_columns.csv").query("file == @b and variable == 'Electricity'").n_outlier.iloc[0]))
(OUT / "bn139_summary.json").write_text(json.dumps(B139, indent=1), encoding="utf-8")

# ---------------------------------------------------------------------------------------------------------- figure
import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import matplotlib.dates as mdates                    # noqa: E402
import matplotlib.transforms                         # noqa: E402,F401

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "text.color": "#191919", "grid.color": "#e6e6e6", "figure.dpi": 110, "savefig.dpi": 300,
                     "lines.linewidth": 1.0})
RAWC, PUBC, CN04C = "#666666", "#f47230", "#ee7fac"        # NB1 Fig 3 colours (raw, published / synthetic, CN04)

# zoom week: the 2017 week with the most code-3 hours (2017 = the NB4 development validation year)
wk = pd.Series(c3 & (YEAR == 2017), index=GRID).resample("W-MON", label="left", closed="left").sum()
w0 = wk.idxmax()
z = (GRID >= w0) & (GRID < w0 + pd.Timedelta(days=7))
B139["figure_zoom_week_start"] = str(w0.date())

fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.6), gridspec_kw=dict(height_ratios=[1, 1, 1, 0.8]))
ylim = (0.05, 300)
a0 = ax[0]
a0.plot(GRID, np.where(v & (r > 0), r, np.nan), color=RAWC, lw=0.3)
a0.plot(GRID[c3], r[c3], ls="none", marker="o", ms=1.6, mec="none", color=PUBC, label="code 3 (replaced by HEEW)")
a0.set_yscale("log"); a0.set_ylim(*ylim); a0.set_ylabel("kW (log)")
a0.set_title(f"(a) BN139 Electricity, raw 2014–2022 ({int(c3.sum()):,} code-3 readings)", loc="left")
a0.axhline(theta, color="#191919", lw=0.6, ls="--")
a0.text(1.005, theta, "TCCA θ\n" + f"{theta:g} kW", fontsize=7, color="#191919", va="center", ha="left",
        transform=matplotlib.transforms.blended_transform_factory(a0.transAxes, a0.transData))
a0.legend(loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, markerscale=2, borderaxespad=0.2)
a1 = ax[1]
a1.plot(GRID, np.where(p > 0, p, np.nan), color=PUBC, lw=0.3)
a1.set_yscale("log"); a1.set_ylim(*ylim); a1.set_ylabel("kW (log)")
a1.set_title("(b) BN139 Electricity, published 2014–2022 (same scale)", loc="left")
for a in ax[:2]:
    a.xaxis.set_major_locator(mdates.YearLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.grid(axis="y", lw=0.4)
a2 = ax[2]
a2.plot(GRID[z], np.where(v[z], r[z], np.nan), color=RAWC, lw=1.0, label="raw")
a2.plot(GRID[z], p[z], color=PUBC, lw=1.0, label="published")
a2.plot(GRID[z & c3], r[z & c3], ls="none", marker="o", ms=3, mec="white", mew=0.5, color=PUBC)
a2.set_ylabel("kW"); a2.legend(loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, ncol=2, borderaxespad=0.2)
a2.set_title(f"(c) BN139, week of {w0:%Y-%m-%d} (dots: code-3 hours)", loc="left")
a3 = ax[3]
a3.plot(GRID[z], np.where(cv[z], c[z], np.nan), color=CN04C, lw=1.0)
for t in np.flatnonzero(z & c3):
    a3.axvspan(GRID[t] - pd.Timedelta("30min"), GRID[t] + pd.Timedelta("30min"), color=PUBC, alpha=0.15, lw=0)
a3.set_ylabel("kW"); a3.set_title(f"(d) {cn} raw measured total, same week (shaded: BN139 code-3 hours)", loc="left")
for a in ax[2:]:
    a.xaxis.set_major_locator(mdates.DayLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    a.grid(axis="y", lw=0.4)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"bn139_raw_vs_published.{ext}", bbox_inches="tight")
(OUT / "bn139_summary.json").write_text(json.dumps(B139, indent=1), encoding="utf-8")

res = dict(task="gross-fault candidates before an R5 revision (analysis only; no version changed)",
           archive_sha256=ARCHIVE_SHA256,
           ks=list(KS), roles=ROLE, runtime_s=round(time.time() - T0, 1), checks=CHECKS)
(OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(S.drop(columns=["valid_cells"]).to_string())
print(json.dumps(CHECKS, indent=1))
assert all(CHECKS.values()), CHECKS
