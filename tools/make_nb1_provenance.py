"""Generate notebooks/NB1_provenance.ipynb (P4 / NB1). Edit this file, never the notebook.

Run (from the repository root):
  python -E -P -X utf8 tools/make_nb1_provenance.py
  python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB1_provenance.ipynb \
      --ExecutePreprocessor.timeout=1800
"""
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# NB1 — Provenance of every HEEW cell (P4)

Guide §5 (typology), §10 (episode catalogue), §16 (Tab 2, Fig 1–3), §17 (gate: counts equal the audit).

**Inputs:** `data/raw/HEEW-20250912/` (raw and published CSV files, archive SHA-256 `6e206eec…2726`),
`results/audit/` (P0 audit outputs, used only for the equality checks).
**Outputs:** `results/nb1_provenance/` — `provenance_codes.npz`, `fill_labels.npz`, `zero_flags.npz`,
`phi_hourly.npz`, `tab2_typology.csv`, `curated_share_by_year.csv`, `fill_methods.csv`, `zero_runs.csv`,
`tcca_columns.csv`, `weather_flags.csv`, `episodes.csv`, `summary.json`, `figures/fig1–3`.
**Modules:** `src/heew_io.py`, `src/provenance.py`, `src/tcca.py`.
""")

code(r"""
import json, platform, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "heew_io.py").exists())
sys.path.insert(0, str(REPO / "src"))
from heew_io import (load_energy, load_weather, BN, CN, ENTITIES, IDX, BN_ROWS, CN_MEMBERS, AGG_MEMBERS, VARS,
                     METERED, UNITS, GRID, NT, YEAR, YEARS, runs_of)
from provenance import mask_codes, zero_run_flags, curated_share, weather_flags, CODES, FAMILY, FILLED
from tcca import tcca_column, published_value, LABELS

OUT = REPO / "results" / "nb1_provenance"; FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
AUD = REPO / "results" / "audit"
T0 = time.time(); CHECKS = {}
warnings.filterwarnings("ignore", "Mean of empty slice")
J3 = json.loads((AUD / "out" / "sec3.json").read_text(encoding="utf-8"))
J5 = json.loads((AUD / "out" / "sec5.json").read_text(encoding="utf-8"))
J6 = json.loads((AUD / "out" / "sec6.json").read_text(encoding="utf-8"))

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "text.color": "#191919", "grid.color": "#e6e6e6", "figure.dpi": 110, "savefig.dpi": 300,
                     "lines.linewidth": 1.2})
# families: P not installed (blank), M measured (grey), Q zero run (aqua), S synthetic (orange), D deleted (blue)
FAM_COL = {"P": "#ffffff", "M": "#d9d9d9", "Q": "#00b894", "S": "#f47230", "D": "#257de0"}
RAWC, PUBC = "#666666", "#f47230"
SERIES = {"Total": "#257de0", "CN01": "#f47230", "CN02": "#00b894", "CN03": "#f2a600", "CN04": "#ee7fac"}

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")

RAW = load_energy("raw"); PUB = load_energy("published")
for k in ("TE", "GHG"):
    RAW.pop(k); PUB.pop(k)
WR, WP = load_weather("raw"), load_weather("published")
print("loaded in", round(time.time() - T0), "s;", platform.python_version(), "numpy", np.__version__,
      "pandas", pd.__version__, "matplotlib", matplotlib.__version__)
""")

md(r"""
## 1. Provenance codes 0–6 (exact raw/published diff)
Same rule as the audit (`src/provenance.py::mask_codes`). Gate: identical to `results/audit/imputation_mask.npz`
and to the audit §5.1 counts.
""")

code(r"""
M = {v: mask_codes(RAW[v][BN_ROWS], PUB[v][BN_ROWS]) for v in METERED}
np.savez_compressed(OUT / "provenance_codes.npz", **M)
ref = np.load(AUD / "imputation_mask.npz")
CHECKS["codes_equal_audit_mask"] = all(int((M[v] != ref[v]).sum()) == 0 for v in METERED)
counts = pd.DataFrame({VARS[v]: [int((M[v] == c).sum()) for c in CODES] for v in METERED},
                      index=pd.Index([f"{c} {CODES[c]}" for c in CODES], name="code"))
CHECKS["code_counts_equal_audit_5_1"] = all(
    int((M[v] == c).sum()) == J5["categories"][VARS[v]][CODES[c]] for v in METERED for c in CODES)
assert CHECKS["codes_equal_audit_mask"] and CHECKS["code_counts_equal_audit_5_1"], CHECKS
counts
""")

md(r"""
## 2. How each cell was produced: the TCCA re-implementation (`src/tcca.py`)
The authors' cleaning is re-implemented step by step and run on every raw building column. Gate: after the final
rounding it reproduces every published building value. It also labels each cell with the step that produced it
(neighbour offset of the fill, random draw, or a −1 rule). This answers K1's open question (which offsets) and
gives the C-HEEW cleaner for the injection study (guide §11).
""")

code(r"""
t = time.time()
LAB, cols = {}, []
for v in METERED:
    L = np.zeros((len(BN), NT), np.int8); ndiff = 0
    for i, r in enumerate(BN_ROWS):
        x, lab, out, theta = tcca_column(RAW[v][r])
        ndiff += int((np.abs(published_value(x) - PUB[v][r]) > 1e-9).sum())
        L[i] = lab
        raw = RAW[v][r]; ok = ~np.isnan(raw) & (raw > -0.01)
        cols.append(dict(file=BN[i], variable=VARS[v], theta=theta, n_outlier=int(out.sum()),
                         raw_valid=int(ok.sum()), raw_max=float(np.nanmax(raw)) if ok.any() else np.nan,
                         **{LABELS[k]: int((lab == k).sum()) for k in LABELS}))
    LAB[v] = L
    CHECKS[f"tcca_reproduces_published_{v}"] = ndiff == 0
    print(VARS[v], "cells differing from published:", ndiff)
np.savez_compressed(OUT / "fill_labels.npz", **LAB)
tc = pd.DataFrame(cols); tc.to_csv(OUT / "tcca_columns.csv", index=False)
assert all(CHECKS[f"tcca_reproduces_published_{v}"] for v in METERED)
fm = []
for v in METERED:
    ct = pd.crosstab(pd.Series(M[v].ravel(), name="code"), pd.Series(LAB[v].ravel(), name="label"))
    for c in ct.index:
        for k in ct.columns:
            if ct.loc[c, k]:
                fm.append(dict(variable=VARS[v], code=int(c), code_name=CODES[c], label=int(k),
                               label_name=LABELS[k], cells=int(ct.loc[c, k])))
fm = pd.DataFrame(fm); fm.to_csv(OUT / "fill_methods.csv", index=False)
CHECKS["filled_cells_have_fill_labels"] = bool(fm[fm.code.isin(FILLED)].label.between(1, 5).all())
print("TCCA re-implementation:", round(time.time() - t), "s")
fm.pivot_table(index=["variable", "code_name"], columns="label_name", values="cells", fill_value=0)
""")

md(r"""
### 2b. Mechanisms behind the synthetic and deleted cells
Two mechanisms follow from the code and are counted here:
(i) **θ = 0 columns** — when Q75 of a column is 0, θ = 5·Q75 = 0, every positive reading is treated as an outlier,
the refilled column is all ≈ 0 and the zero-column rule sets it to −1;
(ii) **random draws of −1** — the random fallback samples from all non-NaN cells of the column, including the −1
cells of the leading run, so it can write −1 inside the active period.
""")

code(r"""
mech = []
for v in METERED:
    m, lab = M[v], LAB[v]
    fil = np.isin(m, FILLED)
    rawb = RAW[v][BN_ROWS]; pos = np.nan_to_num(rawb, nan=0) > 0
    th0 = tc[(tc.variable == VARS[v]) & (tc.theta == 0) & (tc.raw_max > 0)]
    pubm1_rand = (lab == 5) & (PUB[v][BN_ROWS] == -1)
    mech.append(dict(variable=VARS[v], filled_cells=int(fil.sum()),
                     filled_by_neighbour_pair=int((fil & np.isin(lab, (1, 2, 3, 4))).sum()),
                     filled_by_random_draw=int((fil & (lab == 5)).sum()),
                     random_draw_pct_of_filled=100 * (fil & (lab == 5)).sum() / fil.sum(),
                     theta0_columns_with_positive_raw=len(th0),
                     deleted_cells=int((m == 4).sum()), deleted_positive_cells=int(((m == 4) & pos).sum()),
                     deleted_positive_by_zero_column_rule=int(((m == 4) & pos & (lab == 8)).sum()),
                     deleted_positive_by_random_draw_of_minus1=int(((m == 4) & pos & (lab == 5)).sum()),
                     random_draws_that_wrote_minus1=int(pubm1_rand.sum()),
                     columns_with_random_minus1=int(pubm1_rand.any(1).sum())))
    mech[-1]["deleted_files"] = int((m == 4).any(1).sum())
mech = pd.DataFrame(mech); mech.to_csv(OUT / "tcca_mechanisms.csv", index=False)
ref = {r["variable"]: r for r in J5["deleted"]}
CHECKS["deleted_equal_audit_5_2"] = all(
    (r.deleted_cells, r.deleted_positive_cells, r.deleted_files) ==
    ((ref[r.variable]["deleted_cells"], ref[r.variable]["deleted_positive"], ref[r.variable]["files"])
     if r.variable in ref else (0, 0, 0)) for r in mech.itertuples())
assert CHECKS["deleted_equal_audit_5_2"]
mech.set_index("variable").T
""")

md(r"""
## 3. Flag Z — zero runs ≥ 24 h inside active periods (guide Eq. 3)
On published values, all 152 files. Gate: equal to audit §3.4 per variable.
""")

code(r"""
Z, ZR = {}, []
for v in METERED:
    Zv, runs = zero_run_flags(PUB[v])
    Z[v] = Zv
    runs["file"] = [ENTITIES[i] for i in runs.row]; runs["variable"] = VARS[v]
    ZR.append(runs)
ZR = pd.concat(ZR, ignore_index=True)
ZR["start_time"] = GRID[ZR.start].strftime("%Y-%m-%d %H:00")
ZR["end_time"] = GRID[ZR.start + ZR.hours - 1].strftime("%Y-%m-%d %H:00")
ZR.drop(columns="row").to_csv(OUT / "zero_runs.csv", index=False)
np.savez_compressed(OUT / "zero_flags.npz", **{v: np.packbits(Z[v], axis=1) for v in METERED})
zt = ZR.groupby("variable").agg(n_runs=("hours", "size"), n_files=("file", "nunique"), hours=("hours", "sum"))
ref = {r["variable"]: r for r in J3["zero_runs"]}
CHECKS["zero_runs_equal_audit"] = all(
    (zt.loc[k, "n_runs"], zt.loc[k, "n_files"], zt.loc[k, "hours"]) == (ref[k]["n_runs"], ref[k]["n_files"], ref[k]["hours"])
    for k in zt.index)
assert CHECKS["zero_runs_equal_audit"]
zcode = pd.DataFrame({VARS[v]: pd.Series(M[v][Z[v][BN_ROWS]]).value_counts().reindex(range(7), fill_value=0)
                      for v in METERED}).rename(index=CODES)
print("Z runs:"); print(zt); print("Provenance code of the Z cells in building files:"); zcode
""")

md(r"""
## 4. Flag A — curated share φ of each aggregate (guide Eq. 4)
Gate: energy shares equal the audit §5.4 table (Region = Total).
""")

code(r"""
PHI, rows, yrows = {}, [], []
for v in METERED:
    for agg, mem in AGG_MEMBERS.items():
        ii = [BN.index(b) for b in mem]
        pm = PUB[v][[IDX[b] for b in mem]]
        num, den = curated_share(pm, M[v][ii])
        phi = np.divide(num, den, out=np.zeros(NT), where=den > 0)
        PHI[f"{agg}|{v}"] = phi.astype(np.float32)
        rm = RAW[v][[IDX[b] for b in mem]]
        dele = np.where((M[v][ii] == 4) & (rm > 0), rm, 0.0).sum(0)
        rows.append(dict(series=agg, variable=VARS[v],
                         energy_share_pct=100 * num.sum() / den.sum() if den.sum() else np.nan,
                         hours_phi_gt0=int((phi > 0).sum()), hours_phi_gt_10pct=int((phi > 0.1).sum()),
                         hours_phi_gt_50pct=int((phi > 0.5).sum()), max_phi_pct=100 * float(phi.max())))
        for y in YEARS:
            s = YEAR == y
            yrows.append(dict(series=agg, variable=VARS[v], year=y,
                              filled_share_pct=100 * num[s].sum() / den[s].sum() if den[s].sum() else np.nan,
                              deleted_share_pct=100 * dele[s].sum() / (den[s].sum() + dele[s].sum())
                              if (den[s].sum() + dele[s].sum()) else np.nan))
np.savez_compressed(OUT / "phi_hourly.npz", **PHI)
ph = pd.DataFrame(rows)
cy = pd.DataFrame(yrows); cy.to_csv(OUT / "curated_share_by_year.csv", index=False)
ref = {(r["scope"].replace("Region", "Total"), r["variable"]): r for r in J5["region_share"]}
CHECKS["phi_equal_audit"] = all(
    np.isclose(r.energy_share_pct, ref[(r.series, r.variable)]["energy_share_pct"], equal_nan=True)
    and r.hours_phi_gt_50pct == ref[(r.series, r.variable)]["hours_share_gt_50pct"] for r in ph.itertuples())
assert CHECKS["phi_equal_audit"]
ph
""")

md(r"""
## 5. Flag W — weather cells filled or impossible
Gate: filled cells equal the audit §5.6 total.
""")

code(r"""
WF = weather_flags(WR, WP)
fcols = [f"filled_{c}" for c in WP.columns]
CHECKS["weather_filled_equal_audit"] = int(WF[fcols].values.sum()) == J5["weather"]["total_filled"]
assert CHECKS["weather_filled_equal_audit"]
wsel = WF[WF.any_filled | WF.impossible].copy()
wsel.index.name = "time"; wsel.astype(int).to_csv(OUT / "weather_flags.csv")
raw_imp = weather_flags(WR, WR)
W = dict(filled_cells=int(WF[fcols].values.sum()), filled_hours=int(WF.any_filled.sum()),
         impossible_TTdRH0_hours=int(WF.impossible_TTdRH0.sum()), impossible_P0_hours=int(WF.impossible_P0.sum()),
         impossible_hours=int(WF.impossible.sum()), impossible_hours_also_in_raw=int((WF.impossible & raw_imp.impossible).sum()),
         first_impossible=str(WF.index[WF.impossible][0])[:16])
W
""")

md(r"""
## 6. Tab 2 — typology with counts (guide §5)
Counts are cells of the 147 building files (codes 0–6, Z), aggregate-hours with φ > 0 over Total and CN01–CN04 (A),
and weather cells or hours (W).
""")

code(r"""
def n(v, c): return int((M[v] == c).sum())
b144 = BN.index("BN144"); b106 = BN.index("BN106")
late = [b for b in BN if np.isnan(RAW["E"][IDX[b]][0]) and not np.isnan(RAW["E"][IDX[b]]).all()]
# K1 window: the run of hours with region Electricity phi > 0.5 that contains the longest all-empty run
k1 = np.isnan(RAW["E"][BN_ROWS]).all(0)
k1s, k1l = runs_of(k1); s0 = int(k1s[np.argmax(k1l)])
hs, hl = runs_of(PHI["Total|E"] > 0.5)
jj = int(np.flatnonzero((hs <= s0) & (hs + hl > s0))[0]); w0, wl = int(hs[jj]), int(hl[jj])
PHD = ph.set_index(["series", "variable"])
EX = {
    "0": "most cells",
    "1": f"{GRID[w0]:%Y-%m-%d %H:00} + {wl} h: region Electricity 100 % synthetic; all 147 BN raw-empty in {int(k1l.max())} of these hours",
    "2": f"Electricity {n('E', 2):,} cells",
    "3": f"BN144 PV: {int((M['PV'][b144] == 3).sum()):,} h replaced",
    "4": f"BN106 Cooling: {int(((M['C'][b106] == 4) & (RAW['C'][IDX['BN106']] > 0)).sum()):,} positive h, "
         f"max {np.nanmax(RAW['C'][IDX['BN106']]):.1f} Ton",
    "5": f"{len(late)} buildings whose raw Electricity starts empty",
    "6": f"PV {n('PV', 6):,} cells",
    "Z": "BN110-BN113 Electricity, 23,289 h each",
    "A": f"CN04 PV: phi = {PHD.loc[('CN04', 'PV'), 'energy_share_pct']:.1f} % of energy",
}
rows = [dict(code=str(c), type=CODES[c], family=FAMILY[c], level="BN", unit="cells",
             **{VARS[v]: n(v, c) for v in METERED}, weather=np.nan, example=EX[str(c)]) for c in CODES]
rows.append(dict(code="Z", type="zero_run_ge_24h", family="Q", level="BN", unit="cells",
                 **{VARS[v]: int(Z[v][BN_ROWS].sum()) for v in METERED}, weather=np.nan, example=EX["Z"]))
rows.append(dict(code="A", type="aggregate_with_curated_members", family="derived", level="CN, Total",
                 unit="aggregate-hours with phi > 0 (Total + 4 CN)",
                 **{VARS[v]: sum(int((PHI[f"{g}|{v}"] > 0).sum()) for g in AGG_MEMBERS) for v in METERED},
                 weather=np.nan, example=EX["A"]))
rows.append(dict(code="W", type="weather_filled", family="S", level="region", unit="cells",
                 weather=W["filled_cells"], example=f"{W['filled_hours']} hours with >= 1 filled cell"))
rows.append(dict(code="W", type="weather_impossible", family="Q", level="region", unit="hours",
                 weather=W["impossible_hours"], example=f"from {W['first_impossible']}"))
T2 = pd.DataFrame(rows)
T2.to_csv(OUT / "tab2_typology.csv", index=False)
T2
""")

md(r"""
## 7. Fig 1 — provenance heatmap (buildings × days)
A day is coloured by the most severe family it contains: D > S > Q > M > P.
""")

code(r"""
ND = NT // 24
cmap = ListedColormap([FAM_COL[f] for f in ["P", "M", "Q", "S", "D"]])
fig, axes = plt.subplots(4, 1, figsize=(7.2, 8.6), sharex=True)
for ax, v in zip(axes, METERED):
    m = M[v]
    cat = np.select([np.isin(m, (5, 6)), m == 0, np.isin(m, FILLED), m == 4], [0, 1, 3, 4], 0).astype(np.int8)
    cat[(m == 0) & Z[v][BN_ROWS]] = 2
    day = cat.reshape(len(BN), ND, 24).max(axis=2)
    ax.imshow(day, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-0.5, vmax=4.5)
    for b in (11, 36, 136):
        ax.axhline(b - 0.5, color="#191919", lw=0.5)
    ax.set_yticks([5, 23.5, 86, 141]); ax.set_yticklabels(["CN01", "CN02", "CN03", "CN04"])
    ax.set_ylabel(f"{VARS[v]}\nbuildings", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
yr = [(pd.Timestamp(f"{y}-01-01") - GRID[0]).days for y in YEARS]
axes[-1].set_xticks(yr); axes[-1].set_xticklabels(YEARS)
axes[0].legend(handles=[Patch(facecolor=FAM_COL[k], edgecolor="#666666", lw=0.4, label=l) for k, l in
                        [("M", "measured"), ("S", "synthetic (filled or replaced)"), ("D", "reading deleted to -1"),
                         ("Q", "zero run >= 24 h"), ("P", "not installed (-1)")]],
               ncol=5, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, handlelength=1.2)
fig.tight_layout(); save(fig, "fig1_provenance_heatmap"); plt.show()
""")

md(r"""
## 8. Fig 2 — curated share by variable, aggregate and year
Top: share of the aggregate's energy that comes from synthetic member cells (φ pooled by year). Bottom: deleted raw
readings as a share of (published energy + deleted energy). One log axis for all panels (shares span 10⁻⁴–100 %);
years with a share of 0 are not drawn (the line breaks there).
""")

code(r"""
from matplotlib.ticker import FuncFormatter, LogLocator
pos = cy[["filled_share_pct", "deleted_share_pct"]].stack(); pos = pos[pos > 0]
lo = 10 ** np.floor(np.log10(pos.min()))
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True)
for j, v in enumerate(METERED):
    d = cy[cy.variable == VARS[v]]
    for i, col in enumerate(["filled_share_pct", "deleted_share_pct"]):
        ax = axes[i, j]
        for g in AGG_MEMBERS:
            s = d[d.series == g]
            ax.plot(s.year, s[col].where(s[col] > 0), color=SERIES[g], marker="o", ms=2.5, lw=1.2, label=g)
        ax.set_yscale("log"); ax.set_ylim(lo, 200)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.grid(axis="y", lw=0.4)
        if not (d[col] > 0).any():
            ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center", color="#666666")
        if i == 0: ax.set_title(VARS[v])
        if j == 0: ax.set_ylabel("synthetic share (%)" if i == 0 else "deleted share (%)")
        ax.set_xticks([2014, 2018, 2022])
handles = [plt.Line2D([], [], color=SERIES[g], marker="o", ms=2.5, lw=1.2) for g in AGG_MEMBERS]
fig.legend(handles, ["Total (region)"] + list(CN), ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.tight_layout(); save(fig, "fig2_curated_share"); plt.show()
""")

md(r"""
## 9. Fig 3 — episodes K1, K3, K4: raw vs published
""")

code(r"""
fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6))
LEG = dict(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
# K1: region electricity around the K1 window (phi > 0.5 run that contains the all-empty run)
a, b = w0 - 48, w0 + wl + 48
rb = RAW["E"][BN_ROWS][:, a:b]
rawsum = np.where(rb > -0.01, rb, 0).sum(0)
rawsum[np.isnan(rb).all(0)] = np.nan
ax = axes[0]; t = GRID[a:b]
ax.plot(t, PUB["E"][IDX["Total"]][a:b] / 1e3, color=PUBC, label="published Total")
ax.plot(t, rawsum / 1e3, color=RAWC, label="sum of valid raw building readings")
ax.axvspan(GRID[w0] - pd.Timedelta("30min"), GRID[w0 + wl - 1] + pd.Timedelta("30min"), color=PUBC, alpha=0.12, lw=0)
ax.set_ylabel("Electricity (MW)")
ax.set_title(f"K1 — region Electricity 100 % synthetic for {wl} h", loc="left")
ax.legend(**LEG)
# K3: BN144 PV, week with the most replaced cells
r144 = RAW["PV"][IDX["BN144"]]; p144 = PUB["PV"][IDX["BN144"]]; rep = M["PV"][b144] == 3
wk = int(np.argmax(np.convolve(rep, np.ones(168), "valid"))); a, b = wk, wk + 168
ax = axes[1]; t = GRID[a:b]
ax.plot(t, r144[a:b], color=RAWC, label="raw")
ax.plot(t, p144[a:b], color=PUBC, label="published")
th = float(tc[(tc.file == "BN144") & (tc.variable == "PV")].theta.iloc[0])
ax.axhline(th, color="#191919", lw=0.6, ls="--")
ax.annotate(f"θ = 5·Q75 = {th:.2f} kW", (t[0], th), xytext=(2, 3), textcoords="offset points", fontsize=7,
            va="bottom", bbox=dict(fc="white", ec="none", pad=0.5))
ax.set_ylabel("PV (kW)"); ax.set_title(f"K3 — BN144 PV: {int(rep.sum()):,} readings above θ replaced", loc="left")
ax.legend(**LEG)
# K4: BN106 cooling, daily mean from the start to six months after the last positive reading
r106 = RAW["C"][IDX["BN106"]]; p106 = PUB["C"][IDX["BN106"]]
lastpos = int(np.flatnonzero(np.nan_to_num(r106, nan=0) > 0)[-1]); a, b = 0, min(NT, lastpos + 183 * 24)
ax = axes[2]; t = GRID[a:b]
ax.plot(pd.Series(np.where(r106[a:b] > -0.01, r106[a:b], np.nan), index=t).resample("D").mean(), color=RAWC,
        label="raw (daily mean)")
ax.plot(pd.Series(p106[a:b], index=t).resample("D").mean(), color="#257de0", label="published (-1 everywhere)")
ax.set_ylabel("Cooling (Ton)")
ax.set_title(f"K4 — BN106 Cooling: θ = 0, {int(((M['C'][b106] == 4) & (r106 > 0)).sum()):,} positive readings set to -1",
             loc="left")
ax.legend(frameon=False, loc="upper left")
for ax in axes: ax.grid(axis="y", lw=0.4)
fig.tight_layout(); save(fig, "fig3_episodes"); plt.show()
""")

md(r"""
## 10. Episode catalogue K1–K8 (guide §10) with the checks listed there
""")

code(r"""
E = []
def label_mix(v, mask2d):
    lab = LAB[v][mask2d]; m = M[v][mask2d]
    return "; ".join(f"{LABELS[k]} {int((lab == k).sum()):,}" for k in LABELS if (lab == k).any())

def hour_info(h):
    r = RAW["E"][BN_ROWS][:, h]
    return dict(empty=int(np.isnan(r).sum()), coded=int((r <= -0.01).sum()), zero=int((r == 0).sum()),
                rawsum=float(np.where(r > -0.01, r, 0).sum()), phi=100 * float(PHI["Total|E"][h]))
# K1 and K2: campus-wide raw gaps (hours with region Electricity phi > 0.5)
big = PHI["Total|E"] > 0.5
k1mask = np.zeros_like(M["E"], bool); k1mask[:, w0:w0 + wl] = True
last, before, before2 = hour_info(w0 + wl - 1), hour_info(w0 - 1), hour_info(w0 - 2)
E.append(dict(id="K1", episode=f"{GRID[w0]:%Y-%m-%d %H:00} to {GRID[w0 + wl - 1]:%Y-%m-%d %H:00}",
              type="1 at all BN; A", cells=int((k1mask & np.isin(M["E"], FILLED)).sum()),
              numbers=f"{wl} h with region Electricity phi >= {100 * PHI['Total|E'][w0:w0 + wl].min():.1f} %; all 147 BN raw-empty "
                      f"in {int(k1l.max())} h; last hour ({GRID[w0 + wl - 1]:%H:00}): {last['empty']} empty, {last['coded']} coded, "
                      f"{last['zero']} readings of exactly 0 (code 0, kept); hour before ({GRID[w0 - 1]:%H:00}): {before['empty']} empty, "
                      f"{before['coded']} coded, valid raw sum {before['rawsum']:,.0f} kW vs {before2['rawsum']:,.0f} kW one hour earlier",
              check="fill offsets used: " + label_mix("E", k1mask & np.isin(M["E"], FILLED))))
k2h = np.flatnonzero(big & ~k1mask[0])
k2mask = np.zeros_like(k1mask); k2mask[:, k2h] = True
E.append(dict(id="K2", episode="; ".join(f"{GRID[i]:%Y-%m-%d %H:00}" for i in k2h), type="1; A",
              cells=int((k2mask & np.isin(M["E"], FILLED)).sum()),
              numbers="; ".join(f"{GRID[i]:%Y-%m-%d %H:00} phi {hour_info(i)['phi']:.1f} %, {hour_info(i)['empty']} BN empty"
                                for i in k2h) +
                      f"; hours with every BN raw-empty in the whole record: {int(k1.sum())} in {len(k1s)} runs",
              check="fill offsets used: " + label_mix("E", k2mask & np.isin(M["E"], FILLED))))
# K3
r3 = tc[(tc.file == "BN144") & (tc.variable == "PV")].iloc[0]
E.append(dict(id="K3", episode="BN144 PV", type="3", cells=int(rep.sum()),
              numbers=f"theta = 5 x Q75 = {r3.theta:.2f} kW; raw max {r3.raw_max:.1f} kW; "
                      f"{100 * r144[rep].sum() / np.nansum(np.clip(r144, 0, None)):.1f} % of BN144 raw PV energy replaced; "
                      f"CN04 PV phi {ph.set_index(['series','variable']).loc[('CN04','PV'),'energy_share_pct']:.1f} %",
              check="fill offsets used: " + label_mix("PV", np.isin(M["PV"], FILLED) & (np.arange(len(BN))[:, None] == b144))))
# K4: deleted columns, and coverage of the measured community totals
dl = []
for v in ("C", "H"):
    for i, bname in enumerate(BN):
        k = int(((M[v][i] == 4) & (RAW[v][IDX[bname]] > 0)).sum())
        if k:
            rr = tc[(tc.file == bname) & (tc.variable == VARS[v])].iloc[0]
            dl.append(dict(file=bname, variable=VARS[v], deleted_positive_h=k, raw_max=rr.raw_max, theta=rr.theta,
                           zero_column_rule=bool(rr.zero_column_minus1 == NT)))
dl = pd.DataFrame(dl).sort_values(["variable", "deleted_positive_h"], ascending=[True, False])
dl.to_csv(OUT / "deleted_columns.csv", index=False)
k4 = dl[(dl.variable == "Cooling") & dl.file.isin(["BN106", "BN037", "BN082"])].set_index("file").loc[["BN106", "BN037", "BN082"]]
# check against the CN03 total of the raw files, in hours when deleted CN03 Cooling readings are > 0
mem = CN_MEMBERS["CN03"]; ii = [BN.index(b) for b in mem]; rr_ = [IDX[b] for b in mem]
tot = RAW["C"][IDX["CN03"]]; okt = (tot > -0.01) & (tot < 1e7)
pubm = np.where(PUB["C"][rr_] == -1, 0, PUB["C"][rr_]).sum(0)
rmC = RAW["C"][rr_]
delr = np.where((M["C"][ii] == 4) & (rmC > 0) & (rmC < 1e7), rmC, 0).sum(0)
hh = okt & (delr > 0)
r4 = float(np.corrcoef((tot - pubm)[hh], delr[hh])[0, 1])
K4CHK = dict(hours=int(hh.sum()), first=f"{GRID[hh][0]:%Y-%m-%d}", last=f"{GRID[hh][-1]:%Y-%m-%d}",
             published_members_pct=100 * pubm[hh].sum() / tot[hh].sum(),
             with_deleted_pct=100 * (pubm[hh] + delr[hh]).sum() / tot[hh].sum(), r_residual_deleted=r4)
by = dl.groupby("variable").agg(columns=("file", "size"), theta0_zero_column=("zero_column_rule", "sum"),
                                positive_h=("deleted_positive_h", "sum"))
E.append(dict(id="K4", episode="BN106 / BN037 / BN082 Cooling", type="4",
              cells=int(k4.deleted_positive_h.sum()),
              numbers="; ".join(f"{f}: {r.deleted_positive_h:,} positive h, raw max {r.raw_max:,.1f} Ton, theta {r.theta:g}, "
                                f"zero-column rule {'yes' if r.zero_column_rule else 'no'}" for f, r in k4.iterrows()) +
                      "; all deleted columns: " + "; ".join(f"{v} {r.columns} columns ({int(r.theta0_zero_column)} by theta = 0 "
                                                             f"and the zero-column rule), {r.positive_h:,} positive h" for v, r in by.iterrows()),
              check=f"CN03 total in the raw files, {K4CHK['hours']:,} h ({K4CHK['first']} to {K4CHK['last']}) with deleted CN03 "
                    f"Cooling readings > 0: published members sum to {K4CHK['published_members_pct']:.1f} % of it, "
                    f"{K4CHK['with_deleted_pct']:.1f} % with the deleted readings added back; Pearson r between "
                    f"(CN03 total - published members) and the deleted readings = {r4:.2f}"))
# K5: BN110-BN113 zero run, and what the measured CN03 total does at its start
k5 = ZR[(ZR.variable == "Electricity") & ZR.file.isin(["BN110", "BN111", "BN112", "BN113"])].sort_values("hours").iloc[-1]
st, L = int(k5.start), int(k5.hours); w = 30 * 24
four = [IDX[b] for b in ["BN110", "BN111", "BN112", "BN113"]]
others = [IDX[b] for b in CN_MEMBERS["CN03"] if b not in ["BN110", "BN111", "BN112", "BN113"]]
def mean_valid(x): x = np.where((x > -0.01) & (x <= 1e7), x, np.nan); return float(np.nanmean(x))
cn3b, cn3a = mean_valid(RAW["E"][IDX["CN03"]][st - w:st]), mean_valid(RAW["E"][IDX["CN03"]][st:st + w])
fb = float(np.nansum([mean_valid(RAW["E"][i][st - w:st]) for i in four]))
ob = float(np.nansum([mean_valid(RAW["E"][i][st - w:st]) for i in others]))
oa = float(np.nansum([mean_valid(RAW["E"][i][st:st + w]) for i in others]))
rz = RAW["E"][four][:, st:st + L]
E.append(dict(id="K5", episode=f"BN110-BN113 Electricity {k5.start_time} to {k5.end_time}", type="Z",
              cells=int(4 * L),
              numbers=f"{L:,} h; raw cells 0: {int((rz == 0).sum()):,}, empty: {int(np.isnan(rz).sum()):,} of {rz.size:,}",
              check=f"30 days before vs after the start: the 4 buildings averaged {fb:,.0f} kW before; measured CN03 total "
                    f"{cn3b:,.0f} -> {cn3a:,.0f} kW ({cn3a - cn3b:+,.0f}); other CN03 members {ob:,.0f} -> {oa:,.0f} kW ({oa - ob:+,.0f})"))
# K6: interior -1 in active Electricity
it = np.zeros_like(M["E"], bool)
for i in range(len(BN)):
    pv_ = PUB["E"][BN_ROWS[i]]; nz = np.flatnonzero(pv_ != -1)
    if len(nz): it[i, nz[0]:nz[-1] + 1] = pv_[nz[0]:nz[-1] + 1] == -1
files6 = [BN[i] for i in np.flatnonzero(it.any(1))]
E.append(dict(id="K6", episode="interior -1 in Electricity: " + ", ".join(files6), type="4/6", cells=int(it.sum()),
              numbers=f"BN053 {int(it[BN.index('BN053')].sum())} cells; codes: " +
                      "; ".join(f"{CODES[c]} {int((M['E'][it] == c).sum())}" for c in CODES if (M['E'][it] == c).any()),
              check="producing step: " + label_mix("E", it) + "; leading -1 cells in the same columns (the pool the "
                    "random draw samples from): " + ", ".join(
                        f"{f} {int(tc[(tc.file == f) & (tc.variable == 'Electricity')].leading_minus1.iloc[0]):,}" for f in files6)))
# K7: weather zeros
E.append(dict(id="K7", episode=f"weather from {W['first_impossible']}", type="W", cells=W["impossible_hours"],
              numbers=f"T = Td = RH = 0: {W['impossible_TTdRH0_hours']} h; pressure 0: {W['impossible_P0_hours']} h",
              check=f"{W['impossible_hours_also_in_raw']} of {W['impossible_hours']} impossible hours are already in the raw file"))
# K8: electricity aggregate drift and the number of metered buildings per year
dr = []
meas = RAW["E"][IDX["Total"]]; okm = (meas > 0) & (meas <= 1e7)
rm = RAW["E"][BN_ROWS]; rm = np.where((rm > -0.01) & (rm <= 1e7), rm, 0).sum(0)
for y in YEARS:
    s = (YEAR == y) & okm
    nb = int((np.nan_to_num(RAW["E"][BN_ROWS][:, YEAR == y], nan=0) > 0).any(1).sum())
    dr.append(f"{y}: {100 * rm[s].sum() / meas[s].sum():.1f} % ({nb} BN)")
E.append(dict(id="K8", episode="sum of raw buildings vs measured region Electricity", type="A", cells=0,
              numbers="; ".join(dr), check="buildings with any positive raw Electricity per year in brackets"))
EP = pd.DataFrame(E); EP.to_csv(OUT / "episodes.csv", index=False)
pd.set_option("display.max_colwidth", 400); EP
""")

md(r"""
## 11. Summary and gate
""")

code(r"""
S = dict(notebook="NB1_provenance", python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
         matplotlib=matplotlib.__version__, runtime_s=round(time.time() - T0, 1), archive_sha256=
         json.loads((REPO / "data" / "interim" / "heew_raw_energy.json").read_text())["archive_sha256"],
         checks=CHECKS, code_counts=counts.to_dict(), zero_runs=zt.reset_index().to_dict("records"),
         weather=W, phi=ph.to_dict("records"), mechanisms=mech.to_dict("records"),
         k1_window=dict(start=f"{GRID[w0]:%Y-%m-%d %H:00}", hours=wl), k4_check=K4CHK)
(OUT / "summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8")
print(json.dumps(CHECKS, indent=1))
assert all(CHECKS.values()), "gate failed"
print("GATE PASS — NB1 counts equal the audit; TCCA re-implementation reproduces the published values")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"}})
path = REPO / "notebooks" / "NB1_provenance.ipynb"
nbf.write(nb, path)
print("wrote", path.relative_to(REPO), len(cells), "cells")
