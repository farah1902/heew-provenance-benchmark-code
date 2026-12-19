"""Generate notebooks/NB7_figures.ipynb: the paper's main display items (D73), from stored results only.
Edit this file, never the notebook. Run (from the repository root; about 1 min):
  python -E -P -X utf8 tools/make_nb7_figures.py
  python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB7_figures.ipynb \
      --ExecutePreprocessor.timeout=1800
Outputs: paper/figures/fig1..fig6 (.pdf vector with TrueType fonts, .png 600 dpi, the plotted data as .csv beside
each), paper/tables/tab1, tab2 (.csv + booktabs .tex), paper/figures/nb7_manifest.json (hashes, inputs, checks).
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
# NB7 — Main figures and tables (D73)
Every item is drawn from stored results (no prediction, no new score): `results/nb1_provenance/`, `results/nb5/test/`
(the D60 pass and the D70 review tables), `results/nb6_bdg2/`. Rules (D73): no title inside an image (the caption
carries it), TrueType fonts (Arial), journal widths 90 mm (single column) and 190 mm (full page), derived from the
guide's minimum widths (1063 and 2244 px at 300 dpi); the plotted numbers are written next to each figure as CSV.
Colours follow the entity across the paper (V0 = C-HEEW = HEEW's synthetic cells, vermillion; V1 blue; V2 green;
C-lin sky blue; C-snaive orange; C-BDG2 reddish purple) and are checked below for colour-vision deficiency.
""")

code(r"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "heew_io.py").exists())
sys.path.insert(0, str(REPO / "src"))
from heew_io import BN, BN_ROWS, CN_MEMBERS, ENTITIES, METERED, VARS, GRID, NT, YEARS
NB1 = REPO / "results" / "nb1_provenance"; T5 = REPO / "results" / "nb5" / "test"; REV = T5 / "review"
NB6 = REPO / "results" / "nb6_bdg2"
FIG = REPO / "paper" / "figures"; TAB = REPO / "paper" / "tables"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)
T0 = time.time(); CHECKS = {}; INPUTS = set(); OUTPUTS = []
MM = 1 / 25.4; W1, W2 = 90 * MM, 190 * MM
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "axes.labelcolor": "#1a1a1a", "xtick.color": "#666666",
    "ytick.color": "#666666", "xtick.labelcolor": "#1a1a1a", "ytick.labelcolor": "#1a1a1a", "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "text.color": "#1a1a1a", "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "legend.frameon": False, "savefig.dpi": 600, "figure.dpi": 110})
COL = {"V0": "#D55E00", "V1": "#0072B2", "V2": "#009E73",
       "C-HEEW": "#D55E00", "C-lin": "#56B4E9", "C-snaive": "#E69F00", "C-BDG2": "#CC79A7"}
FAM = [("P", "not installed (placeholder −1)", "#FFFFFF"), ("M", "measured", "#DDDDDD"),
       ("Q", "measured, zero run ≥ 24 h", "#44AA99"), ("S", "filled or replaced", "#D55E00"),
       ("D", "deleted to −1", "#332288")]
INK, MID, LIGHT = "#1a1a1a", "#4D4D4D", "#B3B3B3"
FOLD_MARK = {"A": "o", "B": "s"}
VN = {"E": "Electricity", "C": "Cooling", "H": "Heat", "PV": "PV"}
MODEL = {"naive_daily": "naive daily", "naive_weekly": "naive weekly", "ridge": "Ridge", "lgbm": "LightGBM",
         "nhits": "N-HiTS", "patchtst": "PatchTST"}


def read(path, **kw):
    INPUTS.add(str(Path(path).relative_to(REPO)).replace("\\", "/"))
    return pd.read_csv(path, **kw)


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def legend_clear(fig, name):
    # D78: no legend may cover data. After the layout is drawn, every legend box (figure- or axes-level, padded by 2 px)
    # must contain no plotted vertex, no point along a drawn line (20 samples per segment) and no text of any axes.
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    legs = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    hits = []
    for li, leg in enumerate(legs):
        bb = leg.get_window_extent(r).padded(2)
        for ai, ax in enumerate(fig.axes):
            for ln in ax.lines:
                xy = np.asarray(ln.get_xydata(), float)
                xy = xy[np.isfinite(xy).all(axis=1)] if xy.ndim == 2 else xy[:0]
                if not len(xy):
                    continue
                pts = ln.get_transform().transform(xy)
                if ln.get_linestyle() not in ("None", "", " ") and len(pts) > 1:
                    s = np.linspace(0, 1, 20)[:, None, None]
                    pts = (pts[:-1][None] * (1 - s) + pts[1:][None] * s).reshape(-1, 2)
                if bb.count_contains(pts):
                    hits.append(f"legend {li}, axes {ai}: line '{ln.get_label()}' {np.round(xy[:2], 3).tolist()}")
            hits += [f"legend {li}, axes {ai}: text '{t.get_text()[:20]}'" for t in ax.texts
                     if t.get_visible() and t.get_text().strip() and bb.overlaps(t.get_window_extent(r))]
    CHECKS[f"{name}_legend_clear"] = not hits
    assert not hits, (name, hits[:5])
    # and no axis label or text runs past the figure's edge (it would be clipped in the file)
    fb = fig.bbox
    out = []
    for ax in fig.axes:
        for t in [ax.xaxis.label, ax.yaxis.label, *ax.texts]:
            if t.get_visible() and t.get_text().strip():
                e = t.get_window_extent(r)
                if e.x0 < fb.x0 - 1 or e.y0 < fb.y0 - 1 or e.x1 > fb.x1 + 1 or e.y1 > fb.y1 + 1:
                    out.append(t.get_text()[:30])
    CHECKS[f"{name}_labels_inside"] = not out
    assert not out, (name, out)


def save(fig, name, data):
    legend_clear(fig, name)
    for ext in ("pdf", "png"):
        p = FIG / f"{name}.{ext}"
        fig.savefig(p, metadata={"CreationDate": None} if ext == "pdf" else None)
        OUTPUTS.append(p)
    for suffix, df in (data.items() if isinstance(data, dict) else [("", data)]):
        p = FIG / f"{name}{'_' + suffix if suffix else ''}.csv{'.gz' if suffix.endswith('_matrix') else ''}"
        df.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0} if p.suffix == ".gz" else None)  # mtime 0: same bytes on rerun
        OUTPUTS.append(p)
    print(name, "saved;", round(fig.get_figwidth() / MM), "x", round(fig.get_figheight() / MM), "mm")


def jit(n, w=0.06, seed=0):
    return np.random.default_rng(seed).uniform(-w, w, n)
""")

md(r"""
## Colour check (colour-vision deficiency)
Pairwise OKLab distance (× 100) under normal vision and simulated protan, deutan and tritan vision (Machado et al.
2009, severity 1.0, in linear sRGB). Each set of colours shown together must keep every pair at ≥ 8.
""")

code(r"""
MACH = {"protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
        "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
        "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])}


def _lin(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _oklab(c):
    l, m, s = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                                [0.0883024619, 0.2817188376, 0.6299787005]]) @ c)
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ np.array([l, m, s])


def worst_pair(cols):
    out = 1e9
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = _lin(cols[i]), _lin(cols[j])
            d = [100 * np.linalg.norm(_oklab(a) - _oklab(b))]
            d += [100 * np.linalg.norm(_oklab(np.clip(M @ a, 0, 1)) - _oklab(np.clip(M @ b, 0, 1))) for M in MACH.values()]
            out = min(out, min(d))
    return round(out, 1)


SETS = {"versions V0-V2": [COL[v] for v in ("V0", "V1", "V2")],
        "cleaners": [COL[c] for c in ("C-HEEW", "C-lin", "C-snaive", "C-BDG2")],
        "provenance families": [c for _, _, c in FAM],
        "decomposition parts": [INK, MID, LIGHT]}
CVD = {k: worst_pair(v) for k, v in SETS.items()}
print(CVD)
CHECKS["cvd_worst_pair_ge_8"] = all(v >= 8 for v in CVD.values())
assert CHECKS["cvd_worst_pair_ge_8"]
""")

md(r"""
## Fig 1 — Provenance of every building cell (VT1; §3.2)
(a) buildings × days, one panel per variable; a day takes the most severe family it contains (deleted > filled or
replaced > zero run > measured > placeholder), as NB1's Fig 1. (b) share of all building cells (147 × 78,888 per
variable) in each family, log scale. Source: `results/nb1_provenance/provenance_codes.npz`, `zero_flags.npz`.
""")

code(r"""
PC = np.load(NB1 / "provenance_codes.npz"); ZF = np.load(NB1 / "zero_flags.npz")
INPUTS.update(["results/nb1_provenance/provenance_codes.npz", "results/nb1_provenance/zero_flags.npz"])
order = [b for c in CN_MEMBERS for b in CN_MEMBERS[c]]
CHECKS["fig1_buildings_grouped_by_community"] = order == BN
ND = NT // 24
day_rows, share_rows = [], []
fig = plt.figure(figsize=(W2, 150 * MM), layout="constrained")
gs = fig.add_gridspec(4, 2, width_ratios=[3.3, 1.0])
cmap = ListedColormap([c for _, _, c in FAM])
bounds = np.cumsum([len(CN_MEMBERS[c]) for c in CN_MEMBERS])
for i, v in enumerate(METERED):
    m = PC[v]
    Z = np.unpackbits(ZF[v], axis=1)[:, :NT].astype(bool)
    assert Z.shape[0] == len(ENTITIES)
    Zb = Z[BN_ROWS]
    cat = np.select([np.isin(m, (5, 6)), m == 0, np.isin(m, (1, 2, 3)), m == 4], [0, 1, 3, 4], 0).astype(np.int8)
    cat[(m == 0) & Zb] = 2
    day = cat.reshape(len(BN), ND, 24).max(axis=2)
    ax = fig.add_subplot(gs[i, 0])
    ax.imshow(day, aspect="auto", interpolation="none", cmap=cmap, vmin=-0.5, vmax=4.5, rasterized=True)
    for b in bounds[:-1]:
        ax.axhline(b - 0.5, color=INK, lw=0.4)
    mids = np.concatenate([[0], bounds[:-1]]) + np.array([len(CN_MEMBERS[c]) for c in CN_MEMBERS]) / 2 - 0.5
    ax.set_yticks(mids); ax.set_yticklabels(list(CN_MEMBERS))
    ax.set_ylabel(f"{VN[v]}\nbuildings")
    yr = [(pd.Timestamp(f"{y}-01-01") - GRID[0]).days for y in YEARS]
    ax.set_xticks(yr); ax.set_xticklabels(YEARS if i == 3 else [])
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    if i == 0:
        panel(ax, "a")
    dd = pd.DataFrame(day, columns=[str(d.date()) for d in GRID[::24]]); dd.insert(0, "building", BN); dd.insert(0, "variable", v)
    day_rows.append(dd)
    n = m.size
    sh = {"measured": ((m == 0) & ~Zb).sum(), "zero run ≥ 24 h": ((m == 0) & Zb).sum(), "filled (codes 1–2)": np.isin(m, (1, 2)).sum(),
          "replaced (code 3)": (m == 3).sum(), "deleted to −1 (code 4)": (m == 4).sum(), "placeholder (codes 5–6)": np.isin(m, (5, 6)).sum()}
    for k, c in sh.items():
        share_rows.append(dict(variable=v, family=k, cells=int(c), share_pct=100 * c / n))
    ax2 = fig.add_subplot(gs[i, 1])
    labs = list(sh)[::-1]
    fc = {"measured": "#DDDDDD", "zero run ≥ 24 h": "#44AA99", "filled (codes 1–2)": "white", "replaced (code 3)": "#D55E00",
          "deleted to −1 (code 4)": "#332288", "placeholder (codes 5–6)": "white"}
    ec = {"filled (codes 1–2)": "#D55E00", "placeholder (codes 5–6)": "#666666"}
    for y, k in enumerate(labs):
        val = 100 * sh[k] / n
        if val > 0:
            ax2.plot([val], [y], "o", ms=4.2, mfc=fc[k], mec=ec.get(k, fc[k] if fc[k] != "#DDDDDD" else "#8C8C8C"), mew=0.9)
    ax2.set_xscale("log"); ax2.set_xlim(1.5e-4, 150)
    ax2.set_yticks(range(len(labs))); ax2.set_yticklabels(labs); ax2.set_ylim(-0.6, len(labs) - 0.4)
    ax2.grid(axis="x", which="major"); ax2.set_axisbelow(True)
    ax2.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100]); ax2.set_xticklabels(["0.001", "0.01", "0.1", "1", "10", "100"] if i == 3 else [])
    if i == 3:
        ax2.set_xlabel("share of building cells\n(%, log scale)")   # D78: axis scale from the caption
    if i == 0:
        panel(ax2, "b", x=-0.02)
# D78: the day rule moves from the caption into the legend (entries in order of severity, most severe first)
fig.legend(handles=[Patch(facecolor=c, edgecolor="#666666", lw=0.4, label=l) for _, l, c in FAM[::-1]],
           loc="outside upper center", ncol=5, handlelength=1.2, columnspacing=1.2,
           title="(a) a day takes the status of its most severe hour; from most to least severe:", title_fontsize=6.5)
S1 = pd.DataFrame(share_rows)
CHECKS["fig1_counts_equal_tab2"] = True
T2 = read(NB1 / "tab2_typology.csv"); T2 = T2[T2.level == "BN"].set_index("code")
for v in METERED:
    s = S1[S1.variable == v].set_index("family").cells
    CHECKS["fig1_counts_equal_tab2"] &= int(s["replaced (code 3)"]) == int(T2.loc["3", VARS[v]]) and \
        int(s["deleted to −1 (code 4)"]) == int(T2.loc["4", VARS[v]]) and \
        int(s["zero run ≥ 24 h"]) <= int(T2.loc["Z", VARS[v]])
assert CHECKS["fig1_counts_equal_tab2"] and CHECKS["fig1_buildings_grouped_by_community"]
save(fig, "fig1_provenance", {"b_family_shares": S1, "a_daily_family_matrix": pd.concat(day_rows)})
plt.show()
""")

md(r"""
## Fig 2 — Study design (§4.1; basis of the graphical abstract)
Drawn from the design as decided (D58, D59, D61–D63, D67–D69). The CSV lists every box. **Placeholder (D78):** the
author draws the framework diagram in draw.io (PDF, 190 mm wide); it will replace this file in the paper.
""")

code(r"""
BOX = [
    ("data", 0.004, 0.27, 0.225, 0.71, "HEEW, 2014–2022", ["147 buildings, 4 communities,", "region; electricity, PV,",
     "cooling, heat", "raw + published files", "authors' code, re-run", "→ provenance of every cell:", "codes 0–6; flags Z, G, B, C"]),
    ("versions", 0.257, 0.27, 0.215, 0.71, "Data versions", ["V0  published", "V1  raw, measured cells", "V2  HEEW-R (minimal,",
     "      documented cleaning)", "V3  removal-style (C-BDG2)", "truth: measured cells;", "replaced readings vs raw"]),
    ("factorial", 0.50, 0.27, 0.24, 0.71, "Forecasting factorial", ["train on V0–V2: naives, Ridge,", "LightGBM, N-HiTS, PatchTST;",
     "V3: LightGBM; h = 1, day-ahead", "fold A: test 2018–2019", "fold B: test 2020–2022",
     "score on $\\mathcal{E}^{\\rm all}$, $\\mathcal{E}^{\\rm meas}$, $\\mathcal{E}^{\\rm rep}$, $\\mathcal{E}^{\\rm del}$",
     "→ I, R, PE, $\\tau_b$, reversals,", "    training / input split"]),
    ("treatment", 0.768, 0.27, 0.228, 0.71, "Cleaning as a treatment", ["HEEW: gaps injected in", "measured stretches, 10 seeds;",
     "C0, C-lin, C-snaive, C-HEEW,", "C-BDG2 → fill error, VRR,", "forecasts on injected cells", "BDG2 (transfer): injection at",
     "5 sites; forecasts 2017, 4 sites", "→ fill error, VRR, $\\mathcal{E}^{\\rm rep}$-B"]),
]
fig = plt.figure(figsize=(W2, 66 * MM)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
for key, x, y, w, h, head, lines in BOX:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc="#F5F5F5", ec="#8C8C8C", lw=0.6))
    ax.text(x + 0.008, y + h - 0.03, head, fontsize=7.5, fontweight="bold", va="top")
    for k, t in enumerate(lines):
        ax.text(x + 0.008, y + h - 0.125 - k * 0.07, t, fontsize=6.5, va="top")
for x0, x1 in [(0.229, 0.257), (0.472, 0.50), (0.74, 0.768)]:
    ax.annotate("", xy=(x1, 0.62), xytext=(x0, 0.62), arrowprops=dict(arrowstyle="-|>", color=MID, lw=0.8))
ax.add_patch(FancyBboxPatch((0.257, 0.03), 0.739, 0.13, boxstyle="round,pad=0,rounding_size=0.012", fc="white", ec="#D55E00", lw=0.8))
ax.text(0.6265, 0.095, "Reporting protocol and scale guard for benchmarks built on curated data", fontsize=7, ha="center", va="center")
for xa in (0.62, 0.882):
    ax.annotate("", xy=(xa, 0.16), xytext=(xa, 0.27), arrowprops=dict(arrowstyle="-|>", color=MID, lw=0.8))
D2 = pd.DataFrame([dict(box=k, heading=h, line=i, text=t) for k, _, _, _, _, h, L in BOX for i, t in enumerate(L)])
save(fig, "fig2_design", D2)
plt.show()
""")

md(r"""
## Fig 3 — Headline results are robust (VT2; §6.2)
(a) inflation index I (guide Eq. 8; paper Eq. 6) per row (model × variable × horizon), by level, fold and training version; (b) Kendall
τ_b between the model rankings of V0/𝓔^all and V1/𝓔^meas, median over series (95 % CI), buildings per variable and
the community electricity aggregates; (c) Spearman ρ between a building's curated share and 1 − τ_b (96 rows per
fold), filled = p < 0.05 (uncorrected). Sources: `results/nb5/test/review/a_inflation.csv`, `results/nb5/test/{A,B}/tau.csv`,
`dose_response.csv`, `d79/reversals_buildings.csv` (D79: reversal counts with the Newey–West DM variance at h = 1).
""")

code(r"""
AI = read(REV / "a_inflation.csv"); AI = AI[AI.period == "fold"]
TAU = pd.concat([read(T5 / f / "tau.csv").assign(fold=f) for f in "AB"])
DR = pd.concat([read(T5 / f / "dose_response.csv").assign(fold=f) for f in "AB"])
RV = read(T5 / "d79" / "reversals_buildings.csv")   # D79: main test (Newey-West at h = 1); tools/d79_robust_counts.py
fig, axs = plt.subplots(1, 3, figsize=(W2, 62 * MM), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1.1, 1.0]})
ax = axs[0]
d3a = []
for gi, (lev, f) in enumerate([("building", "A"), ("building", "B"), ("aggregate", "A"), ("aggregate", "B")]):
    for vi, v in enumerate(["V0", "V1", "V2"]):
        r = AI[(AI.level == lev) & (AI.fold == f) & (AI.version == v)]
        y = 100 * r.I_median.to_numpy(); x = gi + (vi - 1) * 0.24
        ax.plot(x + jit(len(y), 0.07, gi * 3 + vi), y, FOLD_MARK[f], ms=2.2, mfc=COL[v], mec="none", alpha=0.75)
        ax.plot([x - 0.1, x + 0.1], [np.median(y)] * 2, color=INK, lw=1.2)
        d3a.append(r.assign(I_pct=y))
ax.axhline(0, color=MID, lw=0.6)
ax.set_yscale("symlog", linthresh=1); ax.set_ylim(-30, 500)
ax.set_yticks([-10, -1, 0, 1, 10, 100]); ax.set_yticklabels(["−10", "−1", "0", "1", "10", "100"])
ax.set_xticks(range(4)); ax.set_xticklabels(["buildings\nfold A", "buildings\nfold B", "aggregates\nfold A", "aggregates\nfold B"])
ax.set_ylabel("inflation index I (%, symmetric log scale)"); ax.grid(axis="y"); ax.set_axisbelow(True)   # D78
ax.set_xlabel("one mark per model × variable × horizon")
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=COL[v], mec="none", label=f"trained on {v}") for v in ["V0", "V1", "V2"]]
          + [Line2D([], [], color=INK, lw=1.2, label="median")], loc="upper left", handletextpad=0.3,
          handlelength=1.0, labelspacing=0.3, borderaxespad=0.2)   # D78: compact, clear of the fold-B building marks
panel(ax, "a")
ax = axs[1]
cats = [("E", "building"), ("C", "building"), ("H", "building"), ("PV", "building"), ("E", "aggregate")]
d3b = []
for ci, (v, lev) in enumerate(cats):
    for hi, h in enumerate(["h1", "da"]):
        for fi, f in enumerate("AB"):
            r = TAU[(TAU.variable == v) & (TAU.level == lev) & (TAU.horizon == h) & (TAU.period == "fold") & (TAU.fold == f)
                    & (TAU.condition_a == "V0/E_all") & (TAU.condition_b == "V1/E_meas")]
            if r.empty:
                continue
            r = r.iloc[0]; x = ci + (hi - 0.5) * 0.36 + (fi - 0.5) * 0.14
            ax.plot([x, x], [r.tau_median_ci_lo, r.tau_median_ci_hi], color=MID if h == "h1" else LIGHT, lw=0.9)
            ax.plot([x], [r.tau_median], FOLD_MARK[f], ms=3.6, mfc=MID if h == "h1" else LIGHT, mec=INK, mew=0.4)
            d3b.append(dict(variable=v, level=lev, horizon=h, fold=f, tau_median=r.tau_median, ci_lo=r.tau_median_ci_lo,
                            ci_hi=r.tau_median_ci_hi, series=r.series))
ax.set_xticks(range(len(cats))); ax.set_xticklabels(["E", "C", "H", "PV", "E"])
grp = ax.secondary_xaxis(-0.09)  # D74: group labels under the variable ticks
grp.set_xticks([1.5, 4]); grp.set_xticklabels(["buildings", "communities"]); grp.tick_params(length=0)
grp.spines["bottom"].set_visible(False)
ax.set_ylim(0.35, 1.05)
ax.set_ylabel("Kendall $\\tau_b$, V0/$\\mathcal{E}^{\\rm all}$ vs V1/$\\mathcal{E}^{\\rm meas}$\nmedian over series, 95 % bootstrap interval")   # D78
ax.grid(axis="y"); ax.set_axisbelow(True)
prim = RV[(RV.condition_a == "V0/E_all") & (RV.condition_b == "V1/E_meas")].groupby("fold")[["reversals_main", "reversals_original", "pairs_tested"]].sum()
CHECKS["fig3_reversals_main_32_98_original_37_110"] = prim.loc["A"].tolist() == [32, 37, 6830] and prim.loc["B"].tolist() == [98, 110, 6967]
assert CHECKS["fig3_reversals_main_32_98_original_37_110"], prim
ax.text(0.02, 0.03, f"significant reversals, buildings:\nfold A {prim.loc['A', 'reversals_main']} of {prim.loc['A', 'pairs_tested']:,} tests;"
        f" fold B {prim.loc['B', 'reversals_main']} of {prim.loc['B', 'pairs_tested']:,}", transform=ax.transAxes, fontsize=6.2, va="bottom")
ax.legend(handles=[Line2D([], [], ls="", marker="s", ms=4, mfc=MID, mec=INK, mew=0.4, label="h = 1"),
                   Line2D([], [], ls="", marker="s", ms=4, mfc=LIGHT, mec=INK, mew=0.4, label="day-ahead"),
                   Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=INK, label="fold A"),
                   Line2D([], [], ls="", marker="s", ms=3.5, mfc="white", mec=INK, label="fold B")],
          loc="lower right", ncol=2, handletextpad=0.3, columnspacing=0.8, bbox_to_anchor=(1.0, 0.14))
panel(ax, "b")
ax = axs[2]
d3c = []
for vi, v in enumerate(["E", "C", "H", "PV"]):
    for fi, f in enumerate("AB"):
        r = DR[(DR.variable == v) & (DR.period == "fold") & (DR.fold == f) & (DR.response == "1 - tau_b")]
        x = vi + (fi - 0.5) * 0.36 + jit(len(r), 0.08, vi * 2 + fi)
        sig = (r.p < 0.05).to_numpy()
        ax.plot(x[sig], r.rho.to_numpy()[sig], FOLD_MARK[f], ms=2.6, mfc=MID, mec="none")
        ax.plot(x[~sig], r.rho.to_numpy()[~sig], FOLD_MARK[f], ms=2.6, mfc="none", mec=MID, mew=0.5)
        d3c.append(r.assign(significant_uncorrected=sig))
ax.axhline(0, color=MID, lw=0.6)
ax.set_xticks(range(4)); ax.set_xticklabels(["E", "C", "H", "PV"]); ax.set_ylabel(r"Spearman $\rho$ (curated share, 1 − $\tau_b$)")
ax.set_xlabel("one mark per condition pair × horizon\n× share (cells, energy)")   # D78: "per row" from the caption
ax.grid(axis="y"); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, mfc=MID, mec="none", label="p < 0.05 (uncorrected)"),
                   Line2D([], [], ls="", marker="o", ms=3, mfc="none", mec=MID, label="p ≥ 0.05")], loc="upper right", ncol=2,
          handletextpad=0.2, columnspacing=0.8)
ax.set_ylim(-0.27, 1.0)
panel(ax, "c")
D3c = pd.concat(d3c)
CHECKS["fig3_dose_counts_46_0_32_1"] = [int(((D3c.fold == f) & (D3c.rho > 0) & D3c.significant_uncorrected).sum()) for f in "AB"] == [46, 32] and \
    [int(((D3c.fold == f) & (D3c.rho < 0) & D3c.significant_uncorrected).sum()) for f in "AB"] == [0, 1]
assert CHECKS["fig3_dose_counts_46_0_32_1"]
save(fig, "fig3_robustness", {"a_inflation": pd.concat(d3a), "b_tau": pd.DataFrame(d3b), "c_dose_response": D3c})
plt.show()
""")

md(r"""
## Fig 4 — Real fills vs injected gaps (VT3; §6.3)
Matched ratio R (guide Eq. 9; paper Eq. 7) of filled vs measured cells, by fill method: HEEW's real fills in the test years (models
trained on V2) and C-HEEW's fills of gaps injected in measured stretches (D61; median over 10 seeds and test years).
Small marks = model × horizon rows; large marks = their median. Source: `results/nb5/test/review/b_R_real_vs_injected.csv`.
""")

code(r"""
BR = read(REV / "b_R_real_vs_injected.csv")
METH = [("interp_1h", "interpolated\n±1 h"), ("interp_24_168_720", "interpolated\n±24/168/720 h"), ("random_draw", "random\ndraw")]
fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), layout="constrained", sharey=True)
d4 = []
for pi, v in enumerate(["E", "C"]):
    ax = axs[pi]
    for mi, (mk, ml) in enumerate(METH):
        for si, (src, col) in enumerate([("real", f"real_V2_{mk}"), ("injected", f"inj_C-HEEW method {mk}")]):
            for fi, f in enumerate("AB"):
                r = BR[(BR.variable == v) & (BR.fold == f)][["model", "horizon", col]].dropna()
                y = r[col].to_numpy(); x = mi + (si - 0.5) * 0.42 + (fi - 0.5) * 0.17
                filled = src == "real"
                ax.plot(x + jit(len(y), 0.025, mi * 9 + si * 3 + fi), y, FOLD_MARK[f], ms=1.8, alpha=0.6,
                        mfc=COL["C-HEEW"] if filled else "none", mec=COL["C-HEEW"], mew=0.4)
                ax.plot([x], [np.median(y)], FOLD_MARK[f], ms=5, mfc=COL["C-HEEW"] if filled else "white", mec=INK if filled else COL["C-HEEW"], mew=0.8)
                d4.append(r.rename(columns={col: "R"}).assign(variable=v, fold=f, source=src, method=mk))
    ax.axhline(1, color=MID, lw=0.7, ls=(0, (3, 2)))
    ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels([m for _, m in METH])
    ax.grid(axis="y", which="major"); ax.set_axisbelow(True)
    ax.text(0.02, 0.98, VN[v], transform=ax.transAxes, fontsize=7, fontweight="bold", va="top")
    panel(ax, "ab"[pi])
axs[0].set_ylabel("matched ratio R (filled / measured), log scale")
axs[0].set_yticks([0.5, 1, 2, 5, 10, 20, 50]); axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}"))
axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
# D78: one shared legend above both panels, left-aligned (was inside panel b); it carries the marker meanings that the
# caption used to give. Columns: source | row or median | fold | reference line.
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=COL["C-HEEW"], mec=INK, mew=0.8, label="real fills, test years (models trained on V2)"),
                    Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=COL["C-HEEW"], mew=0.8, label="C-HEEW fills of injected gaps (median of 10 seeds and test years)"),
                    Line2D([], [], ls="", marker="o", ms=1.8, mfc=MID, mec="none", label="small: one model × horizon row"),
                    Line2D([], [], ls="", marker="o", ms=5, mfc=MID, mec=INK, mew=0.8, label="large: median of the rows"),
                    Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=INK, label="fold A"),
                    Line2D([], [], ls="", marker="s", ms=4, mfc="white", mec=INK, label="fold B"),
                    Line2D([], [], color=MID, lw=0.7, ls=(0, (3, 2)), label="R = 1")],
           loc="outside upper left", ncol=4, handletextpad=0.3, columnspacing=1.2)
D4 = pd.concat(d4)
med = D4.groupby(["variable", "fold", "source", "method"]).R.median()
CHECKS["fig4_real_interp_2.42_5.93_injected_0.99_1.08"] = (round(med.xs("real", level="source").drop("random_draw", level="method").min(), 2) == 2.42 and
    round(med.xs("real", level="source").drop("random_draw", level="method").max(), 2) == 5.93 and
    round(med.xs("injected", level="source").drop("random_draw", level="method").min(), 2) == 0.99 and
    round(med.xs("injected", level="source").drop("random_draw", level="method").max(), 2) == 1.08)
assert CHECKS["fig4_real_interp_2.42_5.93_injected_0.99_1.08"], med
save(fig, "fig4_R_real_vs_injected", D4)
plt.show()
""")

md(r"""
## Fig 5 — What curation hides (VT4; §6.4)
(a) peak error PE (guide Eq. 10; paper Eq. 8; in units of the series' MASE scale, guide Eq. 7) on the replaced readings 𝓔^rep, scored against the raw
value, buildings, by training version; small marks = model × horizon rows, bar = median. (b) the version effect on
𝓔^rep (V1 or V2 against V0, MASE) split into training and input parts (symmetric, D56), median over the 16 rows
(variable × horizon × V1/V2) per model and fold; the label is the median input share. Sources:
`results/nb5/test/{A,B}/peaks.csv`, `results/nb5/test/review/d_decomposition.csv`.
""")

code(r"""
PK = pd.concat([read(T5 / f / "peaks.csv").assign(fold=f) for f in "AB"])
PK = PK[(PK.set == "E_rep") & (PK.level == "building") & (PK.period == "fold") & PK.version.isin(["V0", "V1", "V2"])]
DC = read(REV / "d_decomposition.csv"); DC = DC[(DC.level == "building") & (DC.set == "E_rep") & (DC.period == "fold")]
fig, axs = plt.subplots(1, 2, figsize=(W2, 64 * MM), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1.0]})
ax = axs[0]
for vi, v in enumerate(["E", "C", "H", "PV"]):
    for fi, f in enumerate("AB"):
        for ki, ver in enumerate(["V0", "V1", "V2"]):
            r = PK[(PK.variable == v) & (PK.fold == f) & (PK.version == ver)]
            x = vi + (fi - 0.5) * 0.44 + (ki - 1) * 0.12
            ax.plot(x + jit(len(r), 0.02, vi * 9 + fi * 3 + ki), r.PE_median, FOLD_MARK[f], ms=2.0, mfc=COL[ver], mec="none", alpha=0.8)
            ax.plot([x - 0.05, x + 0.05], [r.PE_median.median()] * 2, color=INK, lw=1.1)
ax.axhline(0, color=MID, lw=0.6)
ax.set_xticks([v + d for v in range(4) for d in (-0.22, 0.22)]); ax.set_xticklabels(["A", "B"] * 4)
for vi, v in enumerate(["E", "C", "H", "PV"]):
    ax.text(vi, -0.13, VN[v], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
ax.set_ylim(-30, 5)   # D78: headroom so the legend clears the zero line
ax.set_ylabel(r"PE on $\mathcal{E}^{\rm rep}$, against the raw value (series scale)"); ax.grid(axis="y"); ax.set_axisbelow(True)
ax.set_xlabel("buildings; one mark per model × horizon row", labelpad=15)   # D78: from the caption; below the variable names
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=COL[v], mec="none", label=f"trained on {v}") for v in ["V0", "V1", "V2"]]
          + [Line2D([], [], color=INK, lw=1.1, label="median")],
          loc="upper left", ncol=4, handletextpad=0.3, columnspacing=1.0)
panel(ax, "a")
bm = {f: PK[PK.fold == f].groupby("version").PE_median.median().round(2).to_dict() for f in "AB"}
CHECKS["fig5_building_PE_medians_D72"] = bm["A"]["V0"] == -19.2 and bm["A"]["V1"] == -8.27 and bm["B"]["V0"] == -17.01 and bm["B"]["V1"] == -6.93
assert CHECKS["fig5_building_PE_medians_D72"], bm
ax = axs[1]
rows5b = []
for mi, mdl in enumerate(["lgbm", "ridge", "naive_daily", "naive_weekly"]):
    for fi, f in enumerate("AB"):
        r = DC[(DC.model == mdl) & (DC.fold == f)]
        share = (r.input / r.total).where(r.total.abs() > 0.05)
        y = mi + (fi - 0.5) * 0.36
        vals = dict(total=r.total.median(), input=r.input.median(), training=r.training.median(), input_share=share.median(), rows=len(r))
        ax.plot([vals["total"], 0], [y, y], color="#D9D9D9", lw=0.6, zorder=0)
        ax.plot(vals["training"], y, FOLD_MARK[f], ms=4, mfc=LIGHT, mec=INK, mew=0.4)
        ax.plot(vals["input"], y, FOLD_MARK[f], ms=4, mfc=MID, mec=INK, mew=0.4)
        ax.plot(vals["total"], y, "|", ms=7, mew=1.4, color=INK)
        ax.text(0.6, y, f"{100 * vals['input_share']:.0f} %", va="center", fontsize=6.2)
        rows5b.append(dict(model=mdl, fold=f, **vals))
ax.axvline(0, color=MID, lw=0.6)
ax.set_yticks([m + d for m in range(4) for d in (-0.18, 0.18)])
ax.set_yticklabels([f"{MODEL[m]}, {f}" for m in ["lgbm", "ridge", "naive_daily", "naive_weekly"] for f in "AB"])
ax.invert_yaxis(); ax.set_xlim(-8.2, 1.6)
ax.set_xlabel("version effect on $\\mathcal{E}^{\\rm rep}$, V1 or V2 minus V0 (MASE; < 0 = V1/V2 better)\n"
              "buildings; median of the 16 rows (variable × horizon × V1/V2)\nper model and fold")   # D78
ax.grid(axis="x"); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], ls="", marker="|", ms=7, mew=1.4, color=INK, label="total"),
                   Line2D([], [], ls="", marker="o", ms=4, mfc=MID, mec=INK, mew=0.4, label="input part"),
                   Line2D([], [], ls="", marker="o", ms=4, mfc=LIGHT, mec=INK, mew=0.4, label="training part")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3)
ax.set_ylim(3.55, -1.05)
ax.text(0.6, -0.7, "median\ninput share", fontsize=6.2, va="center")
panel(ax, "b")
D5b = pd.DataFrame(rows5b)
CHECKS["fig5_input_share_lgbm_0.81"] = all(round(D5b[(D5b.model == "lgbm") & (D5b.fold == f)].input_share.iloc[0], 2) == 0.81 for f in "AB")
assert CHECKS["fig5_input_share_lgbm_0.81"], D5b
save(fig, "fig5_replaced_readings", {"a_PE_Erep": PK, "b_decomposition": D5b})
plt.show()
""")

md(r"""
## Fig 6 — Cleaning as a treatment, HEEW vs BDG2 (VT4; §6.4)
(a, b) mean fill error (guide Eq. 13; paper Eq. 10) on injected gaps by gap length: C-snaive and C-HEEW on all their cells (result B),
C-lin on the cells every cleaner fills (gaps ≤ 3 h, result A); HEEW NB3 test seeds (solid, filled) vs BDG2 NB6 part
(i) (dashed, open). (c) valid-reading removal rate VRR: HEEW measured cells (M = 1) vs BDG2. Sources:
`results/nb5/test/review/f_fill_error.csv`, `f_vrr.csv`.
""")

code(r"""
FE = read(REV / "f_fill_error.csv"); VR = read(REV / "f_vrr.csv")
BINS = ["1", "2-3", "4-24", ">24"]
fig, axs = plt.subplots(1, 3, figsize=(W2, 60 * MM), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.05]})
d6 = []
for pi, (v, meter, lab) in enumerate([("E", "electricity", "Electricity"), ("C", "chilledwater", "Cooling (HEEW) /\nchilled water (BDG2)")]):
    ax = axs[pi]
    for cl, res in [("C-lin", "A"), ("C-snaive", "B"), ("C-HEEW", "B")]:
        r = FE[(FE.heew_variable == v) & (FE.cleaner == cl) & (FE.result == res) & FE.length_bin.isin(BINS)]
        r = r.set_index("length_bin").reindex([b for b in BINS if b in set(r.length_bin)])
        x = [BINS.index(b) for b in r.index]
        ax.plot(x, r.heew_FE_mean, "-o", color=COL[cl], ms=3.2, lw=1.1)
        ax.plot(x, r.bdg2_FE_mean, "--o", color=COL[cl], ms=3.2, lw=1.1, mfc="white", mew=0.9)
        d6.append(r.reset_index().assign(panel=lab))
    ax.set_xticks(range(4)); ax.set_xticklabels(["1", "2–3", "4–24", "> 24"]); ax.set_xlabel("gap length (h)")
    ax.set_ylim(0, 1.6); ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.text(0.02, 0.98, lab, transform=ax.transAxes, fontsize=7, fontweight="bold", va="top")
    panel(ax, "ab"[pi])
axs[0].set_ylabel("mean fill error (scale units)")
# D78: which cells each cleaner is scored on moves from the caption into the legend (two rows of three columns)
fig.legend(handles=[Line2D([], [], color=COL["C-lin"], lw=1.1, label="C-lin: cells every cleaner fills (gaps ≤ 3 h)"),
                    Line2D([], [], color=COL["C-snaive"], lw=1.1, label="C-snaive: all cells it fills"),
                    Line2D([], [], color=COL["C-HEEW"], lw=1.1, label="C-HEEW: all cells it fills"),
                    Line2D([], [], ls="", marker="o", ms=4, mfc=COL["C-BDG2"], mec=COL["C-BDG2"], label="C-BDG2 (panel c only)"),  # D74: shown in (c)
                    Line2D([], [], color=INK, ls="-", marker="o", ms=3, label="HEEW (solid line, filled mark)"),
                    Line2D([], [], color=INK, ls="--", marker="o", ms=3, mfc="white", label="BDG2 (dashed line, open mark)")],
           loc="outside upper center", ncol=3, handletextpad=0.3, columnspacing=1.2)
ax = axs[2]
rows6c = []
ylab = []
for yi, (cl, v, lab) in enumerate([("C-HEEW", "E", "C-HEEW, electricity"), ("C-HEEW", "C", "C-HEEW, cooling / CW"),
                                    ("C-BDG2", "E", "C-BDG2, electricity"), ("C-BDG2", "C", "C-BDG2, cooling / CW")]):
    r = VR[(VR.cleaner == cl) & (VR.heew_variable == v)].iloc[0]
    h, b = 100 * r.heew_VRR_M1, 100 * r.bdg2_VRR
    ax.plot([h, b], [yi, yi], color="#D9D9D9", lw=0.8, zorder=0)
    ax.plot(h, yi, "o", ms=4.5, mfc=COL[cl], mec=COL[cl])
    ax.plot(b, yi, "o", ms=4.5, mfc="white", mec=COL[cl], mew=1.0)
    ylab.append(lab); rows6c.append(dict(cleaner=cl, variable=v, heew_VRR_M1_pct=h, bdg2_VRR_pct=b))
ax.set_xscale("log"); ax.set_xlim(8e-4, 8); ax.set_yticks(range(4)); ax.set_yticklabels(ylab); ax.invert_yaxis()
ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
ax.set_xlabel("valid readings changed outside\nthe injected gaps, VRR (%, log scale)"); ax.grid(axis="x"); ax.set_axisbelow(True)   # D78
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, mfc=MID, mec=MID, label="HEEW, measured cells"),
                   Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=MID, label="BDG2, valid readings")], loc="center right", handletextpad=0.3)
panel(ax, "c")
D6c = pd.DataFrame(rows6c)
CHECKS["fig6_vrr_cw_2.157"] = round(D6c[(D6c.cleaner == "C-HEEW") & (D6c.variable == "C")].bdg2_VRR_pct.iloc[0], 3) == 2.157
assert CHECKS["fig6_vrr_cw_2.157"]
save(fig, "fig6_cleaning_transfer", {"ab_fill_error": pd.concat(d6), "c_vrr": D6c})
plt.show()
""")

md(r"""
## Tab 1 — Data and provenance summary (§3)
HEEW building cells per code family (NB1) and the BDG2 meters used for the transfer (D62, D63).
""")

code(r"""
J6 = json.loads((NB6 / "plan.json").read_text(encoding="utf-8")); INPUTS.add("results/nb6_bdg2/plan.json")
F6 = json.loads((NB6 / "forecast_summary.json").read_text(encoding="utf-8")); INPUTS.add("results/nb6_bdg2/forecast_summary.json")
rows = []
inst = {v: int((~np.isin(PC[v], (5, 6))).any(axis=1).sum()) for v in METERED}
def g(c, v):
    return int(T2.loc[c, VARS[v]])
# D78: the code definitions leave the caption; each row label now says what its code means
for lab, fn in [("Buildings with any reading (codes 0–4)", lambda v: inst[v]),
                ("Measured: valid raw reading published unchanged (code 0)", lambda v: g("0", v)),
                ("  of which in zero runs ≥ 24 h within the active period", lambda v: int(S1[(S1.variable == v) & (S1.family == "zero run ≥ 24 h")].cells.iloc[0])),
                ("Filled from an empty raw cell (code 1)", lambda v: g("1", v)),
                ("Filled from a raw error code (code 2)", lambda v: g("2", v)),
                ("Valid reading replaced by a filled value (code 3)", lambda v: g("3", v)),
                ("Replaced share of filled cells (%)", lambda v: round(100 * g("3", v) / (g("1", v) + g("2", v) + g("3", v)), 1)),
                ("Valid reading deleted to the placeholder −1 (code 4)", lambda v: g("4", v)),
                ("Placeholder −1 over an empty or coded raw cell (codes 5–6)", lambda v: g("5", v) + g("6", v))]:
    rows.append({"item": lab, **{VN[v]: fn(v) for v in METERED}})
TB1 = pd.DataFrame(rows)
sel = J6["selected_meters"]
mt = {t: F6["units"][f"{t}_h1_B-raw"]["meters"] for t in ("electricity", "chilledwater")}
TB1b = pd.DataFrame([
    {"item": "Injection 2016–2017: sites / meters", "electricity": f"5 / {sel['electricity']}", "chilled water": f"5 / {sel['chilledwater']}"},
    {"item": "Forecasting test 2017: sites / meters", "electricity": f"4 / {mt['electricity']}", "chilled water": f"4 / {mt['chilledwater']}"}])
# sites: D62 (Bull, Eagle, Fox, Hog, Moose), D63 (Eagle left out of the forecasting part)
CHECKS["tab1_bdg2_514_369_414_290"] = [sel["electricity"], sel["chilledwater"], mt["electricity"], mt["chilledwater"]] == [514, 369, 414, 290]
CHECKS["tab1_filled_205125_replaced_129018"] = sum(g(c, v) for c in "123" for v in METERED) == 205125 and sum(g("3", v) for v in METERED) == 129018
assert CHECKS["tab1_bdg2_514_369_414_290"] and CHECKS["tab1_filled_205125_replaced_129018"]
TB1.to_csv(TAB / "tab1_data_provenance.csv", index=False); TB1b.to_csv(TAB / "tab1_bdg2.csv", index=False)
def fmt(x):
    return f"{x:,.1f}" if isinstance(x, float) else (f"{x:,}" if isinstance(x, (int, np.integer)) else str(x))
tex = ["\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}Xrrrr@{}}", "\\toprule",   # D78: labels wrap
       "HEEW, 2014--2022 (78,888 h) & Electricity & PV & Cooling & Heat \\\\", "\\midrule"]
for _, r in TB1.iterrows():
    item = r["item"].replace("≥", "$\\geq$").replace("−", "$-$").replace("–", "--").replace("%", "\\%")
    item = "\\quad " + item.strip() if item.startswith("  ") else item
    share_row = "share" in r["item"]
    tex.append(f"{item} & " + " & ".join(f"{r[VN[v]]:.1f}" if share_row else f"{int(r[VN[v]]):,}" for v in METERED) + " \\\\")
tex += ["\\midrule", "BDG2 (transfer) & Electricity & Chilled water & & \\\\", "\\midrule"]
for _, r in TB1b.iterrows():
    tex.append(f"{r['item'].replace('–', '--')} & {fmt(r['electricity'])} & {fmt(r['chilled water'])} & & \\\\")
tex += ["\\bottomrule", "\\end{tabularx}"]
(TAB / "tab1_data_provenance.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
OUTPUTS += [TAB / "tab1_data_provenance.csv", TAB / "tab1_bdg2.csv", TAB / "tab1_data_provenance.tex"]
TB1
""")

md(r"""
## Tab 2 — Hypothesis answers (§7)
Every number is computed here from the stored D60 outputs (fold-level period) and checked against results_summary
(D60 table, corrected by D72).
""")

code(r"""
MR = pd.concat([read(T5 / f / "matched_ratio.csv").assign(fold=f) for f in "AB"]); MR = MR[MR.period == "fold"]
VT = pd.concat([read(T5 / f / "version_tests.csv").assign(fold=f) for f in "AB"])
VT = VT[(VT.period == "fold") & VT.contrast.isin(["V1-V0", "V2-V0"]) & (VT.level == "building")]
N6 = read(T5 / "nb6" / "version_tests.csv")
RT = read(REV / "c_region_total_rankings.csv")
def rgrp(f, grp):
    r = MR[(MR.fold == f) & (MR.group == grp)]
    return r.R_pooled.median(), int((r.R_pooled_ci_lo > 1).sum()), len(r)
def holm(f, s):
    t = VT[(VT.fold == f) & (VT.set == s) & (VT.metric == "PE") & VT.p_holm.notna()]
    exp = t.series_a_lower < t.series / 2; sig = t.p_holm < 0.05
    return int((sig & exp).sum()), int((sig & ~exp).sum()), int((~sig).sum()), len(t)
res = {}
for f in "AB":
    res[f] = dict(h1a=rgrp(f, "interp_1h"), h1b=rgrp(f, "interp_24_168_720"), rd=rgrp(f, "random_draw"),
                  h2a=holm(f, "P99"), h2b=holm(f, "E_rep"), pe=bm[f],
                  h3=(int(((D3c.fold == f) & (D3c.rho > 0) & D3c.significant_uncorrected).sum()),
                      int(((D3c.fold == f) & (D3c.rho < 0) & D3c.significant_uncorrected).sum()), int((D3c.fold == f).sum())),
                  region=float(RT[(RT.fold == f) & (RT.kind == "tau_b (post hoc)")].tau_b.min()),
                  comm=TAU[(TAU.fold == f) & (TAU.variable == "E") & (TAU.level == "aggregate") & (TAU.period == "fold")
                           & (TAU.condition_a == "V0/E_all") & (TAU.condition_b == "V1/E_meas")].set_index("horizon").tau_median.round(2).to_dict())
n6 = N6[(N6.set == "E_rep_B") & (N6.subset == "all") & (N6.contrast == "B-HEEW-B-raw")]
EXPECT = {"A": dict(h1a=(2.31, 108), h1b=(2.62, 105), rd=(3.35, 106), h2a=(28, 3, 45), h2b=(24, 0, 36), h3=(46, 0)),
          "B": dict(h1a=(3.03, 122), h1b=(3.95, 115), rd=(8.46, 122), h2a=(26, 2, 48), h2b=(46, 0, 14), h3=(32, 1))}
ok = True
for f in "AB":
    e, r = EXPECT[f], res[f]
    ok &= all((round(r[k][0], 2), r[k][1]) == e[k] for k in ("h1a", "h1b", "rd"))
    ok &= r["h2a"][:3] == e["h2a"] and r["h2b"][:3] == e["h2b"] and r["h3"][:2] == e["h3"] and r["region"] == 1.0
ok &= round(n6.median_diff.min(), 2) == 3.66 and round(n6.median_diff.max(), 2) == 7.40 and n6.p_holm.max() < 3e-8
CHECKS["tab2_numbers_equal_results_summary"] = bool(ok)
assert ok, res
def pexp(x):
    e = int(np.floor(np.log10(x))); return f"{x / 10 ** e:.1f} × 10^{e}"
def fa(f):
    r = res[f]
    return dict(
        H1=f"R {r['h1a'][0]:.2f} (interp. ±1 h), {r['h1b'][0]:.2f} (±24/168/720 h); CI > 1 in {r['h1a'][1]} and {r['h1b'][1]} of {r['h1a'][2]} rows",
        H1b=f"R {r['rd'][0]:.2f}; CI > 1 in {r['rd'][1]} of {r['rd'][2]} rows",
        H2a=f"not significant in {r['h2a'][2]} of {r['h2a'][3]} PE rows ({r['h2a'][0]} expected, {r['h2a'][1]} opposite)",
        H2b=f"PE V0 {r['pe']['V0']:.1f} vs V1 {r['pe']['V1']:.1f}".replace("-", "−") + f"; Holm-significant in {r['h2b'][0]} of {r['h2b'][3]} rows, none opposite",
        H3=f"ρ > 0 with p < 0.05 in {r['h3'][0]} of {r['h3'][2]} rows, ρ < 0 in {r['h3'][1]}; region τ_b {r['region']:.1f}; communities {r['comm']['h1']:.2f} / {r['comm']['da']:.2f}",
        H4="—" if f == "A" else f"BDG2 2017: replaced readings +{n6.median_diff.min():.2f} to +{n6.median_diff.max():.2f} MASE (B-HEEW vs B-raw), Holm p ≤ {pexp(n6.p_holm.max())}")
TESTS = {"H1": "R ≥ 1, or its CI includes 1, for most series", "H1b": "CI of R includes 1 or lies below it",
         "H2a": "V0 vs V1/V2 PE on the top 1 % of measured cells not significant (Holm)", "H2b": "the same on the replaced readings",
         "H3": "τ_b shows no relation to the curated share", "H4": "the signs of H1 and H2 differ in BDG2"}
VERD = {"H1": "falsified, opposite direction", "H1b": "supported", "H2a": "falsified in most rows", "H2b": "supported in fold B; same sign in every row, significant in 24 of 60 rows in fold A",
        "H3": "partially supported", "H4": "H2 part supported; H1 part not tested"}
FIND = {"H1": "F43, F49", "H1b": "F44", "H2a": "F45", "H2b": "F45, F51", "H3": "F46, F50", "H4": "F47"}
A, B = fa("A"), fa("B")
TB2 = pd.DataFrame([dict(hypothesis=h, falsified_if=TESTS[h], verdict=VERD[h], fold_A_2018_2019=A[h], fold_B_2020_2022=B[h], findings=FIND[h]) for h in TESTS])
TB2.to_csv(TAB / "tab2_hypotheses.csv", index=False)
def tx(s):
    return (s.replace("±", "$\\pm$").replace("≥", "$\\geq$").replace("≤", "$\\leq$").replace("ρ", "$\\rho$").replace("τ_b", "$\\tau_b$")
             .replace("%", "\\%").replace("—", "---").replace("–", "--").replace(" < ", " $<$ ").replace(" > ", " $>$ ")
             .replace("−", "$-$").replace(" × 10^-8", "$\\times10^{-8}$"))
tex = ["\\begin{tabularx}{\\textwidth}{@{}l>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}p{2.6cm}"
       ">{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X@{}}", "\\toprule",
       "H & Falsified if & Verdict & Fold A (2018--2019) & Fold B (2020--2022) \\\\", "\\midrule"]
for _, r in TB2.iterrows():
    tex.append(" & ".join(tx(str(r[c])) for c in ["hypothesis", "falsified_if", "verdict", "fold_A_2018_2019", "fold_B_2020_2022"]) + " \\\\")
tex += ["\\bottomrule", "\\end{tabularx}"]
(TAB / "tab2_hypotheses.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
OUTPUTS += [TAB / "tab2_hypotheses.csv", TAB / "tab2_hypotheses.tex"]
TB2
""")

md(r"""
## Manifest
""")

code(r"""
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
MAN = dict(decision="D73 (display items); numbers corrected by D72", runtime_s=round(time.time() - T0, 1),
           widths_mm=dict(single=90, full=190), font="Arial (TrueType, pdf.fonttype 42)", cvd_worst_pair=CVD,
           checks={k: bool(v) for k, v in CHECKS.items()}, inputs=sorted(INPUTS),
           outputs={str(Path(p).relative_to(REPO)).replace("\\", "/"): sha(p) for p in OUTPUTS if Path(p).suffix != ".pdf"},
           pdf_files=sorted(str(Path(p).relative_to(REPO)).replace("\\", "/") for p in OUTPUTS if Path(p).suffix == ".pdf"))
assert all(CHECKS.values()), CHECKS
(FIG / "nb7_manifest.json").write_text(json.dumps(MAN, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(MAN["checks"], indent=1)); print("runtime", MAN["runtime_s"], "s")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = REPO / "notebooks" / "NB7_figures.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(REPO), len(cells), "cells")
