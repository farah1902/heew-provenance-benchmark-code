"""Generate notebooks/NB7_supplement.ipynb: the supplement's figures and tables (D73 list, built under D74), from stored
results only. Edit this file, never the notebook. Run (from the repository root; about 1 min):
  python -E -P -X utf8 tools/make_nb7_supplement.py
  python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB7_supplement.ipynb \
      --ExecutePreprocessor.timeout=1800
Outputs: paper/supplementary/figures/fig_*.pdf/.png (600 dpi) with the plotted data as .csv,
paper/supplementary/tables/tab_*.csv/.tex, paper/supplementary/nb7_supplement_manifest.json. File names carry no
supplementary number (D75): the numbers follow the order of first citation in the body and are set by LaTeX
(paper/supplementary/supplement.tex; the body gets them through paper/tools/xrefs.py).
The style (rcParams, palette, save(), the colour-vision check) is read from tools/make_nb7_figures.py, so the main
figures and the supplement share one definition.
"""
import re
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


main_src = (REPO / "tools" / "make_nb7_figures.py").read_text(encoding="utf-8")
blocks = re.findall(r'code\(r"""\n(.*?)\n"""\)', main_src, flags=re.S)
SETUP, CVD = blocks[0], blocks[1]
assert SETUP.startswith("import hashlib") and "def save(" in SETUP and "def worst_pair" in CVD
OLD = 'FIG = REPO / "paper" / "figures"; TAB = REPO / "paper" / "tables"'
assert SETUP.count(OLD) == 1
SETUP = SETUP.replace(OLD, 'FIG = REPO / "paper" / "supplementary" / "figures"; TAB = REPO / "paper" / "supplementary" / "tables"')

md(r"""
# NB7 supplement — the supplement's generated figures and tables (D73 list, D74; number-free names, D75)
Every item is drawn from stored results (no prediction, no new score): `results/nb1_provenance/`, `results/nb2_versions/`,
`results/nb5/test/` (the D60 pass and the D70 review tables), `docs/transfer_protocol.md`,
`docs/reporting_checklist.md`, and the model settings in `src/`. Style as NB7 (read from `tools/make_nb7_figures.py`).
Fold-level period throughout (fold A 2018–2019, fold B 2020–2022) unless a table says otherwise.
""")

code(SETUP)
code(CVD)

code(r"""
import re, warnings
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)   # MultiIndex pivot in the factorial table; its message names a temp path
from nb4_models import RIDGE_ALPHAS_D52
from forecast import LGBM_SPACE, SEARCH_SHARE
import deep
SER_COL = {"Total": INK, "CN01": "#0072B2", "CN02": "#D55E00", "CN03": "#56B4E9", "CN04": "#DDCC77"}   # best-separated set with INK (18.9)
MOD_COL = {"naive_daily": "#B3B3B3", "naive_weekly": "#4D4D4D", "ridge": "#56B4E9", "lgbm": "#0072B2",
           "nhits": "#009E73", "patchtst": "#CC79A7"}
CVD.update({"aggregate series": worst_pair(list(SER_COL.values())), "models": worst_pair(list(MOD_COL.values())),
            "cleaners + C0": worst_pair([COL[c] for c in ("C-HEEW", "C-lin", "C-snaive", "C-BDG2")] + [MID])})
print(CVD)
# models: direct labels at the line ends carry identity (colour is not the only cue), so the floor is 6 there
CHECKS["cvd_supplement_sets"] = CVD["aggregate series"] >= 8 and CVD["cleaners + C0"] >= 8 and CVD["models"] >= 6
assert CHECKS["cvd_supplement_sets"], CVD
T5A = {f: T5 / f for f in "AB"}
SUPP = REPO / "paper" / "supplementary"
DOCS = REPO / "docs"
MODELS = ["naive_daily", "naive_weekly", "ridge", "lgbm", "nhits", "patchtst"]
TEXMAP = {"≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "−": "--", "θ": r"$\theta$", "→": r"$\rightarrow$",
          "±": r"$\pm$", "τ": r"$\tau$", "ρ": r"$\rho$", "φ": r"$\varphi$", "Σ": r"$\Sigma$", "≈": r"$\approx$",
          "≠": r"$\neq$", "∈": r"$\in$", "∪": r"$\cup$", "·": r"$\cdot$", "“": "``", "”": "''", "’": "'", "…": r"\ldots{}",
          "μ": r"$\mu$", "σ": r"$\sigma$", "Δ": r"$\Delta$", "€": "EUR", "√": r"$\surd$", "°": r"$^\circ$",
          "\u00a0": "~", "|": r"$|$", "§": r"\S{}"}   # no-break space -> tie (a plain space stays a space)


def tex(s):
    s = str(s).replace("`", "")
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    out = []
    for ch in s:
        if ch in "&%#_$":
            out.append("\\" + ch)
        elif ch in "{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "/":
            out.append(r"/\allowbreak{}")   # file paths may break after a slash
        else:
            out.append(TEXMAP.get(ch, ch))
    t = "".join(out)
    bad = sorted({c for c in t if ord(c) > 127 and c not in "–—éèàüöäçñ"})
    assert not bad, (bad, s[:80])
    return t


def num(x, d=2, pct=False, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    v = 100 * x if pct else x
    v = 0.0 if abs(v) < 0.5 * 10 ** -d else v   # no "-0.000"
    s = f"{v:+,.{d}f}" if sign else f"{v:,.{d}f}"
    return s.replace("-", "$-$") if not s.startswith("$") else s


def write_table(name, df_csv, lines):
    if lines[0].startswith(r"\begin{longtable}"):
        # caption + label once (supplement.tex defines \LTcaption before each \input); the header repeats with "(continued)"
        k = lines.index(r"\endhead"); head = lines[1:k]
        lines = [lines[0], r"\LTcaption"] + head + [r"\endfirsthead", r"\caption[]{(continued)}\\"] + head + lines[k:]
    df_csv.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUTPUTS.extend([TAB / f"{name}.csv", TAB / f"{name}.tex"])
    print(name, "written,", len(df_csv), "rows")
""")

# ---------------------------------------------------------------- Table: transfer protocol
md(r"""
## Supplementary table — The transfer protocol (body §5.4; `docs/transfer_protocol.md`, rows 1–35)
""")
code(r"""
rows = []
for line in (DOCS / "transfer_protocol.md").read_text(encoding="utf-8").splitlines():
    m = re.match(r"^\|\s*(\d+)\s*\|(.*)\|\s*$", line)
    if m:
        parts = [p.strip().replace("\\|", "|") for p in re.split(r"(?<!\\)\|", m.group(2))]   # \| = a literal bar in the markdown
        assert len(parts) == 4, line[:80]
        rows.append(dict(row=int(m.group(1)), component=parts[0], status=parts[1], heew=parts[2], bdg2=parts[3]))
INPUTS.add("docs/transfer_protocol.md")
P = pd.DataFrame(rows)
PUBLIC = [(r"\s*\(`(?:tools|results|src)/[^`]*`\)", ""),            # file paths go in comments, not in the text
          (r"\s*\(D\d+(?:, D\d+)*\)", ""), (r"\bD\d+ result: ", "result: "), (r"\(D12: ", "("),
          (r"\bD63, pre-stated: ", "pre-stated: "), (r"as in the D25 gate", "as in the check of the released cleaning"),
          (r"\bD53 decomposition", "the training/input decomposition"), (r"\(D62\)", ""),
                    (r"\(6 marks NB6;", "(6 marks the BDG2 study;"), (r"as NB3\)", "as for HEEW)"),
          # D75: the protocol names the research guide's equation numbers (Eq. 7 = MASE, Eq. 13 = fill error); the
          # paper's numbers differ, so they become cross-references (@@label@@ -> \mainref in LaTeX, a name in the CSV)
          (r"\(Eq\. 7, 13\)", "(main text, Eqs. @@eq:mase@@ and @@eq:fe@@)"), (r"MASE \(Eq\. 7\)", "MASE (main text, Eq. @@eq:mase@@)")]
# D75 review (m30): code identifiers and internal references become words; the source row stays exact in the docs
PUBLIC += [(r"`", ""), (r"provenance\.valid_raw \((.*?)\)", r"\1"), (r"\s*\(§11 fairness statement\)", ""),
           (r"provenance\.zero_runs, the Z rule, unchanged", "the zero-run rule, unchanged"),
           (r"\s*\(gap_model\.json\)", ""), (r" and checked against gap_model\.json", " and checked against the HEEW gap models"),
           (r"injection\.inject_nested, rates 0\.5, 2, 8 % nested", "nested rates of 0.5, 2 and 8 %"),
           (r"SeedSequence\(\[seed, variable, community\]\)", "one stream per seed, variable and community"),
           (r"SeedSequence\(\[seed, 6, type, site\]\) \(.*?row 2\)", "one stream per seed, meter type and site"),
           (r"\s*\(injection\.daily_peak\)", ""), (r"\s*\(pandas USFederalHolidayCalendar\)", ""),
           (r"\bcleaners\.run\b", "one implementation"), (r"tcca\.tcca_column per building", "per building"),
           (r"cbdg2\.clean_matrix, HEEW timestamps", "HEEW timestamps"), (r"\s*\(t_ns\)", ""),
           (r"forecast\.design: ", ""), (r"4 communities, Tier A buildings", "4 communities, electricity and cooling buildings"),
           (r"at the community's Magg = 1 hours", "at the hours where every member of the community has M = 1 or is not installed"),
           (r"from weather\.csv: ", "from the release: ")]
EQNAME = {"eq:mase": "[MASE equation]", "eq:fe": "[fill-error equation]"}


def public(t):
    for pat, rep in PUBLIC:
        t = re.sub(pat, rep, t)
    return t


for c in ("component", "status", "heew", "bdg2"):
    P[c] = P[c].map(public)
left = sorted({m for c in ("component", "heew", "bdg2") for v in P[c] for m in re.findall(r"\b[DFK]\d{1,2}\b|\bNB\d\b|tools/|results/|[a-z]\w*\.[a-z]+_\w+|\.json|SeedSequence|§\d+|Magg|Tier A", v)})
CHECKS["protocol_no_internal_codes"] = not left
assert CHECKS["protocol_no_internal_codes"], left
CHECKS["protocol_rows_1_to_35"] = P.row.tolist() == list(range(1, 36))
assert CHECKS["protocol_rows_1_to_35"]
guide_eq = sorted({m for c in ("component", "heew", "bdg2") for v in P[c] for m in re.findall(r"Eqs?\. \d+", v)})
CHECKS["protocol_no_guide_equation_numbers"] = not guide_eq
assert CHECKS["protocol_no_guide_equation_numbers"], guide_eq


def eqref(s):
    return re.sub(r" @@(eq:[a-z]+)@@", r"~\\mainref{\1}", s)
L = [r"\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{2.7cm}>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{4.0cm}>{\raggedright\arraybackslash}p{5.3cm}@{}}",
     r"\toprule", r"\# & Component & Status & HEEW & BDG2 \\", r"\midrule", r"\endhead",
     r"\bottomrule", r"\endfoot"]
for r in P.itertuples():
        L.append(f"{r.row} & {eqref(tex(r.component))} & {tex(r.status)} & {eqref(tex(r.heew))} & {eqref(tex(r.bdg2))} \\\\")
L.append(r"\end{longtable}")
for c in ("component", "heew", "bdg2"):
    P[c] = P[c].map(lambda s: re.sub(r"@@(eq:[a-z]+)@@", lambda m: EQNAME[m.group(1)], s))
write_table("tab_transfer_protocol", P, L)
""")

# ---------------------------------------------------------------- Table: data versions and cleaners
md(r"""
## Supplementary table — Data versions and cleaners (body §3.4, §5.2)
Definitions from the decisions (D18–D23, D27–D29, D47); counts from `results/nb2_versions/versions_counts_buildings.csv`
(building cells with a value, missing cells, cells filled by V2's rule R6), `r5_outliers.csv` and `v3_removals.csv`.
""")
code(r"""
VC = read(REPO / "results" / "nb2_versions" / "versions_counts_buildings.csv").set_index(["version", "variable"])
R5 = read(REPO / "results" / "nb2_versions" / "r5_outliers.csv")
V3R = read(REPO / "results" / "nb2_versions" / "v3_removals.csv").set_index("variable")
CHECKS["versions_r5_7_r6_E_1087"] = len(R5) == 7 and int(VC.loc[("V2", "E"), "filled_by_us_S"]) == 1087
assert CHECKS["versions_r5_7_r6_E_1087"]
DEF = [("V0", "published", "the cleaned release, unchanged", "filled (HEEW cleaning)", "sums of the published members"),
       ("V1", "raw-masked", "valid raw readings, incl. those the release replaced or deleted; electricity and PV zero runs $\\geq$ 24 h missing",
        "none", "missing unless every member is measured or not installed"),
       ("V2", "HEEW-R", "valid raw readings with rules R1--R8: gross outliers removed (R5, %d cells), gaps $\\leq$ 3 h filled linearly (R6); zero runs kept and flagged" % len(R5),
        "$\\leq$ 3 h, linear", "recomputed from the members"),
       ("V3", "removal-style", "V1 + BDG2's released cleaning (seasonal-hybrid ESD outliers removed)", "none", "as V1")]
rows = []
for v, name, build, fill, agg in DEF:
    r = dict(version=v, name=name, construction=build, fill=fill, aggregates=agg)
    for var in METERED:
        r[f"{var}_with_value"] = int(VC.loc[(v, var), "present"]); r[f"{var}_missing"] = int(VC.loc[(v, var), "missing"])
    r["V2_R6_filled"] = int(VC.loc[(v, "E"), "filled_by_us_S"]) if v == "V2" else 0
    rows.append(r)
S9 = pd.DataFrame(rows)
CLN = [("C0", "none", "nothing"), ("C-lin", "linear interpolation of gaps $\\leq$ 3 h", "nothing"),
       ("C-snaive", "weekly seasonal naive, every gap (the nearest week with a value)", "nothing"),
       ("C-HEEW", "the HEEW cleaning as released (main text, Eq.~\\mainref{eq:tcca}): nearest symmetric pair at 1/24/168/720 h, else a random draw", "readings $>$ 5 $Q_{0.75}$; all-zero columns to the placeholder $-1$"),
       ("C-BDG2", "none", "seasonal-hybrid ESD outliers (at most 2 \\%)")]
L = [r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{7.2cm}rrrr@{}}", r"\toprule",
     r"\multicolumn{2}{@{}l}{Data versions: construction} & \multicolumn{4}{c}{Building cells with a value (millions)} \\",
     r"\cmidrule(l){3-6}", r" & & E & PV & C & H \\", r"\midrule"]
for r in S9.itertuples():
    L.append(f"{r.version} ({r.name}) & {r.construction}; fill: {r.fill}; aggregates: {r.aggregates} & "
             + " & ".join(f"{getattr(r, f'{v}_with_value') / 1e6:.3f}" for v in METERED) + r" \\")
L += [r"\midrule", r"\multicolumn{2}{@{}l}{Cleaners (injection study, main text, Section~\mainref{sec:design-injection}): fills} & \multicolumn{4}{l}{Removes valid readings} \\", r"\midrule"]
for c, f, rm in CLN:
    L.append(f"{c} & {f} & \\multicolumn{{4}}{{>{{\\raggedright\\arraybackslash}}p{{4.2cm}}}}{{{rm}}} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_versions_cleaners", S9, L)
""")

# ---------------------------------------------------------------- Table: models
md(r"""
## Supplementary table — Models, search spaces, budgets and seeds (body §5.1)
From the code: `src/forecast.py` (`LGBM_SPACE`), `src/nb4_models.py` (`RIDGE_ALPHAS_D52`), `src/deep.py` (`DEV_SPACE`,
`NF_VERSION`), and the decisions D38, D42, D44, D49, D51, D52, D55, D58, D59.
""")
code(r"""
a = RIDGE_ALPHAS_D52; ls = LGBM_SPACE; dn = deep.DEV_SPACE
CHECKS["models_ridge_grid_20_1e-5_1e5"] = len(a) == 20 and np.isclose(a[0], 1e-5) and np.isclose(a[-1], 1e5)
assert CHECKS["models_ridge_grid_20_1e-5_1e5"]
fmtset = lambda xs: "\\{" + ", ".join(str(x) for x in xs) + "\\}"
M10 = [
    ("Seasonal naive, daily / weekly", "value 24 h / 168 h before", "no search", "--", "deterministic"),
    ("Ridge (per series; vanilla benchmark terms, lags, missing shares)", f"penalty: {len(a)} values, log-spaced $10^{{-5}}$ to $10^{{5}}$", "per series, on 2017 (development fold)", "closed form (one SVD per series)", "deterministic"),
    ("LightGBM (global per variable and level)",
     f"learning rate {ls['learning_rate'][0]}--{ls['learning_rate'][1]} (log); leaves {fmtset(ls['num_leaves'])}; min. data in leaf {fmtset(ls['min_data_in_leaf'])}; "
     f"feature and bagging fraction {ls['feature_fraction'][0]}--{ls['feature_fraction'][1]}; L2 {ls['lambda_l2'][0]}--{ls['lambda_l2'][1]} (log); objective {fmtset(ls['objective'])}",
     f"20 configurations on a fixed {100 * SEARCH_SHARE:.0f} \\% subset of buildings (aggregates: every series); lowest series-mean MASE on 2017",
     "up to 3,000 rounds, early stopping after 100 (2017); test refits use the development refit's best iteration",
     "0, 1 (test); V3 control: 0"),
    ("N-HiTS (h = 1, day ahead; E and C only)",
     f"input {fmtset(dn['NHITS']['input_size'])} h; learning rate $10^{{-4}}$--$10^{{-2}}$ (log); batch {fmtset(dn['NHITS']['batch_size'])}; windows {fmtset(dn['NHITS']['windows_batch_size'])}; pooling and down-sampling as the library's Auto space",
     "20 configurations on the building search subset; aggregates reuse the buildings' choice", "1,000 steps, weights of the best validation check (development); 3,000 steps, all training years, final weights (test)", "0--2 (test)"),
    ("PatchTST (day ahead; E and C only)",
     f"input {fmtset(dn['PatchTST']['input_size'])} h; learning rate $10^{{-4}}$--$10^{{-2}}$ (log); hidden {fmtset(dn['PatchTST']['hidden_size'])}; heads {fmtset(dn['PatchTST']['n_heads'])}; patch {fmtset(dn['PatchTST']['patch_len'])}",
     "as N-HiTS", "as N-HiTS", "0--2 (test)")]
S10 = pd.DataFrame(M10, columns=["model", "search_space", "selection", "budget", "seeds"])
L = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{4.7cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{2.1cm}@{}}",
     r"\toprule", r"Model & Search space & Selection & Budget & Seeds \\", r"\midrule"]
for r in S10.itertuples():
    L.append(f"{r.model} & {r.search_space} & {r.selection} & {r.budget} & {r.seeds} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_models", S10, L)
print("software: Python 3.12, LightGBM 4.6.0, neuralforecast", deep.NF_VERSION)
""")

# ---------------------------------------------------------------- Figure: curated share
md(r"""
## Supplementary figure — Curated share by variable, aggregate and year (NB1; body §3.2)
φ (Eq. 3) pooled by year as an energy share, and the deleted share D / (Σ|p| + D) (`docs/methods.md`), for the region
(Total) and the four communities. Years with a share of 0 are not drawn (log axis).
""")
code(r"""
CS = read(NB1 / "curated_share_by_year.csv")
fig, axs = plt.subplots(2, 2, figsize=(W2, 105 * MM), layout="constrained", sharex=True, sharey=True)
for ax, (v, vname) in zip(axs.flat, [("E", "Electricity"), ("PV", "PV"), ("C", "Cooling"), ("H", "Heat")]):
    for s, c in SER_COL.items():
        r = CS[(CS.variable == vname) & (CS.series == s)].sort_values("year")
        for colname, ls in (("filled_share_pct", "-"), ("deleted_share_pct", "--")):
            y = r[colname].where(r[colname] > 0)
            ax.plot(r.year, y, ls, color=c, marker="o", ms=2.2, lw=0.9)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 150); ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.text(0.02, 0.97, vname, transform=ax.transAxes, fontsize=7, fontweight="bold", va="top")
for ax in axs[:, 0]:
    ax.set_ylabel("share of energy (%, log scale)")   # D78
for ax in axs[1]:
    ax.set_xticks(range(2014, 2023)); ax.set_xticklabels([str(y)[2:] for y in range(2014, 2023)]); ax.set_xlabel("year (20..)")
fig.legend(handles=[Line2D([], [], color=c, lw=1.1, label="region (Total)" if s == "Total" else s) for s, c in SER_COL.items()]
           + [Line2D([], [], color=LIGHT, lw=1.1, ls="-", label="solid: energy in filled or replaced cells"),
              Line2D([], [], color=LIGHT, lw=1.1, ls="--", label="dashed: raw energy deleted")],
           loc="outside upper center", ncol=7, handletextpad=0.3, columnspacing=1.0)   # D78
CHECKS["curated_rows_180"] = len(CS) == 180
save(fig, "fig_curated_share", CS)
plt.show()
""")

# ---------------------------------------------------------------- Table: main factorial
md(r"""
## Supplementary table — The main factorial: median MASE per model, version and evaluation set (body §6.2)
`results/nb5/test/{A,B}/scores.csv`, scope V0V1V2, headline rows (PV: daytime nMAE on all and measured cells), fold
period, median over series (seeded models: the mean of that median over seeds). The CSV holds every version (V3 control included), set and
subset.
""")
code(r"""
SC = pd.concat([read(T5A[f] / "scores.csv").assign(fold=f) for f in "AB"])
SC = SC[(SC.period == "fold") & (SC.status == "scored")]
SC.to_csv(TAB / "tab_factorial_all_rows.csv", index=False); OUTPUTS.append(TAB / "tab_factorial_all_rows.csv")
H = SC[(SC.scope == "V0V1V2") & (SC.role == "headline")]
assert not H.duplicated(["fold", "variable", "level", "horizon", "model", "version", "set"]).any()   # one headline row per cell of the table
COLS = [("V0", "E_all"), ("V0", "E_meas"), ("V1", "E_all"), ("V1", "E_meas"), ("V2", "E_meas"), ("V0", "E_rep"), ("V1", "E_rep"), ("V2", "E_rep")]
piv = H.pivot_table(index=["fold", "variable", "level", "horizon", "model"], columns=["version", "set"], values="median", aggfunc="first")
piv = piv.reindex(columns=pd.MultiIndex.from_tuples(COLS))
order = {"E": 0, "C": 1, "H": 2, "PV": 3}
piv = piv.reset_index()
piv["o"] = piv.variable.map(order) * 1000 + (piv.level == "aggregate") * 100 + (piv.horizon == "da") * 10 + piv.model.map({m: i for i, m in enumerate(MODELS)})
piv = piv.sort_values(["fold", "o"]).drop(columns="o")
n_src = int(sum(((H.version == v) & (H.set == s)).sum() for v, s in COLS))
CHECKS["factorial_every_headline_value_once"] = int(piv[COLS].notna().to_numpy().sum()) == n_src
assert CHECKS["factorial_every_headline_value_once"], (int(piv[COLS].notna().to_numpy().sum()), n_src)
hdr = " & ".join(["V0/all", "V0/meas", "V1/all", "V1/meas", "V2/meas", "V0/rep", "V1/rep", "V2/rep"])
L = [r"\begin{longtable}{@{}lllrrrrrrrr@{}}", r"\toprule", f"Variable & h & Model & {hdr} \\\\", r"\midrule", r"\endhead",
     r"\bottomrule", r"\endfoot"]
last = None
for r in piv.itertuples(index=False):
    key = (r[0], r[2])
    if key != last:
        L.append(r"\midrule" if last else "")
        L.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{Fold {r[0]}, {'buildings' if r[2] == 'building' else 'aggregates'}}}}} \\\\")
        last = key
    vals = r[5:]
    L.append(f"{r[1]} & {'1 h' if r[3] == 'h1' else 'day'} & {MODEL[r[4]]} & " + " & ".join(num(x, 3) for x in vals) + r" \\")
L.append(r"\end{longtable}")
flat = piv.copy(); flat.columns = [c if isinstance(c, str) else "_".join(c) for c in flat.columns]
write_table("tab_factorial", flat, L)
""")

# ---------------------------------------------------------------- Table: ranking stability
md(r"""
## Supplementary table — Ranking stability per condition pair: τ_b and significant reversals, buildings (body §6.2)
`results/nb5/test/d79/reversals_buildings.csv` (`tools/d79_robust_counts.py`; τ_b median over series; significant
reversal = Diebold–Mariano sign flip with Holm p < 0.05 in both conditions, D64 f). D79: at h = 1 the main test uses the
Newey–West variance (automatic bandwidth); the original lag-0 counts (D60) are kept in their own column.
""")
code(r"""
D79 = T5 / "d79"
RV = read(D79 / "reversals_buildings.csv")
PAIRS = ["V0/E_all|V1/E_meas", "V0/E_all|V0/E_meas", "V0/E_meas|V1/E_meas", "V0/E_meas|V2/E_meas", "V0/E_all|V2/E_meas", "V0/E_rep|V1/E_rep"]
RV["pair"] = RV.condition_a + "|" + RV.condition_b
assert set(RV.pair) == set(PAIRS)
prim = RV[RV.pair == PAIRS[0]].groupby("fold")[["reversals_main", "reversals_original", "pairs_tested"]].sum()
CHECKS["ranking_primary_main_32_98_original_37_110"] = prim.loc["A"].tolist() == [32, 37, 6830] and prim.loc["B"].tolist() == [98, 110, 6967]
assert CHECKS["ranking_primary_main_32_98_original_37_110"], prim
L = [r"\begin{longtable}{@{}lllrrrrr@{}}", r"\toprule",
     r" & & & \multicolumn{3}{c}{One hour ahead} & \multicolumn{2}{c}{Day ahead} \\",
     r"\cmidrule(lr){4-6}\cmidrule(l){7-8}",
     r"Fold & Condition pair & Var. & $\tau_b$ & reversals / tests & original & $\tau_b$ & reversals / tests \\",
     r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
out = []
pretty = lambda p: p.replace("E_all", "all").replace("E_meas", "meas").replace("E_rep", "rep").replace("|", r" $\rightarrow$ ")
for f in "AB":
    for p in PAIRS:
        for v in ["E", "C", "H", "PV"]:
            g = RV[(RV.fold == f) & (RV.pair == p) & (RV.variable == v)].set_index("horizon")
            row = dict(fold=f, pair=p, variable=v)
            for h in ("h1", "da"):
                row[f"tau_{h}"] = g.loc[h, "tau_median"]; row[f"rev_{h}"] = int(g.loc[h, "reversals_main"]); row[f"tests_{h}"] = int(g.loc[h, "pairs_tested"])
            row["rev_h1_original"] = int(g.loc["h1", "reversals_original"])
            out.append(row)
            L.append(f"{f} & {pretty(p)} & {v} & {num(row['tau_h1'], 2)} & {row['rev_h1']} / {row['tests_h1']:,} & {row['rev_h1_original']} & "
                     f"{num(row['tau_da'], 2)} & {row['rev_da']} / {row['tests_da']:,} \\\\")
L.append(r"\end{longtable}")
write_table("tab_ranking_stability", pd.DataFrame(out), L)
""")

# ---------------------------------------------------------------- Figure: matched ratio by fill group
md(r"""
## Supplementary figure — Matched ratio R by fill group, all variables, folds and training versions (body §6.3)
`results/nb5/test/{A,B}/matched_ratio.csv`, fold period, pooled R per row (model × horizon), versions V0–V2.
""")
code(r"""
MR = pd.concat([read(T5A[f] / "matched_ratio.csv").assign(fold=f) for f in "AB"])
MR = MR[(MR.period == "fold") & MR.version.isin(["V0", "V1", "V2"])]
GR = [("interp_1h", "interp.\n±1 h"), ("interp_24_168_720", "interp.\n±24–720 h"), ("random_draw", "random\ndraw")]
fig, axs = plt.subplots(1, 4, figsize=(W2, 62 * MM), layout="constrained", sharey=True)
for ax, v in zip(axs, ["E", "C", "H", "PV"]):
    for gi, (g, gl) in enumerate(GR):
        for fi, f in enumerate("AB"):
            for vi, ver in enumerate(["V0", "V1", "V2"]):
                r = MR[(MR.variable == v) & (MR.group == g) & (MR.fold == f) & (MR.version == ver)]
                x = gi + (fi - 0.5) * 0.4 + (vi - 1) * 0.11
                ax.plot(x + jit(len(r), 0.02, gi * 9 + fi * 3 + vi), r.R_pooled, FOLD_MARK[f], ms=1.8, mfc=COL[ver], mec="none", alpha=0.75)
                if len(r):
                    ax.plot([x - 0.045, x + 0.045], [r.R_pooled.median()] * 2, color=INK, lw=1.0)
    ax.axhline(1, color=MID, lw=0.7, ls=(0, (3, 2)))
    ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in GR], fontsize=6)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50]); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.text(0.03, 0.98, VN[v], transform=ax.transAxes, fontsize=7, fontweight="bold", va="top")
    ax.grid(axis="y"); ax.set_axisbelow(True)
axs[0].set_ylabel("matched ratio R (filled / measured), log scale")   # D78
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=COL[v], mec="none", label=f"trained on {v}") for v in ["V0", "V1", "V2"]]
           + [Line2D([], [], ls="", marker="o", ms=1.8, mfc=MID, mec="none", label="one model × horizon row"),
              Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=INK, label="fold A"), Line2D([], [], ls="", marker="s", ms=3.5, mfc="white", mec=INK, label="fold B"),
              Line2D([], [], color=INK, lw=1.0, label="median of the rows"), Line2D([], [], color=MID, lw=0.7, ls=(0, (3, 2)), label="R = 1")],
           loc="outside upper center", ncol=4, handletextpad=0.3, columnspacing=1.2)
MR4 = pd.concat([read(T5A[f] / "matched_ratio.csv").assign(fold=f) for f in "AB"]); MR4 = MR4[MR4.period == "fold"]
med = MR4[MR4.group == "interp_1h"].groupby("fold").R_pooled.median().round(2).to_dict()   # 122 rows incl. the 8 V3 control rows, as results_summary
CHECKS["R_interp1h_median_2.31_3.03"] = med == {"A": 2.31, "B": 3.03}
assert CHECKS["R_interp1h_median_2.31_3.03"], med
save(fig, "fig_R_by_fill_group", MR)
plt.show()
""")

# ---------------------------------------------------------------- Figure: peak error
md(r"""
## Supplementary figure — Peak error on the top 1 % of measured cells (buildings) and on the replaced readings (aggregates) (body §6.4)
`results/nb5/test/{A,B}/peaks.csv`, fold period, PE_median per row (model × horizon), versions V0–V2.
""")
code(r"""
PK = pd.concat([read(T5A[f] / "peaks.csv").assign(fold=f) for f in "AB"])
PK = PK[(PK.period == "fold") & PK.version.isin(["V0", "V1", "V2"])]
fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), layout="constrained")
for pi, (st, lev, lab) in enumerate([("P99", "building", "top 1 % of measured cells, buildings"), ("E_rep", "aggregate", "replaced readings, aggregates")]):
    ax = axs[pi]
    vs = ["E", "C", "H", "PV"] if lev == "building" else ["E", "C", "H"]
    for vi, v in enumerate(vs):
        for fi, f in enumerate("AB"):
            for ki, ver in enumerate(["V0", "V1", "V2"]):
                r = PK[(PK.set == st) & (PK.level == lev) & (PK.variable == v) & (PK.fold == f) & (PK.version == ver)]
                x = vi + (fi - 0.5) * 0.44 + (ki - 1) * 0.12
                ax.plot(x + jit(len(r), 0.02, vi * 9 + fi * 3 + ki), r.PE_median, FOLD_MARK[f], ms=2.0, mfc=COL[ver], mec="none", alpha=0.8)
                if len(r):
                    ax.plot([x - 0.05, x + 0.05], [r.PE_median.median()] * 2, color=INK, lw=1.0)
    ax.axhline(0, color=MID, lw=0.6)
    ax.set_xticks([v + d for v in range(len(vs)) for d in (-0.22, 0.22)]); ax.set_xticklabels(["A", "B"] * len(vs))
    for vi, v in enumerate(vs):
        ax.text(vi, -0.13, VN[v], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
    ax.set_ylabel("PE, against the raw value (series scale)"); ax.grid(axis="y"); ax.set_axisbelow(True)   # D78
    ax.text(1.0, 1.02, lab, transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom")
    panel(ax, "ab"[pi])
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=COL[v], mec="none", label=f"trained on {v}") for v in ["V0", "V1", "V2"]]
           + [Line2D([], [], ls="", marker="o", ms=2.0, mfc=MID, mec="none", label="one model × horizon row"),
              Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=INK, label="fold A"), Line2D([], [], ls="", marker="s", ms=3.5, mfc="white", mec=INK, label="fold B"),
              Line2D([], [], color=INK, lw=1.0, label="median of the rows")], loc="outside upper center", ncol=4, handletextpad=0.3, columnspacing=1.2)   # D78
bm = PK[(PK.set == "P99") & (PK.level == "building")].groupby(["fold", "version"]).PE_median.median().round(3)
CHECKS["peaks_P99_V0_-1.444_-1.312"] = bm[("A", "V0")] == -1.444 and bm[("B", "V0")] == -1.312
assert CHECKS["peaks_P99_V0_-1.444_-1.312"], bm
save(fig, "fig_peak_error", PK)
plt.show()
""")

# ---------------------------------------------------------------- Figure: ranking stability
md(r"""
## Supplementary figure — Ranking stability across the six condition pairs, and a ranking bump chart (body §6.2)
(a) τ_b, median over buildings, per variable × horizon × fold, for every condition pair
(`review/c_reversals_buildings.csv`). (b, c) Model rank by median MASE (1 = lowest) across scoring conditions,
Electricity buildings, day ahead, fold A and fold B (`test/{A,B}/scores.csv`, scope V0V1V2, headline).
""")
code(r"""
fig = plt.figure(figsize=(W2, 66 * MM), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1])
ax = fig.add_subplot(gs[0])
for pi, p in enumerate(PAIRS):
    for fi, f in enumerate("AB"):
        r = RV[(RV.pair == p) & (RV.fold == f)]
        x = pi + (fi - 0.5) * 0.3
        ax.plot(x + jit(len(r), 0.04, pi * 2 + fi), r.tau_median, FOLD_MARK[f], ms=2.6, mfc="none" if f == "B" else MID, mec=MID, mew=0.6)
ax.set_xticks(range(len(PAIRS))); ax.set_xticklabels([pretty(p).replace(r" $\rightarrow$ ", "\n→ ") for p in PAIRS], fontsize=5.6)
ax.set_ylim(-0.05, 1.05); assert RV.tau_median.between(-0.05, 1.05).all(); ax.set_ylabel(r"Kendall $\tau_b$ (median over buildings)"); ax.grid(axis="y"); ax.set_axisbelow(True)
ax.set_xlabel("pair of scoring conditions (version/set); one mark per variable × horizon")   # D78
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=MID, mec=MID, label="fold A"), Line2D([], [], ls="", marker="s", ms=3.5, mfc="none", mec=MID, label="fold B")], loc="lower left")
panel(ax, "a")
CONDS = [("V0", "E_all"), ("V0", "E_meas"), ("V1", "E_meas"), ("V2", "E_meas"), ("V0", "E_rep"), ("V1", "E_rep")]
bump = []
for k, f in enumerate("AB"):
    ax = fig.add_subplot(gs[k + 1])
    g = SC[(SC.fold == f) & (SC.variable == "E") & (SC.level == "building") & (SC.horizon == "da") & (SC.scope == "V0V1V2") & (SC.role == "headline") & (SC.subset == "all")]
    R = pd.DataFrame({f"{v}/{s}": g[(g.version == v) & (g.set == s)].set_index("model")["median"] for v, s in CONDS})
    RK = R.rank(axis=0, method="min")
    for m in RK.index:
        ax.plot(range(len(CONDS)), RK.loc[m], "-o", color=MOD_COL[m], ms=3, lw=1.1)
        ax.text(len(CONDS) - 1 + 0.15, RK.loc[m].iloc[-1], MODEL[m], va="center", fontsize=5.8, color=INK)
        bump += [dict(fold=f, model=m, condition=c, median_mase=R.loc[m, c], rank=RK.loc[m, c]) for c in R.columns]
    ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([f"{v}/{s[2:]}" for v, s in CONDS], rotation=60, fontsize=5.8)
    ax.set_yticks(range(1, len(RK) + 1)); ax.invert_yaxis(); ax.set_xlim(-0.3, len(CONDS) + 1.3)
    ax.set_ylabel("rank by median MASE (1 = lowest)") if k == 0 else None
    ax.set_xlabel("scoring condition (version/set)")   # D78
    ax.text(1.0, 1.02, f"Electricity buildings, day ahead, fold {f}", transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom")
    panel(ax, "bc"[k])
save(fig, "fig_ranking_stability", {"a_tau": RV, "bc_bump": pd.DataFrame(bump)})
plt.show()
""")

# ---------------------------------------------------------------- Table: transfer to BDG2
md(r"""
## Supplementary table — Transfer to BDG2: LightGBM on three versions, 2017 (body §6.4)
`results/nb5/test/nb6/per_meter.csv.gz` (median over meters of the seed-mean MASE, as the tests use) and
`version_tests.csv` (Wilcoxon across meters, Holm per type × horizon × set × subset; D64 l), subset all.
""")
code(r"""
PM = read(T5 / "nb6" / "per_meter.csv.gz")
VT = read(T5 / "nb6" / "version_tests.csv"); VT = VT[VT.subset == "all"]
sm = PM.groupby(["type", "horizon", "version", "set", "meter"]).mase.mean().groupby(["type", "horizon", "version", "set"]).median()
SETS6 = ["E_all_B", "E_meas_B", "E_rep_B", "E_del_B", "E_rem_B"]
out = []
for t in ["electricity", "chilledwater"]:
    for h in ["h1", "da"]:
        for s in SETS6:
            row = dict(type=t, horizon=h, set=s)
            for v in ["B-raw", "B-HEEW", "B-rel"]:
                row[v] = sm.get((t, h, v, s), np.nan)
            for c in ["B-HEEW-B-raw", "B-rel-B-raw"]:
                q = VT[(VT.type == t) & (VT.horizon == h) & (VT.set == s) & (VT.contrast == c)]
                row[f"{c}_diff"] = q.median_diff.iloc[0] if len(q) else np.nan
                row[f"{c}_meters"] = int(q.meters.iloc[0]) if len(q) else 0
                row[f"{c}_p_holm"] = q.p_holm.iloc[0] if len(q) else np.nan
            out.append(row)
S13 = pd.DataFrame(out)
rep = S13[S13.set == "E_rep_B"].set_index(["type", "horizon"])["B-HEEW-B-raw_diff"].round(2)
CHECKS["transfer_Erep_diffs_7.40_3.66_3.87_3.94"] = rep.to_dict() == {("electricity", "h1"): 7.40, ("electricity", "da"): 3.66, ("chilledwater", "h1"): 3.87, ("chilledwater", "da"): 3.94}
assert CHECKS["transfer_Erep_diffs_7.40_3.66_3.87_3.94"], rep
pe = lambda p: "--" if not np.isfinite(p) else (f"{p:.2f}" if p >= 0.01 else f"{p:.1e}".replace("e-0", r"$\times10^{-").replace("e-", r"$\times10^{-") + "}$")
SN = {"E_all_B": "all (own values)", "E_meas_B": "measured", "E_rep_B": "replaced by C-HEEW", "E_del_B": "deleted by C-HEEW", "E_rem_B": "removed by the release"}
L = [r"\begin{tabular}{@{}lllrrrrrrr@{}}", r"\toprule",
     r" & & & \multicolumn{3}{c}{Median MASE} & \multicolumn{2}{c}{B-HEEW $-$ B-raw} & \multicolumn{2}{c}{B-rel $-$ B-raw} \\",
     r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}", r"Type & h & Set & B-raw & B-HEEW & B-rel & diff. & $p_\mathrm{Holm}$ & diff. & $p_\mathrm{Holm}$ \\", r"\midrule"]
for r in S13.itertuples(index=False):
    d = r._asdict()
    L.append(f"{'electricity' if r.type == 'electricity' else 'chilled water'} & {'1 h' if r.horizon == 'h1' else 'day'} & {SN[r.set]} & "
             f"{num(d['_3'], 3)} & {num(d['_4'], 3)} & {num(d['_5'], 3)} & {num(d['_6'], 3, sign=True)} & {pe(d['_8'])} & {num(d['_9'], 3, sign=True)} & {pe(d['_11'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_transfer_bdg2", S13, L)
""")

# ---------------------------------------------------------------- Table: training/input split
md(r"""
## Supplementary table — Training/input split of the version effect on the replaced readings, buildings (body §6.4; F51)
`results/nb5/test/review/d_decomposition.csv`: symmetric split (Eq. 9), V1 or V2 against V0, E^rep, buildings, fold
period; MASE; input share where |total| > 0.05. LightGBM seed 0, Ridge, naives (no deep model: D67, D68).
""")
code(r"""
DC = read(REV / "d_decomposition.csv")
D = DC[(DC.set == "E_rep") & (DC.level == "building") & (DC.period == "fold")]
DM = ["lgbm", "ridge", "naive_daily", "naive_weekly"]
out = []
for m in DM:
    for v in ["E", "C", "H", "PV"]:
        for h in ["h1", "da"]:
            for vs in ["V1", "V2"]:
                row = dict(model=m, variable=v, horizon=h, versus=vs)
                for f in "AB":
                    q = D[(D.model == m) & (D.variable == v) & (D.horizon == h) & (D.versus == vs) & (D.fold == f)]
                    if len(q):
                        q = q.iloc[0]
                        row.update({f"{f}_total": q.total, f"{f}_training": q.training, f"{f}_input": q.input,
                                    f"{f}_share": q.input / q.total if abs(q.total) > 0.05 else np.nan})
                out.append(row)
S14 = pd.DataFrame(out)
lg = S14[S14.model == "lgbm"]
CHECKS["decomposition_lgbm_input_share_0.81"] = round(lg.A_share.median(), 2) == 0.81 and round(lg.B_share.median(), 2) == 0.81
assert CHECKS["decomposition_lgbm_input_share_0.81"]
L = [r"\begin{longtable}{@{}llllrrrrrrrr@{}}", r"\toprule",
     r" & & & & \multicolumn{4}{c}{Fold A} & \multicolumn{4}{c}{Fold B} \\", r"\cmidrule(lr){5-8}\cmidrule(l){9-12}",
     r"Model & Var. & h & vs & total & train. & input & share & total & train. & input & share \\", r"\midrule", r"\endhead",
     r"\bottomrule", r"\endfoot"]
for r in S14.itertuples(index=False):
    d = r._asdict()
    L.append(f"{MODEL[r.model]} & {r.variable} & {'1 h' if r.horizon == 'h1' else 'day'} & {r.versus} & "
             + " & ".join(num(d.get(f"{f}_{k}", np.nan), 2) for f in "AB" for k in ("total", "training", "input", "share")) + r" \\")
L.append(r"\end{longtable}")
write_table("tab_decomposition", S14, L)
""")

# ---------------------------------------------------------------- Table: inflation index
md(r"""
## Supplementary table — Inflation index I by variable, level and training version (body §6.2; F48)
`results/nb5/test/review/a_inflation.csv`, fold period: median of I over the rows (model × horizon), rows with I > 0,
and rows whose 95 % bootstrap interval lies above or below 0.
""")
code(r"""
AI = read(REV / "a_inflation.csv"); AI = AI[AI.period == "fold"]
out = []
for lev in ["building", "aggregate"]:
    for v in ["E", "C", "H", "PV"]:
        for ver in ["V0", "V1", "V2"]:
            row = dict(level=lev, variable=v, version=ver)
            for f in "AB":
                q = AI[(AI.level == lev) & (AI.variable == v) & (AI.version == ver) & (AI.fold == f)]
                row.update({f"{f}_rows": len(q), f"{f}_I_median": q.I_median.median() if len(q) else np.nan,
                            f"{f}_I_pos": int((q.I_median > 0).sum()), f"{f}_ci_above": int((q.I_ci_lo > 0).sum()), f"{f}_ci_below": int((q.I_ci_hi < 0).sum())})
            if row["A_rows"] or row["B_rows"]:
                out.append(row)
S15 = pd.DataFrame(out)
AI.to_csv(TAB / "tab_inflation_rows.csv", index=False); OUTPUTS.append(TAB / "tab_inflation_rows.csv")   # every row (F48)
bld = AI[AI.level == "building"].groupby("fold").I_median.median().round(4).to_dict()
CHECKS["inflation_building_I_0.0008_0.0027"] = bld == {"A": 0.0008, "B": 0.0027}
assert CHECKS["inflation_building_I_0.0008_0.0027"], bld
L = [r"\begin{tabular}{@{}lllrrrrrrrr@{}}", r"\toprule",
     r" & & & \multicolumn{4}{c}{Fold A} & \multicolumn{4}{c}{Fold B} \\", r"\cmidrule(lr){4-7}\cmidrule(l){8-11}",
     r"Level & Var. & Trained on & median $I$ (\%) & $I>0$ & CI $>0$ & CI $<0$ & median $I$ (\%) & $I>0$ & CI $>0$ & CI $<0$ \\", r"\midrule"]
for r in S15.itertuples(index=False):
    L.append(f"{r.level} & {r.variable} & {r.version} & {num(r.A_I_median, 2, pct=True, sign=True)} & {r.A_I_pos} / {r.A_rows} & {r.A_ci_above} & {r.A_ci_below} & "
             f"{num(r.B_I_median, 2, pct=True, sign=True)} & {r.B_I_pos} / {r.B_rows} & {r.B_ci_above} & {r.B_ci_below} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_inflation", S15, L)
""")

# ---------------------------------------------------------------- Table: R by fill type (D76 item 3b, F59; D79)
md(r"""
## Supplementary table — Matched ratio R split into gap fills and replaced readings (body §6.3; D76 item 3b, F59)
`results/nb5/test/d76/R_by_code.csv` (`tools/d76_analyses.py`): buildings, whole fold, both horizons; median over
model × variable × horizon rows, with the rows whose pooled 95 % interval lies above / below 1.
""")
code(r"""
RC = read(T5 / "d76" / "R_by_code.csv")
METH = {"all_filled": "all fills", "interp_1h": r"interpolated, $\pm$1 h", "interp_24_168_720": r"interpolated, $\pm$24--720 h", "random_draw": "random draw"}
g = RC.set_index(["fold", "version", "method", "code"])
CHECKS["R_by_code_V0_all_1.74_1.36_2.04_2.30_random_5.24_8.70"] = [round(g.loc[k, "R_median"], 2) for k in
    [("A", "V0", "all_filled", "gap"), ("A", "V0", "all_filled", "replaced"), ("B", "V0", "all_filled", "gap"), ("B", "V0", "all_filled", "replaced"),
     ("A", "V0", "random_draw", "gap"), ("B", "V0", "random_draw", "gap")]] == [1.74, 1.36, 2.04, 2.30, 5.24, 8.70]
assert CHECKS["R_by_code_V0_all_1.74_1.36_2.04_2.30_random_5.24_8.70"]
L = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
     r" & & \multicolumn{2}{c}{Fold A} & \multicolumn{2}{c}{Fold B} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
     r"Training version & Fill method & gap fills & replaced & gap fills & replaced \\", r"\midrule"]
# rows per cell: 38 everywhere except random-draw gap fills (22 in fold A, 30 in fold B); the text gives them, the cells do not (D79, width)
nrows = {(f, m, c): int(g.loc[(f, v, m, c), "rows"]) for f in "AB" for v in ("V0", "V2") for m in METH for c in ("gap", "replaced")}
CHECKS["R_by_code_rows_38_random_gap_22_30"] = all(n == ({("A", "random_draw", "gap"): 22, ("B", "random_draw", "gap"): 30}.get(k, 38))
    for k, n in nrows.items()) and all(int(g.loc[(k[0], "V2", k[1], k[2]), "rows"]) == n for k, n in nrows.items())
assert CHECKS["R_by_code_rows_38_random_gap_22_30"]
out = []
for ver, vname in (("V0", "published (V0)"), ("V2", "HEEW-R (V2)")):
    for m, mname in METH.items():
        cells = []
        for f in "AB":
            for c in ("gap", "replaced"):
                r = g.loc[(f, ver, m, c)]
                out.append(dict(version=ver, method=m, fold=f, code=c, R_median=r.R_median, rows=int(r.rows), ci_above_1=int(r.ci_above_1), ci_below_1=int(r.ci_below_1)))
                cells.append(f"{r.R_median:.2f} ({int(r.ci_above_1)}/{int(r.ci_below_1)})")
        L.append(f"{vname if m == 'all_filled' else ''} & {mname} & " + " & ".join(cells) + r" \\")
    L.append(r"\addlinespace")
n1 = [f"{int(g.loc[(f, 'V0', 'all_filled', c), 'filled_cells_h1']):,}" for f in "AB" for c in ("gap", "replaced")]
L += [r"\midrule", r"\multicolumn{2}{@{}l}{filled cells, one hour ahead} & " + " & ".join(n1) + r" \\", r"\bottomrule", r"\end{tabular}"]
write_table("tab_R_by_fill_type", pd.DataFrame(out), L)
""")

# ---------------------------------------------------------------- Table: replaced readings by variable (D75 review)
md(r"""
## Supplementary table — Replaced readings by variable (body §6.4; D75 review M5; F57)
`results/nb5/test/review_d75/pe_by_variable.csv` and `input_share.csv` (`tools/d75_review_evidence.py`, stored tables only).
""")
code(r"""
R75 = T5 / "review_d75"
PV_ = read(R75 / "pe_by_variable.csv").set_index(["fold", "variable"]); IS = read(R75 / "input_share.csv").set_index(["model", "fold", "variable"])
out = []
for f in "AB":
    for v in ["E", "PV", "C", "H"]:
        r = PV_.loc[(f, v)]; g = {m: IS.loc[(m, f, v)] for m in ("lgbm", "ridge")}
        out.append(dict(fold=f, variable=v, buildings=int(r.buildings), PE_V0=r.V0, PE_V1=r.V1, PE_V2=r.V2, ratio_V0_V1=r.ratio_V0_V1,
                        **{f"{m}_share_{s}": g[m][s] for m in g for s in ("median", "min", "max")}))
S18 = pd.DataFrame(out)
CHECKS["replaced_ratio_range_1.4_8.2"] = (round(S18.ratio_V0_V1.min(), 1), round(S18.ratio_V0_V1.max(), 1)) == (1.4, 8.2)
kB = S18.set_index(["fold", "variable"]).loc[("B", "C")]
CHECKS["replaced_cooling_B_lgbm_share_0.42_0.56"] = (round(kB.lgbm_share_min, 2), round(kB.lgbm_share_max, 2)) == (0.42, 0.56)
assert CHECKS["replaced_ratio_range_1.4_8.2"] and CHECKS["replaced_cooling_B_lgbm_share_0.42_0.56"], S18
L = [r"\begin{tabular}{@{}llrrrrrll@{}}", r"\toprule", r" & & & \multicolumn{3}{c}{Median PE} & & \multicolumn{2}{c}{Input share} \\",
     r"\cmidrule(lr){4-6}\cmidrule(l){8-9}", r"Fold & Var. & Buildings & V0 & V1 & V2 & V0/V1 & LightGBM & Ridge \\", r"\midrule"]
for r in S18.itertuples(index=False):
    sh = [f"{getattr(r, m + '_share_median'):.2f} ({getattr(r, m + '_share_min'):.2f}--{getattr(r, m + '_share_max'):.2f})" for m in ("lgbm", "ridge")]
    L.append(f"{r.fold} & {r.variable} & {r.buildings} & {num(r.PE_V0)} & {num(r.PE_V1)} & {num(r.PE_V2)} & {r.ratio_V0_V1:.1f} & {sh[0]} & {sh[1]} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_replaced_by_variable", S18, L)
""")

# ---------------------------------------------------------------- Tables: plausibility classes of the replaced readings (D77, F60; D79)
md(r"""
## Supplementary tables — Plausibility classes of the replaced readings (body §6.4; D77 rule, F60; D79)
`results/nb5/test/plausibility/` (`tools/d77_plausibility.py`: `shares.csv`; `tools/d77_class_scores.py`: `scores/`) and
the per-series DM counts with the D79 main test at h = 1 (`results/nb5/test/d79/h2b_dm_by_class.csv`).
""")
code(r"""
PLA = T5 / "plausibility"
SH = read(PLA / "shares.csv")
SCOPE = {"whole record": "2014--2022", "fold A scored": "fold A, scored", "fold B scored": "fold B, scored"}
def npct(n, x):
    return "0" if n == 0 else f"{n:,} ({x:.2f})" if x < 0.1 else f"{n:,} ({x:.1f})"
und = SH[SH.scope != "whole record"].set_index(["scope", "variable"]).undetermined_pct
CHECKS["plaus_undetermined_CHPV_86.7_99.8_E_impl_24.7_51.9"] = (
    round(und.drop(["E"], level=1).min(), 1), round(und.drop(["E"], level=1).max(), 1),
    round(SH.set_index(["scope", "variable"]).loc[("fold A scored", "E"), "implausible_pct"], 1),
    round(SH.set_index(["scope", "variable"]).loc[("fold B scored", "E"), "implausible_pct"], 1)) == (86.7, 99.8, 24.7, 51.9)
assert CHECKS["plaus_undetermined_CHPV_86.7_99.8_E_impl_24.7_51.9"]
L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
     r"Scope & Var. & Replaced readings & Plausible & Implausible & Undetermined \\", r"\midrule"]
for sc, scn in SCOPE.items():
    for v in ["E", "C", "H", "PV"]:
        r = SH[(SH.scope == sc) & (SH.variable == v)].iloc[0]
        L.append(f"{scn if v == 'E' else ''} & {v} & {int(r.readings):,} & {npct(int(r.plausible), r.plausible_pct)} & "
                 f"{npct(int(r.implausible), r.implausible_pct)} & {npct(int(r.undetermined), r.undetermined_pct)} \\\\")
    L.append(r"\addlinespace") if sc != "fold B scored" else None
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_plausibility_shares", SH, L)

PO = read(PLA / "scores" / "pe_pooled.csv").set_index(["cls", "fold"])
H2C = read(PLA / "scores" / "h2b_by_class.csv").set_index(["cls", "fold"])
ISC = read(PLA / "scores" / "input_share_by_class.csv").set_index(["cls", "fold", "model"])
HBN = read(T5 / "d79" / "h2b_dm_by_class.csv").set_index(["cls", "fold"])
CHECKS["plaus_undetermined_ratio_2.62_2.39"] = (round(PO.loc[("undetermined", "A"), "ratio_V0_V1"], 2), round(PO.loc[("undetermined", "B"), "ratio_V0_V1"], 2)) == (2.62, 2.39)
assert CHECKS["plaus_undetermined_ratio_2.62_2.39"]
CN = {"all": "all replaced", "plausible": "plausible", "implausible": "implausible", "undetermined": "undetermined"}
L = [r"\begin{tabular}{@{}llrrrrrrrrrr@{}}", r"\toprule",
     r" & & & & \multicolumn{3}{c}{Median PE} & & & & \multicolumn{2}{c}{Input share} \\", r"\cmidrule(lr){5-7}\cmidrule(l){11-12}",
     r"Class & Fold & Bldgs & Readings & V0 & V1 & V2 & V0/V1 & V0 lower & Tests & LightGBM & Ridge \\", r"\midrule"]
out = []
for c in CN:
    for f in "AB":
        r, h, hn = PO.loc[(c, f)], H2C.loc[(c, f)], HBN.loc[(c, f)]
        if int(h.rows) > 0:
            test = f"W {int(h.expected)}/{int(h.rows)}"
        else:
            test = f"DM {int(hn.reference_better_main)}/{int(hn.tested_main)}"
        sh = [ISC.loc[(c, f, m)] for m in ("lgbm", "ridge")]
        shs = [f"{x.input_share_median:.2f}" + ("" if int(x.share_rows) == int(x.rows) else f"$^{{{int(x.share_rows)}}}$") for x in sh]
        out.append(dict(cls=c, fold=f, buildings=int(r.buildings), readings=int(r.readings), PE_V0=r.V0, PE_V1=r.V1, PE_V2=r.V2,
                        ratio_V0_V1=r.ratio_V0_V1, rows=int(r.rows), rows_V0_more_negative=int(r.rows_V0_more_negative),
                        wilcoxon_rows=int(h.rows), wilcoxon_expected=int(h.expected), wilcoxon_opposite=int(h.opposite),
                        dm_tested_main=int(hn.tested_main), dm_reference_better_main=int(hn.reference_better_main),
                        dm_published_better_main=int(hn.published_better_main),
                        dm_tested_original=int(hn.tested_original), dm_reference_better_original=int(hn.reference_better_original),
                        dm_published_better_original=int(hn.published_better_original),
                        lgbm_input_share=sh[0].input_share_median, ridge_input_share=sh[1].input_share_median,
                        lgbm_share_rows=int(sh[0].share_rows), ridge_share_rows=int(sh[1].share_rows)))
        L.append(f"{CN[c] if f == 'A' else ''} & {f} & {int(r.buildings)} & {int(r.readings):,} & {num(r.V0, 1)} & {num(r.V1, 1)} & {num(r.V2, 1)} & "
                 f"{r.ratio_V0_V1:.2f} & {int(r.rows_V0_more_negative)}/{int(r.rows)} & {test} & {shs[0]} & {shs[1]} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_plausibility_scores", pd.DataFrame(out), L)
""")

# ---------------------------------------------------------------- Table: whole-column deletions
md(r"""
## Supplementary table — Whole-column deletions (E^del-col): coverage and accuracy (body §6.4; F53)
`results/nb5/test/review/g_del_col.csv`: coverage summed over the test years of each fold; accuracy on the raw > 0
cells (secondary set, D48), median over models and horizons of the median MASE over series, per training version.
""")
code(r"""
G = read(REV / "g_del_col.csv")
cov = G[(G.part == "coverage") & (G.version == "V0")].groupby(["fold", "variable"])[["cells", "cells_zero", "cells_positive"]].sum()
bld = G[(G.part == "coverage") & (G.version == "V0")].groupby(["fold", "variable"]).buildings.max()
acc = G[(G.part != "coverage") & (G.status == "scored") & G.version.isin(["V1", "V2"])]
out = []
for f in "AB":
    for v in ["E", "PV", "C", "H"]:
        a = acc[(acc.fold == f) & (acc.variable == v)]
        out.append(dict(fold=f, variable=v, buildings=int(bld.get((f, v), 0)), cells=int(cov.loc[(f, v), "cells"]),
                        cells_zero=int(cov.loc[(f, v), "cells_zero"]), cells_positive=int(cov.loc[(f, v), "cells_positive"]),
                        V1_mase_median=a[a.version == "V1"]["median"].median() if len(a) else np.nan,
                        V2_mase_median=a[a.version == "V2"]["median"].median() if len(a) else np.nan, series=int(a.series.max()) if len(a) else 0))
S16 = pd.DataFrame(out)
k = S16.set_index(["fold", "variable"])
CHECKS["delcol_cells_C_192720_289157_H_350375_525736"] = (k.loc[("A", "C"), "cells"], k.loc[("B", "C"), "cells"], k.loc[("A", "H"), "cells"], k.loc[("B", "H"), "cells"]) == (192720, 289157, 350375, 525736)
CHECKS["delcol_heat_mase_V1_3.09_1.35"] = round(k.loc[("A", "H"), "V1_mase_median"], 2) == 3.09 and round(k.loc[("B", "H"), "V1_mase_median"], 2) == 1.35
assert CHECKS["delcol_cells_C_192720_289157_H_350375_525736"] and CHECKS["delcol_heat_mase_V1_3.09_1.35"], S16
L = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
     r"Fold & Var. & Buildings & Test cells & of which zero & positive & MASE V1 (raw $>0$) & MASE V2 & series \\", r"\midrule"]
for r in S16.itertuples(index=False):
    L.append(f"{r.fold} & {r.variable} & {r.buildings} & {r.cells:,} & {r.cells_zero:,} & {r.cells_positive:,} & {num(r.V1_mase_median, 2)} & {num(r.V2_mase_median, 2)} & {r.series} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write_table("tab_del_col", S16, L)
""")

# ---------------------------------------------------------------- Figure: practical peaks
md(r"""
## Supplementary figure — Practical peak measures by training version, buildings (body §6.4; F54)
`results/nb5/test/review/h_practical.csv`: per building and year-period, the error of the annual peak and the bias and
MAE on the 10 highest truth hours (% of the truth peak); small marks = model × horizon (median over buildings), bar =
their median.
""")
code(r"""
HP = read(REV / "h_practical.csv")
HP = HP[(HP.level == "building") & HP.version.isin(["V0", "V1", "V2"])]
G6 = HP.groupby(["fold", "variable", "version", "model", "horizon"])[["peak_err_pct", "top10_mae_pct", "top10_bias_pct"]].median().reset_index()
fig, axs = plt.subplots(1, 3, figsize=(W2, 60 * MM), layout="constrained")
vs = sorted(G6.variable.unique(), key=lambda v: ["E", "C", "H", "PV"].index(v))
for pi, (col, lab) in enumerate([("top10_bias_pct", "bias on the 10 highest hours of each test year\n(% of the year's peak)"),
                                  ("top10_mae_pct", "MAE on the 10 highest hours of each test year\n(% of the year's peak)"),
                                  ("peak_err_pct", "error of the annual peak (%)")]):   # D78
    ax = axs[pi]
    for vi, v in enumerate(vs):
        for fi, f in enumerate("AB"):
            for ki, ver in enumerate(["V0", "V1", "V2"]):
                r = G6[(G6.variable == v) & (G6.fold == f) & (G6.version == ver)]
                x = vi + (fi - 0.5) * 0.44 + (ki - 1) * 0.12
                ax.plot(x + jit(len(r), 0.02, vi * 9 + fi * 3 + ki), r[col], FOLD_MARK[f], ms=1.8, mfc=COL[ver], mec="none", alpha=0.8)
                if len(r):
                    ax.plot([x - 0.05, x + 0.05], [r[col].median()] * 2, color=INK, lw=1.0)
    ax.axhline(0, color=MID, lw=0.6)
    ax.set_xticks([v + d for v in range(len(vs)) for d in (-0.22, 0.22)]); ax.set_xticklabels(["A", "B"] * len(vs), fontsize=6)
    for vi, v in enumerate(vs):
        ax.text(vi, -0.12, VN[v], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
    ax.set_ylabel(lab, fontsize=6.5); ax.grid(axis="y"); ax.set_axisbelow(True)
    panel(ax, "abc"[pi])
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=COL[v], mec="none", label=f"trained on {v}") for v in ["V0", "V1", "V2"]]
           + [Line2D([], [], ls="", marker="o", ms=1.8, mfc=MID, mec="none", label="one model × horizon row (median over buildings)"),
              Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=INK, label="fold A"), Line2D([], [], ls="", marker="s", ms=3.5, mfc="white", mec=INK, label="fold B"),
              Line2D([], [], color=INK, lw=1.0, label="median of the rows")], loc="outside upper center", ncol=4, handletextpad=0.3, columnspacing=1.2)   # D78: was inside (a)
save(fig, "fig_practical_peaks", G6)
plt.show()
""")

# ---------------------------------------------------------------- Figure: injected cells
md(r"""
## Supplementary figure — Forecasting on injected cells per cleaner: R, I, ΔMASE and τ_b (body §6.3; F52)
`results/nb5/test/review/e_d61_R_I.csv` and `e_d61_tau.csv` (fold value = median over test years of the seed medians;
rows = model × variable × fold × horizon). τ_b: the four CPU models (filled) and with N-HiTS where covered (open).
""")
code(r"""
E61 = read(REV / "e_d61_R_I.csv"); T61 = read(REV / "e_d61_tau.csv")
CL = ["C-HEEW", "C-lin", "C-snaive", "C0", "C-BDG2"]
CCOL = {**{c: COL[c] for c in ("C-HEEW", "C-lin", "C-snaive", "C-BDG2")}, "C0": MID}
fig, axs = plt.subplots(1, 4, figsize=(W2, 58 * MM), layout="constrained")
for pi, (col, lab, cls) in enumerate([("R_pooled", "matched ratio R on the cells each cleaner fills", CL[:3]),
                                      ("I_pooled", "inflation index I on the cells each cleaner fills", CL[:3]),
                                      ("delta_mase_median", "change in median MASE against the input\nwithout injection (log scale)", CL)]):   # D78
    ax = axs[pi]
    for ci, c in enumerate(cls):
        r = E61[E61.cleaner == c][col].dropna()
        ax.plot(ci + jit(len(r), 0.12, ci), r, "o", ms=2.0, mfc=CCOL[c], mec="none", alpha=0.75)
        if len(r):
            ax.plot([ci - 0.22, ci + 0.22], [r.median()] * 2, color=INK, lw=1.1)
    ax.axhline(1 if col == "R_pooled" else 0, color=MID, lw=0.6, ls=(0, (3, 2)) if col == "R_pooled" else "-")
    ax.set_xticks(range(len(cls))); ax.set_xticklabels(cls, rotation=45, fontsize=6); ax.set_ylabel(lab, fontsize=6.5)
    ax.grid(axis="y"); ax.set_axisbelow(True); panel(ax, "abc"[pi])
axs[2].set_yscale("log"); axs[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}"))
assert (E61.delta_mase_median.dropna() > 0).all()   # log axis: every ΔMASE is positive
ax = axs[3]
for ci, c in enumerate(CL[:3]):
    for mi, (mdl, mf) in enumerate([("all_cpu", CCOL[c]), ("all_with_nhits", "white")]):
        r = T61[(T61.cleaner == c) & (T61.model == mdl)].tau_median
        ax.plot(ci + (mi - 0.5) * 0.3 + jit(len(r), 0.05, ci * 2 + mi), r, "o", ms=2.4, mfc=mf, mec=CCOL[c], mew=0.6)
ax.set_xticks(range(3)); ax.set_xticklabels(CL[:3], rotation=45, fontsize=6)
ax.set_ylabel("Kendall $\\tau_b$: ranking scored against the\ncleaner's values vs against the truth", fontsize=6.5)   # D78
ax.set_ylim(-1.05, 1.05); ax.grid(axis="y"); ax.set_axisbelow(True); panel(ax, "d")
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, mfc=MID, mec=MID, label="4 CPU models"), Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=MID, label="with N-HiTS")], loc="center left")   # D78: away from the C-snaive marks
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=2.0, mfc=MID, mec="none", label="(a–c) one model × variable × fold × horizon row; (d) one variable × fold × horizon"),
                    Line2D([], [], color=INK, lw=1.1, label="median of the rows")], loc="outside upper center", ncol=2, handletextpad=0.3, columnspacing=1.5)   # D78
med = E61[E61.cleaner == "C-HEEW"].R_pooled.median(); tau = T61[(T61.cleaner == "C-HEEW") & (T61.model == "all_cpu")].tau_median.median()
CHECKS["injected_CHEEW_R_1.12_tau_0.67"] = round(med, 2) == 1.12 and round(tau, 2) == 0.67
assert CHECKS["injected_CHEEW_R_1.12_tau_0.67"], (med, tau)
save(fig, "fig_injected_cells", {"abc_R_I_dMASE": E61, "d_tau": T61})
plt.show()
""")

# ---------------------------------------------------------------- Table: reporting checklist
md(r"""
## Supplementary table — The reporting checklist (C5; accepted by the author, D75; `docs/reporting_checklist.md`)
""")
code(r"""
rows = []
for line in (DOCS / "reporting_checklist.md").read_text(encoding="utf-8").splitlines():
    m = re.match(r"^\|\s*(\d+)\s*\|(.*)\|\s*$", line)
    if m:
        parts = [p.strip().replace("\\|", "|") for p in re.split(r"(?<!\\)\|", m.group(2))]   # \| = a literal bar in the markdown
        rows.append(dict(item=int(m.group(1)), who=parts[0], text=parts[1], why=parts[2]))
INPUTS.add("docs/reporting_checklist.md")
S17 = pd.DataFrame(rows)
CHECKS["checklist_items_numbered"] = S17.item.tolist() == list(range(1, len(S17) + 1)) and len(S17) >= 5
assert CHECKS["checklist_items_numbered"]
L = [r"\begin{longtable}{@{}r>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{6.0cm}>{\raggedright\arraybackslash}p{6.4cm}@{}}",
     r"\toprule", r"\# & For & Item & Why (result of this study) \\", r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
for r in S17.itertuples():
    why = re.sub(r"\s*\((F[\d–, F-]+)\)", "", r.why)   # finding numbers are internal: the table cites the paper's sections
    L.append(f"{r.item} & {tex(r.who)} & {tex(r.text)} & {tex(why)} \\\\")
L.append(r"\end{longtable}")
write_table("tab_checklist", S17, L)
""")

# ---------------------------------------------------------------- manifest
md(r"""
## Manifest
""")
code(r"""
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
MAN = {"decision": "D73 list, built under D74", "runtime_s": round(time.time() - T0, 1), "font": "Arial (TrueType, pdf.fonttype 42)",
       "cvd_worst_pair": CVD, "checks": {k: bool(v) for k, v in CHECKS.items()}, "inputs": sorted(INPUTS),
       "outputs": {str(Path(p).relative_to(REPO)).replace("\\", "/"): sha(p) for p in OUTPUTS if not str(p).endswith(".pdf")},
       "pdf": sorted(str(Path(p).relative_to(REPO)).replace("\\", "/") for p in OUTPUTS if str(p).endswith(".pdf"))}
(SUPP / "nb7_supplement_manifest.json").write_text(json.dumps(MAN, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(MAN["checks"], indent=1)); assert all(MAN["checks"].values())
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = REPO / "notebooks" / "NB7_supplement.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(REPO), len(cells), "cells")
