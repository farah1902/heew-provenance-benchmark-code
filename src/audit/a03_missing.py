"""Section 3 - missing values, placeholder coding, flatlines, zero runs, availability; claims 5-9."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import (AUDIT, BN, CACHE, ENTITIES, EVARS, GRID, IDX, MD, METERED, NT, OUT, equal_runs,
                    load, runs_of, save_json, ts)

t0 = time.time()
md = MD("sec3")
J = {}
md.h(2, "3. Missing values and placeholder coding")
ORDER = {e: i for i, e in enumerate(ENTITIES)}


def grp(f):
    return "Total" if f.startswith("Total") else f[:2]


# ---------------- 3.1 counts per file x variable --------------------------------
cnt = {}
for k in ("cleaned", "raw"):
    c = pd.read_csv(CACHE / f"columns_{k}.csv")
    c = c[c.file.str.endswith("_energy.csv") & c.column.isin(EVARS.values())].copy()
    c["entity"] = c.file.str.replace("_energy.csv", "", regex=False)
    c["group"] = c.entity.map(grp)
    cnt[k] = c
keys = ["n_nan", "n_empty", "n_nonnumeric", "n_minus1", "n_minus0p01", "n_zero", "n_neg_other", "n_pos"]
md.h(3, "3.1 Value coding counts (all files x variables)")
md.p("Counts of cells, summed over files in each group. `n_nan` = cells that are not numbers after parsing "
     "(empty or non-numeric); `n_empty` = empty strings; `n_minus1` = exactly -1; `n_minus0p01` = exactly -0.01; "
     "`n_neg_other` = negative and not -1 (includes -0.01); `n_pos` = > 0. Per-file counts are in "
     "`results/audit/per_building_summary.csv`. Each file has 78,888 cells per variable.")
for k in ("cleaned", "raw"):
    g = cnt[k].groupby(["column", "group"])[keys].sum().reset_index()
    g["column"] = pd.Categorical(g.column, list(EVARS.values()))
    g = g.sort_values(["column", "group"])
    md.p(f"**{k}**")
    md.table(g)
    J[f"counts_{k}"] = cnt[k].groupby("column")[keys].sum().to_dict("index")
wide = []
for k in ("cleaned", "raw"):
    p = cnt[k].pivot(index="entity", columns="column", values=keys)
    p.columns = [f"{k}|{c}|{s}" for s, c in p.columns]
    wide.append(p)
pd.concat(wide, axis=1).to_csv(OUT / "sec3_counts_per_file.csv")

# ---------------- load cleaned arrays -------------------------------------------
A = {v: np.asarray(load("cleaned", v), dtype=float) for v in EVARS}

# ---------------- 3.2 placeholder coding ----------------------------------------
md.h(3, "3.2 How 'not installed' is encoded")
rows = []
for v in ["E", "PV", "C", "H", "TE", "GHG"]:
    X = A[v]
    allm1 = (X == -1).all(1)
    rows.append(dict(variable=EVARS[v], files_entirely_minus1=int(allm1.sum()),
                     files_entirely_zero=int((X == 0).all(1).sum()),
                     files_with_leading_minus1=int(((X[:, 0] == -1) & ~allm1).sum()),
                     files_with_leading_zero_run_ge_720h=int(sum(
                         1 for i in range(len(X)) if X[i, 0] == 0 and (np.argmax(X[i] != 0) >= 720 or (X[i] == 0).all())))))
pt = pd.DataFrame(rows)
md.table(pt)
# interior -1 (after first and before last non-placeholder value) and trailing -1
irows, iex = [], []
for v in METERED:
    X = A[v]
    n_int = n_trail = f_int = 0
    for i, e in enumerate(ENTITIES):
        nz = np.flatnonzero(X[i] != -1)
        if len(nz) == 0:
            continue
        a, b = nz[0], nz[-1]
        m = np.flatnonzero(X[i, a:b + 1] == -1) + a
        if len(m):
            n_int += len(m)
            f_int += 1
            for j in m[:2]:
                iex.append(dict(file=e, variable=EVARS[v], timestamp=ts(j),
                                prev=X[i, j - 1], value=X[i, j], next=X[i, j + 1] if j + 1 < NT else np.nan))
        n_trail += NT - 1 - b
    irows.append(dict(variable=EVARS[v], interior_minus1_cells=n_int, files_with_interior_minus1=f_int,
                      trailing_minus1_cells=n_trail))
it = pd.DataFrame(irows)
J["interior_minus1"] = it.to_dict("records")
# TE / GHG during all-placeholder rows
allph = (A["E"] == -1) & (A["C"] == -1) & (A["H"] == -1)
te0 = int(((A["TE"] == 0) & allph).sum())
J["placeholder_rows"] = dict(rows_E_C_H_all_minus1=int(allph.sum()), of_which_TE_eq_0=te0,
                             of_which_GHG_eq_0=int(((A["GHG"] == 0) & allph).sum()),
                             TE_eq_minus1_cells=int((A["TE"] == -1).sum()), GHG_eq_minus1_cells=int((A["GHG"] == -1).sum()))
md.p(f"Rows where Electricity, Cooling and Heat are all -1: {allph.sum():,}; in {te0:,} of them Total Energy = 0 "
     f"and in {J['placeholder_rows']['of_which_GHG_eq_0']:,} Emission = 0. No cleaned cell of Total Energy or "
     f"Emission equals -1 (counts: {J['placeholder_rows']['TE_eq_minus1_cells']}, {J['placeholder_rows']['GHG_eq_minus1_cells']}).")
md.p("-1 cells located after a file's first and before its last non-placeholder value (interior), and after "
     "its last non-placeholder value (trailing):")
md.table(it)
if iex:
    md.p("Examples of interior -1 cells (up to 2 per file shown here, first 8 files):")
    md.table(pd.DataFrame(iex).head(8))

# BN018 example around the start
i18 = IDX["BN018"]
raw = {v: np.asarray(load("raw", v)[i18], dtype=float) for v in EVARS}   # one row only
ex = []
first18 = int(np.argmax(A["E"][i18] != -1))
for j in [0, 1, first18 - 2, first18 - 1, first18, first18 + 1]:
    r = dict(file="BN018", timestamp=ts(j))
    for v in ["E", "C", "H", "PV", "TE", "GHG"]:
        r[f"{EVARS[v]} cleaned"] = A[v][i18, j]
        r[f"{EVARS[v]} raw"] = raw[v][j]
    ex.append(r)
ext = pd.DataFrame(ex)
md.p(f"Example: BN018 (paper: starts 2018). First cleaned Electricity value that is not -1: {ts(first18)}.")
md.table(ext)
J["bn018_first_E"] = ts(first18)
del raw

# ---------------- 3.3 flatlines -------------------------------------------------
md.h(3, "3.3 Flatlines (same value for >= 24 consecutive hours, placeholder -1 excluded)")
frows, fex = [], []
for v in ["E", "PV", "C", "H", "TE", "GHG"]:
    X = A[v]
    tot_active = 0
    agg = dict(zero=[0, 0, 0, None], nonzero=[0, 0, 0, None])     # runs, hours, files, longest(len,ent,start,val)
    files_hit = dict(zero=set(), nonzero=set())
    for i, e in enumerate(ENTITIES):
        x = X[i]
        valid = (x != -1) & ~np.isnan(x)
        tot_active += int(valid.sum())
        st, ln, val = equal_runs(x, valid)
        keep = ln >= 24
        for s, L, vv in zip(st[keep], ln[keep], val[keep]):
            kind = "zero" if vv == 0 else "nonzero"
            agg[kind][0] += 1
            agg[kind][1] += int(L)
            files_hit[kind].add(e)
            if agg[kind][3] is None or L > agg[kind][3][0]:
                agg[kind][3] = (int(L), e, ts(s), float(vv))
            if kind == "nonzero" and L >= 24:
                fex.append(dict(variable=EVARS[v], file=e, start=ts(s), end=ts(s + L - 1), hours=int(L), value=float(vv)))
    for kind in ("zero", "nonzero"):
        lg = agg[kind][3]
        frows.append(dict(variable=EVARS[v], value_kind=kind, n_runs=agg[kind][0], n_files=len(files_hit[kind]),
                          hours_in_runs=agg[kind][1], share_of_active_hours=agg[kind][1] / tot_active,
                          longest_hours=lg[0] if lg else 0, longest_file=lg[1] if lg else "",
                          longest_start=lg[2] if lg else "", longest_value=lg[3] if lg else np.nan))
ft = pd.DataFrame(frows)
J["flatlines"] = ft.to_dict("records")
md.p("Active hours = cells not equal to -1. Runs are counted per file; aggregate files are included.")
md.table(ft)
fexd = pd.DataFrame(fex).sort_values("hours", ascending=False)
fexd.to_csv(OUT / "sec3_flatlines_nonzero.csv", index=False)
md.p("Five longest non-zero flatlines (full list: `results/audit/out/sec3_flatlines_nonzero.csv`):")
md.table(fexd.head(5))

# ---------------- 3.4 zero runs inside active periods ---------------------------
md.h(3, "3.4 Zero runs inside active periods (>= 24 h of exact 0 between the first and last positive value)")
zrows, zex = [], []
for v in ["E", "PV", "C", "H"]:
    X = A[v]
    nr = hrs = 0
    files = set()
    for i, e in enumerate(ENTITIES):
        x = X[i]
        pos = np.flatnonzero(x > 0)
        if len(pos) == 0:
            continue
        a, b = pos[0], pos[-1]
        st, ln = runs_of(x[a:b + 1] == 0)
        keep = ln >= 24
        for s, L in zip(st[keep] + a, ln[keep]):
            nr += 1
            hrs += int(L)
            files.add(e)
            zex.append(dict(variable=EVARS[v], file=e, start=ts(s), end=ts(s + L - 1), hours=int(L),
                            value_before=x[s - 1], value_after=x[s + L]))
    zrows.append(dict(variable=EVARS[v], n_runs=nr, n_files=len(files), hours=hrs))
zt = pd.DataFrame(zrows)
J["zero_runs"] = zt.to_dict("records")
md.table(zt)
zexd = pd.DataFrame(zex).sort_values("hours", ascending=False)
zexd.to_csv(OUT / "sec3_zero_runs.csv", index=False)
md.p("Longest zero runs in Electricity (full list for all variables: `results/audit/out/sec3_zero_runs.csv`):")
md.table(zexd[zexd.variable == "Electricity"].head(5))

# ---------------- 3.5 availability per building ---------------------------------
t1 = pd.read_csv(AUDIT / "paper" / "table1_transcribed.csv").set_index("entity")
t4 = pd.read_csv(AUDIT / "paper" / "table4_ranges.csv").set_index("entity")
arows = []
for i, e in enumerate(ENTITIES):
    r = dict(entity=e)
    for v in METERED:
        x = A[v][i]
        nz = np.flatnonzero(x != -1)
        pos = np.flatnonzero(x > 0)
        if len(nz):
            a, b = nz[0], nz[-1]
            r[f"{v}_first"] = str(GRID[a])[:16]
            r[f"{v}_last"] = str(GRID[b])[:16]
            r[f"{v}_pct_nonplaceholder_in_span"] = 100 * (x[a:b + 1] != -1).mean()
            r[f"{v}_pct_nonplaceholder_all"] = 100 * (x != -1).mean()
            r[f"{v}_pct_positive_in_span"] = 100 * (x[a:b + 1] > 0).mean()
        else:
            r[f"{v}_first"] = r[f"{v}_last"] = ""
            r[f"{v}_pct_nonplaceholder_in_span"] = r[f"{v}_pct_nonplaceholder_all"] = r[f"{v}_pct_positive_in_span"] = 0.0
        r[f"{v}_first_positive"] = str(GRID[pos[0]])[:16] if len(pos) else ""
        r[f"{v}_has_nonplaceholder"] = int(len(nz) > 0)
        r[f"{v}_has_positive"] = int(len(pos) > 0)
    r["paper_EC"] = t1.loc[e, "EC"]
    r["paper_PV"] = int(t1.loc[e, "paper_PV"])
    r["paper_start_year"] = int(t4.loc[e, "start_year"])
    arows.append(r)
av = pd.DataFrame(arows)


def code(r, col="has_positive"):
    e, c, h = r[f"E_{col}"], r[f"C_{col}"], r[f"H_{col}"]
    if e and c and h:
        return "ALL"
    s = "&".join(n for n, f in (("E", e), ("C", c), ("H", h)) if f)
    return s or "-"


av["data_EC_positive"] = av.apply(code, axis=1)
av["data_EC_nonplaceholder"] = av.apply(lambda r: code(r, "has_nonplaceholder"), axis=1)
av["EC_matches_paper"] = av.data_EC_positive == av.paper_EC
av["PV_matches_paper"] = av.PV_has_positive == av.paper_PV
av["data_start_year_E"] = av.E_first.str[:4].replace("", np.nan).astype(float)
av["data_start_year_any"] = av[[f"{v}_first" for v in METERED]].apply(lambda r: min([x for x in r if x] or ["nan"])[:4], axis=1).astype(float)
av.to_csv(OUT / "sec3_availability.csv", index=False)

bn = av[av.entity.str.startswith("BN")]
shares = {}
for v, name in [("E", "Electricity"), ("PV", "PV"), ("C", "Cooling"), ("H", "Heat")]:
    shares[name] = dict(paper={"Electricity": 99.3, "PV": 29.9, "Cooling": 66.0, "Heat": 37.4}[name],
                        n_nonplaceholder=int(bn[f"{v}_has_nonplaceholder"].sum()),
                        pct_nonplaceholder=100 * bn[f"{v}_has_nonplaceholder"].mean(),
                        n_positive=int(bn[f"{v}_has_positive"].sum()),
                        pct_positive=100 * bn[f"{v}_has_positive"].mean(),
                        n_table1=int(t1.loc[BN, {"E": "paper_E", "PV": "paper_PV", "C": "paper_C", "H": "paper_H"}[v]].sum()))
te_any = (A["TE"][[IDX[b] for b in BN]] > 0).any(1)
shares["Total Energy"] = dict(paper=99.3, n_positive=int(te_any.sum()), pct_positive=100 * te_any.mean(),
                              n_nonplaceholder=int(te_any.sum()), pct_nonplaceholder=100 * te_any.mean(),
                              n_table1=int(t1.loc[BN, "paper_E"].sum()))
J["claim7"] = shares
J["claim8"] = av.set_index("entity").loc["BN075", [c for c in av.columns if c.startswith(("E_", "PV_", "C_", "H_"))]].to_dict()
late = av[(av.data_start_year_any > 2014) | (av.paper_start_year > 2014)][
    ["entity", "paper_start_year", "data_start_year_E", "data_start_year_any", "E_first", "E_first_positive"]]
J["claim9"] = late.to_dict("records")
J["table1_mismatch"] = av[~av.EC_matches_paper | ~av.PV_matches_paper][
    ["entity", "paper_EC", "data_EC_positive", "data_EC_nonplaceholder", "paper_PV", "PV_has_positive", "PV_has_nonplaceholder"]].to_dict("records")
J["table1_match_counts"] = dict(EC=int(av.EC_matches_paper.sum()), PV=int(av.PV_matches_paper.sum()), n=len(av))

# claim 5: missing / abnormal after cleaning
ab = []
for v in ["E", "PV", "C", "H", "TE", "GHG"]:
    X = A[v]
    q75 = np.percentile(X, 75, axis=1)          # same column statistic as the authors' code (includes -1)
    over = (X > (5 * q75)[:, None]) & (q75[:, None] > 0)
    ab.append(dict(variable=EVARS[v], nan_cells=int(np.isnan(X).sum()),
                   negative_not_minus1=int(((X < 0) & (X != -1)).sum()),
                   files_with_negative=int(((X < 0) & (X != -1)).any(1).sum()),
                   above_5xQ75=int(over.sum()), files_above_5xQ75=int(over.any(1).sum())))
abt = pd.DataFrame(ab)
J["claim5"] = abt.to_dict("records")

md.h(3, "3.5 Claims 5, 7, 8, 9")
md.p("**Claim 5 (missing rate 0 %, abnormal rate 0 %).** Cleaned files: NaN cells, negative cells other than "
     "-1, and cells above 5 x the column's upper quartile (the authors' own outlier rule, applied to the cleaned "
     "column; columns with Q75 <= 0 skipped):")
md.table(abt)
st = pd.DataFrame([dict(variable=k, **v) for k, v in shares.items()])
md.p("**Claim 7 (availability shares over the 147 buildings).** `n_positive` = buildings whose cleaned column "
     "has at least one value > 0; `n_nonplaceholder` = at least one value other than -1; `n_table1` = count "
     "implied by the paper's Table 1 (`results/audit/paper/table1_transcribed.csv`: load codes checked against the PDF text layer; the PV ticks are not in the text layer and were read from the page image by eye, so they are a manual transcription). For Total Energy, `n_positive` counts buildings with any "
     "Total Energy > 0.")
md.table(st)
b75 = J["claim8"]
md.p(f"**Claim 8 (BN075 PV only).** BN075: Electricity has a value other than -1: {bool(b75['E_has_nonplaceholder'])}, "
     f"> 0: {bool(b75['E_has_positive'])}; Cooling {bool(b75['C_has_nonplaceholder'])}/{bool(b75['C_has_positive'])}; "
     f"Heat {bool(b75['H_has_nonplaceholder'])}/{bool(b75['H_has_positive'])}; PV {bool(b75['PV_has_nonplaceholder'])}/"
     f"{bool(b75['PV_has_positive'])} (first PV > 0 at {b75['PV_first_positive']}).")
md.p("**Claim 9 (late-starting buildings).** Every file whose paper start year (Table 4) or whose data start "
     "(first value that is not -1 in any metered column) is after 2014:")
md.table(late)
md.p(f"**Table 1 vs data.** Load code (E/C/H present = has a value > 0) matches the paper for "
     f"{J['table1_match_counts']['EC']} of {len(av)} files; PV tick matches for {J['table1_match_counts']['PV']} "
     f"of {len(av)}. Mismatches:")
md.table(pd.DataFrame(J["table1_mismatch"]))

# ---------------- full availability table --------------------------------------
md.h(3, "3.6 Per-building availability table (all 152 energy files)")
md.p("Each cell: first and last timestamp (YYYY-MM-DD) with a value other than -1, then the % of hours "
     "between them that are not -1, then the % of those hours that are > 0. `-` = column is entirely -1. "
     "`T1` = paper Table 1 code; `data` = code from the data (variable has a value > 0); `T4` = paper start "
     "year.")


def cell(r, v):
    if not r[f"{v}_first"]:
        return "-"
    return (f"{r[f'{v}_first'][:10]}..{r[f'{v}_last'][:10]} "
            f"({r[f'{v}_pct_nonplaceholder_in_span']:.1f}%/{r[f'{v}_pct_positive_in_span']:.1f}%)")


full = pd.DataFrame({
    "file": av.entity,
    "Electricity": av.apply(lambda r: cell(r, "E"), axis=1),
    "PV": av.apply(lambda r: cell(r, "PV"), axis=1),
    "Cooling": av.apply(lambda r: cell(r, "C"), axis=1),
    "Heat": av.apply(lambda r: cell(r, "H"), axis=1),
    "T1": av.paper_EC + np.where(av.paper_PV == 1, "+PV", ""),
    "data": av.data_EC_positive + np.where(av.PV_has_positive == 1, "+PV", ""),
    "T4": av.paper_start_year,
})
md.table(full)
md.save()
save_json("sec3", J)
(OUT / "runtime_a03.txt").write_text(f"{time.time() - t0:.1f}\n")
print(pt); print(it); print(ft.to_string()); print(zt); print(st); print(late.to_string()); print(abt)
print(pd.DataFrame(J["table1_mismatch"]).to_string())
