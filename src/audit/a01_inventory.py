"""Section 1 - inventory of files, headers, dtypes, GitHub repo; claims 1-3."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import re
import subprocess
import time

import numpy as np
import pandas as pd

from common import (BN, CACHE, CN, ENERGY_FILES, GH, MD, NT, WEATHER_FILE, save_json)

t0 = time.time()
md = MD("sec1")
J = {}

files = {k: pd.read_csv(CACHE / f"files_{k}.csv") for k in ("cleaned", "raw")}
cols = {k: pd.read_csv(CACHE / f"columns_{k}.csv") for k in ("cleaned", "raw")}
present = {k: pd.read_csv(CACHE / f"present_{k}.csv").file.tolist() for k in ("cleaned", "raw")}
zl = pd.read_csv(CACHE / "zip_listing.csv")


def group(f):
    if f == WEATHER_FILE:
        return "Total_weather"
    if f.startswith("Total"):
        return "Total_energy"
    return f[:2] + "_energy"


# ---------------- claim 1: file count ------------------------------------------
claimed = ["Total_energy.csv", WEATHER_FILE] + [f"{c}_energy.csv" for c in CN] + [f"{b}_energy.csv" for b in BN]
J["claim1"] = dict(
    n_claimed_names=len(claimed), paper_count=152,
    n_cleaned=len(present["cleaned"]), n_raw=len(present["raw"]),
    missing_in_cleaned=sorted(set(claimed) - set(present["cleaned"])),
    extra_in_cleaned=sorted(set(present["cleaned"]) - set(claimed)),
    missing_in_raw=sorted(set(claimed) - set(present["raw"])),
    extra_in_raw=sorted(set(present["raw"]) - set(claimed)),
    n_energy_files=len([f for f in present["cleaned"] if f.endswith("_energy.csv")]),
    zip_entries=len(zl), zip_dirs=int(zl.name.str.endswith("/").sum()),
)
# ---------------- claim 2: rows ------------------------------------------------
J["claim2"] = dict(expected_hours=NT,
                   rows_cleaned=sorted(files["cleaned"].n_rows.unique().tolist()),
                   rows_raw=sorted(files["raw"].n_rows.unique().tolist()))
# ---------------- claim 3: 11,987,328 ------------------------------------------
TARGET = 11_987_328
days_diff = (pd.Timestamp("2022-12-31") - pd.Timestamp("2014-01-01")).days
cl = cols["cleaned"]
ev = cl[cl.file.str.endswith("_energy.csv") & ~cl.column.isin(["Year", "Month", "Day", "Hour", "Weekday"])]
cands = {
    "152 files x 78,888 rows": 152 * NT,
    "153 files x 78,888 rows": 153 * NT,
    "147 buildings x 78,888 rows": 147 * NT,
    "152 files x 78,864 rows (=(2022-12-31 - 2014-01-01).days x 24)": 152 * days_diff * 24,
    "153 files x 78,864 rows": 153 * days_diff * 24,
    "152 energy files x 78,888 x 6 energy variables": 152 * NT * 6,
    "152 x 78,888 x 11 columns": 152 * NT * 11,
    "13 variables x 78,888 x 152": 13 * NT * 152,
    "non-placeholder (!= -1) energy values, 152 files x 6 vars": int(ev.shape[0] * NT - ev.n_minus1.sum()),
    "non-zero, non-placeholder energy values": int((ev.n_pos + ev.n_neg_other).sum()),
    "all data cells, 153 cleaned files (rows x cols)": int((files["cleaned"].n_rows * files["cleaned"].n_cols).sum()),
}
J["claim3"] = dict(target=TARGET, days_diff=days_diff,
                   candidates={k: int(v) for k, v in cands.items()},
                   exact_matches=[k for k, v in cands.items() if v == TARGET])

# ---------------- inventory tables ----------------------------------------------
md.h(2, "1. Inventory")
md.h(3, "1.1 Files as downloaded")
zdates = zl[~zl.name.str.endswith("/")].assign(folder=lambda d: d.name.str.split("/").str[0],
                                                 date=lambda d: d.date.str[:10])
zsum = zdates.groupby("folder").agg(n_files=("name", "size"), first_date=("date", "min"),
                                    last_date=("date", "max"), total_bytes=("size", "sum")).reset_index()
md.p("The figshare archive `HEEW-20250912.zip` contains two folders. File dates are the timestamps stored "
     "inside the zip:")
md.table(zsum)
rows = []
for k in ("cleaned", "raw"):
    f = files[k].assign(group=lambda d: d.file.map(group))
    for g, d in f.groupby("group"):
        rows.append(dict(set=k, group=g, n_files=len(d), size_min=int(d.size_bytes.min()),
                         size_median=int(d.size_bytes.median()), size_max=int(d.size_bytes.max()),
                         rows=";".join(map(str, sorted(d.n_rows.unique()))),
                         cols=";".join(map(str, sorted(d.n_cols.unique()))),
                         n_distinct_headers=d.header.nunique()))
inv = pd.DataFrame(rows)
md.p("Per group of files (sizes in bytes). Every file's own size, row count, column count and dtypes "
     "are listed in Appendix A and in `results/audit/per_building_summary.csv`.")
md.table(inv)

md.h(3, "1.2 Header strings (exact)")
hdr = []
for k in ("cleaned", "raw"):
    f = files[k].assign(group=lambda d: d.file.map(lambda x: "weather" if x == WEATHER_FILE else "energy"))
    for (g, h), d in f.groupby(["group", "header"]):
        hdr.append(dict(set=k, file_type=g, n_files=len(d), header="`" + h.replace("|", ",") + "`"))
md.table(pd.DataFrame(hdr))
ce = files["cleaned"].query("file != @WEATHER_FILE").header.iloc[0].split("|")
re_ = files["raw"].query("file != @WEATHER_FILE").header.iloc[0].split("|")
cw = files["cleaned"].query("file == @WEATHER_FILE").header.iloc[0].split("|")
rw = files["raw"].query("file == @WEATHER_FILE").header.iloc[0].split("|")
J["headers"] = dict(cleaned_energy=ce, raw_energy=re_, cleaned_weather=cw, raw_weather=rw,
                    energy_names_equal=set(ce) == set(re_), energy_order_equal=ce == re_,
                    n_distinct_cleaned_energy_headers=int(files["cleaned"].query("file != @WEATHER_FILE").header.nunique()),
                    n_distinct_raw_energy_headers=int(files["raw"].query("file != @WEATHER_FILE").header.nunique()),
                    weather_dropped=[c for c in rw if c not in cw])
md.p(f"- All 152 cleaned energy files share one header, and all 152 raw energy files share one header "
     f"(distinct headers: cleaned {J['headers']['n_distinct_cleaned_energy_headers']}, raw "
     f"{J['headers']['n_distinct_raw_energy_headers']}).")
md.p("- Cleaned and raw energy files have the same column names in a different order: raw ends "
     "`...,Total Energy,Emission`, cleaned ends `...,Emission,Total Energy`.")
md.p(f"- The weather file names its weekday column `DOW`; energy files call it `Weekday`. Cleaned weather "
     f"drops raw columns {', '.join('`' + c + '`' for c in J['headers']['weather_dropped'])}.")

md.h(3, "1.3 dtypes (pandas 2.2.0 default inference)")
dt = files["cleaned"].query("file != @WEATHER_FILE").copy()


def int_cols(s):
    return ",".join(c.split(":")[0] for c in s.split("|")[5:] if c.endswith("int64")) or "(none)"


dt["int64 value columns"] = dt["dtypes"].map(int_cols)
dtab = dt.groupby("int64 value columns").size().rename("n_cleaned_energy_files").reset_index()
md.p("Time columns are `int64` in every file. In the raw energy files every value column is `float64`. "
     "In the cleaned energy files a value column is read as `int64` when every value in it is an integer, "
     "which in practice means a column that is entirely the placeholder `-1`. Count of cleaned energy files "
     "by which value columns are `int64`:")
md.table(dtab)
wdt = files["raw"].query("file == @WEATHER_FILE")["dtypes"].iloc[0]
md.p(f"Raw weather dtypes: `{wdt.replace('|', ', ')}`. Cleaned weather: every value column is `float64`.")
J["dtypes"] = dtab.to_dict("records")

# ---------------- GitHub repo ---------------------------------------------------
md.h(3, "1.4 GitHub repository (hanjiang98/HEEW-dataset)")
gitlog = subprocess.run(["git", "-C", str(GH), "log", "--format=%h %ad %s", "--date=short"],
                        capture_output=True, text=True).stdout.strip().splitlines()
tracked = subprocess.run(["git", "-C", str(GH), "ls-files"], capture_output=True, text=True).stdout.split("\n")
tracked = [t for t in tracked if t]
pyfiles = sorted(p for p in tracked if p.endswith(".py"))
rep = []
for p in pyfiles:
    txt = (GH / p).read_text(encoding="utf-8", errors="replace")
    last = subprocess.run(["git", "-C", str(GH), "log", "-1", "--format=%ad", "--date=short", "--", p],
                          capture_output=True, text=True).stdout.strip()
    reads = sorted(set(re.findall(r"read_csv\(\s*f?['\"]([^'\"]+)['\"]", txt)))
    writes = sorted(set(re.findall(r"to_csv\(\s*f?['\"]([^'\"]+)['\"]", txt)))
    rep.append(dict(file=p, lines=len(txt.splitlines()), last_commit=last,
                    reads="; ".join(reads)[:120], writes="; ".join(writes)[:120]))
rep = pd.DataFrame(rep)
data_tracked = [t for t in tracked if t.lower().endswith((".csv", ".xlsx", ".zip", ".txt", ".parquet", ".pkl"))]
md.p(f"Commits: {len(gitlog)} (`" + "`, `".join(gitlog) + "`). Tracked files: " + ", ".join(f"`{t}`" for t in tracked) + ".")
md.p(f"Data files tracked in the repository: {len(data_tracked)}. The repository contains no raw or cleaned data. "
     "Python scripts (paths they read and write, as string literals):")
md.table(rep)

# parameter search
pats = {
    "mu = 5 (threshold = 5 x upper quartile)": r"percentile\(col_list,\s*75\)\s*\*\s*5",
    "seed = 77": r"random_state\s*=\s*77",
    "k = 3 clusters (KMeans / n_clusters / TimeSeriesKMeans)": r"KMeans|n_clusters|TimeSeriesKMeans|kmeans\(",
    "epsilon = 3000": r"3000",
    "tslearn import": r"tslearn",
    "ratio correction x_j = y_j * avg(x_{j-1}/y_{j-1}, x_{j+1}/y_{j+1})": r"/\s*y|ratio",
    "reads CRAC output folder 'kmeans和倍比法修正后的文件'": r"kmeans和倍比法修正后的文件",
    "creates/writes CRAC output folder": r"(to_csv|makedirs)\([^)]*kmeans和倍比法",
    "uniform RANDOM(MIN, MAX) fallback": r"uniform|randint|random\.rand",
    "imputation offsets (1 h, 1 day, 1 week, 30 days)": r"offsets\.(Hour\(1\)|Day\(1\)|Week\(1\)|Day\(30\))",
    "leading-NaN -> -1 (no installation)": r"iloc\[0:idx\]\s*=\s*-1",
    "all-zero column -> -1": r"np\.isclose\(df_base\[col\],\s*0\)",
    "negative (<= -0.01) -> NaN": r"v\s*<=\s*-0\.01",
    "Total Energy recomputed (3.41/1000, 3.41/0.284/1000)": r"3\.41\s*/\s*0\.284",
    "Emission formula (2204.62; 21; 310)": r"2204\.62",
}
prow = []
for name, pat in pats.items():
    hits = []
    for p in pyfiles:
        for i, line in enumerate((GH / p).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(pat, line) and not line.strip().startswith("#"):
                hits.append(f"{p}:{i}")
    prow.append(dict(item=name, n_code_lines=len(hits), where="; ".join(hits[:6]) + (" ..." if len(hits) > 6 else "")))
ptab = pd.DataFrame(prow)
md.p("Search of the scripts for the paper's cleaning parameters and steps (comment lines excluded):")
md.table(ptab)


def where(pat, fname):
    lines = (GH / fname).read_text(encoding="utf-8", errors="replace").splitlines()
    hits = [i for i, l in enumerate(lines, 1) if re.search(pat, l) and not l.strip().startswith("#")]
    return f"`{fname}:{hits[0]}`" if hits else f"absent from `{fname}`"


EC, EA, WC = "energy_data_cleaning.py", "energy_data_aggregation.py", "weather_data_cleaning.py"
cmp_rows = [
    ("Outlier threshold", "theta = UQ(x) x mu, mu = 5", "5 x 75th percentile of the column's non-NaN values, "
     "computed after leading gaps were set to -1 (so -1 values enter the percentile) " + where(r"percentile\(col_list", EC)),
    ("Negative raw values", "not described", "every value <= -0.01 becomes NaN " + where(r"v\s*<=\s*-0\.01", EC)),
    ("Leading gap", "x[0:i] = -1", "same " + where(r"iloc\[0:idx\]\s*=\s*-1", EC)),
    ("Whole column missing", "x = -1", "same " + where(r"df_base\[col\]\s*=\s*-1", EC)),
    ("All-zero column", "not described", "a column whose values are all close to 0 becomes -1 " + where(r"np\.isclose", EC)),
    ("Imputation offsets", "+/-1 h, 24 h, 24x7 h, 24x7x4 = 672 h", "+/-1 h, 1 day, 1 week, 30 days = 720 h "
     + where(r"offsets\.Day\(30\)", EC)),
    ("Fallback when no pair exists", "RANDOM(MAX(x), MIN(x))", "one existing value of the column drawn with "
     "`sample(1, random_state=77)` " + where(r"random_state\s*=\s*77", EC)),
    ("CRAC: k-means (k = 3) + ratio correction (epsilon = 3000)", "Algorithm 2", "no implementation; the CRAC output "
     "folder is read " + where(r"kmeans和倍比法修正后的文件", EA) + " under a condition `index[0] == -1` "
     + where(r"index\[0\]\s*==\s*-1", EA)),
    ("Weather outlier step", "TCCA covers weather", ("threshold step " + where(r"percentile", WC))),
    ("Total Energy", "E x 3412/1e6 + C x 3.51685 x 3412/1e6 + H", "E x 3.41/1000 + C x 3.41/0.284/1000 + H, each "
     "clipped at 0 " + where(r"3\.41\s*/\s*0\.284", EA)),
    ("Emission", "PV offset shared across buildings by consumption", "(Total Energy x 1000/3.41 - own PV) / 1000 / "
     "2204.62 x (1191.35 + 0.01913 x 21 + 0.01558 x 310) " + where(r"2204\.62", EA)),
    ("Aggregation", "CN = sum of buildings, Total = sum of CN", "same; -1 treated as 0, aggregate set to -1 when every "
     "member is -1 " + where(r"df_res\[df_count == total_files\]\s*=\s*-1", EA)),
]
cmp = pd.DataFrame(cmp_rows, columns=["step", "paper", "code (first matching line)"])
md.p("Paper vs code, step by step (as written in the scripts; Section 5.8 runs them):")
md.table(cmp)
J["code_vs_paper"] = cmp.to_dict("records")
J["repo"] = dict(commits=gitlog, tracked=tracked, n_data_files=len(data_tracked),
                 params=ptab.to_dict("records"))

# ---------------- claims 1-3 text -----------------------------------------------
md.h(3, "1.5 Claims 1-3")
c1 = J["claim1"]
md.p(f"- **Claim 1 (152 files).** The claimed name list has {c1['n_claimed_names']} names. The cleaned folder holds "
     f"{c1['n_cleaned']} files and the raw folder {c1['n_raw']}; names missing from the list: cleaned "
     f"{c1['missing_in_cleaned'] or 'none'}, raw {c1['missing_in_raw'] or 'none'}; extra files: cleaned "
     f"{c1['extra_in_cleaned'] or 'none'}, raw {c1['extra_in_raw'] or 'none'}. There are "
     f"{c1['n_energy_files']} energy files plus 1 weather file per folder.")
md.p(f"- **Claim 2 (78,888 hours).** Row counts: cleaned {c1 and J['claim2']['rows_cleaned']}, raw "
     f"{J['claim2']['rows_raw']} (all files).")
ctab = pd.DataFrame([dict(formula=k, value=v, equals_11987328=v == TARGET) for k, v in cands.items()])
md.p(f"- **Claim 3 (11,987,328 records).** Candidate counts:")
md.table(ctab)
md.p(f"Exact match: {'; '.join(J['claim3']['exact_matches']) or 'none'}. 78,864 = 78,888 - 24, i.e. "
     f"(2022-12-31 - 2014-01-01) = {days_diff} days times 24 h, one day short of the 3,287 days covered.")

# ---------------- Appendix A (full listing) -------------------------------------
fa = files["cleaned"][["file", "size_bytes", "n_rows", "n_cols", "dtypes"]].rename(
    columns={"size_bytes": "bytes_cleaned"}).merge(
    files["raw"][["file", "size_bytes", "n_cols"]].rename(columns={"size_bytes": "bytes_raw", "n_cols": "n_cols_raw"}),
    on="file")
fa["int64_value_cols_cleaned"] = fa["dtypes"].map(lambda s: int_cols(s) if "Weekday" in s else "(weather)")
fa = fa.drop(columns="dtypes")
order = {f: i for i, f in enumerate(ENERGY_FILES + [WEATHER_FILE])}
fa = fa.sort_values("file", key=lambda s: s.map(order))
fa.to_csv(CACHE / "appendixA.csv", index=False)
appA = MD("appA")
appA.h(2, "Appendix A. Full file listing")
appA.p("One row per file name (same names in both folders). Rows: data rows excluding the header. "
       "All value columns not listed as int64 are float64; all time columns are int64.")
appA.table(fa)
appA.save()
md.save()
save_json("sec1", J)
(CACHE.parent / "out" / "runtime_a01.txt").write_text(f"{time.time() - t0:.1f}\n")
print(J["claim1"]); print(J["claim3"]["exact_matches"]); print(ptab.to_string())
