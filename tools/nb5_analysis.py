"""NB5 analysis: every pre-stated NB5 output from saved predictions (guide §2, §6 Eq. 7-12, §12, §13, §15 g; D30, D34,
D41, D47, D48, D53, D54, D56, D58, D60, D64). Development fold now; the D60 scoring pass runs it over folds A and B.

THE DEVELOPMENT FOLD (2017) IS THE SELECTION YEAR: its configurations were chosen on it, so its numbers are not
out-of-sample; every output carries that label. Folds A and B are test folds: this tool refuses them unless
--scoring-pass is given AND the deep test folds are complete (D60: one scoring pass for every model).

Predictions read (nothing is fitted or predicted here):
  dev  CPU models: data/interim/nb4_dev/pred/ (the development refits; the fold runner reproduced them exactly);
       deep models: data/interim/nb4_dev_deep/pred/ (budget-capped, D49, D50); units listed by their run JSONs, as
       tools/nb4_dev_report.py; swapped-input predictions (D53): data/interim/nb4_version_effect/pred/*_dev.npz
  A, B CPU models: data/interim/nb4_folds/pred/*_<fold>.npz (run JSONs results/nb4_forecast/folds/runs/);
       deep models: data/interim/nb4_deep_test_out/pred/ (D59); swapped inputs: *_<fold>.npz when made
Periods: dev = 2017; A = 2018, 2019 and the fold; B = 2020, 2021, 2022 and the fold (D58: per fold and per test year).
Scale and PV p99: the fold's training years (Eq. 7; src/nb4_scoring.eval_sets with years and train_end).

Outputs (results/nb5/<fold>/; every number from the predictions and the evaluation sets of src/nb4_scoring.py):
  scores_seed.csv, scores.csv, per_series.csv.gz  rows of D48 per model, variable, level, horizon, version, seed,
        scope (V0V1V2; aggregates also V0V2; E_del_col V1V2; the V3 control V1V3), set, subset, metric, period
  lowest_test.csv     D54: lowest-median model vs the next, Wilcoxon across series, Holm in the row family; <= 5
        series "not tested"
  inflation.csv       I (Eq. 8) = MAE(E_all, published truth) / MAE(E_meas, raw truth) - 1 per series (headline
        metric; PV daytime), median, share of series with I < 0, pooled I, moving-block bootstrap CI of the median
  matched_ratio.csv   R (Eq. 9) by fill group (H1: interp_1h, interp_24_168_720; H1b: random_draw; all_filled),
        buildings: bins (series, month, hour), w_b = filled cells; pooled R with its bootstrap CI; per-series R:
        median, share < 1, share with the 95 % CI below 1 and above 1
  peaks.csv           H2a: PE and MAE on P_0.99 (M = 1 cells of the period at or above the series' 0.99 quantile of its
        M = 1 truth in the period), scaled by the series' scale; H2b: the same on E_rep; daily peak-hour timing
        error (days with 24 M = 1 hours)
  version_tests.csv   H2: V1 - V0, V2 - V0 (and V3 - V1) per model on P_0.99 and E_rep (PE, MAE) and on E_meas, E_all
        (MASE): Wilcoxon across series, Holm in the family (period, set, metric); DM-HLN per series with Holm across
        the series of the row
  tau.csv, tau_series.csv.gz  H3, Eq. 11: Kendall tau_b per series between the model rankings (MASE) of two
        conditions (version, set), median over series with a moving-block bootstrap CI, top-1 agreement, significant
        reversals (DM sign flips, Holm p < 0.05 in both conditions)
  dm.csv.gz, dm_summary.csv  Eq. 12: DM-HLN per series and model pair (loss |e|; HAC lag h - 1: 0 for h = 1, 23 for
        day-ahead), Holm across the pairs of the series
  wilcoxon_pairs.csv  every model pair across series (per-series metric), Holm in the row (variable, level, horizon,
        version, set, period)
  decomposition.csv   D53/D56 symmetric version decomposition from the swapped-input predictions (F40). D69 (folds A
        and B): E_all and E_meas on the fixed 10 % cell sample (src/cell_sample.py), E_rep on every cell, the same
        cells for every arm (S(A, A) included), so training + input = total on those cells. The main scores
        (scores*.csv and the other parts) stay on every cell. --d69-dev-check: the same sampled path on the
        development fold (a dev sample drawn the same way), written to results/nb5/dev_d69_check/ and compared with
        the full-cell dev decomposition (a code check; selection year)
  dose_response.csv   H3: Spearman rho across buildings between the curated share (cells and energy, m in {1, 2, 3},
        Eq. 4 per series) and 1 - tau_b, and between the curated share and I
  sensitivity.csv     g (D41): Electricity buildings E_all, E_meas, E_rep with and without BN139; E_meas without the B
        and C exclusions (M_noBC = m = 0, not Z (variables in versions.Z_EXCLUDES), not G; buildings)
  del_col.csv         E_del_col coverage first (D48), then the positive-cell accuracy rows (V1-V3)
  practical.csv, practical_summary.csv  guide §13.1: annual peak error and the top-10 peak hours (error, bias, hits)
        per building and community, on M = 1 (Magg = 1) cells, per year
  overlap_dev.json    dev only: the overlap check against results/nb4_forecast/dev/ and version_effect/dev/
  summary.json, tables.md
Usage: python -E -P -X utf8 -W ignore tools/nb5_analysis.py --fold dev [--boot 1000] [--parts ...]
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import BN, ENTITIES, GRID, YEAR  # noqa: E402
import cell_sample as cs  # noqa: E402
import forecast as fc  # noqa: E402
import versions as vs  # noqa: E402
from nb4_scoring import AGG, SETS, eval_sets, holm, per_series, row_specs, summarise  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="dev", choices=["dev", "A", "B"])
ap.add_argument("--scoring-pass", action="store_true", help="D60: required for folds A and B")
ap.add_argument("--boot", type=int, default=1000, help="moving-block bootstrap replicates (weekly blocks)")
ap.add_argument("--boot-seed", type=int, default=64)
ap.add_argument("--parts", default="all")
ap.add_argument("--vars", default="E,C,H,PV")
ap.add_argument("--levels", default="building,aggregate")
ap.add_argument("--horizons", default="h1,da")
ap.add_argument("--tables-only", action="store_true", help="rebuild tables.md from the saved CSVs of the fold")
ap.add_argument("--dm-lag", default="h-1", choices=["h-1", "nw"],
                help="DM-HLN variance: autocovariances to lag h - 1 (rectangular; the D60 pass) or, D76, the Newey-West "
                     "automatic bandwidth L = floor(4 (n/100)^(2/9)) with Bartlett weights (L at least h - 1)")
ap.add_argument("--ratio-groups", default="fill-method", choices=["fill-method", "fill-method-by-code"],
                help="R groups: by fill method (the D60 pass) or, D76, each fill method split into gap fills (codes 1-2) "
                     "and replaced readings (code 3)")
ap.add_argument("--dm-boot-check", type=float, default=0.0,
                help="D76: share of the one-hour DM tests of the whole fold also tested with a moving-block bootstrap "
                     "(24 h blocks, 999 replicates, fixed seed); written to dm_boot_check.csv")
ap.add_argument("--rep-class", default=None, choices=["implausible", "plausible", "undetermined"],
                help="D77: restrict the building replaced readings (E_rep) to one plausibility class of "
                     "results/nb5/test/plausibility/classes.npz (tools/d77_plausibility.py)")
ap.add_argument("--out", default=None, help="D76: write to this folder (relative to the repository) instead of the "
                                            "fold's folder; required with a non-default --dm-lag or --ratio-groups")
ap.add_argument("--d69-dev-check", action="store_true",
                help="D69 code check: the decomposition with a dev-fold 10 %% sample (results/nb5/dev_d69_check/)")
args = ap.parse_args()

FOLDS = {"dev": (2016, (2017,)), "A": (2017, (2018, 2019)), "B": (2019, (2020, 2021, 2022))}      # D58
TRAIN_END, YEARS = FOLDS[args.fold]
PARTS = set("scores lowest inflation ratio peaks versions tau dm decomposition dose sensitivity delcol practical"
            .split()) if args.parts == "all" else set(args.parts.split(","))
VARS = args.vars.split(",")
OUT = REPO / "results" / "nb5" / ("test/" + args.fold if args.fold in ("A", "B") else args.fold)   # D68: test/A, test/B
if args.dm_lag != "h-1" or args.ratio_groups != "fill-method" or args.dm_boot_check or args.rep_class:
    assert args.out, "D76: a non-default --dm-lag or --ratio-groups needs --out (the stored folds stay as scored)"
if args.out:
    OUT = (REPO / args.out).resolve()
    STORED = {(REPO / "results" / "nb5" / d).resolve() for d in ("test/A", "test/B", "dev", "test/d61", "test/nb6")}
    assert OUT not in STORED and (REPO / "results").resolve() in OUT.parents, f"--out {OUT}: not a stored folder"
if args.d69_dev_check:
    assert args.fold == "dev" and PARTS == {"decomposition"}, "--d69-dev-check: --fold dev --parts decomposition"
    OUT = REPO / "results" / "nb5" / "dev_d69_check"
OUT.mkdir(parents=True, exist_ok=True)
D69 = args.fold in ("A", "B") or args.d69_dev_check          # the decomposition on the fixed 10 % sample
SAMPLE_DIR = cs.DIR
if args.d69_dev_check:                                       # a dev sample, drawn the same way (code check only)
    SAMPLE_DIR = OUT / "sample"
    cs.save(cs.draw(folds=("dev",)), SAMPLE_DIR)


def d69_sets(E, k, lvl, cols):
    """D69: E with E_all and E_meas restricted to the fixed 10 % sample of (fold, variable, level); other sets full."""
    S = cs.rows_for(args.fold, k, lvl, E["names"], d=SAMPLE_DIR)[:, cols]
    E2 = dict(E)
    E2["sets"] = dict(E["sets"])
    for st in ("E_all", "E_meas"):
        E2["sets"][st] = E["sets"][st] & S
    return E2
LABEL = ("selection year: 2017 selected the configurations, not out-of-sample" if args.fold == "dev"
         else f"test fold {args.fold}")


# ------------------------------------------------------------------ tables.md (a view of the saved CSVs; no new number)
def _md(df: pd.DataFrame, cols=None, max_rows=400) -> str:
    if df is None or not len(df):
        return "_(no rows)_\n"
    d = df[[c for c in (cols or df.columns) if c in df.columns]].head(max_rows)
    fmt = lambda v: (f"{v:.4g}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else  # noqa: E731
                     ("" if isinstance(v, (float, np.floating)) else str(v)))
    out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    out += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    more = f"\n_({len(df) - max_rows} more rows in the CSV)_" if len(df) > max_rows else ""
    return "\n".join(out) + more + "\n"


def write_tables(out: Path):
    rd = lambda f: pd.read_csv(out / f) if (out / f).exists() and (out / f).stat().st_size > 2 else None  # noqa
    L = [f"# NB5 tables, fold {args.fold} ({LABEL})", "",
         "Generated by `tools/nb5_analysis.py` from the CSVs of this folder (a view: no number is computed here). "
         "Medians over series; LightGBM and deep models: mean over seeds of the per-seed medians.", ""]
    S = rd("scores.csv")
    if S is not None:
        h = S[(S.role == "headline") & (S.scope.isin(["V0V1V2", "V1V3"])) & (S.status == "scored")]
        pv = h.pivot_table(index=["period", "variable", "level", "horizon", "set", "subset", "metric", "version"],
                           columns="model", values="median").reset_index()
        L += ["## 1. Headline scores (median per model)", "", _md(pv, max_rows=600)]
    for title, f, cols in (
            ("2. Lowest model (D54: lowest / tied / not tested)", "lowest_test.csv",
             ["period", "level", "scope", "set", "variable", "horizon", "version", "lowest", "next", "series_paired",
              "median_diff", "p_holm", "label"]),
            ("3. Inflation index I (H1, Eq. 8)", "inflation.csv", None),
            ("4. Matched ratio R by fill group (H1, H1b, Eq. 9)", "matched_ratio.csv", None),
            ("5. Peaks (H2a: P_0.99; H2b: E_rep)", "peaks.csv", None),
            ("7. Kendall tau_b between rankings (H3, Eq. 11)", "tau.csv", None),
            ("8. Symmetric version decomposition (D53, D56; F40)", "decomposition.csv",
             ["period", "model", "variable", "level", "horizon", "set", "versus", "S_V0_V0", "S_B_B", "total",
              "training", "input", "interaction", "status"]),
            ("9. Dose-response (curated share vs 1 - tau_b and I)", "dose_response.csv", None),
            ("10. Sensitivity (without BN139; without the B and C exclusions)", "sensitivity.csv", None),
            ("11. E_del_col coverage and positive-cell accuracy", "del_col.csv", None),
            ("12. Practical impact (annual peak, top-10 peak hours)", "practical_summary.csv", None)):
        df = rd(f)
        if df is not None:
            df = df.drop(columns=[c for c in ("label", "family") if c in df.columns and c not in (cols or [])])
        if title.startswith("5"):
            L += [f"## {title}", "", _md(df), ""]
            VT = rd("version_tests.csv")
            if VT is not None:
                VT = VT.assign(cell=[f"{m:.3g}{'*' if (np.isfinite(ph) and ph < 0.05) else ''}"
                                     if np.isfinite(m) else "" for m, ph in zip(VT.median_diff, VT.p_holm)])
                pv = VT.pivot_table(index=["period", "variable", "level", "horizon", "contrast", "set", "metric"],
                                    columns="model", values="cell", aggfunc="first").reset_index()
                L += ["## 6. Version contrasts (median difference across series; * Holm p < 0.05)", "", _md(pv, max_rows=800)]
            continue
        L += [f"## {title}", "", _md(df, cols), ""]
    DMS = rd("dm_summary.csv")
    if DMS is not None:
        L += ["## 13. DM-HLN (Eq. 12): series where a model pair differs (Holm p < 0.05)", "",
              _md(DMS.drop(columns=["label"]), max_rows=300)]
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if args.tables_only:
    if args.fold != "dev" and not args.scoring_pass:
        raise SystemExit("D60: the test-fold tables are read in the scoring pass only (--scoring-pass)")
    write_tables(OUT)
    print(f"tables.md written for fold {args.fold}")
    raise SystemExit(0)
MODELS = ["naive_daily", "naive_weekly", "ridge", "lgbm", "nhits", "patchtst"]
DEEP = ["nhits", "patchtst"]
BLOCK = 168
T_START = time.perf_counter()
TIMES = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ the D60 gate
if args.fold != "dev":
    st = REPO / "results" / "nb4_forecast" / "deep_test" / "status.csv"
    ready = st.exists() and (pd.read_csv(st).status == "done").all()
    if not (args.scoring_pass and ready):
        raise SystemExit(f"D60: fold {args.fold} is a test fold. It is scored once, in the scoring pass, after the deep "
                         f"test folds are complete (status: {'complete' if ready else 'not complete'}); "
                         "pass --scoring-pass then.")


# ------------------------------------------------------------------ prediction index
NAME_RE = re.compile(r"^(naive_daily|naive_weekly|ridge|lgbm|nhits|patchtst)_(E|C|H|PV)_(building|aggregate)_(h1|da)_"
                     r"(V[0-3])(?:_s(\d+))?$")


def pred_index() -> pd.DataFrame:
    rows = []
    if args.fold == "dev":
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in
                sorted((REPO / "results" / "nb4_forecast" / "dev" / "runs").glob("*.json"))]
        cpu = REPO / "data" / "interim" / "nb4_dev" / "pred"
        for u in runs:
            s = u["settings"]
            if s.get("quick") or not u.get("n_series"):
                continue
            fam, k, lvl, hz, V = s["family"], s["variable"], s["level"], s["horizon"], s["version"]
            if fam == "naive":
                rows += [(m, k, lvl, hz, V, 0, cpu / f"{m}_{k}_{lvl}_{hz}_{V}.npz") for m in fc.NAIVE]
            elif fam == "ridge":
                rows.append(("ridge", k, lvl, hz, V, 0, cpu / f"ridge_{k}_{lvl}_{hz}_{V}.npz"))
            else:
                rows += [("lgbm", k, lvl, hz, V, int(r["seed"]), cpu / f"lgbm_{k}_{lvl}_{hz}_{V}_s{r['seed']}.npz")
                         for r in u["refits"]]
        dd = REPO / "results" / "nb4_forecast" / "dev_deep" / "units"
        deep_units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(dd.glob("*.json"))
                      if not p.name.endswith("_selected.json")]
        if len(deep_units) == 540:
            for u in deep_units:
                s = u["settings"]
                if s["part"] != "search":
                    rows.append((s["family"], s["variable"], s["level"], s["horizon"], s["version"], int(s["seed"]),
                                 REPO / "data" / "interim" / "nb4_dev_deep" / "pred" / f"{u['key']}.npz"))
    else:
        for d in (REPO / "data" / "interim" / "nb4_folds" / "pred", REPO / "data" / "interim" / "nb4_deep_test_out"
                  / "pred"):
            for p in sorted(d.glob(f"*_{args.fold}.npz")):
                m = NAME_RE.match(p.stem[:-len(args.fold) - 1])
                if m:
                    rows.append((m[1], m[2], m[3], m[4], m[5], int(m[6] or 0), p))
    P = pd.DataFrame(rows, columns=["model", "variable", "level", "horizon", "version", "seed", "path"])
    assert P.path.map(Path.exists).all(), P[~P.path.map(Path.exists)]
    return P


PI = pred_index()
PI = PI[PI.variable.isin(VARS)]
log(f"fold {args.fold}: {len(PI)} prediction files; models {sorted(PI.model.unique())}")


def load(path) -> tuple[list[str], np.ndarray]:
    z = np.load(path)
    return [str(x) for x in z["names"]], z["pred"].astype(np.float32)


# ------------------------------------------------------------------ periods and evaluation sets
PERIODS = [(str(y), (y,)) for y in YEARS] + ([("fold", YEARS)] if len(YEARS) > 1 else [])
_E = {}


REP_CLASS = None
if args.rep_class:                                   # D77: 1 implausible, 2 plausible, 3 undetermined
    assert args.levels == "building", "--rep-class: buildings only (aggregate E_rep is built from members)"
    REP_CLASS = (np.load(REPO / "results" / "nb5" / "test" / "plausibility" / "classes.npz"),
                 {"implausible": 1, "plausible": 2, "undetermined": 3}[args.rep_class])


def E_of(k, lvl, period):
    key = (k, lvl, period[0])
    if key not in _E:
        E = eval_sets(k, lvl, years=period[1], train_end=TRAIN_END)
        if REP_CLASS is not None and lvl == "building":
            E = dict(E)
            E["sets"] = dict(E["sets"])
            E["sets"]["E_rep"] = E["sets"]["E_rep"] & (REP_CLASS[0][k][:, E["val"]] == REP_CLASS[1])
        _E[key] = E
    return _E[key]


FOLD_HOURS = np.isin(YEAR, YEARS)


def cols_of(period) -> np.ndarray:
    """columns of a fold prediction (fold hours in time order) that belong to the period."""
    return np.isin(YEAR[FOLD_HOURS], period[1])


# ------------------------------------------------------------------ moving-block bootstrap (weekly blocks)
_C = {}


def boot_counts(T: int) -> np.ndarray:
    """(B, T) float32: how often each hour enters each replicate (blocks of 168 h, start uniform in [0, T - 168])."""
    if T not in _C:
        rng = np.random.default_rng([args.boot_seed, T])
        nb = int(np.ceil(T / BLOCK))
        C = np.zeros((args.boot, T), np.float32)
        for b in range(args.boot):
            idx = (rng.integers(0, T - BLOCK + 1, nb)[:, None] + np.arange(BLOCK)[None, :]).ravel()[:T]
            C[b] = np.bincount(idx, minlength=T)
        _C[T] = C
    return _C[T]


def ci(x: np.ndarray, axis=-1):
    with np.errstate(invalid="ignore"):
        return np.nanpercentile(x, 2.5, axis=axis), np.nanpercentile(x, 97.5, axis=axis)


# ------------------------------------------------------------------ DM-HLN (Eq. 12)
def dm_hln(d: np.ndarray, h: int) -> tuple[float, float, int]:
    """Diebold-Mariano with the Harvey-Leybourne-Newbold correction; d = loss differential over the valid cells in
    time order; HAC variance with lag h - 1 (rectangular). Returns (statistic, two-sided p from t(n - 1), n)."""
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10 or not np.any(d != d[0]):
        return np.nan, np.nan, n
    dm_ = d - d.mean()
    if args.dm_lag == "nw":                       # D76: Newey-West automatic bandwidth, Bartlett weights
        L = max(h - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
        w = [1.0] + [1 - l / (L + 1) for l in range(1, L + 1)]
    else:                                          # D60 pass: lag h - 1, rectangular
        L = h - 1
        w = [1.0] * (L + 1)
    g = [dm_ @ dm_ / n] + [w[l] * (dm_[l:] @ dm_[:-l]) / n for l in range(1, L + 1)]
    var = (g[0] + 2 * sum(g[1:])) / n
    if not var > 0:
        var = g[0] / n
    s = d.mean() / np.sqrt(var)
    s *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1)), n


H_OF = {"h1": 1, "da": 24}
BOOT_RNG = np.random.default_rng(76)


def dm_boot_p(d: np.ndarray, block: int = 24, B: int = 999) -> float:
    """D76 check: two-sided moving-block bootstrap p of the mean loss differential (blocks of `block` valid hours, start
    uniform; the centred bootstrap means against the observed mean)."""
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10 * block or not np.any(d != d[0]):
        return np.nan
    cs_ = np.concatenate([[0.0], np.cumsum(d)])
    bs = cs_[block:] - cs_[:-block]                                  # block sums, start 0 .. n - block
    nb = n // block
    starts = BOOT_RNG.integers(0, len(bs), (B, nb))
    m_star = bs[starts].sum(1) / (nb * block)
    return float((1 + np.sum(np.abs(m_star - m_star.mean()) >= abs(d.mean()))) / (B + 1))


# ------------------------------------------------------------------ per (variable, level, horizon): load everything
def group_preds(k, lvl, hz):
    """{(model, version, seed): (names, pred float32 (n, fold hours))}"""
    g = PI[(PI.variable == k) & (PI.level == lvl) & (PI.horizon == hz)]
    return {(r.model, r.version, int(r.seed)): load(r.path) for r in g.itertuples()}


def scopes_of(loaded, lvl):
    have = {}
    for (m, V, s), (names, _) in loaded.items():
        have.setdefault((m, V), set()).update(names)
    out = {}
    for m in {m for (m, V) in have}:
        hv = {V: n for (mm, V), n in have.items() if mm == m}
        out[(m, "V0V1V2")] = set.intersection(*[hv.get(V, set()) for V in ("V0", "V1", "V2")])
        if lvl == "aggregate":
            out[(m, "V0V2")] = set.intersection(*[hv.get(V, set()) for V in ("V0", "V2")])
        else:
            out[(m, "V1V2")] = set.intersection(*[hv.get(V, set()) for V in ("V1", "V2")])
        if "V3" in hv:
            out[(m, "V1V3")] = set.intersection(*[hv.get(V, set()) for V in ("V1", "V3")])
    return out


SCOPE_VERSIONS = {"V0V1V2": ("V0", "V1", "V2"), "V0V2": ("V0", "V2"), "V1V2": ("V1", "V2"), "V1V3": ("V1", "V3")}


def headline(k, st):
    return next((sub, met) for s2, sub, met, ro in row_specs(k) if s2 == st and ro == "headline")


def cellmask(E, st, rows, sub, pred):
    """cells of set st (subset sub) with a finite prediction, truth and scale; as nb4_scoring.per_series."""
    den = E["p99"][rows] if sub == "daytime" else E["scale"][rows]
    tr = E["truth"][st][rows]
    c = E["sets"][st][rows] & np.isfinite(pred) & np.isfinite(tr) & np.isfinite(den)[:, None]
    if sub == "truth>0":
        with np.errstate(invalid="ignore"):
            c &= tr > 0
    elif sub == "daytime":
        c &= E["daytime"][None, :]
    return c, tr, den


# accumulators
R = {k_: [] for k_ in ("scores_seed", "per_series", "inflation", "ratio", "peaks", "peaks_series", "version_tests",
                       "tau", "tau_series", "dm", "wilcoxon", "dose", "sensitivity", "practical", "dm_boot")}
PS_CACHE = {}      # (k, lvl, hz, period, model, V, scope, set, subset) -> per-series Series (seed mean)
DM_CACHE = {}      # (k, lvl, hz, period, version, set, models, series) -> (DM (n, pairs), Holm p (n, pairs))


def run_group(k, lvl, hz):
    t0 = time.perf_counter()
    loaded = group_preds(k, lvl, hz)
    if not loaded:
        return
    scopes = scopes_of(loaded, lvl)
    models = [m for m in MODELS if any(mm == m for (mm, V, s) in loaded)]
    for period in PERIODS:
        E = E_of(k, lvl, period)
        cols = cols_of(period)
        T = int(cols.sum())
        # ---------------- scores (D48 rows), per seed and scope
        for (m, V, seed), (names, pr) in loaded.items():
            pr = pr[:, cols].astype(float)
            for sc in [s for (mm, s) in scopes if mm == m]:
                if V not in SCOPE_VERSIONS[sc]:
                    continue
                keep = scopes[(m, sc)]
                sel = [i for i, n in enumerate(names) if n in keep]
                if not sel:
                    continue
                rows = np.array([E["row"][names[i]] for i in sel])
                res = per_series(pr[sel], E, rows, k)
                for (st, sub, met, role), (vals, cells, esum, n_set) in res.items():
                    if (sc == "V1V2") != (st == "E_del_col"):
                        continue
                    R["scores_seed"].append(dict(model=m, variable=k, level=lvl, horizon=hz, version=V, seed=seed,
                                                 scope=sc, set=st, subset=sub, metric=met, role=role, period=period[0],
                                                 **summarise(vals, cells, esum, n_set, st, E["status"][rows])))
                    R["per_series"] += [dict(model=m, variable=k, level=lvl, horizon=hz, version=V, seed=seed,
                                             scope=sc, set=st, subset=sub, metric=met, period=period[0],
                                             series=names[i], value=vals[j], cells=int(cells[j]))
                                        for j, i in enumerate(sel) if np.isfinite(vals[j])]
        # ---------------- seed-mean absolute errors per (model, version) on the V0V1V2 scope (and V1V3 for V3)
        errs = {}
        for m in models:
            for V in ("V0", "V1", "V2", "V3"):
                seeds = sorted(s for (mm, VV, s) in loaded if mm == m and VV == V)
                if not seeds:
                    continue
                sc = "V1V3" if V == "V3" else "V0V1V2"
                if (m, sc) not in scopes:
                    continue
                names = loaded[(m, V, seeds[0])][0]
                keep = scopes[(m, sc)]
                sel = [i for i, n in enumerate(names) if n in keep]
                if not sel:
                    continue
                stack = np.stack([loaded[(m, V, s)][1][sel][:, cols] for s in seeds])            # float32
                assert all(loaded[(m, V, s)][0] == names for s in seeds)
                errs[(m, V)] = ([names[i] for i in sel], stack)          # (seeds, n, T)
        if "inflation" in PARTS:
            part_inflation(k, lvl, hz, period, E, errs, T)
        if "ratio" in PARTS and lvl == "building":
            part_ratio(k, hz, period, E, errs, T)
        if "peaks" in PARTS or "versions" in PARTS:
            part_peaks_versions(k, lvl, hz, period, E, errs)
        if "tau" in PARTS or "dm" in PARTS:
            part_tau_dm(k, lvl, hz, period, E, errs, T)
        if "sensitivity" in PARTS and lvl == "building":
            part_sensitivity(k, hz, period, E, errs)
        if "practical" in PARTS and k in ("E", "C", "H"):
            part_practical(k, lvl, hz, period, E, errs)
    TIMES[f"{k}_{lvl}_{hz}"] = round(time.perf_counter() - t0, 1)
    log(f"{k} {lvl} {hz}: {len(loaded)} prediction files, {TIMES[f'{k}_{lvl}_{hz}']} s")


def rows_of(E, names):
    return np.array([E["row"][n] for n in names])


# ------------------------------------------------------------------ I (Eq. 8)
def part_inflation(k, lvl, hz, period, E, errs, T):
    C = boot_counts(T)
    for (m, V), (names, stack) in errs.items():
        if V == "V3":
            continue
        rows = rows_of(E, names)
        # I per seed, then the mean over seeds (as the scores); the bootstrap uses the seed-mean absolute errors
        sub, met = headline(k, "E_all")
        S_, N_ = {}, {}
        I_seed = []
        for si in range(stack.shape[0]):
            parts = {}
            for st in ("E_all", "E_meas"):
                c, tr, den = cellmask(E, st, rows, sub, stack[si])
                e = np.where(c, np.abs(np.nan_to_num(stack[si]) - np.nan_to_num(tr)), 0.0)
                parts[st] = (e.sum(1), c.sum(1))
            with np.errstate(invalid="ignore", divide="ignore"):
                I_seed.append((parts["E_all"][0] / parts["E_all"][1]) / (parts["E_meas"][0] / parts["E_meas"][1]) - 1)
        Iser = np.nanmean(np.stack(I_seed), 0)
        for st in ("E_all", "E_meas"):
            ae = []
            for si in range(stack.shape[0]):
                c, tr, den = cellmask(E, st, rows, sub, stack[si])
                ae.append(np.where(c, np.abs(np.nan_to_num(stack[si]) - np.nan_to_num(tr)), 0.0))
            A_ = np.mean(ae, 0)
            cc = cellmask(E, st, rows, sub, stack[0])[0].astype(np.float32)
            S_[st], N_[st] = A_.astype(np.float32) @ C.T, cc @ C.T                       # (n, B)
            den = E["p99"][rows] if sub == "daytime" else E["scale"][rows]
            S_[st + "_pooled"] = (A_.sum(1) / den, cc.sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            Ib = (S_["E_all"] / N_["E_all"]) / (S_["E_meas"] / N_["E_meas"]) - 1
            okser = np.isfinite(Iser)
            med_b = np.nanmedian(np.where(okser[:, None], Ib, np.nan), 0)
            pa, na_ = S_["E_all_pooled"]
            pm, nm_ = S_["E_meas_pooled"]
            ok2 = okser
            pooled = (np.nansum(pa[ok2]) / na_[ok2].sum()) / (np.nansum(pm[ok2]) / nm_[ok2].sum()) - 1 if ok2.any() \
                else np.nan
        lo, hi = ci(med_b)
        R["inflation"].append(dict(model=m, variable=k, level=lvl, horizon=hz, version=V, period=period[0],
                                   subset=sub, metric=met, series=int(okser.sum()),
                                   seeds=int(stack.shape[0]), I_median=float(np.nanmedian(Iser)) if okser.any()
                                   else np.nan, I_ci_lo=float(lo), I_ci_hi=float(hi),
                                   share_I_below_0=float((Iser[okser] < 0).mean()) if okser.any() else np.nan,
                                   I_pooled_scaled=float(pooled), label=LABEL))
        PS_CACHE[("I", k, lvl, hz, period[0], m, V)] = pd.Series(Iser, index=names)


# ------------------------------------------------------------------ R (Eq. 9), buildings
_FILL = {}
GROUPS = {"interp_1h": (1,), "interp_24_168_720": (2, 3, 4), "random_draw": (5,), "all_filled": (1, 2, 3, 4, 5)}
CODES = {g: (1, 2, 3) for g in GROUPS}
if args.ratio_groups == "fill-method-by-code":    # D76: gap fills (codes 1-2) vs replaced readings (code 3)
    GROUPS, CODES = ({f"{g}|{c}": labs for g, labs in GROUPS.items() for c in ("gap", "replaced")},
                     {f"{g}|{c}": ((1, 2) if c == "gap" else (3,)) for g in GROUPS for c in ("gap", "replaced")})


def fill_cells(k, E):
    key = (k, E["years"])
    if key not in _FILL:
        fl = vs.load_version("flags", k)
        lab = np.load(REPO / "results" / "nb1_provenance" / "fill_labels.npz")[k][:, E["val"]]
        m = fl["m"][:, E["val"]]
        pub_ok = E["sets"]["E_all"]                     # published value present and not -1 (buildings, BN order)
        filled = np.isin(m, (1, 2, 3)) & pub_ok
        bad = filled & ~np.isin(lab, (1, 2, 3, 4, 5))
        _FILL[key] = {g: filled & np.isin(lab, labs) & np.isin(m, CODES[g]) for g, labs in GROUPS.items()}
        _FILL[key]["_unlabelled_filled_cells"] = int(bad.sum())
    return _FILL[key]


def part_ratio(k, hz, period, E, errs, T):
    C = boot_counts(T)
    hrs = np.flatnonzero(E["val"])
    binh = ((GRID.month.values[hrs] - 1) * 24 + GRID.hour.values[hrs]).astype(int)
    order = np.argsort(binh, kind="mergesort")
    bounds = np.searchsorted(binh[order], np.arange(289))
    Co = C[:, order]
    F = fill_cells(k, E)
    for (m, V), (names, stack) in errs.items():
        rows = rows_of(E, names)
        okscale = np.isfinite(E["scale"][rows])
        pub, raw = E["truth"]["E_all"][rows], E["truth"]["E_meas"][rows]
        Mc = E["sets"]["E_meas"][rows]
        e_pub = np.nanmean(np.abs(stack - pub[None]), 0)          # seed-mean |e| against published
        e_raw = np.nanmean(np.abs(stack - raw[None]), 0)
        for g in GROUPS:
            Fc = F[g][rows] & np.isfinite(e_pub) & okscale[:, None]
            Mm = Mc & np.isfinite(e_raw) & okscale[:, None]
            if not Fc.any():
                R["ratio"].append(dict(model=m, variable=k, horizon=hz, version=V, period=period[0], group=g,
                                       filled_cells=0, status="no filled cells", label=LABEL))
                continue
            A_F = np.where(Fc, e_pub, 0.0)[:, order].astype(np.float32)
            A_M = np.where(Mm, e_raw, 0.0)[:, order].astype(np.float32)
            nF, nM = Fc[:, order].astype(np.float32), Mm[:, order].astype(np.float32)
            n = len(names)
            num, den = np.zeros((n, args.boot + 1)), np.zeros((n, args.boot + 1))
            numpt, denpt, wcells = np.zeros(n), np.zeros(n), np.zeros(n)
            for b in range(288):
                a, z = bounds[b], bounds[b + 1]
                if z <= a or not nF[:, a:z].any():
                    continue
                Cb = np.vstack([np.ones((1, z - a), np.float32), Co[:, a:z]]).T      # (hours, 1 + B)
                sF, cF = A_F[:, a:z] @ Cb, nF[:, a:z] @ Cb
                sM, cM = A_M[:, a:z] @ Cb, nM[:, a:z] @ Cb
                ok = (cF > 0) & (cM > 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    num += np.where(ok, sF, 0.0)
                    den += np.where(ok, cF * sM / np.where(cM > 0, cM, 1), 0.0)
                wcells += np.where(ok[:, 0], cF[:, 0], 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                Rser = num / den                                      # (n, 1 + B)
                Rpool = num.sum(0) / den.sum(0)
            okser = np.isfinite(Rser[:, 0]) & (den[:, 0] > 0)
            lo, hi = ci(Rser[:, 1:], axis=1)
            plo, phi = ci(Rpool[1:])
            R["ratio"].append(dict(
                model=m, variable=k, horizon=hz, version=V, period=period[0], group=g,
                filled_cells=int(Fc.sum()), matched_filled_cells=int(wcells.sum()), series=int(okser.sum()),
                seeds=int(stack.shape[0]), R_pooled=float(Rpool[0]), R_pooled_ci_lo=float(plo),
                R_pooled_ci_hi=float(phi), R_series_median=float(np.median(Rser[okser, 0])) if okser.any() else np.nan,
                share_series_R_below_1=float((Rser[okser, 0] < 1).mean()) if okser.any() else np.nan,
                share_series_ci_below_1=float((hi[okser] < 1).mean()) if okser.any() else np.nan,
                share_series_ci_above_1=float((lo[okser] > 1).mean()) if okser.any() else np.nan,
                status="scored", label=LABEL))


# ------------------------------------------------------------------ H2a / H2b and version tests
def p99_cells(E, rows):
    """P_0.99: M = 1 (aggregates Magg = 1) cells of the period at or above the series' 0.99 quantile of its M = 1
    truth in the period (Eq. 10)."""
    Mc, tr = E["sets"]["E_meas"][rows], E["truth"]["E_meas"][rows]
    out = np.zeros_like(Mc)
    for i in range(len(rows)):
        v = tr[i, Mc[i]]
        if len(v):
            out[i] = Mc[i] & (tr[i] >= np.quantile(v, 0.99))
    return out


def daily_peak_timing(pred, tr, Mc):
    """mean |argmax hour of the forecast - argmax hour of the truth| over days with 24 M = 1 hours, per series."""
    n, T = pred.shape
    d = T // 24
    P, Tr, Mm = pred[:, :d * 24].reshape(n, d, 24), tr[:, :d * 24].reshape(n, d, 24), Mc[:, :d * 24].reshape(n, d, 24)
    full = Mm.all(2)
    err = np.abs(np.argmax(np.nan_to_num(P, nan=-np.inf), 2) - np.argmax(np.nan_to_num(Tr, nan=-np.inf), 2))
    with np.errstate(invalid="ignore"):
        return np.where(full.any(1), np.where(full, err, 0).sum(1) / np.maximum(full.sum(1), 1), np.nan), full.sum(1)


VERSION_CONTRASTS = [("V1", "V0"), ("V2", "V0"), ("V3", "V1")]


def part_peaks_versions(k, lvl, hz, period, E, errs):
    sets_ = {"P99": None, "E_rep": "E_rep", "E_meas": "E_meas", "E_all": "E_all"}
    per = {}
    for (m, V), (names, stack) in errs.items():
        rows = rows_of(E, names)
        scale = E["scale"][rows]
        P99 = p99_cells(E, rows)
        for sname, st in sets_.items():
            cells = P99 if sname == "P99" else E["sets"][st][rows]
            tr = E["truth"]["E_meas" if sname == "P99" else st][rows]
            c = cells & np.isfinite(tr) & np.isfinite(scale)[:, None]
            sgn = np.where(c[None], stack - tr[None], np.nan)          # (seeds, n, T)
            with np.errstate(invalid="ignore"):
                pe = np.nanmean(np.nanmean(sgn, 2) / scale[None, :], 0)
                mae = np.nanmean(np.nanmean(np.abs(sgn), 2) / scale[None, :], 0)
            per[(m, V, sname)] = (names, pe, mae, c, np.nanmean(np.abs(sgn), 0))
            if sname in ("P99", "E_rep") and "peaks" in PARTS:
                ok = np.isfinite(pe)
                timing, days = (daily_peak_timing(np.nanmean(stack, 0), E["truth"]["E_meas"][rows],
                                                  E["sets"]["E_meas"][rows]) if sname == "P99" else (None, None))
                R["peaks"].append(dict(model=m, variable=k, level=lvl, horizon=hz, version=V, period=period[0],
                                       set=sname, series=int(ok.sum()), cells=int(c.sum()), seeds=int(stack.shape[0]),
                                       PE_median=float(np.median(pe[ok])) if ok.any() else np.nan,
                                       PE_mean=float(pe[ok].mean()) if ok.any() else np.nan,
                                       MAE_median=float(np.median(mae[ok])) if ok.any() else np.nan,
                                       share_PE_below_0=float((pe[ok] < 0).mean()) if ok.any() else np.nan,
                                       peak_hour_error_h_median=float(np.nanmedian(timing)) if timing is not None
                                       and np.isfinite(timing).any() else np.nan,
                                       days_with_24_measured_hours=int(np.sum(days)) if days is not None else None,
                                       scale="series scale (Eq. 7)", label=LABEL))
    if "versions" not in PARTS:
        return
    for m in {m for (m, V, s) in per}:
        for a, b in VERSION_CONTRASTS:
            for sname in sets_:
                if (m, a, sname) not in per or (m, b, sname) not in per:
                    continue
                na, pea, maea, ca, aea = per[(m, a, sname)]
                nb, peb, maeb, cb, aeb = per[(m, b, sname)]
                common = sorted(set(na) & set(nb))
                ia, ib = [na.index(x) for x in common], [nb.index(x) for x in common]
                for metric, va, vb in (("PE", pea, peb), ("MAE", maea, maeb)):
                    d = va[ia] - vb[ib]
                    ok = np.isfinite(d)
                    W = p = np.nan
                    if ok.sum() > 5 and (d[ok] != 0).any():
                        w_ = stats.wilcoxon(d[ok])
                        W, p = float(w_.statistic), float(w_.pvalue)
                    # DM per series on the cells of both (absolute loss; seed-mean |e|)
                    dmp, dms = [], []
                    if metric == "MAE":
                        for j, (x, y) in enumerate(zip(ia, ib)):
                            cc = ca[x] & cb[y]
                            s_, p_, n_ = dm_hln(np.where(cc, aea[x] - aeb[y], np.nan), H_OF[hz])
                            dms.append(s_)
                            dmp.append(p_)
                        dmh = holm(np.array(dmp)) if dmp else np.array([])
                        dms = np.array(dms)
                    R["version_tests"].append(dict(
                        model=m, variable=k, level=lvl, horizon=hz, period=period[0], set=sname, metric=metric,
                        contrast=f"{a}-{b}", series=int(ok.sum()),
                        median_diff=float(np.median(d[ok])) if ok.any() else np.nan,
                        series_a_lower=int((d[ok] < 0).sum()), W=W, p=p,
                        family=f"{period[0]} | {sname} | {metric}",
                        dm_series_a_better=int(((dmh < 0.05) & (dms < 0)).sum()) if metric == "MAE" else None,
                        dm_series_b_better=int(((dmh < 0.05) & (dms > 0)).sum()) if metric == "MAE" else None,
                        dm_series_tested=int(np.isfinite(dmh).sum()) if metric == "MAE" else None, label=LABEL))


# ------------------------------------------------------------------ tau (Eq. 11), DM, Wilcoxon pairs
TAU_PAIRS = [("V0", "E_all", "V1", "E_meas"), ("V0", "E_all", "V0", "E_meas"), ("V0", "E_meas", "V1", "E_meas"),
             ("V0", "E_meas", "V2", "E_meas"), ("V0", "E_all", "V2", "E_meas"), ("V0", "E_rep", "V1", "E_rep")]


def tau_b_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Kendall tau_b along the last axis (models); x, y (..., k)."""
    kk = x.shape[-1]
    iu, ju = np.triu_indices(kk, 1)
    sx = np.sign(x[..., iu] - x[..., ju])
    sy = np.sign(y[..., iu] - y[..., ju])
    num = (sx * sy).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / np.sqrt((sx != 0).sum(-1) * (sy != 0).sum(-1))


def part_tau_dm(k, lvl, hz, period, E, errs, T):
    C = boot_counts(T)
    for (va, sa, vb, sb) in TAU_PAIRS:
        ms = [m for m in MODELS if (m, va) in errs and (m, vb) in errs]
        if len(ms) < 3:
            continue
        common = set.intersection(*[set(errs[(m, v)][0]) for m in ms for v in (va, vb)])
        names = sorted(common)
        if not names:
            continue
        rows = rows_of(E, names)
        cond = {}
        for v, st in ((va, sa), (vb, sb)):
            sub, met = headline(k, st)
            A_, N_, AE = [], [], []
            for m in ms:
                nm, stack = errs[(m, v)]
                idx = [nm.index(x) for x in names]
                st_ = stack[:, idx]
                c, tr, den = cellmask(E, st, rows, sub, st_[0])
                ae = np.nanmean(np.abs(st_ - tr[None]), 0)
                ae = np.where(c, ae, np.nan)
                AE.append(ae)
                A_.append(np.nan_to_num(ae).astype(np.float32))
                N_.append(c.astype(np.float32))
            AE = np.stack(AE)                                            # (models, n, T)
            A_, N_ = np.stack(A_), np.stack(N_)
            with np.errstate(invalid="ignore", divide="ignore"):
                pt = A_.sum(2) / N_.sum(2)                               # (models, n)  scale cancels in a ranking
                bs = (A_.reshape(-1, T) @ C.T) / (N_.reshape(-1, T) @ C.T)
            cond[(v, st)] = (pt.T, bs.reshape(len(ms), len(names), -1).transpose(1, 2, 0), AE, sub, met)
        x_pt, x_bs, AEa, suba, meta = cond[(va, sa)]
        y_pt, y_bs, AEb, subb, metb = cond[(vb, sb)]
        okser = np.isfinite(x_pt).all(1) & np.isfinite(y_pt).all(1)
        tau = tau_b_matrix(x_pt, y_pt)
        tau_bs = tau_b_matrix(x_bs, y_bs)                                # (n, B)
        tau_bs = np.where(okser[:, None], tau_bs, np.nan)
        top1 = (np.argmin(np.where(np.isfinite(x_pt), x_pt, np.inf), 1)
                == np.argmin(np.where(np.isfinite(y_pt), y_pt, np.inf), 1))
        # DM per series and model pair in each condition; Holm across the pairs of the series (computed once per
        # condition, model set and series set; recorded once)
        h = H_OF[hz]
        iu, ju = np.triu_indices(len(ms), 1)
        dmres = {}
        for key, AE, v, st in (("a", AEa, va, sa), ("b", AEb, vb, sb)):
            ck = (k, lvl, hz, period[0], v, st, tuple(ms), tuple(names))
            if ck not in DM_CACHE:
                S = np.full((len(names), len(iu)), np.nan)
                Pv = np.full((len(names), len(iu)), np.nan)
                for i in range(len(names)):
                    for q, (x, y) in enumerate(zip(iu, ju)):
                        S[i, q], Pv[i, q], _ = dm_hln(AE[x, i] - AE[y, i], h)
                        if args.dm_boot_check and hz == "h1" and period[0] == "fold" and BOOT_RNG.random() < args.dm_boot_check:
                            dd = AE[x, i] - AE[y, i]
                            lag_now = args.dm_lag
                            args.dm_lag = "h-1"
                            s0, p0, n0 = dm_hln(dd, 1)
                            args.dm_lag = "nw"
                            s1, p1, _ = dm_hln(dd, 1)
                            args.dm_lag = lag_now
                            R["dm_boot"].append(dict(variable=k, level=lvl, horizon=hz, period=period[0], version=v,
                                                     set=st, series=names[i], model_a=ms[x], model_b=ms[y], n=n0,
                                                     DM_lag0=s0, p_lag0=p0, DM_nw=s1, p_nw=p1,
                                                     nw_lag=int(np.floor(4 * (n0 / 100) ** (2 / 9))),
                                                     p_boot_24h=dm_boot_p(dd)))
                    Pv_h = holm(Pv[i])
                    if "dm" in PARTS:
                        R["dm"] += [dict(variable=k, level=lvl, horizon=hz, period=period[0], version=v, set=st,
                                         series=names[i], model_a=ms[x], model_b=ms[y], DM=S[i, q], p=Pv[i, q],
                                         p_holm=Pv_h[q]) for q, (x, y) in enumerate(zip(iu, ju))]
                    Pv[i] = Pv_h
                DM_CACHE[ck] = (S, Pv)
            dmres[key] = DM_CACHE[ck]
        Sa, Pa = dmres["a"]
        Sb, Pb = dmres["b"]
        rev = (np.sign(Sa) != np.sign(Sb)) & (Pa < 0.05) & (Pb < 0.05)
        lo, hi = ci(np.nanmedian(tau_bs, 0))
        R["tau"].append(dict(variable=k, level=lvl, horizon=hz, period=period[0],
                             condition_a=f"{va}/{sa}", condition_b=f"{vb}/{sb}", models=",".join(ms),
                             series=int(okser.sum()), tau_median=float(np.nanmedian(tau[okser])) if okser.any() else
                             np.nan, tau_median_ci_lo=float(lo), tau_median_ci_hi=float(hi),
                             tau_mean=float(np.nanmean(tau[okser])) if okser.any() else np.nan,
                             share_tau_1=float((tau[okser] == 1).mean()) if okser.any() else np.nan,
                             top1_agreement=float(top1[okser].mean()) if okser.any() else np.nan,
                             significant_reversals=int(rev[okser].sum()),
                             series_with_a_reversal=int(rev[okser].any(1).sum()), label=LABEL))
        R["tau_series"] += [dict(variable=k, level=lvl, horizon=hz, period=period[0], condition_a=f"{va}/{sa}",
                                 condition_b=f"{vb}/{sb}", series=names[i], tau_b=float(tau[i]),
                                 top1_same=bool(top1[i]), reversals=int(rev[i].sum()))
                            for i in range(len(names)) if okser[i]]
        PS_CACHE[("tau", k, lvl, hz, period[0], f"{va}/{sa}", f"{vb}/{sb}")] = pd.Series(
            np.where(okser, tau, np.nan), index=names)
    # Wilcoxon across series for every model pair, per (version, set), Holm in the row
    if "dm" in PARTS:
        for v in ("V0", "V1", "V2"):
            for st in ("E_all", "E_meas", "E_rep"):
                ms = [m for m in MODELS if (m, v) in errs]
                if len(ms) < 2:
                    continue
                sub, met = headline(k, st)
                vals = {}
                for m in ms:
                    nm, stack = errs[(m, v)]
                    rows = rows_of(E, nm)
                    ser = []
                    for si in range(stack.shape[0]):
                        c, tr, den = cellmask(E, st, rows, sub, stack[si])
                        e = np.where(c, np.abs(np.nan_to_num(stack[si]) - np.nan_to_num(tr)), 0.0)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            ser.append(e.sum(1) / c.sum(1) / den)
                    vals[m] = pd.Series(np.nanmean(ser, 0), index=nm)
                rows_ = []
                for x in range(len(ms)):
                    for y in range(x + 1, len(ms)):
                        d = (vals[ms[x]] - vals[ms[y]]).dropna()
                        W = p = np.nan
                        if len(d) > 5 and (d != 0).any():
                            w_ = stats.wilcoxon(d.values)
                            W, p = float(w_.statistic), float(w_.pvalue)
                        rows_.append(dict(variable=k, level=lvl, horizon=hz, period=period[0], version=v, set=st,
                                          subset=sub, metric=met, model_a=ms[x], model_b=ms[y], series=len(d),
                                          median_diff=float(d.median()) if len(d) else np.nan, W=W, p=p))
                ph = holm(np.array([r["p"] for r in rows_]))
                for r, q in zip(rows_, ph):
                    r["p_holm"] = q
                    r["label"] = LABEL
                R["wilcoxon"] += rows_


# ------------------------------------------------------------------ sensitivity (guide §15 g, D41; B/C)
_NOBC = {}


def m_nobc(k, E):
    key = (k, E["years"])
    if key not in _NOBC:
        fl = vs.load_version("flags", k)
        hr = vs.load_version("flags", "hourly")
        Z = fl["Z"][vs.N_AGG:] if k in vs.Z_EXCLUDES else np.zeros_like(fl["m"], bool)   # as versions.build_variable
        M2 = (fl["m"] == 0) & ~Z & ~hr["G"][None, :]
        assert np.array_equal(fl["M"], M2 & ~hr["B"][None, :] & ~hr["C"][None, :]), "M = M_noBC minus B and C"
        _NOBC[key] = M2[:, E["val"]]
    return _NOBC[key]


def part_sensitivity(k, hz, period, E, errs):
    Mnb = m_nobc(k, E)
    for (m, V), (names, stack) in errs.items():
        rows = rows_of(E, names)
        for st in (["E_all", "E_meas", "E_rep"] if k == "E" else []):
            sub, met = headline(k, st)
            for variant, drop in (("with BN139", None), ("without BN139", "BN139")):
                keep = np.array([n != drop for n in names])
                ser = []
                for si in range(stack.shape[0]):
                    c, tr, den = cellmask(E, st, rows[keep], sub, stack[si][keep])
                    e = np.where(c, np.abs(np.nan_to_num(stack[si][keep]) - np.nan_to_num(tr)), 0.0)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        ser.append(e.sum(1) / c.sum(1) / den)
                v = np.nanmean(ser, 0)
                ok = np.isfinite(v)
                R["sensitivity"].append(dict(check="BN139 (D41)", variant=variant, model=m, variable=k, horizon=hz,
                                             version=V, period=period[0], set=st, subset=sub, metric=met,
                                             series=int(ok.sum()), median=float(np.median(v[ok])) if ok.any()
                                             else np.nan, mean=float(v[ok].mean()) if ok.any() else np.nan,
                                             label=LABEL))
        sub, met = headline(k, "E_meas")
        for variant, cells_ in (("E_meas (M)", E["sets"]["E_meas"][rows]), ("E_meas without B and C exclusions",
                                                                              Mnb[rows])):
            ser, ncell = [], 0
            for si in range(stack.shape[0]):
                tr = E["truth"]["E_meas"][rows]
                den = E["p99"][rows] if sub == "daytime" else E["scale"][rows]
                c = cells_ & np.isfinite(stack[si]) & np.isfinite(tr) & np.isfinite(den)[:, None]
                if sub == "daytime":
                    c &= E["daytime"][None, :]
                e = np.where(c, np.abs(np.nan_to_num(stack[si]) - np.nan_to_num(tr)), 0.0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ser.append(e.sum(1) / c.sum(1) / den)
                ncell = int(c.sum())
            v = np.nanmean(ser, 0)
            ok = np.isfinite(v)
            R["sensitivity"].append(dict(check="B and C exclusions", variant=variant, model=m, variable=k, horizon=hz,
                                         version=V, period=period[0], set="E_meas", subset=sub, metric=met,
                                         series=int(ok.sum()), cells=ncell,
                                         median=float(np.median(v[ok])) if ok.any() else np.nan,
                                         mean=float(v[ok].mean()) if ok.any() else np.nan, label=LABEL))


# ------------------------------------------------------------------ practical impact (guide §13.1)
def part_practical(k, lvl, hz, period, E, errs):
    for (m, V), (names, stack) in errs.items():
        if lvl == "aggregate":
            pick = [i for i, n in enumerate(names) if n.startswith("CN")]
        else:
            pick = list(range(len(names)))
        if not pick:
            continue
        rows = rows_of(E, [names[i] for i in pick])
        Mc = E["sets"]["E_meas"][rows]
        tr = E["truth"]["E_meas"][rows]
        for si in range(stack.shape[0]):
            pr = stack[si][pick]
            for j, i in enumerate(pick):
                c = Mc[j] & np.isfinite(pr[j]) & np.isfinite(tr[j])
                if c.sum() < 10:
                    continue
                t_idx = np.flatnonzero(c)
                pk_t = tr[j, t_idx].max()
                if not pk_t > 0:
                    continue
                top = t_idx[np.argsort(-tr[j, t_idx], kind="mergesort")[:10]]
                topp = t_idx[np.argsort(-pr[j, t_idx], kind="mergesort")[:10]]
                R["practical"].append(dict(model=m, variable=k, level=lvl, horizon=hz, version=V, seed=si,
                                           period=period[0], series=names[i], cells=int(c.sum()),
                                           peak_truth=float(pk_t), peak_err_pct=float((pr[j, t_idx].max() - pk_t)
                                                                                     / pk_t * 100),
                                           top10_mae_pct=float(np.abs(pr[j, top] - tr[j, top]).mean() / pk_t * 100),
                                           top10_bias_pct=float((pr[j, top] - tr[j, top]).mean() / pk_t * 100),
                                           top10_hits=int(len(set(top) & set(topp)))))


# ------------------------------------------------------------------ run
for k in VARS:
    for lvl in args.levels.split(","):
        for hz in args.horizons.split(","):
            run_group(k, lvl, hz)


def frame(name):
    return pd.DataFrame(R[name])


def save(df, fn, *parts, **kw):
    """write fn only if one of its parts ran: a --parts subset run leaves the other saved files as they are."""
    if any(p_ in PARTS for p_ in parts):
        df.to_csv(OUT / fn, index=False, **kw)


GZ = dict(compression={"method": "gzip", "mtime": 0})


SS = frame("scores_seed")
save(SS, "scores_seed.csv", "scores")
if R["dm_boot"]:
    frame("dm_boot").to_csv(OUT / "dm_boot_check.csv", index=False)
keys = ["model", "variable", "level", "horizon", "version", "scope", "set", "subset", "metric", "role", "status",
        "period"]
S = SS.groupby(keys).agg(seeds=("seed", "nunique"), series=("series", "first"), cells=("cells", "first"),
                         median=("median", "mean"), median_sd=("median", "std"), mean=("mean", "mean"),
                         mean_sd=("mean", "std"), loo_min=("loo_min", "mean"), loo_max=("loo_max", "mean"),
                         pooled=("pooled", "mean"),
                         series_left_out_scale_zero=("series_left_out_scale_zero", "first"),
                         series_left_out_no_scale_pair=("series_left_out_no_scale_pair", "first")).reset_index()
S["budget_capped"] = S.model.isin(DEEP)
S["label"] = LABEL
save(S, "scores.csv", "scores")
PS = frame("per_series")
PSm = PS.groupby(["model", "variable", "level", "horizon", "version", "scope", "set", "subset", "metric", "period",
                  "series"]).agg(value=("value", "mean"), cells=("cells", "first"),
                                 seeds=("seed", "nunique")).reset_index()
save(PSm, "per_series.csv.gz", "scores", **GZ)

# D54 lowest or tied, per period
_lt = []
for kk, g in S[(S.role == "headline") & (S.status == "scored") & (S.scope != "V1V3")].groupby(
        ["period", "level", "scope", "set", "variable", "horizon", "version"]):
    g = g.sort_values(["median", "model"])
    if len(g) < 2:
        continue
    per_, lv, sc, st, kv, hz, V = kk
    sub_, met_ = headline(kv, st)
    q = PSm[(PSm.period == per_) & (PSm.level == lv) & (PSm.scope == sc) & (PSm.set == st) & (PSm.subset == sub_)
            & (PSm.metric == met_) & (PSm.variable == kv) & (PSm.horizon == hz) & (PSm.version == V)]
    a = q[q.model == g.model.iloc[0]].set_index("series").value
    b = q[q.model == g.model.iloc[1]].set_index("series").value
    d = (a - b).dropna()
    row = dict(fold=args.fold, period=per_, level=lv, scope=sc, set=st, subset=sub_, metric=met_, variable=kv,
               horizon=hz, version=V, lowest=g.model.iloc[0], next=g.model.iloc[1], series_paired=len(d),
               median_diff=float(d.median()) if len(d) else np.nan, lowest_better_series=int((d < 0).sum()),
               W=np.nan, p=np.nan, family=f"{args.fold} | {per_} | {lv} | {sc} | {st} | {sub_} | {met_}")
    if len(d) > 5 and (d != 0).any():
        w_ = stats.wilcoxon(d.values, alternative="two-sided")
        row.update(W=float(w_.statistic), p=float(w_.pvalue))
    _lt.append(row)
LT = pd.DataFrame(_lt)
if len(LT):
    LT["family_size"] = LT.groupby("family").p.transform(lambda s: int(s.notna().sum()))
    LT["p_holm"] = LT.groupby("family").p.transform(lambda s: pd.Series(holm(s.values), index=s.index))
    LT["label"] = np.where(LT.series_paired <= 5, "not tested",
                           np.where((LT.p_holm < 0.05) & (LT.median_diff < 0), "lowest", "tied"))
save(LT, "lowest_test.csv", "lowest")

for name, fn, parts in (("inflation", "inflation.csv", ("inflation",)), ("ratio", "matched_ratio.csv", ("ratio",)),
                        ("peaks", "peaks.csv", ("peaks",)), ("tau", "tau.csv", ("tau",)),
                        ("wilcoxon", "wilcoxon_pairs.csv", ("tau", "dm")), ("sensitivity", "sensitivity.csv",
                                                                            ("sensitivity",))):
    save(frame(name), fn, *parts)
VT = frame("version_tests")
if len(VT):
    VT["p_holm"] = VT.groupby("family").p.transform(lambda s: pd.Series(holm(s.values), index=s.index))
save(VT, "version_tests.csv", "versions")
save(frame("tau_series"), "tau_series.csv.gz", "tau", **GZ)
DM = frame("dm")
save(DM, "dm.csv.gz", "dm", **GZ)
if len(DM):
    DMS = (DM.assign(a_better=(DM.p_holm < 0.05) & (DM.DM < 0), b_better=(DM.p_holm < 0.05) & (DM.DM > 0),
                     tested=DM.p.notna())
           .groupby(["variable", "level", "horizon", "period", "version", "set", "model_a", "model_b"])
           .agg(series=("series", "nunique"), tested=("tested", "sum"), a_better=("a_better", "sum"),
                b_better=("b_better", "sum")).reset_index())
    DMS["label"] = LABEL
    save(DMS, "dm_summary.csv", "dm")

# practical: per series rows, then the summary (seed mean per series; buildings: median; communities: each)
PR = frame("practical")
save(PR, "practical.csv", "practical")
if len(PR):
    PRm = PR.groupby(["model", "variable", "level", "horizon", "version", "period", "series"]).agg(
        peak_err_pct=("peak_err_pct", "mean"), top10_mae_pct=("top10_mae_pct", "mean"),
        top10_bias_pct=("top10_bias_pct", "mean"), top10_hits=("top10_hits", "mean")).reset_index()
    summ_rows = []
    for kk, g in PRm.groupby(["model", "variable", "level", "horizon", "version", "period"]):
        base = dict(zip(["model", "variable", "level", "horizon", "version", "period"], kk))
        if kk[2] == "building":
            summ_rows.append(dict(base, series="buildings (median)", n=len(g),
                                  **{c: float(g[c].median()) for c in ("peak_err_pct", "top10_mae_pct",
                                                                       "top10_bias_pct", "top10_hits")}))
        else:
            summ_rows += [dict(base, series=r.series, n=1, peak_err_pct=r.peak_err_pct, top10_mae_pct=r.top10_mae_pct,
                               top10_bias_pct=r.top10_bias_pct, top10_hits=r.top10_hits) for r in g.itertuples()]
    PRS = pd.DataFrame(summ_rows)
    PRS["label"] = LABEL
    save(PRS, "practical_summary.csv", "practical")

# ------------------------------------------------------------------ dose-response (H3)
if "dose" in PARTS:
    dose = []
    for k in VARS:
        fl = vs.load_version("flags", k)
        for period in PERIODS:
            E = E_of(k, "building", period)
            m = fl["m"][:, E["val"]]
            pub = E["truth"]["E_all"]
            has = E["sets"]["E_all"]
            cur = np.isin(m, (1, 2, 3)) & has
            with np.errstate(invalid="ignore", divide="ignore"):
                share_cells = cur.sum(1) / has.sum(1)
                share_energy = np.where(cur, np.abs(pub), 0).sum(1) / np.where(has, np.abs(pub), 0).sum(1)
            shares = {"cells": pd.Series(share_cells, index=BN), "energy": pd.Series(share_energy, index=BN)}
            for key, ser in PS_CACHE.items():
                if key[1] != k or key[2] != "building" or key[4] != period[0]:
                    continue
                kind = key[0]
                y = (1 - ser) if kind == "tau" else ser
                for sname, sh in shares.items():
                    d = pd.concat([sh.rename("x"), y.rename("y")], axis=1, join="inner").dropna()
                    rho = p = np.nan
                    if len(d) > 5 and d.x.nunique() > 1 and d.y.nunique() > 1:
                        rho, p = stats.spearmanr(d.x, d.y)
                    dose.append(dict(variable=k, horizon=key[3], period=period[0],
                                     response="1 - tau_b" if kind == "tau" else "I",
                                     condition=f"{key[5]} -> {key[6]}" if kind == "tau" else f"{key[5]} {key[6]}",
                                     share=sname, series=len(d), series_with_share_gt_0=int((d.x > 0).sum()),
                                     rho=float(rho), p=float(p), label=LABEL))
    pd.DataFrame(dose).to_csv(OUT / "dose_response.csv", index=False)

# ------------------------------------------------------------------ E_del_col: coverage first (D48)
if "delcol" in PARTS:
    EDC = pd.read_csv(REPO / "results" / "nb4_forecast" / "edel_split_counts.csv").query("fold == @args.fold")
    UC = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_counts.csv").query(
        "fold == @args.fold and level == 'building'")
    cov = []
    for r in EDC.itertuples():
        uc = UC[UC.variable == r.variable].iloc[0]
        for V in ("V0", "V1", "V2", "V3"):
            status = ("no E_del_col cells" if r.del_col_cells_in_universe == 0 else
                      "no series, not forecastable" if V == "V0" else "series present; accuracy on raw > 0 cells")
            cov.append(dict(fold=args.fold, eval_year=int(r.eval_year), variable=r.variable, version=V, status=status,
                            buildings=int(r.del_col_buildings_in_universe), cells=int(r.del_col_cells_in_universe),
                            cells_zero=int(r.del_col_cells_in_universe_zero),
                            buildings_positive=int(r.del_col_buildings_in_universe_positive),
                            cells_positive=int(r.del_col_cells_in_universe_positive),
                            buildings_with_series_in_version=int(uc[f"ex_present_{V}"])))
    COV = pd.DataFrame(cov)
    acc = S[S.set == "E_del_col"][["model", "variable", "horizon", "version", "period", "status", "series", "cells",
                                    "median", "mean"]]
    pd.concat([COV.assign(part="coverage"), acc.assign(part="accuracy, raw > 0 cells")]).to_csv(
        OUT / "del_col.csv", index=False)

# ------------------------------------------------------------------ decomposition (D53, D56; F40)
if "decomposition" in PARTS:
    SW = REPO / "data" / "interim" / "nb4_version_effect" / "pred"
    dec_rows, sc_rows = [], []
    swaps = sorted(SW.glob(f"*_{args.fold}.npz"))
    if not swaps:
        pd.DataFrame([dict(status=f"pending: no swapped-input predictions for fold {args.fold} "
                                  "(tools/nb4_version_effect.py; predictions only)")]).to_csv(
            OUT / "decomposition.csv", index=False)
    else:
        SWRE = re.compile(r"^(naive_daily|naive_weekly|ridge|lgbm|nhits|patchtst)_(E|C|H|PV)_(building|aggregate)_(h1|da)_(V[0-3])_in"
                          r"(V[0-3])(?:_s(\d+))?$")
        idx = []
        for p in swaps:
            mt = SWRE.match(p.stem[:-len(args.fold) - 1])
            if mt:
                idx.append((mt[1], mt[2], mt[3], mt[4], mt[5], mt[6], int(mt[7] or 0), p))
        SWI = pd.DataFrame(idx, columns=["model", "variable", "level", "horizon", "train", "inputs", "seed", "path"])
        # D58: seeds 0-1 (as tools/nb4_version_effect.py; 16 seed-2 files of H and PV aggregates from a run of
        # 2026-12-12, before D58, are still in the folder and are not used). D65: N-HiTS and PatchTST, seed 0 only
        # (tools/nb3_forecast_nhits_pull.py puts only the models whose S(A, A) gate passed in this folder); their
        # S(A, A) is the D59 prediction of seed 0 (the own predictions are filtered to the swapped files' seeds)
        # D77: --levels also limits the decomposition (no-op with the default building,aggregate; before 2026-12-18
        # the class runs plausible/A and plausible/B also wrote aggregate rows, which are not restricted to the class)
        SWI = SWI[SWI.variable.isin(VARS) & SWI.seed.isin([0, 1]) & SWI.level.isin(args.levels.split(","))]
        if args.fold in ("A", "B"):                     # D68: LightGBM swaps of the test folds with seed 0 only
            SWI = SWI[(SWI.model != "lgbm") | (SWI.seed == 0)]
        for (m, k, lvl, hz), g in SWI.groupby(["model", "variable", "level", "horizon"]):
            for period in PERIODS:
                E = E_of(k, lvl, period)
                cols = cols_of(period)
                if D69:
                    E = d69_sets(E, k, lvl, cols)
                own = PI[(PI.model == m) & (PI.variable == k) & (PI.level == lvl) & (PI.horizon == hz)
                         & PI.seed.isin(set(g.seed))]                  # the swapped files' seeds (0-1, D58)
                scores = {}
                allp = [(r.version, r.version, r.seed, r.path) for r in own.itertuples() if r.version in ("V0", "V1",
                                                                                                        "V2")]
                allp += [(r.train, r.inputs, r.seed, r.path) for r in g.itertuples()]
                names_by = {}
                for A_, B_, s, p in allp:
                    nm, pr = load(p)
                    names_by[(A_, B_, s)] = (nm, pr[:, cols].astype(float))
                have = {V: set.intersection(*[set(n) for (a, b, s), (n, _) in names_by.items() if a == V and b == V])
                        for V in ("V0", "V1", "V2") if any(a == V and b == V for (a, b, s) in names_by)}
                if len(have) < 3:
                    continue
                keep = have["V0"] & have["V1"] & have["V2"]
                for (A_, B_, s), (nm, pr) in names_by.items():
                    sel = [i for i, n in enumerate(nm) if n in keep]
                    rows = np.array([E["row"][nm[i]] for i in sel])
                    res = per_series(pr[sel], E, rows, k)
                    for (st, sub, met, role), (vals, cells, esum, n_set) in res.items():
                        if role != "headline" or st not in ("E_all", "E_meas", "E_rep"):
                            continue
                        ok = np.isfinite(vals)
                        scores[(A_, B_, s, st, sub, met)] = float(np.median(vals[ok])) if ok.any() else np.nan
                        sc_rows.append(dict(model=m, variable=k, level=lvl, horizon=hz, period=period[0], train=A_,
                                            inputs=B_, seed=s, set=st, subset=sub, metric=met, scope="V0V1V2",
                                            series=int(ok.sum()), median=scores[(A_, B_, s, st, sub, met)]))
                for st in ("E_all", "E_meas", "E_rep"):
                    sub, met = headline(k, st)
                    for Bv in ("V1", "V2"):
                        seeds = sorted({s for (a, b, s, st2, *_r) in scores if st2 == st})

                        def Sm(a, b):
                            v = [scores.get((a, b, s, st, sub, met), np.nan) for s in seeds]
                            return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                        s00, sbb, sb0, s0b = Sm("V0", "V0"), Sm(Bv, Bv), Sm(Bv, "V0"), Sm("V0", Bv)
                        tot = sbb - s00
                        tr_ = 0.5 * (sb0 - s00) + 0.5 * (sbb - s0b)
                        in_ = 0.5 * (s0b - s00) + 0.5 * (sbb - sb0)
                        dec_rows.append(dict(model=m, variable=k, level=lvl, horizon=hz, set=st, subset=sub,
                                             metric=met, scope="V0V1V2", versus=Bv, period=period[0], label=LABEL,
                                             cells=("D69 10 % sample" if D69 and st != "E_rep" else "all"),
                                             S_V0_V0=s00, S_B_B=sbb, S_B_V0=sb0, S_V0_B=s0b, total=tot, training=tr_,
                                             input=in_, training_V0_inputs=sb0 - s00, training_B_inputs=sbb - s0b,
                                             input_V0_model=s0b - s00, input_B_model=sbb - sb0,
                                             interaction=tot - (sb0 - s00) - (s0b - s00),
                                             sum_check=tot - tr_ - in_))
        pd.DataFrame(dec_rows).to_csv(OUT / "decomposition.csv", index=False)
        pd.DataFrame(sc_rows).to_csv(OUT / "decomposition_scores.csv", index=False)

# ------------------------------------------------------------------ overlap check (dev)
overlap = {}
if args.d69_dev_check:                       # D69 code check: sampled vs full-cell dev decomposition
    dfull = pd.read_csv(REPO / "results" / "nb5" / "dev" / "decomposition.csv")
    dsam = pd.read_csv(OUT / "decomposition.csv")
    k3 = ["model", "variable", "level", "horizon", "set", "subset", "metric", "versus", "period"]
    m3 = dfull.merge(dsam, on=k3, suffixes=("_full", "_sample"))
    chk = dict(rows_full=len(dfull), rows_sample=len(dsam), rows_matched=len(m3),
               sum_check_max_abs=float(dsam.sum_check.abs().max()),
               E_rep_equal=bool(np.allclose(m3[m3.set == "E_rep"].total_full, m3[m3.set == "E_rep"].total_sample,
                                            rtol=0, atol=1e-12, equal_nan=True)))
    for st in ("E_all", "E_meas"):
        g = m3[m3.set == st]
        for c in ("total", "training", "input"):
            d = (g[f"{c}_sample"] - g[f"{c}_full"]).abs()
            chk[f"{st}_{c}_abs_diff_median"] = float(d.median())
            chk[f"{st}_{c}_abs_diff_max"] = float(d.max())
        chk[f"{st}_total_sign_agree"] = f"{int((np.sign(g.total_sample) == np.sign(g.total_full)).sum())} of {len(g)}"
    (OUT / "d69_dev_check.json").write_text(json.dumps(chk, indent=1, default=float), encoding="utf-8")
    overlap["d69_dev_check"] = chk
if args.fold == "dev" and not args.d69_dev_check:
    DEVR = REPO / "results" / "nb4_forecast" / "dev"
    if "scores" in PARTS:
        old = pd.read_csv(DEVR / "scores_seed.csv")
        kk = ["model", "variable", "level", "horizon", "version", "seed", "scope", "set", "subset", "metric"]
        new = SS[SS.period == "2017"]
        mg = old.merge(new, on=kk, suffixes=("_old", "_new"))
        diff = {c: float(np.nanmax(np.abs(mg[f"{c}_old"] - mg[f"{c}_new"]))) for c in ("median", "mean", "pooled")}
        overlap["scores_seed"] = dict(rows_old=len(old), rows_new_V0V1V2_scopes=int(new.scope.ne("V1V3").sum()),
                                      rows_matched=len(mg), max_abs_diff=diff,
                                      series_equal=bool((mg.series_old == mg.series_new).all()),
                                      cells_equal=bool((mg.cells_old == mg.cells_new).all()),
                                      status_equal=bool((mg.status_old == mg.status_new).all()))
    if "scores" in PARTS and "lowest" in PARTS:
        lo_old = pd.read_csv(DEVR / "lowest_test.csv")
        k2 = ["level", "scope", "set", "variable", "horizon", "version"]
        m2 = lo_old.merge(LT[LT.period == "2017"], on=k2, suffixes=("_old", "_new"))
        # p_holm equals the report's only when every variable runs: the report's Holm family spans the variables
        overlap["lowest_test"] = dict(rows_old=len(lo_old), rows_matched=len(m2),
                                      same_lowest=int((m2.lowest_old == m2.lowest_new).sum()),
                                      same_next=int((m2.next_old == m2.next_new).sum()),
                                      same_label=int((m2.label_old == m2.label_new).sum()),
                                      max_abs_diff_W=float(np.nanmax(np.abs(m2.W_old - m2.W_new))),
                                      max_abs_diff_p=float(np.nanmax(np.abs(m2.p_old - m2.p_new))),
                                      same_family_size=int((m2.family_size_old == m2.family_size_new).sum()),
                                      max_abs_diff_p_holm=float(np.nanmax(np.abs(m2.p_holm_old - m2.p_holm_new))))
    if "delcol" in PARTS:
        cov_old = pd.read_csv(DEVR / "coverage_E_del_col.csv")
        c3 = cov_old.merge(COV, on=["variable", "version"], suffixes=("_old", "_new"))
        overlap["coverage_E_del_col"] = dict(rows=len(cov_old), rows_matched=len(c3), counts_equal=bool(all(
            (c3[f"{c}_old"] == c3[f"{c}_new"]).all() for c in ("buildings", "cells", "cells_zero", "buildings_positive",
                                                               "cells_positive", "buildings_with_series_in_version"))))
    if "decomposition" in PARTS and (OUT / "decomposition_scores.csv").exists():
        dold = pd.read_csv(REPO / "results" / "nb4_forecast" / "version_effect" / "dev" / "decomposition.csv")
        dnew = pd.read_csv(OUT / "decomposition.csv")
        k3 = ["model", "variable", "level", "horizon", "set", "subset", "metric", "versus"]
        m3 = dold.merge(dnew, on=k3, suffixes=("_old", "_new"))
        overlap["decomposition"] = dict(rows_old=len(dold), rows_matched=len(m3), max_abs_diff={
            c: float(np.nanmax(np.abs(m3[f"{c}_old"] - m3[f"{c}_new"]))) for c in ("total", "training", "input",
                                                                                   "interaction")})
    if args.parts != "all" and (OUT / "overlap_dev.json").exists():          # a subset run updates its own blocks
        overlap = {**json.loads((OUT / "overlap_dev.json").read_text(encoding="utf-8")), **overlap}
    (OUT / "overlap_dev.json").write_text(json.dumps(overlap, indent=1, default=float), encoding="utf-8")

write_tables(OUT)
summary = dict(tool="tools/nb5_analysis.py", fold=args.fold, label=LABEL, periods=[p[0] for p in PERIODS],
               train_years=[2014, TRAIN_END], parts=sorted(PARTS), boot=args.boot, boot_block_h=BLOCK,
               boot_seed=args.boot_seed, dm_lag=args.dm_lag, ratio_groups=args.ratio_groups,
               dm_boot_check=args.dm_boot_check, rep_class=args.rep_class, out=str(OUT.relative_to(REPO)), prediction_files=len(PI), models=sorted(PI.model.unique()),
               runtime_s=round(time.perf_counter() - T_START, 1), runtime_s_per_group=TIMES,
               python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
               unlabelled_filled_cells={f"{k}_{y}": v["_unlabelled_filled_cells"] for (k, y), v in _FILL.items()},
               outputs=sorted(p.name for p in OUT.iterdir()), overlap_dev=overlap or None)
# summary.json records full runs only; a --parts run writes summary_parts.json
(OUT / ("summary.json" if args.parts == "all" else "summary_parts.json")).write_text(
    json.dumps(summary, indent=1, default=str), encoding="utf-8")
log(f"NB5 {args.fold}: done in {summary['runtime_s']} s; outputs in {OUT.relative_to(REPO).as_posix()}/")
print(json.dumps(overlap, indent=1, default=float))
