"""NB3 test seeds: post-hoc reporting (D39). Reads the saved test files; re-draws no mask and changes no NB3
setting (D37).

1. Holm-adjusted p-values for every test-seed Wilcoxon (`test_wilcoxon.csv`). Family = one comparison x one rate x
   one result (A or B), across variables, length bins (including the pooled bin "all") and cell subsets; the FE-mean
   and FE-median tests form separate families (each statistic is its own analysis).
2. Exact counterfactual decomposition of C-HEEW's result-B fill error by fill method
   (`test_fill_error_by_method.csv`). FE is a cell-pooled mean, and the method groups partition a bin's result-B
   cells, so replacing the C-HEEW values of one group by C-snaive's values on the same cells gives
   FE* = FE_HEEW - w_g (FE_HEEW_g - FE_snaive_g), w_g = n_g / N, exactly. The contributions of the groups add up to
   FE_HEEW - FE_snaive.
3. Random-draw share in the published HEEW (codes 1-3; NB1's per-cell TCCA labels) by length of the run of codes
   1-3, next to the injection's share at 8 % (test seeds), with counts for the candidate explanations.

Outputs (`results/nb3_injection/`): posthoc_wilcoxon_holm.csv, posthoc_decomposition.csv,
posthoc_decomposition_pooled.csv, posthoc_random_draw_share.csv, posthoc_random_draw_checks.csv,
posthoc_summary.json.

Run from the repo root: python -E -P -X utf8 tools/nb3_posthoc.py   (about 1 min)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import BN, BN_ROWS, NT, YEAR, load_energy, runs_of  # noqa: E402
import injection as inj  # noqa: E402
import versions as vs  # noqa: E402

OUT = REPO / "results" / "nb3_injection"
NB1 = REPO / "results" / "nb1_provenance"
VARS = ["E", "PV", "C", "H"]
VNAME = {"E": "Electricity", "PV": "PV", "C": "Cooling", "H": "Heat"}
METHODS = ("interp_1h", "interp_24_168_720", "random_draw")      # the groups with a C-HEEW fill (-1 cells: none)
CHECKS: dict[str, bool] = {}
T0 = time.time()


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN kept as NaN and not counted in m)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="mergesort")]
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.maximum.accumulate(adj)
    return out


# ---------------------------------------------------------------- 1. Holm
W = pd.read_csv(OUT / "test_wilcoxon.csv")
W["family"] = W.comparison + " | rate " + W.rate.map(lambda r: f"{r:g}") + " | result " + W.result + " | " + W.statistic_on
W["family_size"] = W.groupby("family").p.transform(lambda s: int(s.notna().sum()))
W["p_holm"] = W.groupby("family").p.transform(lambda s: pd.Series(holm(s.values), index=s.index))
W["reject_raw_005"] = W.p < 0.05
W["reject_holm_005"] = W.p_holm < 0.05
W.to_csv(OUT / "posthoc_wilcoxon_holm.csv", index=False)
CHECKS["holm_ge_raw"] = bool((W.p_holm.dropna() >= W.p.dropna() - 1e-15).all())
CHECKS["holm_le_1"] = bool((W.p_holm.dropna() <= 1).all())
p_floor = 2.0 / 2 ** 10                                          # exact two-sided Wilcoxon, 10 seeds, no zeros
fam = (W.groupby("family").agg(comparison=("comparison", "first"), rate=("rate", "first"), result=("result", "first"),
                               statistic_on=("statistic_on", "first"), tests=("family_size", "first"),
                               min_p=("p", "min"), min_p_holm=("p_holm", "min"),
                               raw_p_lt_005=("reject_raw_005", "sum"), holm_p_lt_005=("reject_holm_005", "sum"))
       .reset_index())
fam["smallest_possible_p_holm"] = np.minimum(1, fam.tests * p_floor)

# ---------------------------------------------------------------- 2. decomposition
FM = pd.read_csv(OUT / "test_fill_error_by_method.csv")
FE = pd.read_csv(OUT / "test_fill_error.csv")
FEB = FE[FE.result == "B"].pivot_table(index=["seed", "variable", "rate", "subset", "length_bin"], columns="cleaner",
                                       values=["FE_mean", "cells"])
rows = []
for key, d in FM.groupby(["seed", "variable", "rate", "subset", "length_bin"]):
    d = d.set_index("heew_method")
    n = d.loc[list(METHODS), "cells_result_B"].astype(float)
    N = n.sum()
    if N == 0:
        continue
    w = n / N
    fh = d.loc[list(METHODS), "FE_mean_C-HEEW"].fillna(0.0)          # empty group: weight 0
    fs = d.loc[list(METHODS), "FE_mean_C-snaive"].fillna(0.0)
    FE_h, FE_s = float((w * fh).sum()), float((w * fs).sum())
    contrib = w * (fh - fs)
    ref_h, ref_s = FEB.loc[key, ("FE_mean", "C-HEEW")], FEB.loc[key, ("FE_mean", "C-snaive")]
    ref_n = FEB.loc[key, ("cells", "C-HEEW")]
    row = dict(zip(["seed", "variable", "rate", "subset", "length_bin"], key), cells_result_B=int(N),
               FE_snaive=FE_s, FE_heew=FE_h, gap=FE_h - FE_s,
               FE_heew_star_random=FE_h - contrib["random_draw"],
               FE_heew_star_interp_24_168_720=FE_h - contrib["interp_24_168_720"],
               FE_heew_star_both=FE_h - contrib["random_draw"] - contrib["interp_24_168_720"],
               **{f"w_{m}": float(w[m]) for m in METHODS},
               **{f"contrib_{m}": float(contrib[m]) for m in METHODS},
               rebuild_err_heew=abs(FE_h - ref_h), rebuild_err_snaive=abs(FE_s - ref_s), rebuild_cells_equal=int(N) == int(ref_n))
    rows.append(row)
DEC = pd.DataFrame(rows)
DEC.to_csv(OUT / "posthoc_decomposition.csv", index=False)
CHECKS["decomposition_rebuilds_FE_C-HEEW"] = bool(DEC.rebuild_err_heew.max() < 1e-9)
CHECKS["decomposition_rebuilds_FE_C-snaive"] = bool(DEC.rebuild_err_snaive.max() < 1e-9)
CHECKS["decomposition_cells_equal_result_B"] = bool(DEC.rebuild_cells_equal.all())
CHECKS["contributions_add_to_gap"] = bool((DEC[[f"contrib_{m}" for m in METHODS]].sum(1) - DEC.gap).abs().max() < 1e-12)

g = DEC.groupby(["variable", "rate", "subset", "length_bin"])
cols = ["FE_snaive", "FE_heew", "gap", "FE_heew_star_random", "FE_heew_star_interp_24_168_720", "FE_heew_star_both",
        "w_random_draw", "w_interp_24_168_720", "contrib_interp_1h", "contrib_interp_24_168_720", "contrib_random_draw"]
DP = g[cols].mean().add_suffix("_mean").join(g[cols].std().add_suffix("_sd"))
DP["seeds"] = g.size()
DP["seeds_gap_pos"] = g.gap.apply(lambda s: int((s > 0).sum()))
for m in ("random_draw", "interp_24_168_720"):              # share of the mean gap closed by replacing group m
    DP[f"share_closed_{m}"] = DP[f"contrib_{m}_mean"] / DP.gap_mean
DP["share_closed_both"] = (DP.contrib_random_draw_mean + DP.contrib_interp_24_168_720_mean) / DP.gap_mean
DP["share_closed_interp_1h"] = DP.contrib_interp_1h_mean / DP.gap_mean
DP = DP.reset_index()
DP.to_csv(OUT / "posthoc_decomposition_pooled.csv", index=False)

# ---------------------------------------------------------------- 3. random-draw share, real data vs injection
codes = np.load(NB1 / "provenance_codes.npz")
labels = np.load(NB1 / "fill_labels.npz")
tcol = pd.read_csv(NB1 / "tcca_columns.csv")
RAW = load_energy("raw")
FL = {k: vs.load_version("flags", k) for k in VARS}


def scales(raw_b, M):                                       # NB3 FE scale (Eq. 7), same code as the NB3 generator
    v = np.where(M, raw_b, np.nan)
    d = np.abs(v[:, 168:] - v[:, :-168])
    early = (YEAR[168:] <= 2016)[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanmean(np.where(early, d, np.nan), axis=1)
        s_all = np.nanmean(d, axis=1)
    return np.where(np.isfinite(s) & (s > 0), s, np.where(np.isfinite(s_all) & (s_all > 0), s_all, np.nan))


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """Per cell of mask: the length of its run in the row (0 outside)."""
    L = np.zeros(mask.shape, dtype=np.int32)
    for i in np.flatnonzero(mask.any(1)):
        st, ln = runs_of(mask[i])
        for s, l in zip(st, ln):
            L[i, s:s + l] = l
    return L


rows_s, rows_c = [], []
for k in VARS:
    m, lab = codes[k], labels[k]
    with np.errstate(all="ignore"):
        has_scale = np.isfinite(scales(RAW[k][BN_ROWS], FL[k]["M"]))
    filled = np.isin(m, (1, 2, 3))
    CHECKS[f"{k}_filled_cells_have_labels_1_5"] = bool(((lab >= 1) & (lab <= 5))[filled].all())
    rd = lab == 5
    L = run_lengths(filled)
    lb = np.where(filled, inj.length_bin(np.maximum(L, 1)), "")
    th = tcol[tcol.variable == VNAME[k]].set_index("file").theta.reindex(BN).values
    theta0 = (th == 0)[:, None] & np.ones((1, NT), bool)
    edge = np.zeros(NT, bool); edge[:720] = True; edge[-720:] = True
    for scope, rowsel in (("all building columns", np.ones(len(BN), bool)), ("buildings with an NB3 scale", has_scale)):
        F = filled & rowsel[:, None]
        for b in (*inj.LENGTH_BINS, "all"):
            sel = F & ((lb == b) if b != "all" else True)
            n = int(sel.sum())
            rows_s.append(dict(variable=k, source="real (published, codes 1-3)", scope=scope, length_bin=b, cells=n,
                               cell_share_of_bins=n / F.sum() if F.sum() else np.nan,
                               random_draw_share=float(rd[sel].mean()) if n else np.nan))
        if scope != "all building columns":
            continue
        R = rd & F
        for c in (1, 2, 3):
            for b in (*inj.LENGTH_BINS, "all"):
                sel = F & (m == c) & ((lb == b) if b != "all" else True)
                rows_c.append(dict(variable=k, check="random-draw share by code", code=c, length_bin=b,
                                   cells=int(sel.sum()), value=float(rd[sel].mean()) if sel.any() else np.nan))
        rows_c += [
            dict(variable=k, check="filled cells in runs > 720 h (share)", value=float((L[F] > 720).mean())),
            dict(variable=k, check="random-draw cells in runs > 720 h (share of random-draw cells)",
                 value=float((L[R] > 720).mean()) if R.any() else np.nan),
            dict(variable=k, check="random-draw cells that are code 3 (share)",
                 value=float((m[R] == 3).mean()) if R.any() else np.nan),
            dict(variable=k, check="theta = 0 columns", value=int((th == 0).sum())),
            dict(variable=k, check="random-draw cells in theta = 0 columns (share)",
                 value=float(theta0[R].mean()) if R.any() else np.nan),
            dict(variable=k, check="random-draw share in theta = 0 columns",
                 value=float(rd[F & theta0].mean()) if (F & theta0).any() else np.nan),
            dict(variable=k, check="random-draw share in theta > 0 columns",
                 value=float(rd[F & ~theta0].mean()) if (F & ~theta0).any() else np.nan),
            dict(variable=k, check="random-draw cells within 720 h of the series start or end (share)",
                 value=float(edge[None, :].repeat(len(BN), 0)[R].mean()) if R.any() else np.nan),
            dict(variable=k, check="random draws that produced -1 (label 5, code 4-6; not in codes 1-3)",
                 value=int((rd & np.isin(m, (4, 5, 6))).sum())),
            dict(variable=k, check="random-draw cells, codes 1-3", value=int(R.sum())),
            dict(variable=k, check="buildings with an NB3 scale", value=int(has_scale.sum())),
        ]
        # Why no pair: TCCA fills in time order, so t - k is always present (filled) unless outside the series; a
        # random draw means t + k is still NaN (or outside) for every k. Classify each random-draw cell by its last
        # chance, t + 720: in the same run of TCCA-NaN cells (a gap >= 720 h ahead), in another TCCA-NaN cell
        # (a removal recurring 30 days later), or outside the series.
        tofill = (lab >= 1) & (lab <= 5)
        rid = np.cumsum(np.diff(np.concatenate([np.zeros((tofill.shape[0], 1), bool), tofill], 1).astype(np.int8), 1) == 1, 1)
        ii, tt = np.nonzero(R)
        t2 = tt + 720
        inside = (t2 < NT) & (tt >= 720)
        t2c = np.minimum(t2, NT - 1)
        nxt = tofill[ii, t2c] & inside
        same = nxt & (rid[ii, t2c] == rid[ii, tt])
        cls = np.select([tt < 720, t2 >= NT, same, nxt], ["series start", "series end", "same run", "another removed cell"],
                        "other")
        for c in ("same run", "another removed cell", "series end", "series start", "other"):
            rows_c.append(dict(variable=k, check=f"random-draw cells by t + 720 h: {c} (share)",
                               value=float((cls == c).mean()) if len(cls) else np.nan))
            for code in (1, 2, 3):
                sel = m[ii, tt] == code
                rows_c.append(dict(variable=k, check=f"random-draw cells by t + 720 h: {c} (share), code {code}",
                                   code=code, cells=int(sel.sum()),
                                   value=float((cls[sel] == c).mean()) if sel.any() else np.nan))
        CHECKS[f"{k}_random_draw_classification_has_no_other"] = bool((cls != "other").all())

# injection at 8 % (test seeds): share of injected cells (buildings with a scale) by method and bin, per seed
inj8 = FM[(FM.rate == 0.08) & (FM.subset == "all")]
piv = inj8.pivot_table(index=["seed", "variable", "length_bin"], columns="heew_method", values="cells", aggfunc="sum")
piv["total"] = piv.sum(1)
piv["rd_share"] = piv.random_draw / piv.total
piv["rd_share_filled"] = piv.random_draw / (piv.total - piv.deleted_minus1)
gi = piv.groupby(["variable", "length_bin"])
INJ = pd.DataFrame({"random_draw_share": gi.rd_share.mean(), "random_draw_share_sd": gi.rd_share.std(),
                    "random_draw_share_of_filled": gi.rd_share_filled.mean(), "cells_per_seed": gi.total.mean()}).reset_index()
tot = INJ[INJ.length_bin == "all"].set_index("variable").cells_per_seed
INJ["cell_share_of_bins"] = INJ.cells_per_seed / INJ.variable.map(tot)
INJ["source"] = "injection, 8 %, test seeds 0-9 (mean over seeds)"
INJ["scope"] = "buildings with an NB3 scale"
RS = pd.concat([pd.DataFrame(rows_s), INJ], ignore_index=True)
RS.to_csv(OUT / "posthoc_random_draw_share.csv", index=False)

# injected events in gaps > 720 h at 8 % (event lengths; adjacent events can merge into longer runs)
EV = pd.read_csv(OUT / "test_events.csv.gz")
EV = EV[EV.first_rate <= 0.08 + 1e-12]
for k in VARS:
    e = EV[EV.variable == k]
    rows_c.append(dict(variable=k, check="injected cells (8 %) in events > 720 h (share)",
                       value=float(e.cells[e.length > 720].sum() / e.cells.sum())))
CK = pd.DataFrame(rows_c)
CK.to_csv(OUT / "posthoc_random_draw_checks.csv", index=False)

summary = dict(script="tools/nb3_posthoc.py", label="post-hoc reporting (D39); NB3 settings unchanged (D37)",
               runtime_s=round(time.time() - T0, 1), wilcoxon_p_floor_10_seeds=p_floor,
               holm_families=fam.to_dict(orient="records"), checks=CHECKS)
(OUT / "posthoc_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
print("checks:", sum(CHECKS.values()), "/", len(CHECKS), "true;", [k for k, v in CHECKS.items() if not v])
print(fam[["family", "tests", "min_p", "min_p_holm", "raw_p_lt_005", "holm_p_lt_005"]].to_string())
print("runtime", round(time.time() - T0, 1), "s")
