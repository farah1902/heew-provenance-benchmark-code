"""D61 measures (D61 item 7) on the saved D61 predictions (tools/nb3_forecast_run.py --predict). RUN ONLY IN THE D60
SCORING PASS: an injected-cell score. Before then only --selftest runs (the measure code on synthetic arrays; no
prediction, mask or fill file is read).

Per (variable, fold, test year, horizon, model, seed, cleaner), on the injected cells of the year (truth = the raw
value; scale = the guide's Eq. 7 scale on the fold's training years, src/nb4_scoring.eval_sets):
  mase            MASE on the injected cells: per series, then the median over series; also pooled (cell mean of
                  |e| / scale); and the same for the reference input (no injection) on the same cells, and the change
  inflation_I     Eq. 8 on the injected cells the cleaner fills: MAE against the cleaner's value / MAE against the
                  truth - 1 (pooled, scaled); none for C0 and C-BDG2 (they fill nothing)
  ratio_R         Eq. 9: filled injected cells scored against the cleaner's value vs the comparison cells of the same
                  (series, month, hour) bin scored against the truth; pooled over series, w_b = filled cells. D66
                  (pre-stated 2026-12-14): the comparison cells are the eligible (M = 1, predicted) test-year cells that
                  are NOT injected and NOT changed by ANY of the five cleaners (per unit and seed; the cleaners' whole
                  outputs against ref, from the N-HiTS bundle's diffs), one set for every cleaner
  tau_b           Eq. 11 over the models: per series, the ranking by MAE against the cleaner's value vs against the
                  truth on the filled injected cells; median over series. D67: row "all_cpu" = the four CPU models
                  in every unit (primary); row "all_with_nhits" = plus N-HiTS seed 0 (Colab, D61 item 4) where its
                  inputs are complete (Electricity folds A and B, Cooling fold A seeds 0-8; V2 gates passed, every
                  input hash equal to the CPU file's)
  by gap-length bin (1, 2-3, 4-24, > 24 h: contiguous injected runs of the mask row, injection.length_bin) and, for
  C-HEEW, by fill method (cleaners.HEEW_METHODS)
  wilcoxon        across the 10 seeds (D39): per (variable, fold, year, horizon, model, measure, bin) the cleaner
                  contrasts C-HEEW - C-snaive, C-HEEW - C-lin, C-HEEW - C-BDG2, C-HEEW - C0 on the MASE against the
                  truth; Holm within (variable, fold, year, horizon, model) across contrasts and bins
  changed cells   D66: per cleaner, the cells it changes OUTSIDE the injected cells in the test years (targets = V2's
                  ok, and non-targets), and on the changed target cells with a prediction: MASE against the raw value
                  of the forecast fed the cleaner's input and of the one fed ref (changed_cells.csv)
  ref vs V2       D66 item 3: per model, the median over series of the mean |prediction(V2) - prediction(ref)| / Eq. 7
                  scale on the eligible cells (V2's own R6 fills are the only input difference; ref_vs_v2.csv)
  D69 (2026-12-15, the author; compute-driven, no score seen): every measure outside the injected cells uses the fixed
                  10 % cell sample (src/cell_sample.py), for Electricity (full-row files) and Cooling (files after D69
                  hold only the injected and sampled cells) alike: R's comparison cells = sampled, eligible (M = 1),
                  not injected, unchanged by every cleaner (D66 within the sample); the changed-cell measures on the
                  sampled changed cells; ref vs V2 on the sampled eligible cells. Counts of changed cells stay full.
                  The injected-cell measures (MASE, I, tau_b, bins, methods, Wilcoxon) use every injected cell.
Outputs: results/nb3_forecast/scores.csv, scores_seed.csv, wilcoxon.csv, changed_cells.csv, changed_cells_summary.csv,
ref_vs_v2.csv, summary.json.
Usage: python -E -P -X utf8 tools/nb3_forecast_score.py --selftest
       python -E -P -X utf8 tools/nb3_forecast_score.py --scoring-pass      (D60 only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--scoring-pass", action="store_true")
ap.add_argument("--out", default=None, help="output folder (D68: the D60 pass writes results/nb5/test/d61)")
args = ap.parse_args()

CLEANERS = ("C0", "C-lin", "C-snaive", "C-HEEW", "C-BDG2")
HEEW_METHODS = ("interp_1h", "interp_24_168_720", "random_draw", "deleted_minus1")
LENGTH_BINS = ("1", "2-3", "4-24", ">24")
CONTRASTS = (("C-HEEW", "C-snaive"), ("C-HEEW", "C-lin"), ("C-HEEW", "C-BDG2"), ("C-HEEW", "C0"))


def holm(p):
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return out
    o = ok[np.argsort(p[ok], kind="mergesort")]
    out[o] = np.maximum.accumulate(np.minimum(1.0, (len(ok) - np.arange(len(ok))) * p[o]))
    return out


def length_bin(L):
    L = np.asarray(L)
    return np.select([L == 1, L <= 3, L <= 24], LENGTH_BINS[:3], LENGTH_BINS[3])


def run_lengths(mask_row: np.ndarray) -> np.ndarray:
    """per cell of a bool row: the length of its contiguous True run (0 elsewhere)."""
    m = np.asarray(mask_row, bool)
    out = np.zeros(len(m), np.int32)
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        out[s:e] = e - s
    return out


def tau_b(x, y):
    kk = x.shape[-1]
    iu, ju = np.triu_indices(kk, 1)
    sx, sy = np.sign(x[..., iu] - x[..., ju]), np.sign(y[..., iu] - y[..., ju])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (sx * sy).sum(-1) / np.sqrt((sx != 0).sum(-1) * (sy != 0).sum(-1))


# ------------------------------------------------------------------ the measures on one (seed, cleaner) input
def measures(pred: dict, ref: dict, truth, scale, inj, fill, elig, binkey, lbin, meth=None, comp=None,
             tau_sets: dict | None = None) -> list[dict]:
    """pred, ref: {model: (n, T) float} predictions (NaN outside the eligible cells); truth (n, T) raw; scale (n,);
    inj (n, T) bool injected cells of the period; fill (n, T) the cleaner's value at the injected cells (NaN = none);
    elig (n, T) eligible cells; binkey (T,) month*24 + hour; lbin (n, T) gap-length bin label at injected cells;
    meth (n, T) C-HEEW fill method index or None; comp (n, T) the comparison cells of R (D66; default: eligible and
    not injected); tau_sets {row name: models} for tau_b (D67; default {"all": every model}). Returns rows per (model,
    subset)."""
    out = []
    okS = np.isfinite(scale) & (scale > 0)
    subsets = [("all", inj)] + [(f"bin {b}", inj & (lbin == b)) for b in LENGTH_BINS]
    if meth is not None:
        subsets += [(f"method {h}", inj & (meth == j)) for j, h in enumerate(HEEW_METHODS)]
    for model, P in pred.items():
        e = np.abs(P - truth) / scale[:, None]
        er = np.abs(ref[model] - truth) / scale[:, None]
        ef = np.abs(P - fill) / scale[:, None]
        for name, cells in subsets:
            c = cells & np.isfinite(e) & okS[:, None]
            n = c.sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                per = np.where(n > 0, np.where(c, e, 0).sum(1) / np.maximum(n, 1), np.nan)
                per_r = np.where(n > 0, np.where(c, er, 0).sum(1) / np.maximum(n, 1), np.nan)
            ok = np.isfinite(per)
            fc_ = c & np.isfinite(fill)                                 # filled injected cells
            row = dict(model=model, subset=name, series=int(ok.sum()), cells=int(c.sum()),
                       mase_median=float(np.median(per[ok])) if ok.any() else np.nan,
                       mase_pooled=float(e[c].mean()) if c.any() else np.nan,
                       ref_mase_median=float(np.median(per_r[ok])) if ok.any() else np.nan,
                       ref_mase_pooled=float(er[c].mean()) if c.any() else np.nan,
                       filled_cells=int(fc_.sum()))
            row["delta_mase_median"] = row["mase_median"] - row["ref_mase_median"]
            if fc_.any():
                row["I_pooled"] = float(ef[fc_].mean() / e[fc_].mean() - 1) if e[fc_].mean() > 0 else np.nan
                # R (Eq. 9): filled (vs fill) against the comparison cells of the bin (vs truth; D66)
                num = den = 0.0
                M = (comp if comp is not None else elig & ~inj) & np.isfinite(e) & okS[:, None]
                row["R_comparison_cells"] = int(M.sum())
                for i in np.flatnonzero(fc_.any(1)):
                    bf = np.bincount(binkey[fc_[i]], weights=ef[i, fc_[i]], minlength=288)
                    nf = np.bincount(binkey[fc_[i]], minlength=288)
                    bm = np.bincount(binkey[M[i]], weights=e[i, M[i]], minlength=288)
                    nm = np.bincount(binkey[M[i]], minlength=288)
                    k_ = (nf > 0) & (nm > 0)
                    num += bf[k_].sum()
                    den += (nf[k_] * bm[k_] / nm[k_]).sum()
                row["R_pooled"] = float(num / den) if den > 0 else np.nan
            else:
                row["I_pooled"] = row["R_pooled"] = np.nan
            out.append(row)
    # tau_b across models on the filled injected cells: ranking vs the cleaner's value against vs the truth
    for tname, models in (tau_sets or {"all": list(pred)}).items():
        if len(models) < 3:
            continue
        fc_ = inj & np.isfinite(fill) & okS[:, None]
        for m in models:
            fc_ &= np.isfinite(pred[m])
        if fc_.any():
            n = fc_.sum(1)
            X = np.stack([np.where(fc_, np.abs(pred[m] - fill), 0).sum(1) for m in models], 1)
            Y = np.stack([np.where(fc_, np.abs(pred[m] - truth), 0).sum(1) for m in models], 1)
            ok = n > 0
            t = tau_b(X[ok], Y[ok])
            out.append(dict(model=tname, subset="tau_b filled cells", series=int(ok.sum()), cells=int(fc_.sum()),
                            tau_median=float(np.nanmedian(t)), tau_mean=float(np.nanmean(t)),
                            top1_agreement=float(np.mean(np.argmin(X[ok], 1) == np.argmin(Y[ok], 1)))))
    return out


def wilcoxon_table(SS: pd.DataFrame) -> pd.DataFrame:
    """across seeds: C-HEEW - other cleaner, per (variable, fold, period, horizon, model, subset); Holm in the family
    (variable, fold, period, horizon, model)."""
    rows = []
    keys = ["variable", "fold", "period", "horizon", "model", "subset"]
    base = SS[~SS.model.str.startswith("all")]
    for kk, g in base.groupby(keys):
        piv = g.pivot_table(index="seed", columns="cleaner", values="mase_median")
        for a, b in CONTRASTS:
            if a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).dropna()
            W = p = np.nan
            if len(d) >= 5 and (d != 0).any():
                w_ = stats.wilcoxon(d.values)
                W, p = float(w_.statistic), float(w_.pvalue)
            rows.append(dict(zip(keys, kk), contrast=f"{a} - {b}", seeds=len(d),
                             median_diff=float(d.median()) if len(d) else np.nan,
                             seeds_a_lower=int((d < 0).sum()), W=W, p=p))
    W_ = pd.DataFrame(rows)
    if len(W_):
        W_["family"] = W_[["variable", "fold", "period", "horizon", "model"]].astype(str).agg(" | ".join, axis=1)
        W_["p_holm"] = W_.groupby("family").p.transform(lambda s: pd.Series(holm(s.values), index=s.index))
    return W_


# ------------------------------------------------------------------ selftest (synthetic; no file read)
def changed_measures(pred: dict, ref: dict, truth, scale, cells) -> list[dict]:
    """D66: on the changed target cells (outside the injected cells) with a prediction: MASE against the raw value of
    the forecast fed the cleaner's input (pred) and of the one fed ref; per series mean, median over series, pooled."""
    out = []
    okS = np.isfinite(scale) & (scale > 0)
    for model, P in pred.items():
        e = np.abs(P - truth) / scale[:, None]
        er = np.abs(ref[model] - truth) / scale[:, None]
        c = cells & np.isfinite(e) & np.isfinite(er) & okS[:, None]
        n = c.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per = np.where(n > 0, np.where(c, e, 0).sum(1) / np.maximum(n, 1), np.nan)
            per_r = np.where(n > 0, np.where(c, er, 0).sum(1) / np.maximum(n, 1), np.nan)
        ok = np.isfinite(per)
        row = dict(model=model, series=int(ok.sum()), cells=int(c.sum()),
                   mase_median=float(np.median(per[ok])) if ok.any() else np.nan,
                   ref_mase_median=float(np.median(per_r[ok])) if ok.any() else np.nan,
                   mase_pooled=float(e[c].mean()) if c.any() else np.nan,
                   ref_mase_pooled=float(er[c].mean()) if c.any() else np.nan)
        row["delta_mase_median"] = row["mase_median"] - row["ref_mase_median"]
        out.append(row)
    return out


def ref_v2_difference(pv2: dict, pref: dict, scale, sel) -> list[dict]:
    """D66 item 3: per model, per series the mean |pred(V2) - pred(ref)| / scale on the eligible cells; the median
    over series, the largest, and the series and cells where the two differ."""
    out = []
    okS = np.isfinite(scale) & (scale > 0)
    for model in pv2:
        d = np.abs(pv2[model] - pref[model]) / scale[:, None]
        c = sel & np.isfinite(d) & okS[:, None]
        n = c.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per = np.where(n > 0, np.where(c, d, 0).sum(1) / np.maximum(n, 1), np.nan)
        ok = np.isfinite(per)
        out.append(dict(model=model, series=int(ok.sum()), cells=int(c.sum()),
                        diff_median=float(np.median(per[ok])) if ok.any() else np.nan,
                        diff_max_series=float(np.max(per[ok])) if ok.any() else np.nan,
                        series_differing=int((per[ok] > 0).sum()), cells_differing=int((c & (d > 0)).sum())))
    return out


def selftest() -> dict:
    rng = np.random.default_rng(0)
    n, T = 6, 24 * 60
    hours = np.arange(T)
    binkey = ((hours // (24 * 30)) % 12) * 24 + hours % 24
    truth = 10 + 5 * np.sin(2 * np.pi * hours / 24)[None, :] + rng.normal(0, 1, (n, T))
    scale = np.full(n, 2.0)
    inj = np.zeros((n, T), bool)
    inj[:, 100:103] = True
    inj[:, 500:540] = True
    elig = np.ones((n, T), bool)
    fill = np.where(inj, truth + 0.5, np.nan)                   # the cleaner's value: truth + 0.5
    pred = {m: truth + rng.normal(0, s, (n, T)) for m, s in (("a", 0.5), ("b", 1.0), ("c", 2.0))}
    ref = {m: v.copy() for m, v in pred.items()}
    lbin = np.where(inj, length_bin(np.vstack([run_lengths(r) for r in inj])), "")
    rows = measures(pred, ref, truth, scale, inj, fill, elig, binkey, lbin)
    df = pd.DataFrame(rows)
    a = df[(df.model == "a") & (df.subset == "all")].iloc[0]
    checks = dict(
        delta_zero_when_ref_equals_pred=bool(abs(a.delta_mase_median) < 1e-12),
        bins_cover_injected=bool(df[(df.model == "a") & df.subset.str.startswith("bin")].cells.sum() == a.cells),
        bin_2_3_has_the_3h_gaps=bool(df[(df.model == "a") & (df.subset == "bin 2-3")].cells.iloc[0] == 3 * n),
        bin_gt24_has_the_40h_gaps=bool(df[(df.model == "a") & (df.subset == "bin >24")].cells.iloc[0] == 40 * n),
        mase_matches_direct=bool(np.isclose(a.mase_pooled, (np.abs(pred["a"] - truth)[inj] / 2.0).mean())),
        tau_is_1_for_well_separated_models=bool(df[df.model == "all"].tau_median.iloc[0] == 1.0),
        R_finite=bool(np.isfinite(a.R_pooled)), I_finite=bool(np.isfinite(a.I_pooled)))
    # I: a perfect forecast of the truth scored against a fill of truth + 0.5 gives MAE_fill / MAE_truth - 1 = +inf;
    # a forecast equal to the fill gives I = -1
    rows2 = measures({"f": fill.copy(), "g": truth + 1.0, "h": truth - 2.0}, {"f": fill.copy(), "g": truth + 1.0,
                     "h": truth - 2.0}, truth, scale, inj, np.where(inj, truth + 0.5, np.nan), elig, binkey, lbin)
    f = pd.DataFrame(rows2)
    checks["I_is_minus_1_when_forecast_equals_fill"] = bool(np.isclose(
        f[(f.model == "f") & (f.subset == "all")].I_pooled.iloc[0], -1.0))
    checks["I_for_bias_1_and_fill_bias_0.5"] = bool(np.isclose(
        f[(f.model == "g") & (f.subset == "all")].I_pooled.iloc[0], 0.5 / 1.0 - 1))
    # D67: tau_b over a named subset of the models
    rt = pd.DataFrame(measures(pred, ref, truth, scale, inj, fill, elig, binkey, lbin,
                               tau_sets={"all_cpu": ["a", "b", "c"], "two": ["a", "b"]}))
    checks["tau_sets_named_rows"] = bool((rt.model == "all_cpu").sum() == 1 and (rt.model == "two").sum() == 0
                                         and rt[rt.model == "all_cpu"].tau_median.iloc[0] == 1.0)
    # D66: R's comparison set. Corrupting model a at "changed" cells moves R with the default set, not with comp
    changed = np.zeros((n, T), bool)
    changed[:, 600:660] = True                                 # same month bins as the injected cells
    comp = elig & ~inj & ~changed
    pa = {"a": pred["a"].copy(), "b": pred["b"], "c": pred["c"]}
    pa["a"][changed] += 100.0
    rA = pd.DataFrame(measures(pa, pa, truth, scale, inj, fill, elig, binkey, lbin, comp=comp))
    rB = pd.DataFrame(measures(pred, ref, truth, scale, inj, fill, elig, binkey, lbin, comp=comp))
    rC = pd.DataFrame(measures(pa, pa, truth, scale, inj, fill, elig, binkey, lbin))
    gA = rA[(rA.model == "a") & (rA.subset == "all")].iloc[0]
    gB = rB[(rB.model == "a") & (rB.subset == "all")].iloc[0]
    gC = rC[(rC.model == "a") & (rC.subset == "all")].iloc[0]
    checks["R_comparison_set_excludes_changed_cells"] = bool(np.isclose(gA.R_pooled, gB.R_pooled)
                                                             and not np.isclose(gC.R_pooled, gB.R_pooled))
    checks["R_comparison_cells_counted"] = bool(gA.R_comparison_cells == int(comp.sum()))
    samp = rng.random((n, T)) < 0.1                            # D69: R's comparison cells within a sample
    rS = pd.DataFrame(measures(pa, pa, truth, scale, inj, fill, elig, binkey, lbin, comp=comp & samp))
    gS = rS[(rS.model == "a") & (rS.subset == "all")].iloc[0]
    checks["R_comparison_within_sample"] = bool(gS.R_comparison_cells == int((comp & samp).sum())
                                                and np.isfinite(gS.R_pooled) and gS.mase_pooled == gA.mase_pooled)
    ch = pd.DataFrame(changed_measures(pa, pred, truth, scale, changed))
    checks["changed_mase_matches_direct"] = bool(np.isclose(
        ch[ch.model == "a"].mase_pooled.iloc[0], (np.abs(pa["a"] - truth)[changed] / 2.0).mean()))
    rv = pd.DataFrame(ref_v2_difference({"a": pred["a"] + 0.4}, {"a": pred["a"]}, scale, elig))
    rv0 = pd.DataFrame(ref_v2_difference({"a": pred["a"]}, {"a": pred["a"]}, scale, elig))
    checks["ref_v2_difference"] = bool(np.isclose(rv.diff_median.iloc[0], 0.2) and rv0.diff_median.iloc[0] == 0
                                       and rv0.series_differing.iloc[0] == 0)
    # wilcoxon: C-HEEW lower than C-snaive in all 10 seeds -> p = 0.00195
    SS = pd.DataFrame([dict(variable="E", fold="A", period="2018", horizon="h1", model="lgbm_s0", subset="all",
                            seed=s, cleaner=c, mase_median=(1.0 if c == "C-HEEW" else 1.1) + 0.01 * s)
                       for s in range(10) for c in CLEANERS])
    W_ = wilcoxon_table(SS)
    checks["wilcoxon_min_p_10_seeds"] = bool(np.isclose(W_.p.min(), 0.001953125))
    checks["wilcoxon_family_size_4"] = bool(len(W_) == 4)
    return checks


if args.selftest:
    ch = selftest()
    print(json.dumps(ch, indent=1))
    assert all(ch.values()), "selftest failed"
    print("selftest passed (synthetic arrays; no D61 file read)")
    raise SystemExit(0)

# ------------------------------------------------------------------ the scoring pass (D60 only)
st = REPO / "results" / "nb4_forecast" / "deep_test" / "status.csv"
if not (args.scoring_pass and st.exists() and (pd.read_csv(st).status == "done").all()):
    raise SystemExit("D60/D64: the D61 measures are injected-cell scores; they run once, in the scoring pass after the "
                     "deep test folds (pass --scoring-pass then). Use --selftest before.")

from heew_io import BN, BN_ROWS, GRID, YEAR, load_energy  # noqa: E402
from nb4_scoring import eval_sets  # noqa: E402
import cell_sample as cs  # noqa: E402

T0 = time.time()
WORK = REPO / "data" / "interim" / "nb3_forecast"
RES = REPO / "results" / "nb3_forecast"                         # the manifests (read)
OUT = Path(args.out) if args.out else RES                         # the measures (written)
OUT.mkdir(parents=True, exist_ok=True)
MAN = json.loads((RES / "predictions_manifest.json").read_text(encoding="utf-8"))
assert MAN.get("complete"), "the D61 prediction set is not complete"
EV = pd.read_csv(REPO / "results" / "nb3_injection" / "test_events.csv.gz")
FOLD_SPEC = {"A": (2017, (2018, 2019)), "B": (2019, (2020, 2021, 2022))}
NH = json.loads((RES / "nhits_manifest.json").read_text(encoding="utf-8"))
assert NH.get("gates_passed") and not NH.get("smoke"), "the D61 N-HiTS V2 gates (tools/nb3_forecast_nhits_pull.py)"
# D67 (2026-12-15): the Colab session ended before the set was complete; N-HiTS enters where its inputs are complete:
# Electricity folds A and B, seeds 0-9; Cooling fold A, seeds 0-8 (seed 9 has C0 only); not Cooling fold B
NH_COVER = {("E", "A"): range(10), ("E", "B"): range(10), ("C", "A"): range(9)}
for (k_, f_), seeds_ in NH_COVER.items():
    need = [f"{k_}_{f_}_V2", f"{k_}_{f_}_ref"] + [f"{k_}_{f_}_s{s_}_{c_}" for s_ in seeds_ for c_ in CLEANERS]
    miss = [nm for nm in need if nm not in NH["files"]]
    assert not miss, f"D67: N-HiTS files missing {miss[:3]}"
    assert all(NH["gates"][f"{k_}_{f_}_{hz}"]["passed"] for hz in ("h1", "da")), f"D67: {k_} {f_} gate"
for nm, r in NH["files"].items():                              # N-HiTS was fed the CPU models' inputs
    assert r["input_hash"] == MAN["files"][f"{nm}.npz"]["input_hash"], f"{nm}: N-HiTS input differs from the CPU one"
MODELS_CPU = list(MAN["models"])


def nh_covered(k, fold, seed=None):
    return (k, fold) in NH_COVER and (seed is None or seed in NH_COVER[(k, fold)])


def models_for(k, fold, seed=None):
    return MODELS_CPU + (["nhits_s0"] if nh_covered(k, fold, seed) else [])


def tau_sets_for(k, fold, seed):
    t = {"all_cpu": MODELS_CPU}                                  # D67: the same four models in every unit
    if nh_covered(k, fold, seed):
        t["all_with_nhits"] = MODELS_CPU + ["nhits_s0"]
    return t


BUNDLE = REPO / "data" / "interim" / "nb3_forecast_nhits"     # the cleaners' whole outputs (D66), hash-checked
BMAN = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))


def bfile(name):
    p = BUNDLE / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == BMAN[name], f"{name} differs from the bundle manifest"
    return np.load(p)


def load_pred(k, fold, inp, nhits=True):
    a = dict(np.load(WORK / "pred" / f"{k}_{fold}_{inp}.npz"))
    if nhits:
        a.update(np.load(WORK / "pred_nhits" / f"{k}_{fold}_{inp}.npz"))
    return a


rows, crow, rvrow, missing = [], [], [], {}
for k in ("E", "C"):
    RAW_B = load_energy("raw")[k][BN_ROWS]
    refb = bfile(f"ref_{k}.npz")
    REFNAN = np.isnan(refb["x"])
    for fold, (train_end, years) in FOLD_SPEC.items():
        cz = np.load(WORK / "cells" / f"{k}_{fold}.npz")
        names, T0f, NE, sel = [str(x) for x in cz["names"]], int(cz["T0"]), int(cz["NE"]), cz["sel"]
        bc = bfile(f"cells_{k}_{fold}.npz")
        assert [str(x) for x in bc["names"]] == names and int(bc["T0"]) == T0f and int(bc["NE"]) == NE \
            and np.array_equal(bc["sel"], sel), f"{k} {fold}: the bundle's cells differ from the D61 unit"
        SAMP = cs.rows_for(fold, k, "building", names)               # D69: the fixed 10 % sample
        assert SAMP.shape == sel.shape
        rowmap = np.full(len(refb["bn_pos"]), -1)
        rowmap[bc["rows"].astype(int)] = np.arange(len(names))
        g2 = bfile(f"test_{fold}_{k}_building_V2.npz")
        assert [str(x) for x in g2["names"]] == names
        okT = g2["ok"][:, T0f:T0f + NE]                              # V2's targets in the test years
        bnpos = np.array([list(BN).index(n) for n in names])
        flat = np.full(sel.shape, -1, np.int64)
        flat[sel] = np.arange(int(sel.sum()))

        def unflat(v):
            A_ = np.full(sel.shape, np.nan)
            A_[sel] = v
            return A_

        hours = np.arange(T0f, T0f + NE)
        binkey = ((GRID.month.values[hours] - 1) * 24 + GRID.hour.values[hours]).astype(int)
        truth = np.where(sel, RAW_B[bnpos][:, T0f:T0f + NE], np.nan)
        E_ = {y: eval_sets(k, "building", years=(y,), train_end=train_end) for y in years}
        scale = E_[years[0]]["scale"][[E_[years[0]]["row"][n] for n in names]]
        refz = load_pred(k, fold, "ref", nh_covered(k, fold))
        v2z = load_pred(k, fold, "V2", nh_covered(k, fold))          # D66 item 3: V2 gate vs ref, all models
        for hz in ("h1", "da"):
            ms = [m for m in models_for(k, fold) if f"{hz}__{m}" in v2z and f"{hz}__{m}" in refz]
            for y in years:
                cy = np.isin(YEAR[hours], (y,))
                res = ref_v2_difference({m: unflat(v2z[f"{hz}__{m}"])[:, cy] for m in ms},
                                        {m: unflat(refz[f"{hz}__{m}"])[:, cy] for m in ms}, scale,
                                        (sel & SAMP)[:, cy])
                rvrow += [dict(r, variable=k, fold=fold, period=str(y), horizon=hz) for r in res]
        for seed in MAN["seeds"]:
            fz = np.load(WORK / "fills" / f"{k}_s{seed}.npz")
            ib = {int(b): i for i, b in enumerate(bnpos)}
            m_ = np.zeros(sel.shape, bool)
            fills = {c: np.full(sel.shape, np.nan) for c in CLEANERS}
            meth = np.full(sel.shape, -1, np.int8)
            keep = np.array([(int(b) in ib) and T0f <= t < T0f + NE for b, t in zip(fz["bn_row"], fz["t"])])
            r_ = np.array([ib[int(b)] for b in fz["bn_row"][keep]])
            t_ = fz["t"][keep] - T0f
            m_[r_, t_] = True
            for c in CLEANERS:
                fills[c][r_, t_] = fz[f"value_{c}"][keep]
            meth[r_, t_] = fz["heew_method"][keep]
            assert (sel | ~m_).all(), "an injected cell outside the eligible cells"
            lbin = np.where(m_, length_bin(np.vstack([run_lengths(r) for r in m_])), "")
            # D66: the cells each cleaner changes against ref (value or availability) in the test years
            dz = bfile(f"diffs_{k}_s{seed}.npz")
            chg = {}
            for c in CLEANERS:
                r, t, v = dz[f"r_{c}"].astype(int), dz[f"t_{c}"].astype(int), dz[f"v_{c}"]
                q = (rowmap[r] >= 0) & (t >= T0f) & (t < T0f + NE) & ~(np.isnan(v) & REFNAN[r, t])
                chg[c] = np.zeros(sel.shape, bool)
                chg[c][rowmap[r[q]], t[q] - T0f] = True
            comp = sel & SAMP & ~m_ & ~np.logical_or.reduce([chg[c] for c in CLEANERS])   # D66 within the D69 sample
            need = sel & (m_ | SAMP)                                  # the cells every file must predict (D69)
            for c in CLEANERS:
                MS = models_for(k, fold, seed)
                pz = load_pred(k, fold, f"s{seed}_{c}", nh_covered(k, fold, seed))
                for hz in ("h1", "da"):
                    pred = {m: unflat(pz[f"{hz}__{m}"]) for m in MS}
                    ref = {m: unflat(refz[f"{hz}__{m}"]) for m in MS}
                    for m in MODELS_CPU:                               # D69 coverage record (CPU models)
                        missing[f"{k}_{fold}_s{seed}_{c}_{hz}_{m}"] = int((need & ~np.isfinite(pred[m])).sum())
                    for y in years:
                        cy = np.isin(YEAR[hours], (y,))
                        sub = lambda a: a[:, cy]  # noqa: E731
                        res = measures({m: sub(v) for m, v in pred.items()}, {m: sub(v) for m, v in ref.items()},
                                       sub(truth), scale, sub(m_), sub(fills[c]), sub(sel), binkey[cy], sub(lbin),
                                       sub(meth) if c == "C-HEEW" else None, comp=sub(comp),
                                       tau_sets=tau_sets_for(k, fold, seed))
                        rows += [dict(r, variable=k, fold=fold, period=str(y), horizon=hz, seed=seed, cleaner=c)
                                 for r in res]
                        out_ = sub(chg[c] & ~m_)                      # changed outside the injected cells
                        cnt = dict(changed=int(out_.sum()), changed_target=int((out_ & sub(okT)).sum()),
                                   changed_not_target=int((out_ & ~sub(okT)).sum()),
                                   changed_target_eligible=int((out_ & sub(okT) & sub(sel)).sum()),
                                   changed_target_eligible_sampled=int((out_ & sub(okT) & sub(sel) & sub(SAMP)).sum()))
                        res = changed_measures({m: sub(v) for m, v in pred.items()},
                                               {m: sub(v) for m, v in ref.items()}, sub(truth), scale,
                                               out_ & sub(okT) & sub(sel) & sub(SAMP))
                        crow += [dict(r, **cnt, variable=k, fold=fold, period=str(y), horizon=hz, seed=seed,
                                      cleaner=c) for r in res]
SS = pd.DataFrame(rows)
SS.to_csv(OUT / "scores_seed.csv", index=False)
num = [c for c in SS.columns if SS[c].dtype.kind == "f"]
S = SS.groupby(["variable", "fold", "period", "horizon", "cleaner", "model", "subset"])[num].median().reset_index()
S.to_csv(OUT / "scores.csv", index=False)
W_ = wilcoxon_table(SS)
W_.to_csv(OUT / "wilcoxon.csv", index=False)
CC = pd.DataFrame(crow)
CC.to_csv(OUT / "changed_cells.csv", index=False)
numc = [c for c in CC.columns if CC[c].dtype.kind in "fi" and c != "seed"]
CC.groupby(["variable", "fold", "period", "horizon", "cleaner", "model"])[numc].median().reset_index().to_csv(
    OUT / "changed_cells_summary.csv", index=False)
RV = pd.DataFrame(rvrow)
RV.to_csv(OUT / "ref_vs_v2.csv", index=False)
(OUT / "summary.json").write_text(json.dumps(dict(tool="tools/nb3_forecast_score.py", scored=True, rows=len(SS),
                                                  changed_rows=len(CC), ref_vs_v2_rows=len(RV),
                                                  r_comparison="D66 within the D69 sample: sampled, eligible, not "
                                                               "injected, not changed by any cleaner (per unit, seed)",
                                                  d69="outside the injected cells: the fixed 10 % sample "
                                                      "(src/cell_sample.py; R, changed cells, ref vs V2)",
                                                  sample_manifest_sha256=hashlib.sha256((cs.DIR / "sample_manifest.json")
                                                                                        .read_bytes()).hexdigest(),
                                                  cpu_cells_without_prediction=int(sum(missing.values())),
                                                  cpu_cells_without_prediction_files=sorted(
                                                      kk for kk, v in missing.items() if v),
                                                  runtime_s=round(time.time() - T0, 1)), indent=1), encoding="utf-8")
print(f"D61 measures written: {len(SS)} rows")
