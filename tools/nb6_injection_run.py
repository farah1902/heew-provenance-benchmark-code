"""NB6 part (i): injection and cleaners on BDG2 (D62; guide §11; docs/transfer_protocol.md rows 1-21). RUN ONCE.

The NB3 test phase (tools/make_nb3_injection.py, sections 1-8) with the adaptations of the transfer protocol:
meter types electricity and chilled water; groups = the five sites; eligible cells = qualifying meters with M = 1 at
the hours where every qualifying meter of the site has M = 1; years 2016-2017; HEEW's Electricity / Cooling gap models;
seeds 0-9 run once; BDG2's grid for the calendar tags and for C-BDG2; scale on 2016. Everything else is NB3's code.

A unit is (seed, meter type): injection in the five sites, then per rate the five cleaners site by site (each cleaner
works per meter, so this equals cleaning the whole matrix) and the measures; holiday targeted placement at 0.5 %
(D33, frozen). Each unit is saved to data/interim/nb6_bdg2/units/<run>/s<seed>_<type>.pkl; the run resumes per unit
(the draws depend only on (seed, type, site), never on the order). When every unit is there, the pooled tables,
the Wilcoxon tests across seeds with Holm (D39) and test_summary.json go to results/nb6_bdg2/ (test_*).

Usage (repository root):
  python -E -P -X utf8 tools/nb6_injection_run.py --smoke          # seed 100, Moose only; scratch output; fixes nothing
  python -E -P -X utf8 tools/nb6_injection_run.py                  # seeds 0-9, both types (RUN ONCE)
  python -E -P -X utf8 tools/nb6_injection_run.py --report         # pool the saved units only
Threads: one (C-BDG2 workers = 1, BLAS one thread), to leave the CPU to the NB4 run.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import bdg2_io as bio  # noqa: E402
import cbdg2  # noqa: E402
import cleaners as cl  # noqa: E402
import injection as inj  # noqa: E402
from heew_io import runs_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--report", action="store_true")
ap.add_argument("--workers", type=int, default=1)
A = ap.parse_args()

RUN = "smoke" if A.smoke else "test"
SEEDS = [100] if A.smoke else list(inj.TEST_SEEDS)
SITES = ("Moose",) if A.smoke else bio.SITES
UNITS = REPO / "data" / "interim" / "nb6_bdg2" / "units" / RUN
OUT = (REPO / "data" / "interim" / "nb6_bdg2" / "smoke_out") if A.smoke else (REPO / "results" / "nb6_bdg2")
UNITS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if not A.smoke:
    assert not set(SEEDS) & set(inj.DEV_SEEDS)
    assert not (OUT / "test_summary.json").exists(), "NB6 test seeds already pooled: they are spent"
TARGETED = [("electricity", 0.005), ("chilledwater", 0.005)]       # D33 result (0.5 % for every variable), frozen
FILLERS = ("C-lin", "C-snaive", "C-HEEW")
RESULTS = {"A": (("C-lin", "C-snaive", "C-HEEW"), ("all", "1", "2-3")),
           "B": (("C-snaive", "C-HEEW"), ("all", *inj.LENGTH_BINS))}
TAGS = ("peak", "holiday", "season_edge")
assert bio.SEASON_EDGE_MONTHS == inj.SEASON_EDGE_MONTHS
T0 = time.time()


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data, gap models, eligible cells, scales
def heew_gap_models() -> tuple[dict, dict]:
    """HEEW's Electricity and Cooling gap models, recomputed with NB3's code and checked against gap_model.json."""
    from heew_io import BN_ROWS, load_energy
    raw = load_energy("raw")
    saved = {d["variable"]: d for d in json.loads((REPO / "results" / "nb3_injection" / "gap_model.json")
                                                 .read_text(encoding="utf-8"))}
    models, checks = {}, {}
    for k in ("E", "C"):
        m = inj.gap_model(raw[k][BN_ROWS])
        s = saved[k]
        checks[f"gap_model_{k}_equals_nb3"] = bool(
            round(m["p_sim"], 6) == round(s["p_sim"], 6) and m["n_building_gaps_solo"] == s["building_gaps_solo"]
            and m["n_campus_episodes"] == s["campus_episodes"] and int(m["building_lengths"].max()) == s["len_max"]
            and " ".join(map(str, m["sim_lengths"])) == s["sim_lengths"])
        models[k] = m
    return models, checks


def scales(raw: np.ndarray, M: np.ndarray, year: np.ndarray) -> np.ndarray:
    """Eq. 7 scale of the fill error (NB3's function): mean |r_t - r_{t-168}| over M = 1 pairs of 2016 (all if none)."""
    v = np.where(M, raw, np.nan)
    d = np.abs(v[:, 168:] - v[:, :-168])
    early = (year[168:] == 2016)[None, :]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanmean(np.where(early, d, np.nan), axis=1)
        s_all = np.nanmean(d, axis=1)
    return np.where(np.isfinite(s) & (s > 0), s, np.where(np.isfinite(s_all) & (s_all > 0), s_all, np.nan))


def prepare(meter: str) -> dict:
    d = bio.selected(meter, SITES)
    raw, grid = d["raw"], d["grid"]
    M = bio.truth_mask(raw, meter)
    elig, stretch_rows = {}, []
    for s in SITES:
        rows = d["rows"][s]
        magg = M[rows].all(0)
        elig[s] = (rows, M[rows] & magg[None, :])
        _, ln = runs_of(magg)
        stretch_rows.append(dict(meter=meter, site=s, members=len(rows), hours=int(magg.sum()), stretches=len(ln),
                                 stretch_len_p50=float(np.median(ln)) if len(ln) else 0.0,
                                 stretch_len_max=int(ln.max()) if len(ln) else 0, eligible_cells=int(elig[s][1].sum()),
                                 **{f"inject_cells_{r:.3f}": int(round(r * elig[s][1].sum())) for r in inj.RATES}))
    valid = bio.valid_raw(raw)
    return dict(meter=meter, names=d["names"], site=d["site"], rows=d["rows"], raw=raw, grid=grid, M=M,
                VALID=valid, elig=elig, stretches=pd.DataFrame(stretch_rows),
                scale=scales(raw, M, np.asarray(grid.year)), peak=inj.daily_peak(raw, M),
                hol=bio.holiday_hours(grid), se=bio.season_edge_hours(grid), t_ns=bio.t_ns(grid))


# ------------------------------------------------------------------ cleaners (site by site) and measures
def clean_all(D: dict, raw_inj: np.ndarray, names, timing: list, tag: str):
    """Each cleaner on each site's matrix; returns {name: (y, changed)} and C-HEEW's labels and -1 mask."""
    out, lab_all, m1_all = {}, None, None
    for name in names:
        y = np.full(raw_inj.shape, np.nan)
        ch = np.zeros(raw_inj.shape, bool)
        if name == "C-HEEW":
            lab_all = np.zeros(raw_inj.shape, np.int8)
            m1_all = np.zeros(raw_inj.shape, bool)
        for s in SITES:
            rows = D["rows"][s]
            t1 = time.time()
            x = raw_inj[rows]
            if name == "C-HEEW":
                y[rows], ch[rows], lab_all[rows], m1_all[rows] = cl.run_c_heew(x)
            elif name == "C-BDG2":                          # cleaners.run's C-BDG2 with BDG2's grid (protocol row 16)
                base = np.where(cl.valid_raw(x), x, np.nan)
                res = cbdg2.clean_matrix(base, D["meter"], t_ns=D["t_ns"], workers=A.workers)
                y[rows], ch[rows] = res["value"], res["removed"] & ~np.isnan(base)
            else:
                y[rows], ch[rows] = cl.run(name, x, D["meter"])
            timing.append(dict(step=tag, cleaner=name, site=s, seconds=round(time.time() - t1, 2)))
        out[name] = (y, ch)
    return out, lab_all, m1_all


def cell_maps(g, shape):
    lenmap = np.zeros(shape, np.int32)
    tagmap = {t: np.zeros(shape, bool) for t in TAGS}
    for row, s0, L, pk, hd, se in g[["row", "start", "length", "peak", "holiday", "season_edge"]].itertuples(index=False):
        lenmap[row, s0:s0 + L] = L
        for t, v in (("peak", pk), ("holiday", hd), ("season_edge", se)):
            if v:
                tagmap[t][row, s0:s0 + L] = True
    return lenmap, tagmap


def score(D, seed, r, g, names, placement, timing):
    """NB3's score() with BDG2's reference cells (protocol row 19) and no PV subset."""
    raw, sc, meter = D["raw"], D["scale"], D["meter"]
    mask = inj.mask_from_gaps(g, raw.shape)
    ii, tt = np.nonzero(mask)
    truth = raw[ii, tt]
    lenmap, tagmap = cell_maps(g, raw.shape)
    lbin = inj.length_bin(lenmap[ii, tt])
    tags = {t: m_[ii, tt] for t, m_ in tagmap.items()}
    ok_sc = np.isfinite(sc[ii])
    raw_inj = raw.copy()
    raw_inj[mask] = np.nan
    ref = D["VALID"] & ~mask
    ref1 = D["M"] & ~mask
    t1 = time.time()
    res, lab, minus1 = clean_all(D, raw_inj, names, timing, f"{placement}_{r}")
    fill, cov, vrr, meth = {}, [], [], None
    for name in names:
        y, changed = res[name]
        if name == "C-HEEW":
            meth = cl.heew_fill_method(lab[ii, tt], minus1[ii, tt])
        fill[name] = y[ii, tt]
        if placement == "main":
            deleted = changed & np.isnan(y)
            replaced = changed & ~np.isnan(y)
            n, n1 = int(ref.sum()), int(ref1.sum())
            c, c1 = int((changed & ref).sum()), int((changed & ref1).sum())
            vrr.append(dict(seed=seed, meter=meter, rate=r, cleaner=name, reference_cells=n, reference_M1=n1,
                            deleted=int((deleted & ref).sum()), replaced=int((replaced & ref).sum()), changed=c,
                            changed_M1=c1, VRR=c / n if n else np.nan, VRR_M1=c1 / n1 if n1 else np.nan,
                            meters_affected=int((changed & ref).any(1).sum()),
                            **{f"VRR_{s}": float((changed & ref)[D["rows"][s]].sum() / max(ref[D["rows"][s]].sum(), 1))
                               for s in SITES}))
        filled = ~np.isnan(fill[name])
        cov.append(dict(seed=seed, meter=meter, rate=r, placement=placement, cleaner=name, injected=int(mask.sum()),
                        filled=int(filled.sum()), coverage=float(filled.mean()) if len(filled) else np.nan,
                        **{f"coverage_{b}": float(filled[lbin == b].mean()) if (lbin == b).any() else np.nan
                           for b in inj.LENGTH_BINS}))
    del res, lab, minus1
    subsets = {"all": np.ones(len(truth), bool), "truth_pos": truth > 0}
    fe, fet, fem, checks = [], [], [], {}
    with np.errstate(invalid="ignore", divide="ignore"):
        err = {n: np.abs(fill[n] - truth) / sc[ii] for n in fill if n in FILLERS}
    for resn, (rnames, bins) in RESULTS.items():
        if not set(rnames) <= set(fill):
            continue
        base = ok_sc & np.logical_and.reduce([~np.isnan(fill[n]) for n in rnames])
        for sub, sm in subsets.items():
            for n in rnames:
                if placement == "main":
                    for b in bins:
                        sel = base & sm & ((lbin == b) if b != "all" else True)
                        e = err[n][sel]
                        fe.append(dict(seed=seed, meter=meter, rate=r, result=resn, subset=sub, cleaner=n, length_bin=b,
                                       cells=int(sel.sum()), FE_mean=float(e.mean()) if len(e) else np.nan,
                                       FE_median=float(np.median(e)) if len(e) else np.nan))
                for t in (TAGS if placement == "main" else ("holiday",)):
                    sel = base & sm & tags[t]
                    e = err[n][sel]
                    fet.append(dict(seed=seed, meter=meter, rate=r, placement=placement, result=resn, subset=sub,
                                    cleaner=n, tag=t, gaps=int(g[t].sum()), cells=int(sel.sum()),
                                    FE_mean=float(e.mean()) if len(e) else np.nan,
                                    FE_median=float(np.median(e)) if len(e) else np.nan))
            if resn == "B" and placement == "main" and meth is not None:
                for b in bins:
                    inb = ok_sc & sm & ((lbin == b) if b != "all" else True)
                    for mt in cl.HEEW_METHODS:
                        grp = inb & (meth == mt)
                        selb = grp & base
                        row = dict(seed=seed, meter=meter, rate=r, subset=sub, length_bin=b, heew_method=mt,
                                   cells=int(grp.sum()), share=float(grp.sum() / inb.sum()) if inb.sum() else np.nan,
                                   cells_result_B=int(selb.sum()))
                        for n in rnames:
                            e = err[n][selb]
                            row[f"FE_mean_{n}"] = float(e.mean()) if len(e) else np.nan
                            row[f"FE_median_{n}"] = float(np.median(e)) if len(e) else np.nan
                        e = err["C-snaive"][grp & ~np.isnan(fill["C-snaive"])]
                        row["FE_mean_C-snaive_group"] = float(e.mean()) if len(e) else np.nan
                        fem.append(row)
                    checks[f"s{seed}_{meter}_{r}_{sub}_{b}_methods_cover_cells"] = bool(
                        np.isin(meth[inb], cl.HEEW_METHODS).all())
    timing.append(dict(step=f"{placement}_{r}", cleaner="all+score", site="all", seconds=round(time.time() - t1, 2)))
    return cov, vrr, fe, fet, fem, checks


# ------------------------------------------------------------------ one unit
def rng_for(seed, ti, si):
    return np.random.default_rng(np.random.SeedSequence([seed, 6, ti, si]))


def run_unit(D, seed, models) -> dict:
    meter = D["meter"]
    ti = bio.TYPES.index(meter)
    model = models[bio.HEEW_VAR[meter]]
    n, nt = D["raw"].shape
    U = dict(events=[], injection=[], gap_lengths=[], hard_case=[], coverage=[], vrr=[], fe=[], fet=[], fem=[],
             targeted=[], mask_sha={}, checks={}, timing=[])
    t1 = time.time()
    full = {r: np.zeros((n, nt), bool) for r in inj.RATES}
    for s in SITES:
        si = bio.SITES.index(s)
        rows, el = D["elig"][s]
        masks, ev, info = inj.inject_nested(rng_for(seed, ti, si), el, inj.RATES, model)
        U["checks"][f"s{seed}_{meter}_{s}_nested"] = bool((masks[0.005] <= masks[0.02]).all()
                                                          and (masks[0.02] <= masks[0.08]).all())
        U["checks"][f"s{seed}_{meter}_{s}_inside_eligible"] = bool((masks[0.08] <= el).all())
        for r in inj.RATES:
            full[r][rows] |= masks[r]
            m = masks[r]
            sel_ev = [e for e in ev if e["first_rate"] <= r]
            U["injection"].append(dict(seed=seed, meter=meter, site=s, rate=r, eligible=info["eligible"],
                                       target=info["targets"][r], injected=int(m.sum()),
                                       realised_rate=m.sum() / info["eligible"] if info["eligible"] else np.nan,
                                       reached=info["reached"][r], events=len(sel_ev),
                                       simultaneous=sum(e["kind"] == "simultaneous" for e in sel_ev),
                                       redraws=max([e["redraws_so_far"] for e in sel_ev], default=0)))
        for e in ev:
            U["events"].append(dict(seed=seed, meter=meter, site=s, order=e["order"], first_rate=e["first_rate"],
                                    kind=e["kind"], meter_id=D["names"][rows[e["member"]]] if e["member"] >= 0 else "all",
                                    start_idx=e["start"], length=e["length"], cells=e["cells"],
                                    cum_cells=e["cum_cells"]))
    gaps = {}
    for r in inj.RATES:
        U["mask_sha"][f"s{seed}_{meter}_{r}"] = hashlib.sha256(np.packbits(full[r]).tobytes()).hexdigest()
        gp = inj.hard_case_tags(inj.gap_runs(full[r]), D["peak"], D["hol"], D["se"])
        gaps[r] = gp
        U["checks"][f"s{seed}_{meter}_{r}_gap_cells_equal_mask"] = bool(gp.length.sum() == full[r].sum())
        U["checks"][f"s{seed}_{meter}_{r}_gaps_rebuild_mask"] = bool(np.array_equal(inj.mask_from_gaps(gp, full[r].shape),
                                                                                    full[r]))
        for b in inj.LENGTH_BINS:
            sb = gp.length_bin == b
            U["gap_lengths"].append(dict(seed=seed, meter=meter, rate=r, length_bin=b, gaps=int(sb.sum()),
                                         cells=int(gp.length[sb].sum())))
        U["hard_case"].append(dict(seed=seed, meter=meter, rate=r, gaps=len(gp), peak=int(gp.peak.sum()),
                                   holiday=int(gp.holiday.sum()), season_edge=int(gp.season_edge.sum()),
                                   none=int((~gp.peak & ~gp.holiday & ~gp.season_edge).sum())))
    U["timing"].append(dict(step="inject", cleaner="", site="all", seconds=round(time.time() - t1, 2)))
    del full
    groups = [D["elig"][s] for s in SITES]
    for r in inj.RATES:
        g = gaps[r]
        cov, vrr, fe, fet, fem, ck = score(D, seed, r, g, cl.CLEANERS, "main", U["timing"])
        U["coverage"] += cov; U["vrr"] += vrr; U["fe"] += fe; U["fet"] += fet; U["fem"] += fem; U["checks"].update(ck)
        if (meter, r) in TARGETED:
            need = inj.HOLIDAY_GAPS_PER_SEED - int(g.holiday.sum())
            rng = np.random.default_rng(np.random.SeedSequence([seed, 6, ti, 10 + inj.RATES.index(r)]))
            base_mask = inj.mask_from_gaps(g, D["raw"].shape)
            extra, ev, info = inj.inject_targeted(rng, groups, base_mask, model, D["hol"], need)
            g2 = inj.hard_case_tags(inj.gap_runs(base_mask | extra), D["peak"], D["hol"], D["se"])
            ge = inj.gap_runs(extra)
            U["checks"][f"s{seed}_{meter}_{r}_targeted_reached"] = bool(info["reached"])
            U["checks"][f"s{seed}_{meter}_{r}_targeted_inside_eligible"] = bool(
                not (extra & base_mask).any() and all((extra[rows] <= el).all() for rows, el in groups))
            U["checks"][f"s{seed}_{meter}_{r}_targeted_own_gaps"] = bool(len(g2) == len(g) + len(ge))
            U["targeted"].append(dict(seed=seed, meter=meter, rate=r, holiday_gaps_main=int(g.holiday.sum()),
                                      needed=max(need, 0), extra_gaps=len(ge), extra_cells=int(extra.sum()),
                                      redraws=info["redraws"], holiday_gaps_targeted_matrix=int(g2.holiday.sum()),
                                      rate_targeted_matrix=(base_mask | extra).sum() / sum(el.sum() for _, el in groups)))
            cov, _, _, fet, _, _ = score(D, seed, r, g2, FILLERS, "holiday_targeted", U["timing"])
            U["coverage"] += cov; U["fet"] += fet
        log(f"seed {seed} {meter} rate {r} done; unit so far {time.time() - t1:.0f} s")
    U["timing"].append(dict(step="unit", cleaner="", site="all", seconds=round(time.time() - t1, 2)))
    return U


# ------------------------------------------------------------------ pooling, tests
def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN kept, not counted); tools/nb3_posthoc.py's function."""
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


def pool(df, keys, vals):
    g = df.groupby(keys)
    out = g[vals].agg(["mean", "std"])
    out.columns = [f"{v}_{s}" for v, s in out.columns]
    out["seeds"] = g[vals[0]].count()
    return out.reset_index()


def report(extra_checks: dict, stretches: pd.DataFrame):
    units = sorted(UNITS.glob("s*_*.pkl"))
    need = {f"s{s}_{m}.pkl" for s in SEEDS for m in bio.TYPES}
    have = {u.name for u in units}
    if need - have:
        log("report: units missing:", sorted(need - have))
        return False
    U = [pickle.loads(u.read_bytes()) for u in units if u.name in need]
    cat = {k: pd.DataFrame([row for u in U for row in u[k]]) for k in
           ("events", "injection", "gap_lengths", "hard_case", "coverage", "vrr", "fe", "fet", "fem", "targeted", "timing")}
    P = f"{RUN}_"
    cat["events"].to_csv(OUT / f"{P}events.csv.gz", index=False, compression="gzip")
    for k in ("injection", "gap_lengths", "hard_case", "coverage", "vrr", "targeted", "timing"):
        cat[k].to_csv(OUT / f"{P}{k}.csv", index=False)
    cat["fe"].to_csv(OUT / f"{P}fill_error.csv", index=False)
    cat["fet"].to_csv(OUT / f"{P}fill_error_by_tag.csv", index=False)
    cat["fem"].to_csv(OUT / f"{P}fill_error_by_method.csv", index=False)
    stretches.to_csv(OUT / f"{P}source_stretches.csv", index=False)
    FE, FET, FEM, COV, VRR, INJ = cat["fe"], cat["fet"], cat["fem"], cat["coverage"], cat["vrr"], cat["injection"]
    pool(FE, ["meter", "rate", "result", "subset", "cleaner", "length_bin"], ["FE_mean", "FE_median", "cells"]
         ).to_csv(OUT / f"{P}pooled_fill_error.csv", index=False)
    pool(FET, ["meter", "rate", "placement", "result", "subset", "cleaner", "tag"], ["FE_mean", "FE_median", "cells", "gaps"]
         ).to_csv(OUT / f"{P}pooled_fill_error_by_tag.csv", index=False)
    pool(FEM, ["meter", "rate", "subset", "length_bin", "heew_method"],
         ["share", "cells", "cells_result_B", "FE_mean_C-snaive", "FE_mean_C-HEEW", "FE_median_C-snaive",
          "FE_median_C-HEEW", "FE_mean_C-snaive_group"]).to_csv(OUT / f"{P}pooled_fill_error_by_method.csv", index=False)
    pool(COV, ["meter", "rate", "placement", "cleaner"], ["coverage", *[f"coverage_{b}" for b in inj.LENGTH_BINS],
                                                          "injected"]).to_csv(OUT / f"{P}pooled_coverage.csv", index=False)
    pool(VRR, ["meter", "rate", "cleaner"], ["VRR", "VRR_M1", "changed", "reference_cells"]
         ).to_csv(OUT / f"{P}pooled_vrr.csv", index=False)
    IV = INJ.groupby(["seed", "meter", "rate"])[["eligible", "injected"]].sum().reset_index()
    IV["realised_rate"] = IV.injected / IV.eligible
    PI = IV.groupby(["meter", "rate"]).agg(eligible=("eligible", "first"), injected_mean=("injected", "mean"),
                                           realised_rate_mean=("realised_rate", "mean"),
                                           realised_rate_sd=("realised_rate", "std"),
                                           realised_rate_min=("realised_rate", "min"),
                                           realised_rate_max=("realised_rate", "max")).reset_index()
    PI.to_csv(OUT / f"{P}pooled_injection.csv", index=False)
    rows_w = []
    for (m, r, res, sub, b), x in FE.groupby(["meter", "rate", "result", "subset", "length_bin"]):
        w = x.pivot_table(index="seed", columns="cleaner", values=["FE_mean", "FE_median"])
        for other in (("C-snaive", "C-lin") if res == "A" else ("C-snaive",)):
            for stat in ("FE_mean", "FE_median"):
                if (stat, "C-HEEW") not in w or (stat, other) not in w:
                    continue
                d = (w[(stat, "C-HEEW")] - w[(stat, other)]).dropna()
                row = dict(meter=m, rate=r, result=res, subset=sub, length_bin=b, comparison=f"C-HEEW vs {other}",
                           statistic_on=stat, seeds=len(d), mean_diff=float(d.mean()) if len(d) else np.nan,
                           median_diff=float(d.median()) if len(d) else np.nan, seeds_C_HEEW_lower=int((d < 0).sum()))
                if len(d) >= 5 and (d != 0).any():
                    s = stats.wilcoxon(d.values, alternative="two-sided")
                    row.update(W=float(s.statistic), p=float(s.pvalue))
                else:
                    row.update(W=np.nan, p=np.nan)
                rows_w.append(row)
    WX = pd.DataFrame(rows_w)
    if len(WX):
        WX["family"] = (WX.comparison + " | " + WX.meter + " | rate " + WX.rate.map(lambda r: f"{r:g}") + " | result "
                        + WX.result + " | " + WX.statistic_on)
        WX["family_size"] = WX.groupby("family").p.transform(lambda s: int(s.notna().sum()))
        WX["p_holm"] = WX.groupby("family").p.transform(lambda s: pd.Series(holm(s.values), index=s.index))
    WX.to_csv(OUT / f"{P}wilcoxon_holm.csv", index=False)
    checks = dict(extra_checks)
    for u in U:
        checks.update(u["checks"])
    main = COV[COV.placement == "main"]
    checks["C0_fills_nothing"] = bool((main[main.cleaner == "C0"].filled == 0).all())
    checks["C-BDG2_fills_nothing"] = bool((main[main.cleaner == "C-BDG2"].filled == 0).all())
    checks["fill_only_cleaners_change_no_valid_reading"] = bool((VRR[VRR.cleaner.isin(["C0", "C-lin", "C-snaive"])]
                                                                 .changed == 0).all())
    checks["C-BDG2_replaces_nothing"] = bool((VRR[VRR.cleaner == "C-BDG2"].replaced == 0).all())
    TG = cat["targeted"]
    checks["targeted_each_seed_ge_40_holiday_gaps"] = bool((TG.holiday_gaps_targeted_matrix
                                                            >= inj.HOLIDAY_GAPS_PER_SEED).all())
    checks["method_shares_add_to_1"] = bool(np.allclose(
        FEM.groupby(["seed", "meter", "rate", "subset", "length_bin"]).share.sum().dropna(), 1.0))
    T = cat["timing"]
    S = dict(notebook=f"NB6 part (i), BDG2 injection ({RUN})", decision="D62", protocol="docs/transfer_protocol.md",
             python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
             seeds_run=SEEDS, sites=list(SITES), meters=list(bio.TYPES), rates=list(inj.RATES),
             unit_seconds=T[T.step == "unit"].seconds.tolist(), report_runtime_s=round(time.time() - T0, 1),
             mask_sha256={k: v for u in U for k, v in u["mask_sha"].items()}, checks=checks,
             injection=PI.to_dict("records"), wilcoxon_tests=int(WX.p.notna().sum()) if len(WX) else 0,
             targets_not_reached=INJ[~INJ.reached][["seed", "meter", "site", "rate", "eligible", "target", "injected",
                                                    "realised_rate", "redraws"]].to_dict("records"))
    (OUT / f"{P}summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8")
    bad = {k: v for k, v in checks.items() if not v}
    log(f"report written to {OUT.relative_to(REPO)}; {len(checks)} checks, failing: {bad if bad else 'none'}")
    return not bad


# ------------------------------------------------------------------ main
log(f"NB6 part (i) {RUN}: seeds {SEEDS}, sites {list(SITES)}, workers {A.workers}")
MODELS, CK = heew_gap_models()
log("HEEW gap models:", CK)
assert all(CK.values()), CK
STRETCHES = []
for meter in bio.TYPES:
    t1 = time.time()
    D = prepare(meter)
    STRETCHES.append(D["stretches"])
    log(f"{meter}: {len(D['names'])} meters; prepared in {time.time() - t1:.0f} s;",
        D["stretches"][["site", "members", "hours", "eligible_cells"]].to_dict("records"))
    if A.report:
        continue
    for seed in SEEDS:
        f = UNITS / f"s{seed}_{meter}.pkl"
        if f.exists():
            log("unit done before:", f.name)
            continue
        U = run_unit(D, seed, MODELS)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(U))
        tmp.replace(f)
        bs = pd.DataFrame(U["timing"])
        first = bs[(bs.cleaner != "") & (bs.site == SITES[0])].seconds.sum()
        log(f"UNIT DONE {f.name}: {U['timing'][-1]['seconds']:.0f} s (cleaning, site {SITES[0]}: {first:.0f} s)")
    del D
ok = report(CK, pd.concat(STRETCHES, ignore_index=True))
log("NB6 part (i) finished" if ok else "NB6 part (i): report not written or checks failing", f"{time.time() - T0:.0f} s")
