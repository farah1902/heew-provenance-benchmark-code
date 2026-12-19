"""Generate the NB3 notebooks (injection benchmark, guide §11). Edit this file, never the notebooks.

Two phases, the same code path:
  --phase dev   notebooks/NB3_injection.ipynb: development seeds 100-104, injection in 2014-2017; the D33 holiday
                decision is computed from these seeds. Outputs dev_*. (Executed 2026-12-05 from this generator at
                commit 8fd13cd, i.e. before setting 14 was added; not re-run.)
  --phase test  notebooks/NB3_test_seeds.ipynb: test seeds 0-9, injection in 2014-2022, run ONCE with the frozen
                settings 1-14 (D36); the holiday targeted placement is the frozen D33 result, not recomputed.
                Outputs test_*, with the paired Wilcoxon tests across seeds. After it: "NB3 test seeds spent" (D37).
Measures: D31 (VRR), D32 (main results A and B; truth > 0; PV daytime; realised rates), D33 (holiday targeted
placement), D35 (one PV daytime definition), D36 setting 14 (result B split by C-HEEW fill method).

Run (from the repository root; dev about 1.5 h, test about 2.5-3 h, mostly C-BDG2):
  python -E -P -X utf8 tools/make_nb3_injection.py --phase test
  python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB3_test_seeds.ipynb --ExecutePreprocessor.timeout=21600
Needs data/versions/ from NB2 (flags, V2 r5_outlier); the test phase also needs results/nb3_injection/ from the
dev phase (pv_daytime.csv, gap_model.json, dev_holiday_decision.csv).
"""
import argparse
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=("dev", "test"), default="dev")
PHASE = ap.parse_args().phase
DEV = PHASE == "dev"
PFX = "dev" if DEV else "test"
NB_PATH = REPO / "notebooks" / ("NB3_injection.ipynb" if DEV else "NB3_test_seeds.ipynb")
cells = []

# Seed-100 mask hashes of the smoke run (commit 2add930); the development run must reproduce them.
SMOKE_MASK_SHA = {
    "E_0.005": "7188cb36f5ba9ca02215c6a0ff45918b3c546bee2bbd3597e083e6e72cecfcde",
    "E_0.02": "81446d6ad6495c420a8ecf18ece9263c26fe162594bbe6293e5ad74541a35cc7",
    "E_0.08": "722e1278ef14f2b71242f0fb0ca0351a1e859557185a60a06831f730bce1e6eb",
    "PV_0.005": "962d7c9ef69d1d94230d07895bd1158db3c989bfacfce87a0ea360c69f7e5d5a",
    "PV_0.02": "d2e7b6d63e50a9bee06344fe9046645d577155f0ff457dae5d489a19bfdc827f",
    "PV_0.08": "66ae19511c3ce8f9d22378435087414f616cb24b6d5b79f421bd1b41d35dff57",
    "C_0.005": "7eb58aacf93714f6c46fd1e6cd6503015975d8224db3d781195371c523c63c8e",
    "C_0.02": "d7bb8bab28ba7d45c7d307215c9c56d6ee1b77e1546d8a2df74f8b0189c4c28f",
    "C_0.08": "fb5b4e701d9005e67aacbfa69f015c9960a0b31ab826343adc8f04d51d7fea4f",
    "H_0.005": "c62b158c480cf083faf0810ccaa79868d4a47c093b5a4ed217dbffbda869b3df",
    "H_0.02": "40bd8eca69b878e7d97f651acab902c6ed8532dcbb74c5ce1e28fe22fb69ec5b",
    "H_0.08": "ad5b06dbab05991f5f3fd5e00fd8feccbdccb8f51065851cb2b18ed74f41e60b",
}
# D33 result (development seeds 100-104): targeted holiday placement for these (variable, rate) pairs. Frozen (D36).
HOLIDAY_TARGETED_FROZEN = [("E", 0.005), ("PV", 0.005), ("C", 0.005), ("H", 0.005)]


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n").replace("__PFX__", PFX)))


if DEV:
    md(r"""
# NB3 — Injection benchmark, development seeds 100–104

Guide §11 (injection protocol), §12 (FE, VRR), Eq. 13; D08 (test seeds run once), D14 (C-HEEW), D23 and D28 (C-BDG2,
no guard), D27 as accepted with D29 (nested masks, development years, hard-case tags), D31 (VRR), D32 (fill error: main
results A and B, truth > 0, PV daytime, realised rates), D33 (holiday tag: targeted placement rule), D35, D36.

**Scope of this run:** development seeds **100–104**, all four variables, the four communities, the rates 0.5 %, 2 %
and 8 %, the five cleaners. Development seeds inject in **2014–2017 only** (D29b). **Test seeds 0–9 are not run.**

**Outputs:** `results/nb3_injection/`: `gap_lengths.csv`, `gap_model.json`, `source_stretches.csv`, `pv_daytime.csv`,
`dev_*.csv`, `dev_events.csv.gz`, `summary.json`.
""")
else:
    md(r"""
# NB3 — Injection benchmark, test seeds 0–9 (run once)

Guide §11, §12, Eq. 13; D08 (test seeds run once), D27/D29 (design), D31 (VRR), D32 (main results A and B), D33 (holiday
targeted placement, result of the development seeds), D35 (PV daytime), **D36 (NB3 settings 1–14 frozen)**.

**Scope:** test seeds **0–9**, injection in **2014–2022**, all four variables, the four communities, the rates 0.5 %, 2 %
and 8 %, the five cleaners, with the frozen settings 1–14. The holiday targeted placement is the frozen D33 result
(0.5 % for E, PV, C and H), not recomputed from these seeds. **This notebook is run once; afterwards the test seeds are
spent (D37) and no NB3 setting may change.**

**Outputs:** `results/nb3_injection/test_*.csv`, `test_events.csv.gz`, `test_summary.json`.
""")

code(r"""
import hashlib, json, math, platform, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "heew_io.py").exists())
sys.path.insert(0, str(REPO / "src"))
from heew_io import load_energy, BN, BN_ROWS, GRID, NT, YEAR, ARCHIVE_SHA256, runs_of
import versions as vs, injection as inj, cleaners as cl

OUT = REPO / "results" / "nb3_injection"; OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time(); CHECKS = {}
PHASE = "__PHASE__"
if PHASE == "dev":
    SEEDS = list(inj.DEV_SEEDS); Y0, Y1 = inj.DEV_YEARS                      # D29b: 2014-2017
    assert not set(SEEDS) & set(inj.TEST_SEEDS)                              # D08: no test seed here
else:
    SEEDS = list(inj.TEST_SEEDS); Y0, Y1 = inj.TEST_YEARS                    # D29b: 2014-2022, run once (D08)
    assert not (OUT / "test_summary.json").exists(), "test seeds already run: they are spent (D37)"
INJ_HOURS = (YEAR >= Y0) & (YEAR <= Y1)
YEAR_SCOPES = (("2014-2022", np.ones(NT, bool)),) + ((("2014-2017", INJ_HOURS),) if PHASE == "dev" else ())
RAW = load_energy("raw")
VARS = ["E", "PV", "C", "H"]
FL = {k: vs.load_version("flags", k) for k in VARS}
R5 = {k: vs.load_version("V2", k)["r5_outlier"] for k in VARS}
HR = vs.load_version("flags", "hourly"); GBC = HR["G"] | HR["B"] | HR["C"]
RAW_B = {k: RAW[k][BN_ROWS] for k in VARS}
SMOKE_MASK_SHA = __SMOKE_MASK_SHA__
HOLIDAY_TARGETED_FROZEN = __HOLIDAY_TARGETED__
print("archive", ARCHIVE_SHA256[:12], "| phase", PHASE, "| seeds", SEEDS, "| injection years", Y0, "-", Y1)
""".replace("__PHASE__", PHASE).replace("__SMOKE_MASK_SHA__", repr(SMOKE_MASK_SHA))
     .replace("__HOLIDAY_TARGETED__", repr(HOLIDAY_TARGETED_FROZEN)))

md(r"""
## 1. Gap generator: empirical gap lengths and p_sim (D27)
A **building gap** is an interior run of raw-missing cells (empty or ≤ −0.01) between the building's first and last
valid raw reading. A **campus-wide episode** of a variable is a run of hours where ≥ 50 % of the active buildings are
raw-missing in that variable (the G rule of D15 applied to the variable). **p_sim** = campus-wide episodes /
(campus-wide episodes + building gaps that touch no campus-wide hour). A building event draws its length from the list
of solo building-gap lengths; a simultaneous event from the list of campus-wide episode lengths. The test phase checks
that the model equals the development phase's (`gap_model.json`).
""")

code(r"""
MODEL, rows_len, rows_m = {}, [], []
for k in VARS:
    m = inj.gap_model(RAW_B[k]); MODEL[k] = m
    L = m["building_lengths"]
    for length, n in zip(*np.unique(L, return_counts=True)):
        rows_len.append(dict(variable=k, kind="building", length=int(length), events=int(n)))
    for length, n in zip(*np.unique(m["sim_lengths"], return_counts=True)):
        rows_len.append(dict(variable=k, kind="simultaneous", length=int(length), events=int(n)))
    q = np.percentile(L, [50, 75, 90, 95, 99]) if len(L) else [np.nan] * 5
    lb = inj.length_bin(L)
    rows_m.append(dict(variable=k, building_gaps=m["n_building_gaps"], building_gaps_solo=m["n_building_gaps_solo"],
                       campus_episodes=m["n_campus_episodes"], p_sim=m["p_sim"],
                       sim_lengths=" ".join(map(str, m["sim_lengths"])),
                       sim_starts=" ".join(f"{GRID[s]:%Y-%m-%d %H:00}" for s in m["sim_starts"]),
                       cells_building_gaps=m["cells_building_gaps"], cells_campus_hours=m["cells_campus_hours"],
                       len_mean=float(L.mean()) if len(L) else np.nan, len_p50=q[0], len_p75=q[1], len_p90=q[2],
                       len_p95=q[3], len_p99=q[4], len_max=int(L.max()) if len(L) else 0,
                       **{f"share_gaps_{b}": float(np.mean(lb == b)) for b in inj.LENGTH_BINS},
                       **{f"share_cells_{b}": float(L[lb == b].sum() / L.sum()) for b in inj.LENGTH_BINS}))
GL = pd.DataFrame(rows_len)
GM = pd.DataFrame(rows_m)
GM_JSON = GM.round(6).to_json(orient="records", indent=1)
if PHASE == "dev":
    GL.to_csv(OUT / "gap_lengths.csv", index=False)
    (OUT / "gap_model.json").write_text(GM_JSON, encoding="utf-8")
else:
    CHECKS["gap_model_equals_dev_phase"] = (OUT / "gap_model.json").read_text(encoding="utf-8") == GM_JSON
GM.drop(columns=["sim_starts"]).round(4).T
""")

md(r"""
## 2. Source stretches and eligible cells (guide §11; D27, D29b)
Target groups: the four communities CN01–CN04. A **source stretch** is a maximal run of hours with Magg = 1 for the
community. **Eligible cells**: members with M = 1 in those hours, restricted to the injection years of the phase.
""")

code(r"""
rows_s, ELIG = [], {}
for k in VARS:
    f = FL[k]
    for g in ["Total", *inj.GROUPS]:
        j = vs.AGGS.index(g); rows = vs.aggregate_rows(g, f["EX"]); mg = f["Magg"][j]
        el = inj.eligible_cells(f["M"], mg, rows)
        el_ph = el & INJ_HOURS[None, :]
        if g != "Total":
            ELIG[(k, g)] = (rows, el_ph)
        st, ln = runs_of(mg & INJ_HOURS)
        r = {"variable": k, "group": g, "members": len(rows), "stretches___PFX__": len(ln),
             "hours___PFX__": int((mg & INJ_HOURS).sum()), "hours_all_years": int(mg.sum()),
             "stretch_len_p50___PFX__": float(np.median(ln)) if len(ln) else 0,
             "stretch_len_max___PFX__": int(ln.max()) if len(ln) else 0,
             "hours___PFX___in_stretches_ge_24h": int(ln[ln >= 24].sum()), "eligible_cells___PFX__": int(el_ph.sum()),
             "eligible_cells_all_years": int(el.sum())}
        for rate in inj.RATES:
            r[f"inject_cells___PFX___{rate:.3f}"] = int(round(rate * el_ph.sum()))
        rows_s.append(r)
SS = pd.DataFrame(rows_s)
SS.to_csv(OUT / ("source_stretches.csv" if PHASE == "dev" else "test_source_stretches.csv"), index=False)
CHECKS["communities_partition_region"] = bool(sum(len(vs.MEMBER_ROWS[g]) for g in inj.GROUPS) == len(vs.MEMBER_ROWS["Total"]))
SS[SS.group != "Total"].groupby("variable")[["hours___PFX__", "eligible_cells___PFX__"] + [c for c in SS if c.startswith("inject_cells")]].sum()
""")

md(r"""
## 3. Reference cells (VRR, D31), PV daytime (D32, D35), scales (Eq. 7), hard-case calendars (D29c)
- **Reference cells** (D31): M = 1 or code 3, minus R5 cells, minus G, B and C hours; in each run also minus the
  injected cells. Split into the M = 1 part and the code-3 part.
- **PV daytime** (D35): the (month, hour) pairs where ≥ 50 % of the M = 1 PV cells of 2014–2016 are > 0. The dev phase
  writes `pv_daytime.csv`; the test phase checks its recomputation against that file.
- **Scale** of FE (Eq. 7, 13): mean |r_t − r_{t−168}| over the building's M = 1 pairs in 2014–2016 (all years if none).
""")

code(r"""
REF, REF_M1, REF_C3 = {}, {}, {}
for k in VARS:
    REF[k] = vs.reference_cells(FL[k]["M"], FL[k]["m"], R5[k], GBC)
    REF_M1[k] = REF[k] & FL[k]["M"]; REF_C3[k] = REF[k] & (FL[k]["m"] == 3)
    CHECKS[f"{k}_reference_is_M1_plus_code3"] = bool((REF_M1[k] | REF_C3[k]).sum() == REF[k].sum() and not (REF_M1[k] & REF_C3[k]).any())

sel = FL["PV"]["M"] & (YEAR <= 2016)[None, :]
pos = (RAW_B["PV"] > 0) & sel
hh, mm = np.asarray(GRID.hour), np.asarray(GRID.month)
share = np.full((12, 24), np.nan)
for mo in range(1, 13):
    for h in range(24):
        t = (mm == mo) & (hh == h)
        n = sel[:, t].sum()
        share[mo - 1, h] = pos[:, t].sum() / n if n else np.nan
DAY_MH = share >= 0.5
DAY = DAY_MH[mm - 1, hh]
PVD = pd.DataFrame([dict(month=mo, hour=h, share_positive=share[mo - 1, h], daytime=bool(DAY_MH[mo - 1, h]))
                    for mo in range(1, 13) for h in range(24)])
if PHASE == "dev":
    PVD.to_csv(OUT / "pv_daytime.csv", index=False)
else:
    CHECKS["pv_daytime_equals_D35_file"] = bool((pd.read_csv(OUT / "pv_daytime.csv").daytime.values == PVD.daytime.values).all())
print("PV daytime hours per day, by month:", DAY_MH.sum(1).tolist(), "| share of all hours:", round(DAY.mean(), 4))

def scales(raw_b, M):
    v = np.where(M, raw_b, np.nan)
    d = np.abs(v[:, 168:] - v[:, :-168])
    early = (YEAR[168:] <= 2016)[None, :]
    with warnings.catch_warnings():                  # buildings without M = 1 pairs: NaN scale, no fill error
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanmean(np.where(early, d, np.nan), axis=1)
        s_all = np.nanmean(d, axis=1)
    return np.where(np.isfinite(s) & (s > 0), s, np.where(np.isfinite(s_all) & (s_all > 0), s_all, np.nan))

with np.errstate(all="ignore"):
    SCALE = {k: scales(RAW_B[k], FL[k]["M"]) for k in VARS}
HOL, SE = inj.holiday_hours(), inj.season_edge_hours()
PEAK = {k: inj.daily_peak(RAW_B[k], FL[k]["M"]) for k in VARS}
pd.DataFrame([dict(variable=k, reference_cells=int(REF[k].sum()), M1=int(REF_M1[k].sum()), code3=int(REF_C3[k].sum()),
                   buildings_with_scale=int(np.isfinite(SCALE[k]).sum())) for k in VARS])
""")

md(r"""
## 4. Injection (D27, D29a)
Per seed, variable and community, a NumPy generator seeded with (seed, variable, community) draws one event sequence
until 8 % of the eligible cells are injected; the 0.5 % and 2 % masks are its shortest prefixes that reach their
targets (0.5 % ⊂ 2 % ⊂ 8 %). A **gap** is one contiguous injected run in one building column, tagged peak, holiday and
season edge. The realised rate (injected / eligible) is reported next to the nominal one (D32). In the dev phase,
seed 100 must reproduce the smoke run's masks (commit 2add930).
""")

code(r"""
def rng_for(seed, k, g):
    return np.random.default_rng(np.random.SeedSequence([seed, VARS.index(k), inj.GROUPS.index(g)]))

GAPS, EV, rows_i, rows_gl, rows_hc, MASK_SHA = {}, [], [], [], [], {}
for seed in SEEDS:
    t1 = time.time()
    for k in VARS:
        full = {r: np.zeros((len(BN), NT), bool) for r in inj.RATES}
        for g in inj.GROUPS:
            rows, el = ELIG[(k, g)]
            masks, ev, info = inj.inject_nested(rng_for(seed, k, g), el, inj.RATES, MODEL[k])
            CHECKS[f"s{seed}_{k}_{g}_nested"] = bool((masks[0.005] <= masks[0.02]).all() and (masks[0.02] <= masks[0.08]).all())
            CHECKS[f"s{seed}_{k}_{g}_inside_eligible_and_years"] = bool((masks[0.08] <= el).all() and not masks[0.08][:, ~INJ_HOURS].any())
            for r in inj.RATES:
                full[r][rows] |= masks[r]
                m = masks[r]; sel_ev = [e for e in ev if e["first_rate"] <= r]
                rows_i.append(dict(seed=seed, variable=k, group=g, rate=r, eligible=info["eligible"],
                                   target=info["targets"][r], injected=int(m.sum()),
                                   realised_rate=m.sum() / info["eligible"] if info["eligible"] else np.nan,
                                   reached=info["reached"][r], events=len(sel_ev),
                                   simultaneous=sum(e["kind"] == "simultaneous" for e in sel_ev),
                                   redraws=max([e["redraws_so_far"] for e in sel_ev], default=0)))
            for e in ev:                                     # the test phase drops the 'start' text (file size)
                EV.append(dict(seed=seed, variable=k, group=g, order=e["order"], first_rate=e["first_rate"], kind=e["kind"],
                               building=BN[rows[e["member"]]] if e["member"] >= 0 else "all",
                               **({"start": GRID[e["start"]].strftime("%Y-%m-%d %H:00")} if PHASE == "dev" else {}),
                               start_idx=e["start"], length=e["length"], cells=e["cells"], cum_cells=e["cum_cells"]))
        for r in inj.RATES:
            MASK_SHA[f"s{seed}_{k}_{r}"] = hashlib.sha256(np.packbits(full[r]).tobytes()).hexdigest()
            gp = inj.hard_case_tags(inj.gap_runs(full[r]), PEAK[k], HOL, SE)
            GAPS[(seed, k, r)] = gp
            CHECKS[f"s{seed}_{k}_{r}_gap_cells_equal_mask"] = bool(gp.length.sum() == full[r].sum())
            CHECKS[f"s{seed}_{k}_{r}_gaps_rebuild_mask"] = bool(np.array_equal(inj.mask_from_gaps(gp, full[r].shape), full[r]))
            for b in inj.LENGTH_BINS:
                sb = gp.length_bin == b
                rows_gl.append(dict(seed=seed, variable=k, rate=r, length_bin=b, gaps=int(sb.sum()), cells=int(gp.length[sb].sum())))
            rows_hc.append(dict(seed=seed, variable=k, rate=r, gaps=len(gp), peak=int(gp.peak.sum()), holiday=int(gp.holiday.sum()),
                                season_edge=int(gp.season_edge.sum()), none=int((~gp.peak & ~gp.holiday & ~gp.season_edge).sum())))
        del full
    print("seed", seed, "injected in", round(time.time() - t1), "s", flush=True)
if PHASE == "dev":
    for key, h in SMOKE_MASK_SHA.items():
        CHECKS[f"s100_{key}_reproduces_smoke_run"] = MASK_SHA[f"s100_{key}"] == h
pd.DataFrame(EV).to_csv(OUT / "__PFX___events.csv.gz", index=False, compression="gzip")
INJ = pd.DataFrame(rows_i); INJ.to_csv(OUT / "__PFX___injection.csv", index=False)
pd.DataFrame(rows_gl).to_csv(OUT / "__PFX___gap_lengths.csv", index=False)
HC = pd.DataFrame(rows_hc); HC.to_csv(OUT / "__PFX___hard_case_counts.csv", index=False)
NOT_REACHED = INJ[~INJ.reached][["seed", "variable", "group", "rate", "eligible", "target", "injected", "realised_rate", "redraws"]]
if PHASE == "dev":
    CHECKS["all_targets_reached"] = bool(INJ.reached.all())
else:   # frozen redraw limit (D36): a group can stop short on 2014-2022; reported, not a failure (dry run, D36)
    print("targets not reached (redraw limit; realised rate reported):", len(NOT_REACHED))
    print(NOT_REACHED.to_string(index=False))
IV = INJ.groupby(["seed", "variable", "rate"])[["eligible", "injected"]].sum().reset_index()
IV["realised_rate"] = IV.injected / IV.eligible
PI = IV.groupby(["variable", "rate"]).agg(eligible=("eligible", "first"), injected_mean=("injected", "mean"),
                                          realised_rate_mean=("realised_rate", "mean"), realised_rate_sd=("realised_rate", "std"),
                                          realised_rate_min=("realised_rate", "min"), realised_rate_max=("realised_rate", "max")).reset_index()
PI.to_csv(OUT / "__PFX___pooled_injection.csv", index=False)
PI
""")

md(r"""
## 5. Holiday tag: targeted placement (D33)
Dev phase: pool the holiday-tagged gaps over the five development seeds; a (variable, rate) pair with fewer than 200
gets targeted placement for the holiday tag only. Test phase: the pairs are the frozen dev-phase result (0.5 % for
E, PV, C and H; D33, D36); the test seeds' own counts are shown for information only. For each such pair and seed,
extra building gaps covering a holiday hour are added to a copy of the main mask until the seed has 40 holiday gaps;
the copy is used only for the holiday tag's fill error and gap count.
""")

code(r"""
HD = HC.groupby(["variable", "rate"])[["gaps", "peak", "holiday", "season_edge"]].sum().reset_index()
HD["holiday_pooled_ge_200"] = HD.holiday >= inj.HOLIDAY_GAPS_POOLED_MIN
if PHASE == "dev":
    HD["targeted_placement"] = ~HD.holiday_pooled_ge_200
    HD.to_csv(OUT / "dev_holiday_decision.csv", index=False)
    TARGETED = [(k, r) for k, r, t in HD[["variable", "rate", "targeted_placement"]].itertuples(index=False) if t]
else:
    TARGETED = [tuple(x) for x in HOLIDAY_TARGETED_FROZEN]
    dd = pd.read_csv(OUT / "dev_holiday_decision.csv")
    CHECKS["holiday_targeting_is_frozen_D33_result"] = sorted(TARGETED) == sorted(
        (k, r) for k, r, t in dd[["variable", "rate", "targeted_placement"]].itertuples(index=False) if t)
    HD["targeted_placement"] = [(k, r) in TARGETED for k, r in HD[["variable", "rate"]].itertuples(index=False)]
    HD.to_csv(OUT / "test_holiday_counts.csv", index=False)
print("targeted placement for the holiday tag:", TARGETED or "none")
HD
""")

md(r"""
## 6. Cleaners and measures, per seed (guide §11; Eq. 13; D29d, D31, D32, D36)
Each cleaner runs on the whole raw building matrix of the variable (2014–2022) with the injected cells emptied.
- **Fill error** FE = |filled − true| / scale (Eq. 13). **Main result A**: C-lin, C-snaive and C-HEEW on the cells all
  three filled (bins 1 h, 2–3 h). **Main result B**: C-snaive and C-HEEW on the cells both filled (bins 1, 2–3, 4–24,
  > 24 h). Buildings with a scale only. Each on all cells, truth > 0, and for PV daytime cells.
- **Result B by C-HEEW fill method** (setting 14, D36): each injected cell (building with a scale) gets C-HEEW's fill
  method: interpolated ±1 h, interpolated ±24/168/720 h, random draw, or −1 (deleted). Per bin: the share of the
  cells in each group, and FE of C-snaive and C-HEEW on the result-B cells of the group (−1 cells have no C-HEEW fill).
- **VRR** (D31): the share of reference cells (not injected) that the cleaner deletes or replaces; total, M = 1 and
  code 3. Every cleaner.
- **Holiday, targeted** (D33): the filling cleaners also run on the main mask plus the extra holiday gaps; FE on the
  holiday-tagged gaps of that matrix.
""")

code(r"""
FILLERS = ("C-lin", "C-snaive", "C-HEEW")
RESULTS = {"A": (("C-lin", "C-snaive", "C-HEEW"), ("all", "1", "2-3")),
           "B": (("C-snaive", "C-HEEW"), ("all", *inj.LENGTH_BINS))}
TAGS = ("peak", "holiday", "season_edge")

def cell_maps(g, shape):
    lenmap = np.zeros(shape, np.int32); tagmap = {t: np.zeros(shape, bool) for t in TAGS}
    for row, s0, L, pk, hd, se in g[["row", "start", "length", "peak", "holiday", "season_edge"]].itertuples(index=False):
        lenmap[row, s0:s0 + L] = L
        for t, v in (("peak", pk), ("holiday", hd), ("season_edge", se)):
            if v:
                tagmap[t][row, s0:s0 + L] = True
    return lenmap, tagmap

def score(seed, k, r, g, names, placement):
    raw_b, M, sc = RAW_B[k], FL[k]["M"], SCALE[k]
    mask = inj.mask_from_gaps(g, raw_b.shape)
    ii, tt = np.nonzero(mask)
    truth = raw_b[ii, tt]
    lenmap, tagmap = cell_maps(g, raw_b.shape)
    lbin = inj.length_bin(lenmap[ii, tt]); tags = {t: m_[ii, tt] for t, m_ in tagmap.items()}
    ok_sc = np.isfinite(sc[ii])
    raw_inj = raw_b.copy(); raw_inj[mask] = np.nan
    ref = REF[k] & ~mask
    fill, cov, vrr, meth = {}, [], [], None
    for name in names:
        t1 = time.time()
        if name == "C-HEEW":
            y, changed, lab, minus1 = cl.run_c_heew(raw_inj)
            meth = cl.heew_fill_method(lab[ii, tt], minus1[ii, tt])
            del lab, minus1
        else:
            y, changed = cl.run(name, raw_inj, k)
        fill[name] = y[ii, tt]
        if placement == "main":
            deleted = changed & np.isnan(y); replaced = changed & ~np.isnan(y)
            for years, st in YEAR_SCOPES:
                rf = ref & st[None, :]; r1 = rf & REF_M1[k]; r3 = rf & REF_C3[k]
                n, n1, n3 = int(rf.sum()), int(r1.sum()), int(r3.sum())
                c, c1, c3 = int((changed & rf).sum()), int((changed & r1).sum()), int((changed & r3).sum())
                vrr.append(dict(seed=seed, variable=k, rate=r, cleaner=name, years=years, reference_cells=n,
                                reference_M1=n1, reference_code3=n3, deleted=int((deleted & rf).sum()),
                                replaced=int((replaced & rf).sum()), changed=c, changed_M1=c1, changed_code3=c3,
                                VRR=c / n if n else np.nan, VRR_M1=c1 / n1 if n1 else np.nan, VRR_code3=c3 / n3 if n3 else np.nan,
                                buildings_affected=int((changed & rf).any(1).sum())))
            del deleted, replaced
        filled = ~np.isnan(fill[name])
        cov.append(dict(seed=seed, variable=k, rate=r, placement=placement, cleaner=name, injected=int(mask.sum()),
                        filled=int(filled.sum()), coverage=float(filled.mean()) if len(filled) else np.nan,
                        **{f"coverage_{b}": float(filled[lbin == b].mean()) if (lbin == b).any() else np.nan for b in inj.LENGTH_BINS},
                        runtime_s=round(time.time() - t1, 1)))
        del y, changed
    subsets = {"all": np.ones(len(truth), bool), "truth_pos": truth > 0}
    if k == "PV":
        subsets["daytime"] = DAY[tt]
    fe, fet, fem = [], [], []
    with np.errstate(invalid="ignore"):
        err = {n: np.abs(fill[n] - truth) / sc[ii] for n in fill if n in FILLERS}
    for res, (rnames, bins) in RESULTS.items():
        if not set(rnames) <= set(fill):
            continue
        base = ok_sc & np.logical_and.reduce([~np.isnan(fill[n]) for n in rnames])
        for sub, sm in subsets.items():
            for n in rnames:
                if placement == "main":
                    for b in bins:
                        sel = base & sm & ((lbin == b) if b != "all" else True)
                        e = err[n][sel]
                        fe.append(dict(seed=seed, variable=k, rate=r, result=res, subset=sub, cleaner=n, length_bin=b,
                                       cells=int(sel.sum()), FE_mean=float(e.mean()) if len(e) else np.nan,
                                       FE_median=float(np.median(e)) if len(e) else np.nan))
                for t in (TAGS if placement == "main" else ("holiday",)):
                    sel = base & sm & tags[t]
                    e = err[n][sel]
                    fet.append(dict(seed=seed, variable=k, rate=r, placement=placement, result=res, subset=sub, cleaner=n,
                                    tag=t, gaps=int(g[t].sum()), cells=int(sel.sum()),
                                    FE_mean=float(e.mean()) if len(e) else np.nan,
                                    FE_median=float(np.median(e)) if len(e) else np.nan))
            if res == "B" and placement == "main" and meth is not None:
                for b in bins:
                    inb = ok_sc & sm & ((lbin == b) if b != "all" else True)
                    for mt in cl.HEEW_METHODS:
                        grp = inb & (meth == mt)
                        selb = grp & base
                        row = dict(seed=seed, variable=k, rate=r, subset=sub, length_bin=b, heew_method=mt,
                                   cells=int(grp.sum()), share=float(grp.sum() / inb.sum()) if inb.sum() else np.nan,
                                   cells_result_B=int(selb.sum()))
                        for n in rnames:
                            e = err[n][selb]
                            row[f"FE_mean_{n}"] = float(e.mean()) if len(e) else np.nan
                            row[f"FE_median_{n}"] = float(np.median(e)) if len(e) else np.nan
                        e = err["C-snaive"][grp & ~np.isnan(fill["C-snaive"])]          # C-snaive on the whole group
                        row["FE_mean_C-snaive_group"] = float(e.mean()) if len(e) else np.nan
                        fem.append(row)
                    CHECKS[f"s{seed}_{k}_{r}_{sub}_{b}_methods_cover_cells"] = bool(np.isin(meth[inb], cl.HEEW_METHODS).all())
    return cov, vrr, fe, fet, fem
""")

code(r"""
R_COV, R_VRR, R_FE, R_FET, R_FEM, R_TGT = [], [], [], [], [], []
for seed in SEEDS:
    t_seed = time.time()
    for k in VARS:
        for r in inj.RATES:
            g = GAPS[(seed, k, r)]
            cov, vrr, fe, fet, fem = score(seed, k, r, g, cl.CLEANERS, "main")
            R_COV += cov; R_VRR += vrr; R_FE += fe; R_FET += fet; R_FEM += fem
            if (k, r) in TARGETED:
                need = inj.HOLIDAY_GAPS_PER_SEED - int(g.holiday.sum())
                rng = np.random.default_rng(np.random.SeedSequence([seed, VARS.index(k), 10 + inj.RATES.index(r)]))
                base_mask = inj.mask_from_gaps(g, RAW_B[k].shape)
                extra, ev, info = inj.inject_targeted(rng, [ELIG[(k, gg)] for gg in inj.GROUPS], base_mask, MODEL[k], HOL, need)
                g2 = inj.hard_case_tags(inj.gap_runs(base_mask | extra), PEAK[k], HOL, SE)
                ge = inj.gap_runs(extra)
                CHECKS[f"s{seed}_{k}_{r}_targeted_reached"] = bool(info["reached"])
                CHECKS[f"s{seed}_{k}_{r}_targeted_inside_eligible_years"] = bool(
                    not extra[:, ~INJ_HOURS].any() and not (extra & base_mask).any()
                    and all((extra[rows] <= el).all() for rows, el in (ELIG[(k, gg)] for gg in inj.GROUPS)))
                CHECKS[f"s{seed}_{k}_{r}_targeted_own_gaps"] = bool(len(g2) == len(g) + len(ge))
                R_TGT.append(dict(seed=seed, variable=k, rate=r, holiday_gaps_main=int(g.holiday.sum()), needed=max(need, 0),
                                  extra_gaps=len(ge), extra_cells=int(extra.sum()), redraws=info["redraws"],
                                  holiday_gaps_targeted_matrix=int(g2.holiday.sum()),
                                  rate_targeted_matrix=(base_mask | extra).sum() / sum(ELIG[(k, gg)][1].sum() for gg in inj.GROUPS)))
                cov, _, _, fet, _ = score(seed, k, r, g2, FILLERS, "holiday_targeted")
                R_COV += cov; R_FET += fet
            print(seed, k, r, "done", flush=True)
    print("seed", seed, "cleaned and scored in", round(time.time() - t_seed), "s", flush=True)
COV = pd.DataFrame(R_COV); COV.to_csv(OUT / "__PFX___coverage.csv", index=False)
VRR = pd.DataFrame(R_VRR); VRR.to_csv(OUT / "__PFX___vrr.csv", index=False)
FE = pd.DataFrame(R_FE); FE.to_csv(OUT / "__PFX___fill_error.csv", index=False)
FET = pd.DataFrame(R_FET); FET.to_csv(OUT / "__PFX___fill_error_by_tag.csv", index=False)
FEM = pd.DataFrame(R_FEM); FEM.to_csv(OUT / "__PFX___fill_error_by_method.csv", index=False)
TGT = pd.DataFrame(R_TGT, columns=["seed", "variable", "rate", "holiday_gaps_main", "needed", "extra_gaps", "extra_cells",
                                   "redraws", "holiday_gaps_targeted_matrix", "rate_targeted_matrix"])
TGT.to_csv(OUT / "__PFX___holiday_targeted.csv", index=False)
main = COV[COV.placement == "main"]
CHECKS["C0_fills_nothing"] = bool((main[main.cleaner == "C0"].filled == 0).all())
CHECKS["C-BDG2_fills_nothing"] = bool((main[main.cleaner == "C-BDG2"].filled == 0).all())
CHECKS["fill_only_cleaners_change_no_valid_reading"] = bool((VRR[VRR.cleaner.isin(["C0", "C-lin", "C-snaive"])].changed == 0).all())
CHECKS["C-BDG2_replaces_nothing"] = bool((VRR[VRR.cleaner == "C-BDG2"].replaced == 0).all())
CHECKS["VRR_split_adds_up"] = bool((VRR.changed == VRR.changed_M1 + VRR.changed_code3).all())
CHECKS["targeted_each_seed_ge_40_holiday_gaps"] = bool((TGT.holiday_gaps_targeted_matrix >= inj.HOLIDAY_GAPS_PER_SEED).all())
CHECKS["method_shares_add_to_1"] = bool(np.allclose(FEM.groupby(["seed", "variable", "rate", "subset", "length_bin"]).share.sum().dropna(), 1.0))
print("runtime so far", round(time.time() - T0), "s")
""")

md(r"""
## 7. Pooled over the seeds (mean and s.d.)
The per-seed value is computed first (FE mean and median over the cells of that seed); the tables give the mean and
the sample s.d. over the seeds, and the number of seeds with cells.
""")

code(r"""
def pool(df, keys, vals):
    g = df.groupby(keys)
    out = g[vals].agg(["mean", "std"])
    out.columns = [f"{v}_{s}" for v, s in out.columns]
    out["seeds"] = g[vals[0]].count()
    return out.reset_index()

PFE = pool(FE, ["variable", "rate", "result", "subset", "cleaner", "length_bin"], ["FE_mean", "FE_median", "cells"])
PFE.to_csv(OUT / "__PFX___pooled_fill_error.csv", index=False)
PFET = pool(FET, ["variable", "rate", "placement", "result", "subset", "cleaner", "tag"], ["FE_mean", "FE_median", "cells", "gaps"])
PFET.to_csv(OUT / "__PFX___pooled_fill_error_by_tag.csv", index=False)
PFEM = pool(FEM, ["variable", "rate", "subset", "length_bin", "heew_method"],
            ["share", "cells", "cells_result_B", "FE_mean_C-snaive", "FE_mean_C-HEEW", "FE_median_C-snaive", "FE_median_C-HEEW",
             "FE_mean_C-snaive_group"])
PFEM.to_csv(OUT / "__PFX___pooled_fill_error_by_method.csv", index=False)
PCOV = pool(COV, ["variable", "rate", "placement", "cleaner"], ["coverage", *[f"coverage_{b}" for b in inj.LENGTH_BINS], "injected"])
PCOV.to_csv(OUT / "__PFX___pooled_coverage.csv", index=False)
PVRR = pool(VRR, ["variable", "rate", "cleaner", "years"], ["VRR", "VRR_M1", "VRR_code3", "changed", "reference_cells"])
PVRR.to_csv(OUT / "__PFX___pooled_vrr.csv", index=False)

def pm(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}" if np.isfinite(m) else "–"

for res in ("A", "B"):
    x = PFE[(PFE.rate == 0.08) & (PFE.result == res)]
    x = x.assign(cell=[pm(a, b) for a, b in zip(x.FE_mean_mean, x.FE_mean_std)])
    print(f"\nMain result {res}, 8 %, FE mean (mean ± s.d. over seeds)")
    print(x.pivot_table(index=["variable", "subset", "length_bin"], columns="cleaner", values="cell", aggfunc="first").to_string())
x = PVRR[PVRR.years == "2014-2022"]
x = x.assign(cell=[f"{a:.5f} / {b:.5f} / {c:.4f}" for a, b, c in zip(x.VRR_mean, x.VRR_M1_mean, x.VRR_code3_mean)])
print("\nVRR, all years, mean over seeds (total / M = 1 / code 3)")
print(x.pivot_table(index=["variable", "rate"], columns="cleaner", values="cell", aggfunc="first").to_string())
""")

md(r"""
## 8. Paired Wilcoxon tests across seeds
For each variable × rate × result × cell subset × length bin: the per-seed FE mean (and FE median) of C-HEEW against
C-snaive (results A and B) and against C-lin (result A), paired by seed; two-sided Wilcoxon signed-rank test
(`scipy.stats.wilcoxon`, exact for 10 seeds; smallest attainable p = 0.002). No correction for multiplicity is applied
here; the count of tests is reported.
""")

code(r"""
rows_w = []
for (k, r, res, sub, b), x in FE.groupby(["variable", "rate", "result", "subset", "length_bin"]):
    w = x.pivot_table(index="seed", columns="cleaner", values=["FE_mean", "FE_median"])
    for other in (("C-snaive", "C-lin") if res == "A" else ("C-snaive",)):
        for stat in ("FE_mean", "FE_median"):
            if (stat, "C-HEEW") not in w or (stat, other) not in w:
                continue
            d = (w[(stat, "C-HEEW")] - w[(stat, other)]).dropna()
            row = dict(variable=k, rate=r, result=res, subset=sub, length_bin=b, comparison=f"C-HEEW vs {other}",
                       statistic_on=stat, seeds=len(d), mean_diff=float(d.mean()) if len(d) else np.nan,
                       median_diff=float(d.median()) if len(d) else np.nan, seeds_C_HEEW_lower=int((d < 0).sum()))
            if len(d) >= 5 and (d != 0).any():
                s = stats.wilcoxon(d.values, alternative="two-sided")
                row.update(W=float(s.statistic), p=float(s.pvalue))
            else:
                row.update(W=np.nan, p=np.nan)
            rows_w.append(row)
WX = pd.DataFrame(rows_w); WX.to_csv(OUT / "__PFX___wilcoxon.csv", index=False)
print(len(WX), "tests;", int((WX.p < 0.05).sum()), "with p < 0.05")
WX[(WX.rate == 0.08) & (WX.subset == "all") & (WX.statistic_on == "FE_mean")].round(4)
""")

md(r"""
## 9. Summary and checks
""")

code(r"""
S = dict(notebook="NB3_injection (development seeds)" if PHASE == "dev" else "NB3_test_seeds (test seeds, run once)",
         python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, archive_sha256=ARCHIVE_SHA256,
         runtime_s=round(time.time() - T0, 1), phase=PHASE, seeds_run=SEEDS, injection_years=[Y0, Y1],
         rates=list(inj.RATES), mask_sha256=MASK_SHA, holiday_targeted=[dict(variable=k, rate=r) for k, r in TARGETED],
         pv_daytime_hours_per_month=DAY_MH.sum(1).tolist(), checks=CHECKS, injection=PI.to_dict("records"))
if PHASE == "dev":
    S.update(test_seeds_run=[], gap_model=GM.drop(columns=["sim_starts"]).round(6).to_dict("records"),
             holiday_decision=HD.to_dict("records"))
else:
    S.update(holiday_counts=HD.to_dict("records"), wilcoxon_tests=len(WX), wilcoxon_p_lt_005=int((WX.p < 0.05).sum()),
             targets_not_reached=NOT_REACHED.to_dict("records"))
(OUT / ("summary.json" if PHASE == "dev" else "test_summary.json")).write_text(json.dumps(S, indent=1, default=float), encoding="utf-8")
assert all(CHECKS.values()), {k: v for k, v in CHECKS.items() if not v}
print(f"NB3 {PHASE} seeds done;", len(CHECKS), "checks true; runtime", round(time.time() - T0), "s")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"}})
nbf.write(nb, NB_PATH)
print("wrote", NB_PATH.relative_to(REPO), len(cells), "cells")
