"""Section 7 - derived variables: Total Energy and Emission formulas."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import (BN, CN, ENTITIES, EVARS, IDX, MD, NT, OUT, YEAR, YEARS, load, save_json)

t0 = time.time()
md = MD("sec7")
J = {}
md.h(2, "7. Derived variables")
L = {v: load("cleaned", v) for v in ["E", "PV", "C", "H"]}            # memory-mapped
Ep, Cp, Hp, PVp = (np.clip(np.asarray(L[v], dtype=float), 0, None) for v in ["E", "C", "H", "PV"])
TE = np.asarray(load("cleaned", "TE"), dtype=float)
L["GHG"] = np.asarray(load("cleaned", "GHG"), dtype=float)
bidx = [IDX[b] for b in BN]
agg = [IDX[e] for e in ["Total"] + CN]

FORMULAS = {
    "paper: E*3412/1e6 + C*3.51685*3412/1e6 + H": (3412 / 1e6, 3.51685 * 3412 / 1e6),
    "code: E*3.41/1000 + C*3.41/0.284/1000 + H": (3.41 / 1000, 3.41 / 0.284 / 1000),
    "glossary: 1 kWh = 3.4 kBtu, 1 Ton-h = 11.972 kBtu": (3.4 / 1000, 11.972 / 1000),
}
md.h(3, "7.1 Total Energy")
md.p("Residual = Total Energy in the cleaned file minus the formula applied to the same row's Electricity, "
     "Cooling and Heat, each clipped at 0 (so -1 placeholders contribute 0, as in the authors' code). Building "
     "files only (147 x 78,888 cells); cleaned values are rounded to 3 decimals.")
rows = []
for name, (a, b) in FORMULAS.items():
    F = a * Ep + b * Cp + Hp
    d = TE - F
    ad = np.abs(d[bidx])
    per_file_max = ad.max(1)
    rows.append(dict(formula=name, factor_E=a, factor_C=b, max_abs_resid=float(ad.max()),
                     mean_abs_resid=float(ad.mean()), share_cells_gt_0p001=float((ad > 0.001 + 1e-9).mean()),
                     files_all_within_0p001=int((per_file_max <= 0.001 + 1e-9).sum()),
                     mean_rel_resid_pct=float(100 * np.nanmean(np.divide(ad, TE[bidx], out=np.full_like(ad, np.nan),
                                                                          where=TE[bidx] > 0.01)))))
    if name.startswith("code"):
        F_code = F
tet = pd.DataFrame(rows)
J["te"] = tet.to_dict("records")
md.table(tet)
# aggregates: TE = sum of building TE (checked in sec6) vs formula on aggregated E/C/H
ar = []
for e in ["Total"] + CN:
    i = IDX[e]
    d = np.abs(TE[i] - F_code[i])
    ar.append(dict(file=e, max_abs_resid_code_formula=float(d.max()), mean_abs_resid=float(d.mean()),
                   share_gt_0p01=float((d > 0.01).mean())))
art = pd.DataFrame(ar)
J["te_agg"] = art.to_dict("records")
md.p("Aggregate files, code formula applied to the aggregate's own Electricity/Cooling/Heat (their Total Energy is "
     "the sum of building Total Energy, Section 6):")
md.table(art)
# worst building rows under the code formula
d = np.abs(TE - F_code)
d[agg] = 0
fi, ti = np.unravel_index(np.argsort(-d, axis=None)[:5], d.shape)
from common import ts
ex = [dict(file=ENTITIES[f], timestamp=ts(t), Electricity=float(L["E"][f, t]), Cooling=float(L["C"][f, t]), Heat=float(L["H"][f, t]),
           TotalEnergy=TE[f, t], code_formula=F_code[f, t]) for f, t in zip(fi, ti)]
md.p("Largest building residuals under the code formula:")
md.table(pd.DataFrame(ex))
del F_code, d, F

# raw TE: what factors did the source use?
R = {v: np.asarray(load("raw", v)[bidx], dtype=float) for v in ["E", "C", "H", "TE", "GHG"]}   # building rows
valid = np.ones(R["E"].shape, bool)
for v in ["E", "C", "H", "TE"]:
    valid &= ~np.isnan(R[v]) & (R[v] > -0.01) & (R[v] < 1e6)
Xb = np.stack([R["E"][valid], R["C"][valid], R["H"][valid]], 1)
yb = R["TE"][valid]
del R["E"], R["C"], R["H"], valid
coef, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
res = yb - Xb @ coef
J["raw_te_fit"] = dict(n=int(len(yb)), coef_E=float(coef[0]), coef_C=float(coef[1]), coef_H=float(coef[2]),
                       resid_abs_p50=float(np.median(np.abs(res))), resid_abs_p99=float(np.percentile(np.abs(res), 99)))
md.p(f"Raw files (source's own 'Combined mmBTU'): least-squares fit of raw Total Energy on raw Electricity, "
     f"Cooling and Heat over {len(yb):,} valid building cells gives factors E {coef[0]:.6f}, C {coef[1]:.6f}, "
     f"H {coef[2]:.4f} (median |residual| {J['raw_te_fit']['resid_abs_p50']:.4f}, p99 "
     f"{J['raw_te_fit']['resid_abs_p99']:.4f} mmBTU).")
del Xb, yb, res

# ---------------- 7.2 Emission --------------------------------------------------
md.h(3, "7.2 Emission")
f_t = (1191.35 + 0.01913 * 21 + 0.01558 * 310) / 2204.62          # metric t CO2e per MWh
G = L["GHG"]
own = (TE[bidx] * 1000 / 3.41 - PVp[bidx]) / 1000 * f_t
# shared PV offset in proportion to consumption (claim 12)
TEb = TE[bidx]
share = np.divide(TEb, TEb.sum(0), out=np.zeros_like(TEb), where=TEb.sum(0) > 0)
pv_reg = PVp[bidx].sum(0)
shared = (TEb * 1000 / 3.41 - share * pv_reg) / 1000 * f_t
gr = []
for name, F in (("own-building PV (code)", own), ("region PV shared by consumption (paper text)", shared)):
    dd = np.abs(G[bidx] - F)
    gr.append(dict(formula=name, max_abs_resid=float(dd.max()), mean_abs_resid=float(dd.mean()),
                   share_cells_gt_0p001=float((dd > 0.001 + 1e-9).mean()),
                   files_all_within_0p001=int((dd.max(1) <= 0.001 + 1e-9).sum())))
grt = pd.DataFrame(gr)
J["ghg"] = dict(factor_t_per_MWh=f_t, table=grt.to_dict("records"))
md.p(f"Factor from the paper's numbers: (1191.35 + 0.01913 x 21 + 0.01558 x 310) / 2204.62 = {f_t:.6f} t CO2e "
     "per MWh. Two formulas, building files:")
md.p("- own-building PV: Emission = (TotalEnergy x 1000/3.41 - max(PV,0)) / 1000 x factor (as in "
     "`energy_data_aggregation.py` lines 56-59);")
md.p("- shared PV: the region's PV is split across buildings in proportion to their Total Energy and subtracted "
     "(as the paper's text describes).")
md.table(grt)
# region-level reproduction
reg_own = (TE[IDX["Total"]] * 1000 / 3.41 - PVp[IDX["Total"]]) / 1000 * f_t
dr = np.abs(G[IDX["Total"]] - reg_own)
J["ghg_region"] = dict(max_abs=float(dr.max()), mean_abs=float(dr.mean()),
                       rel_mean_pct=float(100 * dr.mean() / G[IDX["Total"]].mean()))
md.p(f"Region: formula applied to the region's Total Energy and PV vs the region's Emission column: max |diff| "
     f"{dr.max():.4f} t, mean {dr.mean():.5f} t ({J['ghg_region']['rel_mean_pct']:.4f} % of mean emission). The "
     "formula is linear, so the region value equals the sum of building values up to rounding: each of the 147 "
     f"building values is rounded to 3 decimals, which bounds the difference by 147 x 0.0005 = {147 * 0.0005:.4f} t.")
# correlations per building
cr = []
for b in BN:
    i = IDX[b]
    g, te, pv = G[i], TE[i], PVp[i]
    if g.std() == 0:
        continue
    cr.append(dict(file=b, corr_GHG_TE=np.corrcoef(g, te)[0, 1] if te.std() > 0 else np.nan,
                   corr_GHG_PV=np.corrcoef(g, pv)[0, 1] if pv.std() > 0 else np.nan))
crt = pd.DataFrame(cr)
J["ghg_corr"] = dict(n=len(crt), TE_min=float(crt.corr_GHG_TE.min()), TE_median=float(crt.corr_GHG_TE.median()),
                     TE_n_gt_0p999=int((crt.corr_GHG_TE > 0.999).sum()),
                     PV_n=int(crt.corr_GHG_PV.notna().sum()), PV_min=float(crt.corr_GHG_PV.min()),
                     PV_median=float(crt.corr_GHG_PV.median()), PV_max=float(crt.corr_GHG_PV.max()))
md.p(f"Per building ({len(crt)} with non-constant Emission): Pearson corr(Emission, Total Energy) min "
     f"{J['ghg_corr']['TE_min']:.4f}, median {J['ghg_corr']['TE_median']:.6f}, {J['ghg_corr']['TE_n_gt_0p999']} "
     f"buildings above 0.999. corr(Emission, PV) over the {J['ghg_corr']['PV_n']} buildings with PV: min "
     f"{J['ghg_corr']['PV_min']:.3f}, median {J['ghg_corr']['PV_median']:.3f}, max {J['ghg_corr']['PV_max']:.3f}.")
crt.to_csv(OUT / "sec7_ghg_corr.csv", index=False)
# ratio over time
yr = []
for y in YEARS:
    s = YEAR == y
    nopv = [IDX[b] for b in BN if PVp[IDX[b]].sum() == 0]
    te_n, g_n = TE[nopv][:, s].sum(), G[nopv][:, s].sum()
    rv = R["GHG"][:, s]
    rt = R["TE"][:, s]
    ok = ~np.isnan(rv) & ~np.isnan(rt) & (rt > 0.01) & (rv > -0.01) & (rv < 1e6) & (rt < 1e6)
    yr.append(dict(year=y, region_GHG_over_TE=G[IDX["Total"], s].sum() / TE[IDX["Total"], s].sum(),
                   noPV_buildings_GHG_over_TE=g_n / te_n,
                   raw_source_GHG_over_TE_median=float(np.median(rv[ok] / rt[ok])) if ok.any() else np.nan,
                   raw_source_GHG_over_TE_pooled=float(rv[ok].sum() / rt[ok].sum()) if ok.any() else np.nan))
yrt = pd.DataFrame(yr)
J["ghg_ratio"] = yrt.to_dict("records")
J["const_ratio_expected"] = f_t / 3.41
md.p(f"Emission / Total Energy by year [t per mmBTU]. For a building without PV the code formula gives the "
     f"constant factor/3.41 = {f_t / 3.41:.6f}. `raw_source_*` = the source's own 'Combined Tons Carbon' / "
     "'Combined mmBTU' in the raw building files (valid cells):")
md.table(yrt, floatfmt=".6f")
md.save()
save_json("sec7", J)
(OUT / "runtime_a07.txt").write_text(f"{time.time() - t0:.1f}\n")
print(tet.to_string()); print(art); print(J["raw_te_fit"]); print(grt); print(J["ghg_region"]); print(J["ghg_corr"]); print(yrt)
