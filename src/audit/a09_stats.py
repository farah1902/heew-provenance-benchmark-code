"""Section 9 - statistical profile, annual totals, structural breaks, COVID-19, autocorrelation."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import time

import numpy as np
import pandas as pd

from common import (CN, EVARS, GRID, IDX, MD, MONTH, NT, OUT, YEAR, YEARS, load, save_json)

t0 = time.time()
md = MD("sec9")
J = {}
md.h(2, "9. Statistical profile and real-world signals")
ENTS = ["Total"] + CN
V = ["E", "PV", "C", "H", "TE", "GHG"]
A = {v: np.asarray(load("cleaned", v), dtype=float)[[IDX[e] for e in ENTS]] for v in V}

# ---------------- descriptive stats ---------------------------------------------
rows = []
for k, e in enumerate(ENTS):
    for v in V:
        x = A[v][k]
        xv = x[x != -1]
        if len(xv) == 0:
            rows.append(dict(file=e, variable=EVARS[v], n_minus1=NT))
            continue
        rows.append(dict(file=e, variable=EVARS[v], n_minus1=int(NT - len(xv)), mean=xv.mean(), std=xv.std(),
                         min=xv.min(), p1=np.percentile(xv, 1), p50=np.median(xv), p99=np.percentile(xv, 99),
                         max=xv.max()))
dt = pd.DataFrame(rows)
J["describe"] = dt.to_dict("records")
md.h(3, "9.1 Descriptive statistics (hourly values, -1 cells excluded)")
md.p("Units: Electricity and PV kW, Cooling Ton, Heat and Total Energy mmBTU, Emission t.")
md.table(dt)

# ---------------- annual totals and breaks --------------------------------------
md.h(3, "9.2 Annual totals and year-to-year changes")
md.p("Sum of hourly values per year (-1 counted as 0): Electricity and PV in MWh, Cooling in thousand Ton-h, "
     "Heat and Total Energy in mmBTU, Emission in t. Year-to-year changes above 20 % in absolute value are "
     "listed after the table.")
SCALE = {"E": 1e-3, "PV": 1e-3, "C": 1e-3, "H": 1, "TE": 1, "GHG": 1}
an, brk = [], []
for k, e in enumerate(ENTS):
    for v in V:
        x = np.where(A[v][k] == -1, 0, A[v][k])
        tot = {y: x[YEAR == y].sum() for y in YEARS}
        an.append(dict(file=e, variable=EVARS[v], **{str(y): tot[y] * SCALE[v] for y in YEARS}))
        for y in YEARS[1:]:
            if tot[y - 1] != 0:
                ch = 100 * (tot[y] / tot[y - 1] - 1)
                if abs(ch) > 20:
                    brk.append(dict(file=e, variable=EVARS[v], from_year=y - 1, to_year=y, change_pct=ch,
                                    total_prev=tot[y - 1], total=tot[y]))
ant = pd.DataFrame(an)
brt = pd.DataFrame(brk)
J["annual"] = ant.to_dict("records")
J["breaks"] = brt.to_dict("records")
md.table(ant, floatfmt=",.0f")
md.p(f"Changes above 20 % ({len(brt)}; totals in the same units as the table above):")
brt["total_prev"] = brt.apply(lambda r: r.total_prev * SCALE[[k for k, n in EVARS.items() if n == r.variable][0]], axis=1)
brt["total"] = brt.apply(lambda r: r.total * SCALE[[k for k, n in EVARS.items() if n == r.variable][0]], axis=1)
md.table(brt if len(brt) else pd.DataFrame([dict(note="none")]))

# ---------------- COVID ----------------------------------------------------------
md.h(3, "9.3 COVID-19 (March 2020 onwards)")
cv = []
for k, e in enumerate(ENTS):
    x = A["E"][k]
    m = pd.Series(x, index=GRID).resample("MS").mean()
    for mo in range(1, 13):
        a19 = m[pd.Timestamp(f"2019-{mo:02d}-01")]
        a20 = m[pd.Timestamp(f"2020-{mo:02d}-01")]
        a21 = m[pd.Timestamp(f"2021-{mo:02d}-01")]
        cv.append(dict(file=e, month=mo, E_2019=a19, E_2020=a20, E_2021=a21,
                       change_2020_vs_2019_pct=100 * (a20 / a19 - 1), change_2021_vs_2019_pct=100 * (a21 / a19 - 1)))
cvt = pd.DataFrame(cv)
reg = cvt[cvt.file == "Total"]
J["covid"] = dict(region=reg.round(3).to_dict("records"),
                  region_Jan_Feb_2020_vs_2019=float(reg[reg.month <= 2].change_2020_vs_2019_pct.mean()),
                  region_Mar_Dec_2020_vs_2019=float(100 * (reg[reg.month >= 3].E_2020.mean() / reg[reg.month >= 3].E_2019.mean() - 1)),
                  region_Apr_May_2020_vs_2019=float(100 * (reg[reg.month.isin([4, 5])].E_2020.mean() / reg[reg.month.isin([4, 5])].E_2019.mean() - 1)),
                  by_community={e: float(100 * (cvt[(cvt.file == e) & (cvt.month >= 3)].E_2020.mean() /
                                                cvt[(cvt.file == e) & (cvt.month >= 3)].E_2019.mean() - 1)) for e in ENTS})
md.p("Region (`Total_energy.csv`) monthly mean Electricity [kW], 2019-2021:")
md.table(reg.drop(columns="file"))
md.p(f"Mean change Jan-Feb 2020 vs 2019: {J['covid']['region_Jan_Feb_2020_vs_2019']:.2f} %; Mar-Dec 2020 vs 2019: "
     f"{J['covid']['region_Mar_Dec_2020_vs_2019']:.2f} %; Apr-May 2020 vs 2019: {J['covid']['region_Apr_May_2020_vs_2019']:.2f} %. "
     "Mar-Dec 2020 vs Mar-Dec 2019 by file: " + ", ".join(f"{e} {v:.2f} %" for e, v in J["covid"]["by_community"].items()) + ".")
# weekday/weekend ratio as a second occupancy signal
wk = GRID.dayofweek < 5
wr = []
for y in YEARS:
    s = YEAR == y
    x = A["E"][0]
    wr.append(dict(year=y, weekday_mean=x[s & wk].mean(), weekend_mean=x[s & ~wk].mean(),
                   weekend_over_weekday=x[s & ~wk].mean() / x[s & wk].mean()))
wrt = pd.DataFrame(wr)
J["weekend_ratio"] = wrt.to_dict("records")
md.p("Region Electricity, weekend mean / weekday mean by year:")
md.table(wrt)

# ---------------- autocorrelation ----------------------------------------------
md.h(3, "9.4 Autocorrelation (region)")
ac = []
for v in ["E", "PV", "GHG"]:
    x = A[v][0]
    r = dict(variable=EVARS[v])
    for L in (1, 24, 168, 8760):
        r[f"lag_{L}"] = float(np.corrcoef(x[:-L], x[L:])[0, 1])
    ac.append(r)
act = pd.DataFrame(ac)
J["acf"] = act.to_dict("records")
md.table(act, floatfmt=".4f")
md.save()
save_json("sec9", J)
(OUT / "runtime_a09.txt").write_text(f"{time.time() - t0:.1f}\n")
print(dt.to_string()); print(brt.to_string()); print(reg.to_string()); print(J["covid"]["by_community"]); print(wrt); print(act)
