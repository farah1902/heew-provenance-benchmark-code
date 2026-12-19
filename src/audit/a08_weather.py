"""Section 8 - weather file."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa
import re
import time

import numpy as np
import pandas as pd

from common import (CACHE, GH, IDX, MD, OUT, SETS, WVARS, load, load_weather, save_json)

t0 = time.time()
md = MD("sec8")
J = {}
md.h(2, "8. Weather file")
wc, wr = load_weather("cleaned"), load_weather("raw")
files = {k: pd.read_csv(CACHE / f"present_{k}.csv").file.tolist() for k in ("cleaned", "raw")}
weather_files = {k: [f for f in v if "weather" in f.lower()] for k, v in files.items()}
hdr_c = [c for c in wc.columns]
hdr_r = [c for c in wr.columns]
rad = [c for c in hdr_c + hdr_r if re.search(r"rad|solar|irrad|ghi|sun", c, re.I)]
units = {"Temperature": "F", "Dew Point": "F", "Humidity": "%", "Wind Speed": "mph", "Wind Gust": "mph",
         "Pressure": "inHg (paper: sea-level pressure)", "Precip": "in"}
desc = []
for c in WVARS:
    x = wc[c]
    desc.append(dict(column=c, unit_per_paper=units[c], min=x.min(), p1=x.quantile(.01), mean=x.mean(),
                     p50=x.median(), p99=x.quantile(.99), max=x.max(), n_unique=x.nunique(),
                     raw_empty=int(wr[c].isna().sum())))
dt = pd.DataFrame(desc)
# station used by the scraper
src = (GH / "collect weather data.py").read_text(encoding="utf-8")
url = re.findall(r"wunderground\.com[^'\"]+", src)
cities = re.findall(r"'(\w+)',?\s*#", src)
nwd = (GH / "number weather data.py").read_text(encoding="utf-8")
names = re.findall(r"'(CN0\d)'", nwd)
J.update(dict(weather_files=weather_files, header_cleaned=hdr_c, header_raw=hdr_r, radiation_columns=rad,
              scraper_url=url, scraper_cities=cities, community_files_named_in_code=names,
              duplicates=int(wc.index.duplicated().sum())))
md.p(f"Weather files in the archive: cleaned {', '.join(weather_files['cleaned'])}, raw {', '.join(weather_files['raw'])}. No community "
     f"weather file is released. Columns matching radiation/solar/irradiance/GHI/sun: {rad or 'none'}. "
     f"Duplicate timestamps: {J['duplicates']}. Raw columns dropped in the cleaned file: `Wind` (direction "
     "text) and `Condition` (sky condition text).")
md.p(f"Source per the repository: `collect weather data.py` scrapes `{url[0] if url else '?'}` for the city "
     f"names {', '.join(cities)}; the station code KPHX is fixed in the URL for all four cities. `number weather data.py` "
     f"maps these four city files to {', '.join(map(str, names)) if isinstance(names, (list, tuple)) else names}. The paper says the weather comes from the National Weather "
     "Service; the scraper reads Weather Underground pages.")
md.table(dt)

# pressure vs standard atmosphere at Phoenix elevation (inference)
elev_m = 340.0
p_station = 29.92 * (1 - 2.25577e-5 * elev_m) ** 5.25588
J["pressure"] = dict(median=float(wc.Pressure.median()), share_below_29=float((wc.Pressure < 29).mean()),
                     standard_atmosphere_station_at_340m=p_station)
md.p(f"Pressure median {J['pressure']['median']:.2f} inHg; {100 * J['pressure']['share_below_29']:.1f} % of hours "
     f"below 29 inHg. Mean sea-level pressure is about 29.92 inHg; the standard atmosphere at 340 m (roughly "
     f"Phoenix's elevation, an assumption) gives {p_station:.2f} inHg, consistent with station pressure rather "
     "than sea-level pressure.")

# monthly climatology
mon = pd.DataFrame({
    "Temperature mean [F]": wc.Temperature.groupby(wc.index.month).mean(),
    "Temperature max [F]": wc.Temperature.groupby(wc.index.month).max(),
    "Humidity mean [%]": wc.Humidity.groupby(wc.index.month).mean(),
    "Dew Point mean [F]": wc["Dew Point"].groupby(wc.index.month).mean(),
    "Precip mean monthly total [in]": wc.Precip.groupby([wc.index.year, wc.index.month]).sum().groupby(level=1).mean(),
})
mon.index.name = "month"
ann = wc.Precip.groupby(wc.index.year).sum()
J["climatology"] = mon.round(2).to_dict("index")
J["precip_annual"] = ann.round(2).to_dict()
md.h(3, "8.1 Monthly climatology (cleaned, 2014-2022)")
md.table(mon, index=True)
md.p("Annual precipitation totals [in]: " + ", ".join(f"{y}: {v:.2f}" for y, v in ann.items()) + ".")
md.p(f"Hours with Temperature exactly 0 F: {int((wc.Temperature == 0).sum())}; with Pressure exactly 0: "
     f"{int((wc.Pressure == 0).sum())}; with Humidity exactly 0: {int((wc.Humidity == 0).sum())}; with Dew Point "
     f"exactly 0: {int((wc['Dew Point'] == 0).sum())}. Examples of Temperature = 0 with neighbouring hours:")
z = np.flatnonzero(wc.Temperature.values == 0)[:5]
md.table(pd.DataFrame([dict(timestamp=str(wc.index[i])[:16], T_prev=wc.Temperature.iloc[i - 1],
                            T=wc.Temperature.iloc[i], T_next=wc.Temperature.iloc[i + 1],
                            DewPoint=wc["Dew Point"].iloc[i], Humidity=wc.Humidity.iloc[i],
                            Pressure=wc.Pressure.iloc[i]) for i in z]))

# correlation with region load
E = np.asarray(load("cleaned", "E")[IDX["Total"]], float)
C = np.asarray(load("cleaned", "C")[IDX["Total"]], float)
T = wc.Temperature.values
ok = T > 0
J["corr"] = dict(E_T=float(np.corrcoef(T, E)[0, 1]), C_T=float(np.corrcoef(T, C)[0, 1]),
                 E_T_excl_T0=float(np.corrcoef(T[ok], E[ok])[0, 1]), C_T_excl_T0=float(np.corrcoef(T[ok], C[ok])[0, 1]))
bins = np.arange(0, 125, 5)
b = pd.cut(T, bins, right=False)
bt = pd.DataFrame(dict(bin=b, E=E, C=C)).groupby("bin", observed=True).agg(hours=("E", "size"), Electricity_mean=("E", "mean"),
                                                                          Cooling_mean=("C", "mean")).reset_index()
bt["bin"] = bt["bin"].astype(str)
J["binned"] = bt.to_dict("records")
md.h(3, "8.2 Region load vs temperature")
md.p(f"Pearson correlation, hourly, region (cleaned `Total_energy.csv`) vs Temperature: Electricity "
     f"{J['corr']['E_T']:.4f}, Cooling {J['corr']['C_T']:.4f}; excluding the Temperature = 0 hours: "
     f"{J['corr']['E_T_excl_T0']:.4f}, {J['corr']['C_T_excl_T0']:.4f}. Means by 5 F bin:")
md.table(bt)
md.save()
save_json("sec8", J)
(OUT / "runtime_a08.txt").write_text(f"{time.time() - t0:.1f}\n")
print(dt.to_string()); print(J); print(mon); print(bt)
