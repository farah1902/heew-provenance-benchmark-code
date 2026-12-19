## 8. Weather file

Weather files in the archive: cleaned Total_weather.csv, raw Total_weather.csv. No community weather file is released. Columns matching radiation/solar/irradiance/GHI/sun: none. Duplicate timestamps: 0. Raw columns dropped in the cleaned file: `Wind` (direction text) and `Condition` (sky condition text).

Source per the repository: `collect weather data.py` scrapes `wunderground.com/history/daily/us/az/{str1}/KPHX/date/{str2}` for the city names mesa, tempe, phoenix, glendale; the station code KPHX is fixed in the URL for all four cities. `number weather data.py` maps these four city files to CN02, CN03, CN01, CN04. The paper says the weather comes from the National Weather Service; the scraper reads Weather Underground pages.

| column | unit_per_paper | min | p1 | mean | p50 | p99 | max | n_unique | raw_empty |
|---|---|---|---|---|---|---|---|---|---|
| Temperature | F | 0 | 43 | 76.61 | 77 | 109.0 | 119.0 | 146 | 187 |
| Dew Point | F | -9 | 7 | 38.83 | 37 | 70 | 76 | 140 | 187 |
| Humidity | % | 0 | 5 | 31.3 | 27 | 90 | 100.0 | 155 | 187 |
| Wind Speed | mph | 0 | 0 | 6.449 | 6 | 20 | 47 | 64 | 187 |
| Wind Gust | mph | 0 | 0 | 1.457 | 0 | 28 | 63 | 49 | 187 |
| Pressure | inHg (paper: sea-level pressure) | 0 | 28.45 | 28.72 | 28.7 | 29.06 | 29.28 | 161 | 187 |
| Precip | in | 0 | 0 | 0.0006655 | 0 | 0 | 1 | 12 | 187 |

Pressure median 28.70 inHg; 97.1 % of hours below 29 inHg. Mean sea-level pressure is about 29.92 inHg; the standard atmosphere at 340 m (roughly Phoenix's elevation, an assumption) gives 28.73 inHg, consistent with station pressure rather than sea-level pressure.

### 8.1 Monthly climatology (cleaned, 2014-2022)

| month | Temperature mean [F] | Temperature max [F] | Humidity mean [%] | Dew Point mean [F] | Precip mean monthly total [in] |
|---|---|---|---|---|---|
| 1 | 57.04 | 83 | 44.59 | 32.02 | 0.5111 |
| 2 | 61.04 | 89 | 36.96 | 30.25 | 0.4833 |
| 3 | 67.82 | 97 | 30.65 | 31.1 | 0.4389 |
| 4 | 75.94 | 103.0 | 20.16 | 27.79 | 0.08889 |
| 5 | 82.56 | 111.0 | 18.66 | 31.54 | 0.1444 |
| 6 | 94.25 | 119.0 | 16.15 | 37.45 | 0.06111 |
| 7 | 96.2 | 117.0 | 28.84 | 55.04 | 0.5889 |
| 8 | 94.49 | 116.0 | 33.09 | 58.12 | 0.9222 |
| 9 | 89.35 | 113.0 | 32.38 | 52.75 | 0.8333 |
| 10 | 77.96 | 106.0 | 31.93 | 42 | 0.85 |
| 11 | 65.7 | 98 | 33.98 | 33.47 | 0.2667 |
| 12 | 56.23 | 84 | 47.95 | 33.53 | 0.6444 |

Annual precipitation totals [in]: 2014: 7.30, 2015: 6.15, 2016: 5.65, 2017: 4.35, 2018: 9.05, 2019: 4.80, 2020: 3.95, 2021: 6.00, 2022: 5.25.

Hours with Temperature exactly 0 F: 15; with Pressure exactly 0: 3; with Humidity exactly 0: 17; with Dew Point exactly 0: 119. Examples of Temperature = 0 with neighbouring hours:

| timestamp | T_prev | T | T_next | DewPoint | Humidity | Pressure |
|---|---|---|---|---|---|---|
| 2015-08-31 22:00 | 83 | 0 | 0 | 0 | 0 | 28.65 |
| 2015-08-31 23:00 | 0 | 0 | 0 | 0 | 0 | 28.72 |
| 2015-09-01 00:00 | 0 | 0 | 0 | 0 | 0 | 28.74 |
| 2015-09-01 01:00 | 0 | 0 | 0 | 0 | 0 | 28.74 |
| 2015-09-01 02:00 | 0 | 0 | 0 | 0 | 0 | 28.72 |

### 8.2 Region load vs temperature

Pearson correlation, hourly, region (cleaned `Total_energy.csv`) vs Temperature: Electricity 0.6475, Cooling 0.8843; excluding the Temperature = 0 hours: 0.6495, 0.8862. Means by 5 F bin:

| bin | hours | Electricity_mean | Cooling_mean |
|---|---|---|---|
| [0, 5) | 15 | 30,240.7 | 8,293.5 |
| [30, 35) | 16 | 22,421.3 | 1,637.4 |
| [35, 40) | 244 | 21,768.3 | 1,807.8 |
| [40, 45) | 1,021 | 21,708.6 | 1,967.5 |
| [45, 50) | 2,808 | 21,515.6 | 2,208.6 |
| [50, 55) | 4,955 | 21,544.6 | 2,530.1 |
| [55, 60) | 6,071 | 21,836.8 | 3,109.4 |
| [60, 65) | 7,004 | 22,265.5 | 3,803.0 |
| [65, 70) | 6,932 | 22,929.2 | 4,685.9 |
| [70, 75) | 7,109 | 23,780.4 | 5,727.5 |
| [75, 80) | 6,834 | 25,247.1 | 7,027.1 |
| [80, 85) | 7,325 | 26,795.0 | 8,426.1 |
| [85, 90) | 7,505 | 28,511.6 | 9,810.0 |
| [90, 95) | 7,266 | 29,585.3 | 10,743.6 |
| [95, 100) | 5,915 | 30,386.0 | 11,898.8 |
| [100, 105) | 4,529 | 30,746.7 | 13,038.4 |
| [105, 110) | 2,605 | 31,416.0 | 14,015.7 |
| [110, 115) | 670 | 31,919.9 | 14,473.2 |
| [115, 120) | 64 | 33,410.7 | 15,275.6 |
