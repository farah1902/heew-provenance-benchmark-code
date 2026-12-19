## 4. Physical plausibility

### 4.1 Negative values other than the -1 placeholder (cleaned files)

| variable | negative_cells | files | building_files | min_value | cells_eq_minus0p01 |
|---|---|---|---|---|---|
| Electricity | 14 | 1 | 1 | -0.5 | 0 |
| PV | 0 | 0 | 0 | NaN | 0 |
| Cooling | 323 | 6 | 6 | -0.5 | 2 |
| Heat | 0 | 0 | 0 | NaN | 0 |
| Total Energy | 0 | 0 | 0 | NaN | 0 |
| Emission | 236,678 | 27 | 27 | -0.532 | 6,647 |

Examples (Electricity and Cooling):

| file | variable | timestamp | prev | value | next |
|---|---|---|---|---|---|
| BN053 | Electricity | 2022-12-21 05:00 | 944.5 | -0.5 | 1,039.7 |
| BN053 | Electricity | 2022-12-21 11:00 | 992.1 | -0.5 | -0.5 |
| BN053 | Electricity | 2022-12-21 12:00 | -0.5 | -0.5 | -0.5 |
| BN053 | Electricity | 2022-12-21 13:00 | -0.5 | -0.5 | -0.5 |
| BN053 | Electricity | 2022-12-21 14:00 | -0.5 | -0.5 | -0.5 |
| BN018 | Cooling | 2020-09-23 11:00 | 17.19 | -0.5 | 2.115 |
| BN018 | Cooling | 2020-09-24 11:00 | 35.38 | -0.5 | 1.07 |
| BN055 | Cooling | 2015-01-21 13:00 | -1 | -0.5 | -0.5 |
| BN055 | Cooling | 2015-01-21 14:00 | -0.5 | -0.5 | -0.5 |
| BN055 | Cooling | 2015-01-21 15:00 | -0.5 | -0.5 | -0.5 |

Files with negative Cooling: BN018, BN055, BN056, BN105, BN123, BN142. Files with negative Electricity: BN053.

### 4.2 PV output at night

Hour labels are local standard time (Section 2.2). Night = labels 20-23 and 0-5; deep night = labels 22-23 and 0-3. Shares are of each file's total PV (negative values set to 0).

Region (`Total_energy.csv`): 32,870 night hours with PV > 0, 0.239 % of total PV energy at night; deep night 19,722 hours, 0.137 %. 7 of 46 buildings with PV have more than 1 % of their PV at night. Ten files with the highest night share:

| file | total_PV | night_cells_gt0 | night_share_pct | deep_night_cells_gt0 | deep_night_share_pct |
|---|---|---|---|---|---|
| BN144 | 27,770.8 | 4,081 | 24.83 | 2,400 | 13.97 |
| CN04 | 27,770.8 | 4,081 | 24.83 | 2,400 | 13.97 |
| BN070 | 1.109e+06 | 5,567 | 6.384 | 3,074 | 3.829 |
| BN103 | 1.129e+06 | 2,256 | 3.469 | 936 | 2.079 |
| CN02 | 639,891.4 | 11,612 | 3.121 | 6,246 | 1.319 |
| BN032 | 639,891.4 | 11,612 | 3.121 | 6,246 | 1.319 |
| BN071 | 428,241.7 | 6,279 | 2.873 | 3,611 | 1.721 |
| BN063 | 1.379e+06 | 32,840 | 1.342 | 19,704 | 0.7792 |
| BN098 | 3.266e+06 | 1,695 | 1.322 | 283 | 0.7838 |
| BN076 | 1.224e+06 | 14,935 | 0.26 | 8,678 | 0.1574 |

Examples of deep-night PV > 0 (first occurrence in the first five such buildings):

| file | timestamp | PV | PV_prev | PV_next |
|---|---|---|---|---|
| BN002 | 2015-02-28 22:00 | 0.02 | 0.02 | 0.02 |
| BN032 | 2014-01-01 00:00 | 0.48 | 0.22 | 0.16 |
| BN037 | 2014-01-01 00:00 | 0.01 | 0 | 0.01 |
| BN040 | 2014-01-01 00:00 | 0.02 | 0 | 0.01 |
| BN041 | 2014-01-13 22:00 | 40.79 | 40.79 | 40.79 |

### 4.3 Total energy and emissions below zero

Total Energy < 0: 0 cells. Emission < 0: 236,678 cells in 27 files (27 of them have PV > 0 at some hour); region 0, communities 0. 53,124 of the negative cells fall in hours where Total Energy = 0. Files with the most negative-emission hours:

| file | negative_GHG_hours | share_pct | has_PV | min_GHG |
|---|---|---|---|---|
| BN098 | 34,907 | 44.25 | 1 | -0.098 |
| BN099 | 34,340 | 43.53 | 1 | -0.33 |
| BN075 | 34,297 | 43.48 | 1 | -0.012 |
| BN064 | 27,107 | 34.36 | 1 | -0.108 |
| BN066 | 27,089 | 34.34 | 1 | -0.142 |
| BN126 | 20,959 | 26.57 | 1 | -0.152 |
| BN127 | 19,468 | 24.68 | 1 | -0.163 |
| BN130 | 7,598 | 9.631 | 1 | -0.029 |
| BN131 | 5,825 | 7.384 | 1 | -0.047 |
| BN115 | 5,709 | 7.237 | 1 | -0.532 |

### 4.4 Seasonality at region level (cleaned `Total_energy.csv`, monthly means 2014-2022)

| month | Electricity | Cooling | Heat | PV |
|---|---|---|---|---|
| 1 | 21,601.4 | 3,144.6 | 8.558 | 1,048.3 |
| 2 | 22,467.2 | 3,718.4 | 8.022 | 1,357.1 |
| 3 | 22,721.0 | 4,765.1 | 6.856 | 1,666.3 |
| 4 | 24,308.0 | 6,262.3 | 6.079 | 1,906.0 |
| 5 | 23,666.1 | 7,276.3 | 5.232 | 1,976.7 |
| 6 | 27,717.8 | 10,182.9 | 4.558 | 1,777.7 |
| 7 | 31,146.5 | 12,552.5 | 4.369 | 1,578.8 |
| 8 | 32,547.9 | 12,985.3 | 4.547 | 1,574.3 |
| 9 | 31,357.2 | 11,249.9 | 4.71 | 1,553.7 |
| 10 | 26,227.7 | 7,601.6 | 5.431 | 1,464.0 |
| 11 | 24,010.8 | 4,827.9 | 6.833 | 1,186.0 |
| 12 | 21,481.5 | 3,150.8 | 8.339 | 913.5 |

Peak month: Electricity 8, Cooling 8, Heat 1, PV 5; lowest month: Electricity 12, Cooling 1, Heat 7, PV 12.

### 4.5 Weather ranges (`Total_weather.csv`)

Counts of hours violating each check (78,888 hours):

| check | cleaned | raw |
|---|---|---|
| Dew Point > Temperature | 0 | 0 |
| Dew Point exactly 0 | 119 | 119 |
| Humidity < 0 or > 100 | 0 | 0 |
| Humidity exactly 0 | 17 | 17 |
| Precip < 0 | 0 | 0 |
| Pressure < 29 or > 31 inHg | 76,604 | 76,417 |
| Pressure exactly 0 | 3 | 3 |
| Temperature < 20 F or > 122 F | 15 | 15 |
| Temperature exactly 0 | 15 | 15 |
| Wind Gust = 0 (no gust reported) | 73,879 | 73,717 |
| Wind Gust > 0 and < Wind Speed | 1 | 0 |
| Wind Speed < 0 | 0 | 0 |

Pressure quantiles (min, p1, p50, p99, max) in the cleaned file: [0.0, 28.45, 28.7, 29.06, 29.28] inHg.

Examples (cleaned file, up to 3 per check):

| check | timestamp | Temperature | Dew Point | Humidity | Wind Speed | Wind Gust | Pressure | Precip |
|---|---|---|---|---|---|---|---|---|
| Temperature < 20 F or > 122 F | 2015-08-31 22:00 | 0 | 0 | 0 | 0 | 0 | 28.65 | 0 |
| Temperature < 20 F or > 122 F | 2015-08-31 23:00 | 0 | 0 | 0 | 0 | 0 | 28.72 | 0 |
| Temperature < 20 F or > 122 F | 2015-09-01 00:00 | 0 | 0 | 0 | 0 | 0 | 28.74 | 0 |
| Dew Point exactly 0 | 2014-01-01 00:00 | 53 | 0 | 45 | 0 | 0 | 28.86 | 0 |
| Dew Point exactly 0 | 2014-01-01 02:00 | 50 | 0 | 50 | 3 | 0 | 28.86 | 0 |
| Dew Point exactly 0 | 2014-01-01 03:00 | 49 | 0 | 52 | 6 | 0 | 28.86 | 0 |
| Wind Gust > 0 and < Wind Speed | 2020-11-08 13:00 | 68.5 | 38.5 | 33.5 | 16 | 15.5 | 28.62 | 0 |
| Pressure < 29 or > 31 inHg | 2014-01-01 00:00 | 53 | 0 | 45 | 0 | 0 | 28.86 | 0 |
| Pressure < 29 or > 31 inHg | 2014-01-01 01:00 | 51 | 33 | 50 | 5 | 0 | 28.86 | 0 |
| Pressure < 29 or > 31 inHg | 2014-01-01 02:00 | 50 | 0 | 50 | 3 | 0 | 28.86 | 0 |
| Pressure exactly 0 | 2016-08-28 00:00 | 82 | 46 | 28 | 0 | 0 | 0 | 0 |
| Pressure exactly 0 | 2016-12-13 10:00 | 61 | 41 | 47 | 12 | 0 | 0 | 0 |
| Pressure exactly 0 | 2016-12-13 14:00 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Temperature exactly 0 | 2015-08-31 22:00 | 0 | 0 | 0 | 0 | 0 | 28.65 | 0 |
| Temperature exactly 0 | 2015-08-31 23:00 | 0 | 0 | 0 | 0 | 0 | 28.72 | 0 |
| Temperature exactly 0 | 2015-09-01 00:00 | 0 | 0 | 0 | 0 | 0 | 28.74 | 0 |
| Humidity exactly 0 | 2015-08-31 22:00 | 0 | 0 | 0 | 0 | 0 | 28.65 | 0 |
| Humidity exactly 0 | 2015-08-31 23:00 | 0 | 0 | 0 | 0 | 0 | 28.72 | 0 |
| Humidity exactly 0 | 2015-09-01 00:00 | 0 | 0 | 0 | 0 | 0 | 28.74 | 0 |

### 4.6 Extreme values

Region and communities, per variable (placeholder -1 excluded from quantiles):

| file | variable | p50 | p99_99 | max | n_gt_p99_99 | q75 | n_gt_5xQ75 | max_over_p50 |
|---|---|---|---|---|---|---|---|---|
| Total | Electricity | 24,904.6 | 44,509.9 | 45,834.4 | 8 | 29,014.2 | 0 | 1.84 |
| Total | PV | 65.84 | 7,502.9 | 7,677.2 | 8 | 3,117.3 | 0 | 116.6 |
| Total | Cooling | 6,476.7 | 20,351.3 | 20,680.4 | 8 | 10,254.5 | 0 | 3.193 |
| Total | Heat | 5.72 | 14.05 | 14.96 | 8 | 7.285 | 0 | 2.616 |
| Total | Total Energy | 167.4 | 394.3 | 402.0 | 8 | 226.7 | 0 | 2.402 |
| Total | Emission | 25.75 | 61.13 | 61.96 | 8 | 35.17 | 0 | 2.407 |
| CN01 | Electricity | 1,022.9 | 2,325.5 | 2,400.7 | 8 | 1,257.9 | 0 | 2.347 |
| CN01 | PV | 0.13 | 66.68 | 68.34 | 8 | 31.14 | 0 | 525.7 |
| CN01 | Cooling | 181.0 | 771.1 | 821.9 | 8 | 311.3 | 0 | 4.54 |
| CN01 | Heat | 0.08 | 0.5 | 0.55 | 3 | 0.15 | 0 | 6.875 |
| CN01 | Total Energy | 5.813 | 15.51 | 16.06 | 8 | 7.882 | 0 | 2.762 |
| CN01 | Emission | 0.918 | 2.453 | 2.534 | 8 | 1.244 | 0 | 2.76 |
| CN02 | Electricity | 1,512.8 | 3,156.5 | 3,299.4 | 8 | 1,830.4 | 0 | 2.181 |
| CN02 | PV | 0.4 | 49.7 | 49.74 | 7 | 9.85 | 159.0 | 124.3 |
| CN02 | Cooling | 186.6 | 964.4 | 1,088.0 | 8 | 372.1 | 0 | 5.83 |
| CN02 | Heat | 0.03 | 0.44 | 0.44 | 0 | 0.09 | 0 | 14.67 |
| CN02 | Total Energy | 7.577 | 21.49 | 23.14 | 8 | 10.35 | 0 | 3.053 |
| CN02 | Emission | 1.202 | 3.402 | 3.683 | 8 | 1.642 | 0 | 3.064 |
| CN03 | Electricity | 21,009.0 | 38,513.4 | 39,515.0 | 8 | 24,701.0 | 0 | 1.881 |
| CN03 | PV | 63 | 7,391.7 | 7,562.5 | 8 | 3,069.4 | 0 | 120.0 |
| CN03 | Cooling | 5,461.2 | 16,224.5 | 16,528.0 | 8 | 8,533.7 | 0 | 3.026 |
| CN03 | Heat | 5.6 | 13.98 | 14.71 | 8 | 7.11 | 0 | 2.628 |
| CN03 | Total Energy | 141.8 | 325.0 | 336.6 | 8 | 191.3 | 0 | 2.374 |
| CN03 | Emission | 21.69 | 50.12 | 51.31 | 8 | 29.57 | 0 | 2.366 |
| CN04 | Electricity | 1,354.5 | 3,810.0 | 4,270.4 | 8 | 1,665.0 | 0 | 3.153 |
| CN04 | PV | 0 | 5.2 | 5.2 | 0 | 0 | NaN | NaN |
| CN04 | Cooling | 596.0 | 2,908.0 | 2,960.7 | 8 | 1,131.5 | 0 | 4.968 |
| CN04 | Heat | NaN | NaN | NaN | 0 | NaN | NaN | NaN |
| CN04 | Total Energy | 12.18 | 40.17 | 41.52 | 8 | 18.3 | 0 | 3.409 |
| CN04 | Emission | 1.938 | 6.39 | 6.608 | 8 | 2.913 | 0 | 3.41 |

Top 10 hours per variable at region level, with the median of the same calendar month and hour label over 2014-2022 for comparison:

| variable | rank | timestamp | value | median_same_month_hour | ratio |
|---|---|---|---|---|---|
| Electricity | 1 | 2018-08-20 10:00 | 45,834.4 | 35,232.3 | 1.301 |
| Electricity | 2 | 2018-08-17 10:00 | 45,649.7 | 35,232.3 | 1.296 |
| Electricity | 3 | 2015-08-21 10:00 | 45,357.0 | 35,232.3 | 1.287 |
| Electricity | 4 | 2018-08-21 10:00 | 45,093.3 | 35,232.3 | 1.28 |
| Electricity | 5 | 2018-08-22 10:00 | 44,973.4 | 35,232.3 | 1.276 |
| Electricity | 6 | 2018-08-20 09:00 | 44,864.6 | 34,330.8 | 1.307 |
| Electricity | 7 | 2018-08-23 10:00 | 44,721.3 | 35,232.3 | 1.269 |
| Electricity | 8 | 2018-08-07 09:00 | 44,642.1 | 34,330.8 | 1.3 |
| Electricity | 9 | 2018-09-19 10:00 | 44,493.3 | 34,195.7 | 1.301 |
| Electricity | 10 | 2018-08-01 10:00 | 44,483.5 | 35,232.3 | 1.263 |
| PV | 1 | 2015-04-16 12:00 | 7,677.2 | 5,831.6 | 1.316 |
| PV | 2 | 2015-04-16 13:00 | 7,618.6 | 5,690.0 | 1.339 |
| PV | 3 | 2015-04-16 11:00 | 7,616.7 | 5,743.4 | 1.326 |
| PV | 4 | 2015-05-22 12:00 | 7,569.0 | 6,013.8 | 1.259 |
| PV | 5 | 2015-04-15 13:00 | 7,553.1 | 5,690.0 | 1.327 |
| PV | 6 | 2015-04-15 12:00 | 7,547.5 | 5,831.6 | 1.294 |
| PV | 7 | 2015-04-07 12:00 | 7,508.4 | 5,831.6 | 1.288 |
| PV | 8 | 2015-04-08 13:00 | 7,506.9 | 5,690.0 | 1.319 |
| PV | 9 | 2015-04-08 12:00 | 7,502.4 | 5,831.6 | 1.287 |
| PV | 10 | 2015-05-09 13:00 | 7,482.0 | 5,779.8 | 1.295 |
| Cooling | 1 | 2018-08-20 15:00 | 20,680.4 | 15,343.8 | 1.348 |
| Cooling | 2 | 2018-08-20 16:00 | 20,584.0 | 15,308.7 | 1.345 |
| Cooling | 3 | 2019-08-27 12:00 | 20,473.5 | 15,206.5 | 1.346 |
| Cooling | 4 | 2018-08-20 14:00 | 20,470.7 | 15,325.0 | 1.336 |
| Cooling | 5 | 2018-08-20 17:00 | 20,418.1 | 14,935.3 | 1.367 |
| Cooling | 6 | 2018-08-23 14:00 | 20,416.9 | 15,325.0 | 1.332 |
| Cooling | 7 | 2018-08-23 13:00 | 20,408.9 | 15,274.2 | 1.336 |
| Cooling | 8 | 2019-08-27 13:00 | 20,356.5 | 15,274.2 | 1.333 |
| Cooling | 9 | 2019-08-27 14:00 | 20,350.6 | 15,325.0 | 1.328 |
| Cooling | 10 | 2019-08-26 11:00 | 20,289.0 | 14,960.3 | 1.356 |
| Heat | 1 | 2016-02-03 06:00 | 14.96 | 8.785 | 1.703 |
| Heat | 2 | 2016-02-03 08:00 | 14.63 | 8.913 | 1.641 |
| Heat | 3 | 2016-02-03 07:00 | 14.56 | 9.066 | 1.606 |
| Heat | 4 | 2016-02-02 08:00 | 14.32 | 8.913 | 1.606 |
| Heat | 5 | 2015-12-31 08:00 | 14.27 | 9.2 | 1.551 |
| Heat | 6 | 2015-12-31 07:00 | 14.13 | 9.367 | 1.508 |
| Heat | 7 | 2015-12-17 07:00 | 14.11 | 9.367 | 1.506 |
| Heat | 8 | 2015-01-02 08:00 | 14.08 | 9.73 | 1.447 |
| Heat | 9 | 2016-02-04 08:00 | 14.05 | 8.913 | 1.576 |
| Heat | 10 | 2016-02-02 07:00 | 14.01 | 9.066 | 1.545 |
| Total Energy | 1 | 2018-08-20 15:00 | 402.0 | 304.6 | 1.32 |
| Total Energy | 2 | 2018-08-20 16:00 | 399.5 | 304.0 | 1.314 |
| Total Energy | 3 | 2018-08-17 10:00 | 399.2 | 298.4 | 1.338 |
| Total Energy | 4 | 2018-08-23 13:00 | 398.9 | 303.6 | 1.314 |
| Total Energy | 5 | 2018-08-23 14:00 | 398.6 | 305.5 | 1.305 |
| Total Energy | 6 | 2018-08-20 10:00 | 398.4 | 298.4 | 1.335 |
| Total Energy | 7 | 2018-08-20 14:00 | 396.3 | 305.5 | 1.297 |
| Total Energy | 8 | 2018-08-20 17:00 | 394.4 | 295.7 | 1.334 |
| Total Energy | 9 | 2018-08-22 15:00 | 394.2 | 304.6 | 1.294 |
| Total Energy | 10 | 2018-08-20 13:00 | 393.8 | 303.6 | 1.297 |
| Emission | 1 | 2018-08-20 17:00 | 61.96 | 46.13 | 1.343 |
| Emission | 2 | 2018-08-20 16:00 | 61.93 | 46.65 | 1.328 |
| Emission | 3 | 2018-08-22 15:00 | 61.85 | 46.17 | 1.34 |
| Emission | 4 | 2018-08-20 15:00 | 61.84 | 46.17 | 1.34 |
| Emission | 5 | 2018-08-17 10:00 | 61.23 | 45.3 | 1.352 |
| Emission | 6 | 2018-08-22 14:00 | 61.19 | 46.01 | 1.33 |
| Emission | 7 | 2018-08-23 14:00 | 61.13 | 46.01 | 1.329 |
| Emission | 8 | 2018-08-22 16:00 | 61.13 | 46.65 | 1.31 |
| Emission | 9 | 2018-08-20 10:00 | 61.12 | 45.3 | 1.349 |
| Emission | 10 | 2018-07-16 17:00 | 61.12 | 44.38 | 1.377 |
