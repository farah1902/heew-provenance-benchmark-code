## 2. Time index

Each file stores time as separate integer columns `Year, Month, Day, Hour` plus `Weekday` (`DOW` in the weather file). No file has a datetime column. Summary of the per-file checks (each file's timestamps rebuilt from Year/Month/Day/Hour and compared with the hourly grid 2014-01-01 00:00 to 2022-12-31 23:00, 78,888 hours):

| set | n_files | first | last | rows | files_identical_to_grid | duplicate_ts_total | missing_hours_total | unparseable_ts | hour_range | weekday_values | wd_mismatch_Mon0 | wd_mismatch_Sun0 | wd_mismatch_Mon1 | sorted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cleaned | 153 | 2014-01-01 00:00:00 | 2022-12-31 23:00:00 | 78888 | 153 | 0 | 0 | 0 | 0-23 | 0;1;2;3;4;5;6 | 0 | 12,069,864 | 12,069,864 | 153 |
| raw | 153 | 2014-01-01 00:00:00 | 2022-12-31 23:00:00 | 78888 | 153 | 0 | 0 | 0 | 0-23 | 0;1;2;3;4;5;6 | 0 | 12,069,864 | 12,069,864 | 153 |

Weekday is checked under three conventions: Monday=0 (pandas `dayofweek`), Sunday=0, and Monday=1. `wd_mismatch_*` is the total number of rows, over all files, whose weekday differs from the convention.

### 2.1 Daylight saving time

US DST dates (2nd Sunday of March 02:00, 1st Sunday of November 01:00). Arizona does not observe DST, so each of these local hours should appear exactly once:

| year | spring_forward_day | rows_at_02h | fall_back_day | rows_at_01h |
|---|---|---|---|---|
| 2014 | 2014-03-09 | 1 | 2014-11-02 | 1 |
| 2015 | 2015-03-08 | 1 | 2015-11-01 | 1 |
| 2016 | 2016-03-13 | 1 | 2016-11-06 | 1 |
| 2017 | 2017-03-12 | 1 | 2017-11-05 | 1 |
| 2018 | 2018-03-11 | 1 | 2018-11-04 | 1 |
| 2019 | 2019-03-10 | 1 | 2019-11-03 | 1 |
| 2020 | 2020-03-08 | 1 | 2020-11-01 | 1 |
| 2021 | 2021-03-14 | 1 | 2021-11-07 | 1 |
| 2022 | 2022-03-13 | 1 | 2022-11-06 | 1 |

Share of empty Electricity cells in the 152 raw energy files: all hours 0.0294; spring-forward 02:00 hours 0.0329; fall-back 01:00 hours 0.0249.

### 2.2 Time zone and hour labelling: PV daily profile

Region-level PV (`Total_energy.csv`, column PV), mean by hour label over 2014-2022 (negative raw codes excluded):

| series | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cleaned_Total_PV | 7.7 | 8.2 | 8.9 | 9.4 | 9.3 | 10.1 | 80.6 | 543.8 | 1584.2 | 2909.9 | 4006.6 | 4694.7 | 4962.7 | 4878.6 | 4493.5 | 3738.4 | 2517.1 | 1170.4 | 296.5 | 40.0 | 9.8 | 7.7 | 7.5 | 7.5 |
| raw_Total_PV | 9.5 | 10.4 | 11.6 | 12.6 | 12.1 | 14.0 | 251.2 | 1825.8 | 4802.1 | 8091.8 | 10493.7 | 11974.8 | 12583.3 | 12412.4 | 11519.6 | 9780.5 | 6919.0 | 3464.6 | 907.1 | 92.3 | 14.1 | 9.8 | 9.4 | 9.2 |

Peak hour label: cleaned 12, raw 12. Energy-weighted centroid of the profile: cleaned 12.33, raw 12.30 (hour-label units). Mean solar noon at Tempe (111.93 W) in MST (UTC-7), from the NOAA equation-of-time approximation: 12.46 h. A PV centroid near 19-20 would indicate UTC labels. If label h covers the interval [h, h+1), the centroid is expected about 0.5 below solar noon; if it covers [h-1, h), about 0.5 above it.

By month (cleaned and raw region PV). If the data followed DST, the summer offset would be about one hour away from the winter offset:

| month | peak_hour_cleaned | peak_hour_raw | centroid_cleaned | centroid_raw | solar_noon_MST | centroid_minus_noon_cleaned |
|---|---|---|---|---|---|---|
| 1 | 12 | 12 | 12.50 | 12.46 | 12.61 | -0.11 |
| 2 | 13 | 13 | 12.59 | 12.56 | 12.69 | -0.10 |
| 3 | 12 | 12 | 12.48 | 12.45 | 12.61 | -0.13 |
| 4 | 12 | 12 | 12.32 | 12.28 | 12.47 | -0.15 |
| 5 | 12 | 12 | 12.23 | 12.21 | 12.40 | -0.17 |
| 6 | 12 | 12 | 12.26 | 12.23 | 12.47 | -0.21 |
| 7 | 13 | 13 | 12.44 | 12.42 | 12.56 | -0.12 |
| 8 | 12 | 12 | 12.39 | 12.36 | 12.53 | -0.15 |
| 9 | 12 | 12 | 12.22 | 12.21 | 12.38 | -0.16 |
| 10 | 12 | 12 | 12.13 | 12.10 | 12.22 | -0.09 |
| 11 | 12 | 12 | 12.16 | 12.08 | 12.22 | -0.06 |
| 12 | 12 | 12 | 12.31 | 12.26 | 12.39 | -0.09 |

Centroid minus solar noon ranges from -0.21 to -0.06 h across months; mean(Apr-Sep) - mean(Nov-Feb) = -0.07 h.

Per entity (51 files with PV > 0): centroid min 12.07, median 12.21, max 13.01; files by peak hour label: 8:00 2, 11:00 4, 12:00 44, 13:00 1. Files whose centroid is more than 0.75 h from the median: BN115 (peak hour 13:00, centroid 13.006, night share 0.002).

### 2.3 Temperature daily profile

`Total_weather.csv` (cleaned) mean Temperature [F] by hour label. In `transform weather data.py` each Weather Underground KPHX observation stamped hh:51 is relabelled (hh+1):00, so label h holds the reading taken 9 minutes earlier.

| months | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 73.4 | 72.0 | 70.7 | 69.4 | 68.3 | 67.3 | 66.6 | 67.0 | 68.9 | 72.4 | 75.9 | 78.9 | 81.6 | 83.7 | 85.3 | 86.3 | 86.6 | 86.2 | 84.8 | 82.8 | 80.6 | 78.5 | 76.6 | 74.9 |
| Jun-Aug | 92.2 | 90.9 | 89.4 | 88.0 | 86.7 | 85.6 | 84.8 | 85.9 | 88.2 | 91.1 | 93.9 | 96.5 | 99.0 | 101.1 | 102.8 | 103.9 | 104.4 | 104.2 | 103.3 | 101.8 | 99.8 | 97.5 | 95.2 | 93.5 |
| Dec-Feb | 54.6 | 53.4 | 52.5 | 51.5 | 50.7 | 50.1 | 49.6 | 49.1 | 49.3 | 52.8 | 56.7 | 60.1 | 63.0 | 65.2 | 66.8 | 67.8 | 68.2 | 67.7 | 65.7 | 63.3 | 61.0 | 59.3 | 57.7 | 56.0 |

Minimum at hour label 6 (Jun-Aug 6, Dec-Feb 7); maximum at 16 (Jun-Aug 16, Dec-Feb 16).

### 2.4 Energy-weather alignment

The weather file's Year/Month/Day/Hour sequence is identical, row for row, to the energy files' sequence: True. Correlation of temperature at t with region Electricity/Cooling at t+lag:

| lag_hours | corr_T_E | corr_T_C |
|---|---|---|
| -4 | 0.6662 | 0.8759 |
| -3 | 0.6690 | 0.8925 |
| -2 | 0.6665 | 0.8997 |
| -1 | 0.6591 | 0.8970 |
| 0 | 0.6475 | 0.8843 |
| 1 | 0.6316 | 0.8618 |
| 2 | 0.6136 | 0.8316 |
| 3 | 0.5957 | 0.7961 |
| 4 | 0.5794 | 0.7577 |
