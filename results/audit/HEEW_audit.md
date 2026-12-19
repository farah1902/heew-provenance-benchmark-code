# HEEW dataset: data-quality audit

Dataset: Dong et al., *Scientific Data* 12:1727 (2025), doi:10.1038/s41597-025-06010-8. Data: figshare doi:10.6084/m9.figshare.28425647. Code: github.com/hanjiang98/HEEW-dataset.

| Item | Value |
|---|---|
| Archive audited | `HEEW-20250912.zip`, 244,469,660 bytes, SHA-256 `6e206eec75566888b80e29cb254fd3214ac16b8675099c2f493a2dcab9032726` |
| Download | file timestamp on the audit machine 2026-12-01 22:36 (local time); archive name gives version 2025-09-12 |
| `cleaned data/` | 153 CSV files, 546,943,223 bytes, zip dates 2025-09-12 to 2025-09-12: `Total_energy.csv`, `Total_weather.csv`, `CN01_energy.csv`-`CN04_energy.csv`, `BN001_energy.csv`-`BN147_energy.csv` |
| `raw data/` | 153 CSV files, 569,665,937 bytes, zip dates 2023-10-03 to 2024-01-08: `Total_energy.csv`, `Total_weather.csv`, `CN01_energy.csv`-`CN04_energy.csv`, `BN001_energy.csv`-`BN147_energy.csv` |
| GitHub clone | commit 3d8575f 2025-09-15 Add files via upload |
| Environment | Python 3.12.1, pandas 2.2.0, numpy 1.26.4, Windows 11 (AMD64) |
| Total runtime | 33.2 min (a00 297 s, a01 1 s, a02 0 s, a03 4 s, a04 2 s, a05 18 s, a05b 1644 s, a05c 0 s, a06 11 s, a07 10 s, a08 0 s, a09 0 s, a10 2 s) |

**How to read this report.** Every number below was produced by the scripts in `src/audit/` (listed at the end) run on the files named above; nothing was edited by hand. The original files were only read. *cleaned* = the `cleaned data/` folder (the dataset the paper describes); *raw* = the `raw data/` folder released with it. *Placeholder* = the value -1 that marks 'not installed'. *Filled-in* = a cleaned cell whose value is not the raw measurement (the raw cell was empty, held the -0.01 code, or held a value the cleaning replaced). Severity: *blocking* = the affected data cannot be used as published; *major* = materially changes results for some variables, files or periods unless handled; *minor* = small effect or documentation only; *none* = check passed.

## Claims in the paper

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 152 files (Total_energy, Total_weather, CN01-04, BN001-147) | CONTRADICTED | The listed names add up to 153. Each folder holds 153 files (152 energy + 1 weather), all names present, none extra; with the raw folder the archive holds 306 CSV files. |
| 2 | Hourly 2014-01-01 00:00 to 2022-12-31 23:00 = 78,888 h | CONFIRMED | All 306 CSV files (cleaned + raw) have 78,888 rows that match the hourly grid exactly: 0 duplicated, 0 missing, 0 unparseable timestamps. |
| 3 | 11,987,328 records | CONTRADICTED | 11,987,328 = 152 x 78,864, and 78,864 = (2022-12-31 - 2014-01-01) = 3286 days x 24, one day short. The 152 energy files hold 152 x 78,888 = 11,990,976 rows (12,069,864 with the weather file). No other candidate (rows x variables, non-placeholder cells) matches. |
| 4 | CN01=BN001-011, CN02=BN012-036, CN03=BN037-136, CN04=BN137-147; CN = hourly sum of buildings; Total = sum of CN | CONFIRMED (cleaned files) | With -1 counted as 0, every community and region series equals the sum of its members in every hour (largest \|difference\| 5.1e-11). A least-squares fit recovers the paper's mapping for all 146 buildings with Electricity. In the raw files the community/region series are the source's measured totals, and the 147 buildings make up 37.9 % of measured region PV, 88.7 % of cooling, 82.3 % of heat (Section 6.4). |
| 5 | Missing rate 0 % and abnormal rate 0 % in every file after cleaning | Missing: CONFIRMED. Abnormal: CONTRADICTED | 0 NaN or empty cells in the cleaned files. Negative cells other than -1: Emission 236,678, Cooling 323, Electricity 14. Cells above 5 x the column's upper quartile (the authors' own outlier rule) remain: Cooling 26,875, Heat 16,468, Electricity 8,324. Weather: 15 hours at 0 F, 3 hours at 0 inHg. |
| 6 | 'Not installed' coded as -1 (one place) or 0 (another) | CONFIRMED: both codings occur, by column | Electricity, PV, Cooling and Heat use -1 (and so do aggregates when every member is -1). Total Energy and Emission never contain -1: in the 459,333 building rows where Electricity, Cooling and Heat are all -1, Total Energy is 0 in 459,333 and Emission is 0 in 407,902. The raw files use empty cells and -0.01. |
| 7 | Availability over buildings: E 99.3 %, PV 29.9 %, C 66.0 %, H 37.4 %, total energy 99.3 % | E, TE: CONFIRMED. PV, C, H: CONTRADICTED | Buildings (of 147) with a value > 0: Electricity 146 (99.3 %), PV 46 (31.3 %), Cooling 89 (60.5 %), Heat 45 (30.6 %), Total Energy 146 (99.3 %). The paper's shares correspond to PV 44, Cooling 97, Heat 55 of 147; the paper's own Table 1 implies PV 44, Cooling 96, Heat 56. Table 1 matches the data for 135 of 152 load codes and 149 of 152 PV ticks. |
| 8 | BN075 has PV only | CONFIRMED | BN075 Electricity, Cooling and Heat are -1 in all 78,888 hours; PV > 0 from 2014-01-01 00:00. |
| 9 | Late starts: BN001 2016, BN018 2018, BN043 2018, BN048 2015, BN053 2015, BN068 2019, BN122-124 2017, BN142 2017 | CONFIRMED | First non-placeholder value: BN001 2016-09-26 14:00; BN018 2018-09-18 11:00; BN043 2018-06-11 12:00; BN048 2015-03-09 11:00; BN053 2015-08-19 10:00; BN068 2019-03-19 14:00; BN122 2017-08-17 11:00; BN123 2017-09-15 09:00; BN124 2017-09-15 09:00; BN142 2017-11-07 13:00. No other file starts after 2014-01-01 00:00. |
| 10 | Total energy = E x 3412/1e6 + C x 3.51685 x 3412/1e6 + H | CONTRADICTED (small) | The published Total Energy follows the code's factors (E x 3.41/1000 + C x 3.41/0.284/1000 + H, each clipped at 0): largest \|residual\| 0.0005 mmBTU, all 147 buildings within 0.001. The paper's factors leave residuals up to 0.035 mmBTU (57 of 147 buildings within 0.001). The source's own raw Total Energy fits factors E 0.003412, C 0.012000, H 0.9996, i.e. the paper's formula. |
| 11 | Weather: temperature, dew point, humidity, wind speed, gust, sea-level pressure, precipitation; 'solar radiation' in Total_weather.csv; weather per community? | 7 variables: CONFIRMED. Solar radiation: CONTRADICTED. Region only: CONFIRMED | Columns: Temperature, Dew Point, Humidity, Wind Speed, Wind Gust, Pressure, Precip. No radiation column. Only `Total_weather.csv` exists. The scraper reads Weather Underground station KPHX for all four city names; the Pressure column has median 28.70 inHg, 97.1 % of hours below 29. |
| 12 | Emissions estimated: (2009 eGRID factors, GWP 21/310) minus a PV offset shared in proportion to consumption | Estimated: CONFIRMED. Shared offset: CONTRADICTED. eGRID 2009 origin: CANNOT VERIFY | Emission = (TotalEnergy x 1000/3.41 - own PV) / 1000 x (1191.35 + 0.01913 x 21 + 0.01558 x 310) / 2204.62 reproduces all 147 buildings within 0.001 t (max 0.0006); the shared-offset version matches 3 buildings (max residual 0.977 t). The source's own emission series in the raw files has Emission/Total Energy = 0.1828 t/mmBTU every year vs 0.1592 in the published files. The factor values were not checked against eGRID tables (no external lookup). |
| 13 | Raw (uncleaned) data released for comparison | CONFIRMED (figshare); not on GitHub | `raw data/` in the figshare archive: 153 files, same names, zip dates 2023-10-03 to 2024-01-08. The GitHub repository tracks 0 data files. |

## 1. Inventory

### 1.1 Files as downloaded

The figshare archive `HEEW-20250912.zip` contains two folders. File dates are the timestamps stored inside the zip:

| folder | n_files | first_date | last_date | total_bytes |
|---|---|---|---|---|
| cleaned data | 153 | 2025-09-12 | 2025-09-12 | 546,943,223 |
| raw data | 153 | 2023-10-03 | 2024-01-08 | 569,665,937 |

Per group of files (sizes in bytes). Every file's own size, row count, column count and dtypes are listed in Appendix A and in `results/audit/per_building_summary.csv`.

| set | group | n_files | size_min | size_median | size_max | rows | cols | n_distinct_headers |
|---|---|---|---|---|---|---|---|---|
| cleaned | BN_energy | 147 | 3,058,417 | 3,537,852 | 4,102,903 | 78888 | 11 | 1 |
| cleaned | CN_energy | 4 | 3,955,151 | 4,062,196 | 4,643,947 | 78888 | 11 | 1 |
| cleaned | Total_energy | 1 | 4,684,042 | 4,684,042 | 4,684,042 | 78888 | 11 | 1 |
| cleaned | Total_weather | 1 | 3,842,018 | 3,842,018 | 3,842,018 | 78888 | 12 | 1 |
| raw | BN_energy | 147 | 2,619,804 | 3,789,781 | 4,101,452 | 78888 | 11 | 1 |
| raw | CN_energy | 4 | 2,861,792 | 3,061,766 | 4,488,671 | 78888 | 11 | 1 |
| raw | Total_energy | 1 | 4,508,720 | 4,508,720 | 4,508,720 | 78888 | 11 | 1 |
| raw | Total_weather | 1 | 3,627,674 | 3,627,674 | 3,627,674 | 78888 | 14 | 1 |

### 1.2 Header strings (exact)

| set | file_type | n_files | header |
|---|---|---|---|
| cleaned | energy | 152 | `Year,Month,Day,Hour,Weekday,Electricity,PV,Cooling,Heat,Emission,Total Energy` |
| cleaned | weather | 1 | `Year,Month,Day,Hour,DOW,Temperature,Dew Point,Humidity,Wind Speed,Wind Gust,Pressure,Precip` |
| raw | energy | 152 | `Year,Month,Day,Hour,Weekday,Electricity,PV,Cooling,Heat,Total Energy,Emission` |
| raw | weather | 1 | `Year,Month,Day,Hour,DOW,Temperature,Dew Point,Humidity,Wind,Wind Speed,Wind Gust,Pressure,Precip,Condition` |

- All 152 cleaned energy files share one header, and all 152 raw energy files share one header (distinct headers: cleaned 1, raw 1).

- Cleaned and raw energy files have the same column names in a different order: raw ends `...,Total Energy,Emission`, cleaned ends `...,Emission,Total Energy`.

- The weather file names its weekday column `DOW`; energy files call it `Weekday`. Cleaned weather drops raw columns `Wind`, `Condition`.

### 1.3 dtypes (pandas 2.2.0 default inference)

Time columns are `int64` in every file. In the raw energy files every value column is `float64`. In the cleaned energy files a value column is read as `int64` when every value in it is an integer, which in practice means a column that is entirely the placeholder `-1`. Count of cleaned energy files by which value columns are `int64`:

| int64 value columns | n_cleaned_energy_files |
|---|---|
| (none) | 24 |
| Cooling,Heat | 13 |
| Electricity,Cooling,Heat | 1 |
| Heat | 13 |
| PV | 25 |
| PV,Cooling,Heat | 42 |
| PV,Heat | 34 |

Raw weather dtypes: `Year:int64, Month:int64, Day:int64, Hour:int64, DOW:int64, Temperature:float64, Dew Point:float64, Humidity:float64, Wind:object, Wind Speed:float64, Wind Gust:float64, Pressure:float64, Precip:float64, Condition:object`. Cleaned weather: every value column is `float64`.

### 1.4 GitHub repository (hanjiang98/HEEW-dataset)

Commits: 3 (`3d8575f 2025-09-15 Add files via upload`, `c5da61e 2025-07-21 Add files via upload`, `37fffe7 2025-07-21 Initial commit`). Tracked files: `.gitignore`, `LICENSE`, `README.md`, `collect energy data.py`, `collect weather data.py`, `data cleansing.py`, `energy_data_aggregation.py`, `energy_data_cleaning.py`, `number energy data.py`, `number weather data.py`, `transform energy data.py`, `transform weather data.py`, `weather_data_aggregation.py`, `weather_data_cleaning.py`.

Data files tracked in the repository: 0. The repository contains no raw or cleaned data. Python scripts (paths they read and write, as string literals):

| file | lines | last_commit | reads | writes |
|---|---|---|---|---|
| collect energy data.py | 123 | 2025-07-21 |  |  |
| collect weather data.py | 84 | 2025-07-21 |  |  |
| data cleansing.py | 73 | 2025-07-21 | dataset/{str}_energy.csv | {str}_energy.csv |
| energy_data_aggregation.py | 185 | 2025-09-15 | kmeans和倍比法修正后的文件\\{}.csv; raw data\\{}.csv; 最终文件\\BN001_energy.csv; 最终文件\\CN01_energy.csv | 最终文件/Total_energy.csv; 最终文件/{filename}.csv; 最终文件/{idx}_energy.csv |
| energy_data_cleaning.py | 254 | 2025-09-15 | 处理后的文件\\BN001_energy.csv; 最终文件\\CN01_energy.csv | 处理后的文件/{filename}.csv; 最终文件/Total.csv; 最终文件/{idx}_energy.csv; 空值异常值统计.csv |
| number energy data.py | 68 | 2025-07-21 | {str1}_{str2}_{num1}_to_{num2}.csv | {str}_energy.csv |
| number weather data.py | 42 | 2025-07-21 | {str1}_weather_2014_to_2022.csv | {str}_weather.csv |
| transform energy data.py | 66 | 2025-07-21 |  | {str1}_{str2}_{num1}_to_{num2}.csv |
| transform weather data.py | 125 | 2025-07-21 |  | {str1}_weather_2014_to_2022.csv |
| weather_data_aggregation.py | 50 | 2025-07-21 | kmeans和倍比法修正后的文件\\{}.csv; raw data\\{}.csv | 最终文件/{filename}.csv |
| weather_data_cleaning.py | 97 | 2025-09-15 |  | 处理后的文件/{filename}.csv |

Search of the scripts for the paper's cleaning parameters and steps (comment lines excluded):

| item | n_code_lines | where |
|---|---|---|
| mu = 5 (threshold = 5 x upper quartile) | 1 | energy_data_cleaning.py:47 |
| seed = 77 | 2 | energy_data_cleaning.py:175; weather_data_cleaning.py:86 |
| k = 3 clusters (KMeans / n_clusters / TimeSeriesKMeans) | 0 |  |
| epsilon = 3000 | 0 |  |
| tslearn import | 0 |  |
| ratio correction x_j = y_j * avg(x_{j-1}/y_{j-1}, x_{j+1}/y_{j+1}) | 0 |  |
| reads CRAC output folder 'kmeans和倍比法修正后的文件' | 2 | energy_data_aggregation.py:24; weather_data_aggregation.py:19 |
| creates/writes CRAC output folder | 0 |  |
| uniform RANDOM(MIN, MAX) fallback | 0 |  |
| imputation offsets (1 h, 1 day, 1 week, 30 days) | 16 | energy_data_cleaning.py:136; energy_data_cleaning.py:137; energy_data_cleaning.py:144; energy_data_cleaning.py:145; energy_data_cleaning.py:153; energy_data_cleaning.py:154 ... |
| leading-NaN -> -1 (no installation) | 1 | energy_data_cleaning.py:40 |
| all-zero column -> -1 | 1 | energy_data_cleaning.py:200 |
| negative (<= -0.01) -> NaN | 2 | energy_data_aggregation.py:13; energy_data_cleaning.py:13 |
| Total Energy recomputed (3.41/1000, 3.41/0.284/1000) | 2 | energy_data_aggregation.py:51; energy_data_cleaning.py:183 |
| Emission formula (2204.62; 21; 310) | 2 | energy_data_aggregation.py:57; energy_data_cleaning.py:189 |

Paper vs code, step by step (as written in the scripts; Section 5.8 runs them):

| step | paper | code (first matching line) |
|---|---|---|
| Outlier threshold | theta = UQ(x) x mu, mu = 5 | 5 x 75th percentile of the column's non-NaN values, computed after leading gaps were set to -1 (so -1 values enter the percentile) `energy_data_cleaning.py:47` |
| Negative raw values | not described | every value <= -0.01 becomes NaN `energy_data_cleaning.py:13` |
| Leading gap | x[0:i] = -1 | same `energy_data_cleaning.py:40` |
| Whole column missing | x = -1 | same `energy_data_cleaning.py:35` |
| All-zero column | not described | a column whose values are all close to 0 becomes -1 `energy_data_cleaning.py:200` |
| Imputation offsets | +/-1 h, 24 h, 24x7 h, 24x7x4 = 672 h | +/-1 h, 1 day, 1 week, 30 days = 720 h `energy_data_cleaning.py:162` |
| Fallback when no pair exists | RANDOM(MAX(x), MIN(x)) | one existing value of the column drawn with `sample(1, random_state=77)` `energy_data_cleaning.py:175` |
| CRAC: k-means (k = 3) + ratio correction (epsilon = 3000) | Algorithm 2 | no implementation; the CRAC output folder is read `energy_data_aggregation.py:24` under a condition `index[0] == -1` `energy_data_aggregation.py:40` |
| Weather outlier step | TCCA covers weather | threshold step absent from `weather_data_cleaning.py` |
| Total Energy | E x 3412/1e6 + C x 3.51685 x 3412/1e6 + H | E x 3.41/1000 + C x 3.41/0.284/1000 + H, each clipped at 0 `energy_data_aggregation.py:51` |
| Emission | PV offset shared across buildings by consumption | (Total Energy x 1000/3.41 - own PV) / 1000 / 2204.62 x (1191.35 + 0.01913 x 21 + 0.01558 x 310) `energy_data_aggregation.py:57` |
| Aggregation | CN = sum of buildings, Total = sum of CN | same; -1 treated as 0, aggregate set to -1 when every member is -1 `energy_data_aggregation.py:122` |

### 1.5 Claims 1-3

- **Claim 1 (152 files).** The claimed name list has 153 names. The cleaned folder holds 153 files and the raw folder 153; names missing from the list: cleaned none, raw none; extra files: cleaned none, raw none. There are 152 energy files plus 1 weather file per folder.

- **Claim 2 (78,888 hours).** Row counts: cleaned [78888], raw [78888] (all files).

- **Claim 3 (11,987,328 records).** Candidate counts:

| formula | value | equals_11987328 |
|---|---|---|
| 152 files x 78,888 rows | 11,990,976 | 0 |
| 153 files x 78,888 rows | 12,069,864 | 0 |
| 147 buildings x 78,888 rows | 11,596,536 | 0 |
| 152 files x 78,864 rows (=(2022-12-31 - 2014-01-01).days x 24) | 11,987,328 | 1 |
| 153 files x 78,864 rows | 12,066,192 | 0 |
| 152 energy files x 78,888 x 6 energy variables | 71,945,856 | 0 |
| 152 x 78,888 x 11 columns | 131,900,736 | 0 |
| 13 variables x 78,888 x 152 | 155,882,688 | 0 |
| non-placeholder (!= -1) energy values, 152 files x 6 vars | 50,597,149 | 0 |
| non-zero, non-placeholder energy values | 44,921,732 | 0 |
| all data cells, 153 cleaned files (rows x cols) | 132,847,392 | 0 |

Exact match: 152 files x 78,864 rows (=(2022-12-31 - 2014-01-01).days x 24). 78,864 = 78,888 - 24, i.e. (2022-12-31 - 2014-01-01) = 3286 days times 24 h, one day short of the 3,287 days covered.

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

## 3. Missing values and placeholder coding

### 3.1 Value coding counts (all files x variables)

Counts of cells, summed over files in each group. `n_nan` = cells that are not numbers after parsing (empty or non-numeric); `n_empty` = empty strings; `n_minus1` = exactly -1; `n_minus0p01` = exactly -0.01; `n_neg_other` = negative and not -1 (includes -0.01); `n_pos` = > 0. Per-file counts are in `results/audit/per_building_summary.csv`. Each file has 78,888 cells per variable.

**cleaned**

| column | group | n_nan | n_empty | n_nonnumeric | n_minus1 | n_minus0p01 | n_zero | n_neg_other | n_pos |
|---|---|---|---|---|---|---|---|---|---|
| Electricity | BN | 0 | 0 | 0 | 464,855 | 0 | 345,947 | 14 | 10,785,720 |
| Electricity | CN | 0 | 0 | 0 | 0 | 0 | 15 | 0 | 315,537 |
| Electricity | Total | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78,888 |
| PV | BN | 0 | 0 | 0 | 7,979,130 | 0 | 1,469,707 | 0 | 2,147,699 |
| PV | CN | 0 | 0 | 0 | 0 | 0 | 129,345 | 0 | 186,207 |
| PV | Total | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78,888 |
| Cooling | BN | 0 | 0 | 0 | 4,695,558 | 2 | 949,817 | 323 | 5,950,838 |
| Cooling | CN | 0 | 0 | 0 | 0 | 0 | 256 | 0 | 315,296 |
| Cooling | Total | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78,888 |
| Heat | BN | 0 | 0 | 0 | 8,107,896 | 0 | 1,212,856 | 0 | 2,275,784 |
| Heat | CN | 0 | 0 | 0 | 101,268 | 0 | 23,738 | 0 | 190,546 |
| Heat | Total | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78,888 |
| Total Energy | BN | 0 | 0 | 0 | 0 | 0 | 773,273 | 0 | 10,823,263 |
| Total Energy | CN | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 315,538 |
| Total Energy | Total | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78,888 |
| Emission | BN | 0 | 0 | 0 | 0 | 6,647 | 770,434 | 236,678 | 10,589,424 |
| Emission | CN | 0 | 0 | 0 | 0 | 0 | 15 | 0 | 315,537 |
| Emission | Total | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 78,888 |

**raw**

| column | group | n_nan | n_empty | n_nonnumeric | n_minus1 | n_minus0p01 | n_zero | n_neg_other | n_pos |
|---|---|---|---|---|---|---|---|---|---|
| Electricity | BN | 352,403 | 352,403 | 0 | 5 | 117,869 | 343,770 | 147,250 | 10,753,108 |
| Electricity | CN | 200 | 200 | 0 | 0 | 0 | 1,265 | 0 | 314,087 |
| Electricity | Total | 17 | 17 | 0 | 0 | 0 | 1 | 103 | 78,767 |
| PV | BN | 352,403 | 352,403 | 0 | 0 | 7,627,811 | 1,461,557 | 7,627,812 | 2,154,764 |
| PV | CN | 81 | 81 | 0 | 0 | 0 | 87,548 | 0 | 227,923 |
| PV | Total | 17 | 17 | 0 | 0 | 0 | 3 | 0 | 78,868 |
| Cooling | BN | 352,403 | 352,403 | 0 | 27 | 3,461,354 | 1,667,646 | 3,506,937 | 6,069,523 |
| Cooling | CN | 218 | 218 | 0 | 0 | 0 | 1,177 | 0 | 314,157 |
| Cooling | Total | 17 | 17 | 0 | 0 | 0 | 2 | 0 | 78,869 |
| Heat | BN | 352,403 | 352,403 | 0 | 0 | 5,787,009 | 3,012,599 | 5,787,009 | 2,444,525 |
| Heat | CN | 236,699 | 236,699 | 0 | 0 | 0 | 2 | 0 | 78,851 |
| Heat | Total | 17 | 17 | 0 | 0 | 7 | 2 | 7 | 78,862 |
| Total Energy | BN | 352,403 | 352,403 | 0 | 40 | 1,861 | 501,286 | 44,108 | 10,698,699 |
| Total Energy | CN | 236,817 | 236,817 | 0 | 0 | 0 | 1 | 0 | 78,734 |
| Total Energy | Total | 17 | 17 | 0 | 0 | 0 | 1 | 101 | 78,769 |
| Emission | BN | 352,403 | 352,403 | 0 | 2 | 12,241 | 1,301,553 | 39,713 | 9,902,865 |
| Emission | CN | 236,817 | 236,817 | 0 | 0 | 0 | 1 | 0 | 78,734 |
| Emission | Total | 17 | 17 | 0 | 0 | 0 | 1 | 101 | 78,769 |

### 3.2 How 'not installed' is encoded

| variable | files_entirely_minus1 | files_entirely_zero | files_with_leading_minus1 | files_with_leading_zero_run_ge_720h |
|---|---|---|---|---|
| Electricity | 1 | 0 | 21 | 0 |
| PV | 101 | 0 | 2 | 2 |
| Cooling | 56 | 0 | 19 | 3 |
| Heat | 103 | 0 | 3 | 2 |
| Total Energy | 0 | 1 | 0 | 22 |
| Emission | 0 | 0 | 0 | 17 |

Rows where Electricity, Cooling and Heat are all -1: 459,333; in 459,333 of them Total Energy = 0 and in 407,902 Emission = 0. No cleaned cell of Total Energy or Emission equals -1 (counts: 0, 0).

-1 cells located after a file's first and before its last non-placeholder value (interior), and after its last non-placeholder value (trailing):

| variable | interior_minus1_cells | files_with_interior_minus1 | trailing_minus1_cells |
|---|---|---|---|
| Electricity | 777 | 4 | 0 |
| PV | 0 | 0 | 0 |
| Cooling | 5,874 | 8 | 0 |
| Heat | 0 | 0 | 0 |

Examples of interior -1 cells (up to 2 per file shown here, first 8 files):

| file | variable | timestamp | prev | value | next |
|---|---|---|---|---|---|
| BN018 | Electricity | 2018-12-03 07:00 | 66.98 | -1 | 42.12 |
| BN018 | Electricity | 2020-12-15 07:00 | 99.27 | -1 | -1 |
| BN048 | Electricity | 2021-01-12 13:00 | 152.7 | -1 | -1 |
| BN048 | Electricity | 2021-01-12 14:00 | -1 | -1 | 236.2 |
| BN053 | Electricity | 2020-11-04 23:00 | 1,816.7 | -1 | -1 |
| BN053 | Electricity | 2020-11-05 00:00 | -1 | -1 | -1 |
| BN142 | Electricity | 2017-12-18 05:00 | 75.21 | -1 | 41.27 |
| BN142 | Electricity | 2018-01-15 05:00 | 75.21 | -1 | 41.27 |

Example: BN018 (paper: starts 2018). First cleaned Electricity value that is not -1: 2018-09-18 11:00.

| file | timestamp | Electricity cleaned | Electricity raw | Cooling cleaned | Cooling raw | Heat cleaned | Heat raw | PV cleaned | PV raw | Total Energy cleaned | Total Energy raw | Emission cleaned | Emission raw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BN018 | 2014-01-01 00:00 | -1 | NaN | -1 | NaN | -1 | NaN | -1 | NaN | 0 | NaN | 0 | NaN |
| BN018 | 2014-01-01 01:00 | -1 | NaN | -1 | NaN | -1 | NaN | -1 | NaN | 0 | NaN | 0 | NaN |
| BN018 | 2018-09-18 09:00 | -1 | NaN | -1 | NaN | -1 | NaN | -1 | NaN | 0 | NaN | 0 | NaN |
| BN018 | 2018-09-18 10:00 | -1 | NaN | -1 | NaN | -1 | NaN | -1 | NaN | 0 | NaN | 0 | NaN |
| BN018 | 2018-09-18 11:00 | 28.98 | 28.98 | 20.17 | 20.17 | -1 | -0.01 | -1 | -0.01 | 0.341 | 0.34 | 0.054 | 0.06 |
| BN018 | 2018-09-18 12:00 | 58.53 | 58.53 | 7.71 | 43.57 | -1 | -0.01 | -1 | -0.01 | 0.292 | 0.72 | 0.047 | 0.13 |

### 3.3 Flatlines (same value for >= 24 consecutive hours, placeholder -1 excluded)

Active hours = cells not equal to -1. Runs are counted per file; aggregate files are included.

| variable | value_kind | n_runs | n_files | hours_in_runs | share_of_active_hours | longest_hours | longest_file | longest_start | longest_value |
|---|---|---|---|---|---|---|---|---|---|
| Electricity | zero | 585 | 102 | 285,396 | 0.02476 | 23,289 | BN110 | 2019-08-01 04:00 | 0 |
| Electricity | nonzero | 367 | 36 | 155,863 | 0.01352 | 2,028 | BN088 | 2021-10-19 01:00 | 27.83 |
| PV | zero | 696 | 42 | 169,350 | 0.04221 | 10,747 | BN042 | 2021-09-10 16:00 | 0 |
| PV | nonzero | 33 | 6 | 6,132 | 0.001528 | 1,208 | BN103 | 2022-05-21 14:00 | 39.55 |
| Cooling | zero | 2,030 | 85 | 762,229 | 0.1045 | 65,043 | BN105 | 2015-07-31 21:00 | 0 |
| Cooling | nonzero | 144 | 20 | 48,162 | 0.006602 | 2,761 | BN061 | 2020-05-01 11:00 | 103.4 |
| Heat | zero | 2,762 | 44 | 996,569 | 0.2635 | 42,119 | BN076 | 2015-04-15 11:00 | 0 |
| Heat | nonzero | 2,478 | 42 | 230,742 | 0.06101 | 5,275 | BN078 | 2014-03-28 09:00 | 0.02 |
| Total Energy | zero | 595 | 98 | 715,491 | 0.05967 | 78,888 | BN075 | 2014-01-01 00:00 | 0 |
| Total Energy | nonzero | 484 | 36 | 158,908 | 0.01325 | 2,028 | BN088 | 2021-10-19 01:00 | 0.095 |
| Emission | zero | 830 | 100 | 630,379 | 0.05257 | 45,687 | BN068 | 2014-01-01 00:00 | 0 |
| Emission | nonzero | 2,568 | 60 | 307,079 | 0.02561 | 8,379 | BN107 | 2018-07-14 07:00 | 0.001 |

Five longest non-zero flatlines (full list: `results/audit/out/sec3_flatlines_nonzero.csv`):

| variable | file | start | end | hours | value |
|---|---|---|---|---|---|
| Emission | BN107 | 2018-07-14 07:00 | 2019-06-28 09:00 | 8,379 | 0.001 |
| Emission | BN111 | 2018-07-14 07:00 | 2019-06-28 09:00 | 8,379 | 0.001 |
| Heat | BN078 | 2014-03-28 09:00 | 2014-11-03 03:00 | 5,275 | 0.02 |
| Heat | BN078 | 2020-02-18 12:00 | 2020-08-21 10:00 | 4,439 | 0.02 |
| Heat | BN078 | 2015-05-25 07:00 | 2015-11-17 09:00 | 4,227 | 0.02 |

### 3.4 Zero runs inside active periods (>= 24 h of exact 0 between the first and last positive value)

| variable | n_runs | n_files | hours |
|---|---|---|---|
| Electricity | 583 | 102 | 284,760 |
| PV | 688 | 42 | 146,543 |
| Cooling | 1,956 | 81 | 521,662 |
| Heat | 2,741 | 44 | 903,583 |

Longest zero runs in Electricity (full list for all variables: `results/audit/out/sec3_zero_runs.csv`):

| variable | file | start | end | hours | value_before | value_after |
|---|---|---|---|---|---|---|
| Electricity | BN113 | 2019-08-01 04:00 | 2022-03-28 12:00 | 23,289 | 1.67 | 2.63 |
| Electricity | BN112 | 2019-08-01 04:00 | 2022-03-28 12:00 | 23,289 | 2.72 | 3.55 |
| Electricity | BN110 | 2019-08-01 04:00 | 2022-03-28 12:00 | 23,289 | 2.82 | 2.39 |
| Electricity | BN111 | 2019-08-01 04:00 | 2022-03-28 12:00 | 23,289 | 0.71 | 1.81 |
| Electricity | BN023 | 2015-10-17 15:00 | 2017-01-11 14:00 | 10,848 | 0.11 | 3.64 |

### 3.5 Claims 5, 7, 8, 9

**Claim 5 (missing rate 0 %, abnormal rate 0 %).** Cleaned files: NaN cells, negative cells other than -1, and cells above 5 x the column's upper quartile (the authors' own outlier rule, applied to the cleaned column; columns with Q75 <= 0 skipped):

| variable | nan_cells | negative_not_minus1 | files_with_negative | above_5xQ75 | files_above_5xQ75 |
|---|---|---|---|---|---|
| Electricity | 0 | 14 | 1 | 8,324 | 4 |
| PV | 0 | 0 | 0 | 320 | 3 |
| Cooling | 0 | 323 | 6 | 26,875 | 20 |
| Heat | 0 | 0 | 0 | 16,468 | 4 |
| Total Energy | 0 | 0 | 0 | 8,250 | 4 |
| Emission | 0 | 236,678 | 27 | 8,594 | 3 |

**Claim 7 (availability shares over the 147 buildings).** `n_positive` = buildings whose cleaned column has at least one value > 0; `n_nonplaceholder` = at least one value other than -1; `n_table1` = count implied by the paper's Table 1 (`results/audit/paper/table1_transcribed.csv`: load codes checked against the PDF text layer; the PV ticks are not in the text layer and were read from the page image by eye, so they are a manual transcription). For Total Energy, `n_positive` counts buildings with any Total Energy > 0.

| variable | paper | n_nonplaceholder | pct_nonplaceholder | n_positive | pct_positive | n_table1 |
|---|---|---|---|---|---|---|
| Electricity | 99.3 | 146 | 99.32 | 146 | 99.32 | 146 |
| PV | 29.9 | 46 | 31.29 | 46 | 31.29 | 44 |
| Cooling | 66 | 91 | 61.9 | 89 | 60.54 | 96 |
| Heat | 37.4 | 45 | 30.61 | 45 | 30.61 | 56 |
| Total Energy | 99.3 | 146 | 99.32 | 146 | 99.32 | 146 |

**Claim 8 (BN075 PV only).** BN075: Electricity has a value other than -1: False, > 0: False; Cooling False/False; Heat False/False; PV True/True (first PV > 0 at 2014-01-01 00:00).

**Claim 9 (late-starting buildings).** Every file whose paper start year (Table 4) or whose data start (first value that is not -1 in any metered column) is after 2014:

| entity | paper_start_year | data_start_year_E | data_start_year_any | E_first | E_first_positive |
|---|---|---|---|---|---|
| BN001 | 2016 | 2016 | 2016 | 2016-09-26 14:00 | 2016-09-26 14:00 |
| BN018 | 2018 | 2018 | 2018 | 2018-09-18 11:00 | 2018-09-18 11:00 |
| BN043 | 2018 | 2018 | 2018 | 2018-06-11 12:00 | 2018-06-11 12:00 |
| BN048 | 2015 | 2015 | 2015 | 2015-03-09 11:00 | 2015-03-09 11:00 |
| BN053 | 2015 | 2015 | 2015 | 2015-08-19 10:00 | 2015-08-19 10:00 |
| BN068 | 2019 | 2019 | 2019 | 2019-03-19 14:00 | 2019-03-19 15:00 |
| BN122 | 2017 | 2017 | 2017 | 2017-08-17 11:00 | 2017-08-17 11:00 |
| BN123 | 2017 | 2017 | 2017 | 2017-09-15 09:00 | 2017-09-28 15:00 |
| BN124 | 2017 | 2017 | 2017 | 2017-09-15 09:00 | 2017-09-28 15:00 |
| BN142 | 2017 | 2017 | 2017 | 2017-11-07 13:00 | 2017-11-07 14:00 |

**Table 1 vs data.** Load code (E/C/H present = has a value > 0) matches the paper for 135 of 152 files; PV tick matches for 149 of 152. Mismatches:

| entity | paper_EC | data_EC_positive | data_EC_nonplaceholder | paper_PV | PV_has_positive | PV_has_nonplaceholder |
|---|---|---|---|---|---|---|
| CN03 | ALL | ALL | ALL | 0 | 1 | 1 |
| BN038 | ALL | E&C | E&C | 0 | 0 | 0 |
| BN047 | ALL | E&C | E&C | 0 | 1 | 1 |
| BN055 | E&H | E | E&C | 1 | 1 | 1 |
| BN058 | ALL | E&C | E&C | 0 | 0 | 0 |
| BN087 | E&H | E | E | 0 | 0 | 0 |
| BN088 | ALL | E&C | E&C | 0 | 0 | 0 |
| BN103 | ALL | ALL | ALL | 0 | 1 | 1 |
| BN105 | E&H | E | E&C | 1 | 1 | 1 |
| BN106 | ALL | E | E | 0 | 0 | 0 |
| BN107 | E&C | E | E | 0 | 0 | 0 |
| BN108 | E&C | E | E | 0 | 0 | 0 |
| BN109 | E&C | E | E | 0 | 0 | 0 |
| BN110 | E&H | E | E | 0 | 0 | 0 |
| BN111 | E&C | E | E | 0 | 0 | 0 |
| BN112 | E&C | E | E | 0 | 0 | 0 |
| BN113 | E&C | E | E | 0 | 0 | 0 |
| BN120 | ALL | E&C | E&C | 0 | 0 | 0 |
| BN133 | ALL | E&C | E&C | 0 | 0 | 0 |

### 3.6 Per-building availability table (all 152 energy files)

Each cell: first and last timestamp (YYYY-MM-DD) with a value other than -1, then the % of hours between them that are not -1, then the % of those hours that are > 0. `-` = column is entirely -1. `T1` = paper Table 1 code; `data` = code from the data (variable has a value > 0); `T4` = paper start year.

| file | Electricity | PV | Cooling | Heat | T1 | data | T4 |
|---|---|---|---|---|---|---|---|
| Total | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | ALL+PV | ALL+PV | 2014 |
| CN01 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/54.6%) | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2016-07-21..2022-12-31 (100.0%/89.1%) | ALL+PV | ALL+PV | 2014 |
| CN02 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/59.9%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/77.7%) | ALL+PV | ALL+PV | 2014 |
| CN03 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | ALL | ALL+PV | 2014 |
| CN04 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/21.5%) | 2014-01-01..2022-12-31 (100.0%/99.8%) | - | E&C+PV | E&C+PV | 2014 |
| BN001 | 2016-09-26..2022-12-31 (100.0%/100.0%) | - | 2016-07-21..2022-12-31 (100.0%/96.3%) | 2016-07-21..2022-12-31 (100.0%/89.1%) | ALL | ALL | 2016 |
| BN002 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/54.6%) | 2014-01-01..2022-12-31 (100.0%/86.3%) | - | E&C+PV | E&C+PV | 2014 |
| BN003 | 2014-01-01..2022-12-31 (100.0%/99.0%) | - | - | - | E | E | 2014 |
| BN004 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | - | - | E | E | 2014 |
| BN005 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | - | - | E | E | 2014 |
| BN006 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | - | - | E | E | 2014 |
| BN007 | 2014-01-01..2022-12-31 (100.0%/85.7%) | - | - | - | E | E | 2014 |
| BN008 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | - | - | E | E | 2014 |
| BN009 | 2014-01-01..2022-12-31 (100.0%/83.5%) | - | - | - | E | E | 2014 |
| BN010 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/99.1%) | - | E&C | E&C | 2014 |
| BN011 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | - | - | E | E | 2014 |
| BN012 | 2014-01-01..2022-12-31 (100.0%/95.0%) | - | - | - | E | E | 2014 |
| BN013 | 2014-01-01..2022-12-31 (100.0%/96.6%) | - | - | - | E | E | 2014 |
| BN014 | 2014-01-01..2022-12-31 (100.0%/98.1%) | - | 2014-01-01..2022-12-31 (100.0%/41.2%) | - | E&C | E&C | 2014 |
| BN015 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | - | - | E | E | 2014 |
| BN016 | 2014-01-01..2022-12-31 (100.0%/99.6%) | - | - | - | E | E | 2014 |
| BN017 | 2014-01-01..2022-12-31 (100.0%/96.8%) | - | 2014-01-01..2022-12-31 (100.0%/87.0%) | - | E&C | E&C | 2014 |
| BN018 | 2018-09-18..2022-12-31 (100.0%/99.9%) | - | 2018-09-18..2022-12-31 (98.1%/95.9%) | - | E&C | E&C | 2018 |
| BN019 | 2014-01-01..2022-12-31 (100.0%/96.0%) | - | - | - | E | E | 2014 |
| BN020 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-01-01..2022-12-31 (100.0%/91.6%) | 2014-01-01..2022-12-31 (100.0%/77.7%) | ALL | ALL | 2014 |
| BN021 | 2014-01-01..2022-12-31 (100.0%/73.0%) | - | 2014-01-01..2022-12-31 (100.0%/71.1%) | - | E&C | E&C | 2014 |
| BN022 | 2014-01-01..2022-12-31 (100.0%/98.9%) | - | - | - | E | E | 2014 |
| BN023 | 2014-01-01..2022-12-31 (100.0%/82.3%) | - | - | - | E | E | 2014 |
| BN024 | 2014-01-01..2022-12-31 (100.0%/96.0%) | - | - | - | E | E | 2014 |
| BN025 | 2014-01-01..2022-12-31 (100.0%/99.1%) | - | - | - | E | E | 2014 |
| BN026 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/90.3%) | - | E&C | E&C | 2014 |
| BN027 | 2014-01-01..2022-12-31 (100.0%/96.7%) | - | - | - | E | E | 2014 |
| BN028 | 2014-01-01..2022-12-31 (100.0%/96.0%) | - | 2014-01-01..2022-12-31 (100.0%/69.6%) | - | E&C | E&C | 2014 |
| BN029 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/76.9%) | - | E&C | E&C | 2014 |
| BN030 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | - | - | E | E | 2014 |
| BN031 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | - | - | E | E | 2014 |
| BN032 | 2014-01-01..2022-12-31 (100.0%/99.2%) | 2014-01-01..2022-12-31 (100.0%/59.9%) | 2014-01-01..2022-12-31 (100.0%/92.0%) | - | E&C+PV | E&C+PV | 2014 |
| BN033 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-01-02..2022-12-31 (100.0%/99.2%) | - | E&C | E&C | 2014 |
| BN034 | 2014-01-01..2022-12-31 (100.0%/99.2%) | - | 2014-01-01..2022-12-31 (100.0%/86.6%) | - | E&C | E&C | 2014 |
| BN035 | 2014-01-01..2022-12-31 (100.0%/99.2%) | - | - | - | E | E | 2014 |
| BN036 | 2014-01-01..2022-12-31 (100.0%/96.9%) | - | 2014-01-01..2022-12-31 (100.0%/72.4%) | - | E&C | E&C | 2014 |
| BN037 | 2014-01-01..2022-12-31 (100.0%/99.8%) | 2014-01-01..2022-12-31 (100.0%/70.8%) | - | - | E+PV | E+PV | 2014 |
| BN038 | 2014-01-01..2022-12-31 (100.0%/99.8%) | - | 2014-01-01..2022-12-31 (100.0%/64.0%) | - | ALL | E&C | 2014 |
| BN039 | 2014-01-01..2022-12-31 (100.0%/97.8%) | - | - | - | E | E | 2014 |
| BN040 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/79.1%) | 2014-01-01..2022-12-31 (100.0%/98.2%) | 2014-01-01..2022-12-31 (100.0%/99.9%) | ALL+PV | ALL+PV | 2014 |
| BN041 | 2014-01-01..2022-12-31 (100.0%/99.8%) | 2014-01-01..2022-12-31 (100.0%/44.1%) | 2014-01-01..2022-12-31 (100.0%/90.2%) | 2014-01-01..2022-12-31 (100.0%/84.7%) | ALL+PV | ALL+PV | 2014 |
| BN042 | 2014-01-01..2022-12-31 (100.0%/96.2%) | 2014-01-01..2022-12-31 (100.0%/42.7%) | 2014-01-01..2022-12-31 (100.0%/98.3%) | 2014-01-01..2022-12-31 (100.0%/85.6%) | ALL+PV | ALL+PV | 2014 |
| BN043 | 2018-06-11..2022-12-31 (100.0%/99.8%) | - | 2018-06-11..2022-12-31 (100.0%/99.2%) | 2018-06-11..2022-12-31 (100.0%/67.9%) | ALL | ALL | 2018 |
| BN044 | 2014-01-01..2022-12-31 (100.0%/98.7%) | - | 2014-01-01..2022-12-31 (100.0%/80.7%) | - | E&C | E&C | 2014 |
| BN045 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/55.6%) | 2014-01-01..2022-12-31 (100.0%/97.1%) | 2014-01-01..2022-12-31 (100.0%/38.6%) | ALL+PV | ALL+PV | 2014 |
| BN046 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-01-01..2022-12-31 (100.0%/96.7%) | - | E&C | E&C | 2014 |
| BN047 | 2014-01-01..2022-12-31 (100.0%/97.5%) | 2014-01-01..2022-12-31 (100.0%/53.0%) | 2014-01-01..2022-12-31 (100.0%/91.5%) | - | ALL | E&C+PV | 2014 |
| BN048 | 2015-03-09..2022-12-31 (100.0%/99.9%) | - | - | - | E | E | 2015 |
| BN049 | 2014-01-01..2022-12-31 (100.0%/98.4%) | - | - | - | E | E | 2014 |
| BN050 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/51.3%) | - | - | E+PV | E+PV | 2014 |
| BN051 | 2014-01-01..2022-12-31 (100.0%/99.8%) | - | 2014-01-01..2022-12-31 (100.0%/96.0%) | 2014-01-01..2022-12-31 (100.0%/37.2%) | ALL | ALL | 2014 |
| BN052 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/53.5%) | 2014-01-01..2022-12-31 (100.0%/96.3%) | 2014-01-01..2022-12-31 (100.0%/31.2%) | ALL+PV | ALL+PV | 2014 |
| BN053 | 2015-08-19..2022-12-31 (98.8%/98.5%) | - | - | - | E | E | 2015 |
| BN054 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/53.1%) | 2014-01-01..2022-12-31 (100.0%/99.1%) | 2014-01-01..2022-12-31 (100.0%/59.1%) | ALL+PV | ALL+PV | 2014 |
| BN055 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/52.1%) | 2015-01-21..2022-12-31 (100.0%/0.0%) | - | E&H+PV | E+PV | 2014 |
| BN056 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/54.1%) | 2014-01-02..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/88.4%) | ALL+PV | ALL+PV | 2014 |
| BN057 | 2014-01-01..2022-12-31 (100.0%/99.7%) | 2014-01-01..2022-12-31 (100.0%/55.1%) | 2014-01-01..2022-12-31 (100.0%/77.0%) | 2014-01-01..2022-12-31 (100.0%/25.8%) | ALL+PV | ALL+PV | 2014 |
| BN058 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/63.9%) | - | ALL | E&C | 2014 |
| BN059 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-01-01..2022-12-31 (100.0%/95.8%) | 2014-01-01..2022-12-31 (100.0%/92.4%) | ALL | ALL | 2014 |
| BN060 | 2014-01-01..2022-12-31 (100.0%/97.7%) | - | 2014-01-01..2022-12-31 (100.0%/80.0%) | 2014-01-01..2022-12-31 (100.0%/43.4%) | ALL | ALL | 2014 |
| BN061 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/99.7%) | ALL | ALL | 2014 |
| BN062 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/87.2%) | 2014-01-01..2022-12-31 (100.0%/56.5%) | ALL | ALL | 2014 |
| BN063 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/90.6%) | 2014-01-01..2022-12-31 (100.0%/25.8%) | ALL+PV | ALL+PV | 2014 |
| BN064 | 2014-11-18..2022-12-31 (100.0%/99.8%) | 2014-01-01..2022-12-31 (100.0%/60.7%) | - | - | E+PV | E+PV | 2014 |
| BN065 | 2014-01-01..2022-12-31 (100.0%/98.9%) | - | 2014-01-01..2022-12-31 (100.0%/97.5%) | - | E&C | E&C | 2014 |
| BN066 | 2014-01-01..2022-12-31 (100.0%/98.9%) | 2014-01-01..2022-12-31 (100.0%/50.5%) | - | - | E+PV | E+PV | 2014 |
| BN067 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-01-01..2022-12-31 (100.0%/95.8%) | 2014-01-01..2022-12-31 (100.0%/52.2%) | ALL | ALL | 2014 |
| BN068 | 2019-03-19..2022-12-31 (100.0%/97.8%) | - | - | - | E | E | 2019 |
| BN069 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/55.6%) | 2014-01-01..2022-12-31 (100.0%/96.9%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | ALL+PV | ALL+PV | 2014 |
| BN070 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/57.1%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/88.3%) | ALL+PV | ALL+PV | 2014 |
| BN071 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/57.9%) | 2014-01-01..2022-12-31 (100.0%/99.8%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | ALL+PV | ALL+PV | 2014 |
| BN072 | 2014-01-01..2022-12-31 (100.0%/87.5%) | 2014-01-01..2022-12-31 (100.0%/51.6%) | 2014-01-01..2022-12-31 (100.0%/72.4%) | - | E&C+PV | E&C+PV | 2014 |
| BN073 | 2014-01-01..2022-12-31 (100.0%/98.1%) | - | 2014-01-01..2022-12-31 (100.0%/91.6%) | - | E&C | E&C | 2014 |
| BN074 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/55.2%) | 2014-01-01..2022-12-31 (100.0%/98.5%) | - | E&C+PV | E&C+PV | 2014 |
| BN075 | - | 2014-01-01..2022-12-31 (100.0%/60.4%) | - | - | -+PV | -+PV | 2014 |
| BN076 | 2014-01-01..2022-12-31 (100.0%/98.0%) | 2014-01-01..2022-12-31 (100.0%/73.0%) | 2014-01-01..2022-12-31 (100.0%/79.8%) | 2014-01-01..2022-12-31 (100.0%/45.1%) | ALL+PV | ALL+PV | 2014 |
| BN077 | 2014-01-01..2022-12-31 (100.0%/58.7%) | - | - | - | E | E | 2014 |
| BN078 | 2014-01-01..2022-12-31 (100.0%/90.7%) | - | 2014-01-01..2022-12-31 (100.0%/75.9%) | 2014-01-01..2022-12-31 (100.0%/79.6%) | ALL | ALL | 2014 |
| BN079 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/54.2%) | 2014-01-01..2022-12-31 (100.0%/99.7%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | ALL+PV | ALL+PV | 2014 |
| BN080 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/99.8%) | ALL | ALL | 2014 |
| BN081 | 2014-01-01..2022-12-31 (100.0%/99.1%) | - | 2014-01-01..2022-12-31 (100.0%/94.5%) | 2014-01-01..2022-12-31 (100.0%/99.1%) | ALL | ALL | 2014 |
| BN082 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/51.9%) | - | - | E+PV | E+PV | 2014 |
| BN083 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/92.8%) | 2014-01-01..2022-12-31 (100.0%/27.4%) | ALL | ALL | 2014 |
| BN084 | 2014-01-01..2022-12-31 (100.0%/99.3%) | - | 2014-01-01..2022-12-31 (100.0%/97.1%) | 2014-01-01..2022-12-31 (100.0%/53.5%) | ALL | ALL | 2014 |
| BN085 | 2014-01-01..2022-12-31 (100.0%/98.0%) | - | 2014-01-01..2022-12-31 (100.0%/97.3%) | 2014-01-01..2022-12-31 (100.0%/76.9%) | ALL | ALL | 2014 |
| BN086 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/99.2%) | 2014-01-01..2022-12-31 (100.0%/34.9%) | ALL | ALL | 2014 |
| BN087 | 2014-01-01..2022-12-31 (100.0%/98.7%) | - | - | - | E&H | E | 2014 |
| BN088 | 2014-01-01..2022-12-31 (100.0%/98.0%) | - | 2014-01-01..2022-12-31 (100.0%/67.9%) | - | ALL | E&C | 2014 |
| BN089 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/99.3%) | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | E&C+PV | E&C+PV | 2014 |
| BN090 | 2014-01-01..2022-12-31 (100.0%/97.2%) | - | 2014-01-01..2022-12-31 (100.0%/93.4%) | 2014-01-01..2022-12-31 (100.0%/37.3%) | ALL | ALL | 2014 |
| BN091 | 2014-07-16..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/56.6%) | - | - | E+PV | E+PV | 2014 |
| BN092 | 2014-01-01..2022-12-31 (100.0%/96.7%) | - | 2014-01-01..2022-12-31 (100.0%/98.1%) | 2014-01-01..2022-12-31 (100.0%/71.0%) | ALL | ALL | 2014 |
| BN093 | 2014-01-01..2022-12-31 (100.0%/99.1%) | - | 2014-01-01..2022-12-31 (100.0%/77.1%) | - | E&C | E&C | 2014 |
| BN094 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/83.2%) | 2014-01-01..2022-12-31 (100.0%/96.4%) | 2014-01-01..2022-12-31 (100.0%/94.0%) | ALL+PV | ALL+PV | 2014 |
| BN095 | 2014-01-01..2022-12-31 (100.0%/96.9%) | - | 2014-01-01..2022-12-31 (100.0%/88.2%) | 2014-01-01..2022-12-31 (100.0%/17.0%) | ALL | ALL | 2014 |
| BN096 | 2014-01-01..2022-12-31 (100.0%/97.1%) | - | 2014-01-01..2022-12-31 (100.0%/91.7%) | 2014-01-01..2022-12-31 (100.0%/52.2%) | ALL | ALL | 2014 |
| BN097 | 2014-01-01..2022-12-31 (100.0%/99.8%) | 2014-01-01..2022-12-31 (100.0%/51.3%) | 2014-01-01..2022-12-31 (100.0%/99.0%) | - | E&C+PV | E&C+PV | 2014 |
| BN098 | 2014-01-01..2022-12-31 (100.0%/96.9%) | 2014-01-01..2022-12-31 (100.0%/55.6%) | - | - | E+PV | E+PV | 2014 |
| BN099 | 2015-08-18..2022-12-31 (100.0%/99.6%) | 2014-01-01..2022-12-31 (100.0%/52.7%) | - | - | E+PV | E+PV | 2014 |
| BN100 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/60.5%) | 2014-01-01..2022-12-31 (100.0%/85.2%) | 2014-01-01..2022-12-31 (100.0%/25.7%) | ALL+PV | ALL+PV | 2014 |
| BN101 | 2014-01-01..2022-12-31 (100.0%/99.8%) | - | 2014-01-01..2022-12-31 (100.0%/99.0%) | 2014-01-01..2022-12-31 (100.0%/95.4%) | ALL | ALL | 2014 |
| BN102 | 2014-01-01..2022-12-31 (100.0%/90.3%) | - | 2014-01-01..2022-12-31 (100.0%/85.5%) | 2014-01-01..2022-12-31 (100.0%/84.9%) | ALL | ALL | 2014 |
| BN103 | 2014-01-01..2022-12-31 (100.0%/99.5%) | 2014-01-01..2022-12-31 (100.0%/56.0%) | 2014-01-01..2022-12-31 (100.0%/99.1%) | 2014-01-01..2022-12-31 (100.0%/41.9%) | ALL | ALL+PV | 2014 |
| BN104 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/74.3%) | ALL | ALL | 2014 |
| BN105 | 2014-01-01..2022-12-31 (100.0%/99.4%) | 2014-01-01..2022-12-31 (100.0%/49.1%) | 2014-08-11..2022-12-31 (99.7%/0.0%) | - | E&H+PV | E+PV | 2014 |
| BN106 | 2014-01-01..2022-12-31 (100.0%/99.7%) | - | - | - | ALL | E | 2014 |
| BN107 | 2014-01-01..2022-12-31 (100.0%/99.7%) | - | - | - | E&C | E | 2014 |
| BN108 | 2014-01-01..2022-12-31 (100.0%/99.7%) | - | - | - | E&C | E | 2014 |
| BN109 | 2014-01-01..2022-12-31 (100.0%/99.7%) | - | - | - | E&C | E | 2014 |
| BN110 | 2014-01-01..2022-12-31 (100.0%/70.3%) | - | - | - | E&H | E | 2014 |
| BN111 | 2014-01-01..2022-12-31 (100.0%/70.3%) | - | - | - | E&C | E | 2014 |
| BN112 | 2014-01-01..2022-12-31 (100.0%/70.3%) | - | - | - | E&C | E | 2014 |
| BN113 | 2014-01-01..2022-12-31 (100.0%/70.3%) | - | - | - | E&C | E | 2014 |
| BN114 | 2014-01-01..2022-12-31 (100.0%/90.2%) | 2014-01-01..2022-12-31 (100.0%/54.4%) | 2014-01-01..2022-12-31 (100.0%/85.1%) | 2014-01-01..2022-12-31 (100.0%/91.6%) | ALL+PV | ALL+PV | 2014 |
| BN115 | 2014-01-01..2022-12-31 (100.0%/99.7%) | 2014-01-01..2022-12-31 (100.0%/82.1%) | 2014-01-01..2022-12-31 (100.0%/99.4%) | 2014-01-01..2022-12-31 (100.0%/83.1%) | ALL+PV | ALL+PV | 2014 |
| BN116 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/98.2%) | 2014-01-01..2022-12-31 (100.0%/46.8%) | ALL | ALL | 2014 |
| BN117 | 2014-11-18..2022-12-31 (100.0%/99.7%) | - | - | - | E | E | 2014 |
| BN118 | 2014-01-01..2022-12-31 (100.0%/98.7%) | - | 2014-01-01..2022-12-31 (100.0%/73.7%) | 2014-01-01..2022-12-31 (100.0%/37.7%) | ALL | ALL | 2014 |
| BN119 | 2014-01-01..2022-12-31 (100.0%/97.9%) | 2014-01-01..2022-12-31 (100.0%/54.3%) | 2014-01-01..2022-12-31 (100.0%/94.2%) | - | E&C+PV | E&C+PV | 2014 |
| BN120 | 2014-01-01..2022-12-31 (100.0%/99.8%) | - | 2014-01-01..2022-12-31 (100.0%/55.6%) | - | ALL | E&C | 2014 |
| BN121 | 2014-01-01..2022-12-31 (100.0%/96.7%) | - | - | - | E | E | 2014 |
| BN122 | 2017-08-17..2022-12-31 (100.0%/95.9%) | - | 2017-09-13..2022-12-31 (100.0%/95.8%) | - | E&C | E&C | 2017 |
| BN123 | 2017-09-15..2022-12-31 (100.0%/95.2%) | - | 2017-09-15..2022-12-31 (92.1%/48.4%) | - | E&C | E&C | 2017 |
| BN124 | 2017-09-15..2022-12-31 (100.0%/95.2%) | - | 2017-09-15..2022-12-31 (100.0%/93.4%) | - | E&C | E&C | 2017 |
| BN125 | 2014-09-16..2022-12-31 (100.0%/96.7%) | - | - | - | E | E | 2014 |
| BN126 | 2014-08-19..2022-12-31 (100.0%/96.6%) | 2014-08-27..2022-12-31 (100.0%/95.0%) | - | - | E+PV | E+PV | 2014 |
| BN127 | 2014-08-19..2022-12-31 (100.0%/94.9%) | 2014-08-27..2022-12-31 (100.0%/93.4%) | - | - | E+PV | E+PV | 2014 |
| BN128 | 2014-01-01..2022-12-31 (100.0%/98.5%) | - | 2014-01-01..2022-12-31 (100.0%/80.8%) | - | E&C | E&C | 2014 |
| BN129 | 2014-10-02..2022-12-31 (100.0%/99.3%) | 2014-01-01..2022-12-31 (100.0%/54.1%) | - | - | E+PV | E+PV | 2014 |
| BN130 | 2014-01-01..2022-12-31 (100.0%/98.8%) | 2014-01-01..2022-12-31 (100.0%/54.2%) | - | - | E+PV | E+PV | 2014 |
| BN131 | 2014-01-01..2022-12-31 (100.0%/99.8%) | 2014-01-01..2022-12-31 (100.0%/53.9%) | - | - | E+PV | E+PV | 2014 |
| BN132 | 2014-01-01..2022-12-31 (100.0%/99.6%) | 2014-01-01..2022-12-31 (100.0%/51.6%) | 2014-01-01..2022-12-31 (100.0%/98.5%) | 2014-01-01..2022-12-31 (100.0%/31.0%) | ALL+PV | ALL+PV | 2014 |
| BN133 | 2014-01-01..2022-12-31 (100.0%/97.6%) | - | 2014-01-01..2022-12-31 (100.0%/92.9%) | - | ALL | E&C | 2014 |
| BN134 | 2014-11-18..2022-12-31 (100.0%/96.2%) | - | - | - | E | E | 2014 |
| BN135 | 2014-11-18..2022-12-31 (100.0%/99.7%) | - | - | - | E | E | 2014 |
| BN136 | 2014-01-01..2022-12-31 (100.0%/99.9%) | 2014-01-01..2022-12-31 (100.0%/50.1%) | 2014-01-01..2022-12-31 (100.0%/76.8%) | - | E&C+PV | E&C+PV | 2014 |
| BN137 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-05-09..2022-12-31 (100.0%/76.0%) | - | E&C | E&C | 2014 |
| BN138 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-05-09..2022-12-31 (100.0%/76.1%) | - | E&C | E&C | 2014 |
| BN139 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | - | - | E | E | 2014 |
| BN140 | 2014-01-01..2022-12-31 (100.0%/98.5%) | - | 2014-05-09..2022-12-31 (100.0%/77.6%) | - | E&C | E&C | 2014 |
| BN141 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-05-09..2022-12-31 (100.0%/76.1%) | - | E&C | E&C | 2014 |
| BN142 | 2017-11-07..2022-12-31 (100.0%/97.1%) | - | 2017-11-07..2022-12-31 (97.2%/92.7%) | - | E&C | E&C | 2017 |
| BN143 | 2014-01-01..2022-12-31 (100.0%/76.3%) | - | 2014-05-09..2022-12-31 (100.0%/75.3%) | - | E&C | E&C | 2014 |
| BN144 | 2014-01-01..2022-12-31 (100.0%/100.0%) | 2014-01-01..2022-12-31 (100.0%/21.5%) | 2014-04-15..2022-12-31 (100.0%/91.5%) | - | E&C+PV | E&C+PV | 2014 |
| BN145 | 2014-01-01..2022-12-31 (100.0%/99.9%) | - | 2014-05-09..2022-12-31 (100.0%/76.1%) | - | E&C | E&C | 2014 |
| BN146 | 2014-09-24..2022-12-31 (100.0%/89.5%) | - | 2014-04-15..2022-12-31 (100.0%/93.8%) | - | E&C | E&C | 2014 |
| BN147 | 2014-01-01..2022-12-31 (100.0%/100.0%) | - | 2014-01-01..2022-12-31 (100.0%/76.7%) | - | E&C | E&C | 2014 |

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

## 5. Imputation fingerprints

A raw (uncleaned) version is released in the same figshare archive (`raw data/`), so the mask below is exact: every cleaned cell is compared with the raw cell at the same file, column and hour. Only the metered columns (Electricity, PV, Cooling, Heat) of the 147 building files are classified cell by cell. Aggregate files and the derived columns (Total Energy, Emission) are recomputed by the authors' code (Sections 6-7) and are traced through the building masks.

Categories: `0` unchanged; `1` filled_from_empty; `2` filled_from_code; `3` replaced_value; `4` deleted_to_minus1; `5` placeholder_empty; `6` placeholder_code. `filled_from_code` means the raw cell held a negative code (almost always -0.01, the source's missing marker) and the cleaned cell holds a number. Codes 1-3 together are the filled-in values.

### 5.1 Cell counts by category (147 building files)

| variable | unchanged | filled_from_empty | filled_from_code | replaced_value | deleted_to_minus1 | placeholder_empty | placeholder_code | filled_total (1+2+3) |
|---|---|---|---|---|---|---|---|---|
| Electricity | 11,081,749 | 6,100 | 28,734 | 15,098 | 31 | 346,303 | 118,521 | 49,932 |
| PV | 3,601,178 | 1,072 | 13 | 15,143 | 0 | 351,331 | 7,627,799 | 16,228 |
| Cooling | 6,819,910 | 4,795 | 32,186 | 44,087 | 873,172 | 347,608 | 3,474,778 | 81,068 |
| Heat | 3,430,743 | 3,205 | 2 | 54,690 | 1,971,691 | 349,198 | 5,787,007 | 57,897 |

### 5.2 Real readings turned into the -1 placeholder (category 4)

44 building columns contain raw readings (>= 0) that are -1 in the cleaned file; in 36 of them the whole cleaned column is -1, and in 37 the raw column's upper quartile (valid values) is 0. With the authors' outlier rule (threshold = 5 x Q75), a Q75 of 0 makes every positive reading an 'outlier'; the remaining zeros then trigger the all-zero-column rule (`np.isclose(col, 0).all()` -> -1). Columns ranked by deleted positive readings (full list `results/audit/out/sec5_deleted_readings.csv`):

| file | variable | deleted_cells | deleted_positive | raw_positive_cells | raw_max | raw_Q75_valid | cleaned_column_all_minus1 |
|---|---|---|---|---|---|---|---|
| BN038 | Heat | 78,870 | 17,969 | 17,969 | 0.23 | 0 | 1 |
| BN058 | Heat | 78,868 | 17,797 | 17,797 | 0.05 | 0 | 1 |
| BN120 | Heat | 78,867 | 17,774 | 17,774 | 0.14 | 0 | 1 |
| BN108 | Cooling | 78,870 | 17,674 | 17,674 | 0.62 | 0 | 1 |
| BN113 | Cooling | 78,870 | 17,433 | 17,433 | 0.49 | 0 | 1 |
| BN107 | Cooling | 78,870 | 17,120 | 17,120 | 0.58 | 0 | 1 |
| BN074 | Heat | 78,868 | 15,716 | 15,716 | 0.06 | 0 | 1 |
| BN111 | Cooling | 78,870 | 15,043 | 15,043 | 0.49 | 0 | 1 |
| BN112 | Cooling | 78,870 | 14,783 | 14,783 | 0.39 | 0 | 1 |
| BN109 | Cooling | 78,870 | 14,254 | 14,254 | 0.62 | 0 | 1 |
| BN072 | Heat | 78,868 | 13,380 | 13,380 | 0.39 | 0 | 1 |
| BN088 | Heat | 78,868 | 12,705 | 12,705 | 4.24 | 0 | 1 |
| BN082 | Cooling | 78,870 | 10,344 | 10,344 | 155.1 | 0 | 1 |
| BN037 | Cooling | 78,870 | 10,344 | 10,344 | 1,307.4 | 0 | 1 |
| BN050 | Cooling | 78,839 | 10,313 | 10,313 | 10.45 | 0 | 1 |

| variable | files | deleted_cells | deleted_positive |
|---|---|---|---|
| Cooling | 17 | 873,172 | 142,974 |
| Electricity | 2 | 31 | 31 |
| Heat | 25 | 1,971,691 | 151,738 |

### 5.3 Filled-in cells by year (codes 1-3, 147 building files)

| variable | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---|---|---|---|---|---|---|---|---|
| Cooling | 15,032 | 14,380 | 12,530 | 9,171 | 7,165 | 5,493 | 7,868 | 5,657 | 3,772 |
| Electricity | 2,168 | 2,450 | 4,988 | 1,976 | 3,966 | 2,230 | 3,308 | 14,091 | 14,755 |
| Heat | 7,090 | 5,009 | 5,064 | 2,289 | 4,626 | 6,434 | 5,940 | 8,969 | 12,476 |
| PV | 1,630 | 472 | 828 | 3,183 | 3,740 | 2,032 | 2,821 | 1,509 | 13 |

Electricity filled-in cells by year (rows) and month (columns), summed over buildings:

| year | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2014 | 136 | 257 | 537 | 185 | 52 | 0 | 11 | 78 | 188 | 285 | 274 | 165 |
| 2015 | 208 | 240 | 352 | 232 | 174 | 60 | 60 | 81 | 259 | 259 | 292 | 233 |
| 2016 | 223 | 250 | 317 | 209 | 210 | 30 | 24 | 850 | 868 | 1,121 | 439 | 447 |
| 2017 | 484 | 125 | 100 | 47 | 58 | 28 | 16 | 140 | 180 | 149 | 525 | 124 |
| 2018 | 356 | 926 | 553 | 266 | 59 | 51 | 35 | 156 | 201 | 548 | 438 | 377 |
| 2019 | 302 | 402 | 201 | 219 | 42 | 66 | 72 | 169 | 289 | 171 | 93 | 204 |
| 2020 | 143 | 161 | 40 | 3 | 0 | 1 | 38 | 909 | 318 | 25 | 427 | 1,243 |
| 2021 | 1,906 | 1,300 | 1,079 | 1,249 | 2,716 | 519 | 588 | 693 | 720 | 981 | 1,115 | 1,225 |
| 2022 | 1,270 | 1,296 | 1,172 | 2,075 | 1,576 | 1,169 | 811 | 798 | 844 | 887 | 1,401 | 1,456 |

Ten buildings with the highest share of filled-in cells (E, PV, C, H pooled; share of non-placeholder cells):

| file | filled_total | active_cells | filled_share_pct |
|---|---|---|---|
| BN037 | 16,984 | 157,776 | 10.76 |
| BN053 | 6,705 | 63,854 | 10.5 |
| BN077 | 7,902 | 78,888 | 10.02 |
| BN123 | 8,478 | 89,145 | 9.51 |
| BN033 | 13,563 | 157,736 | 8.599 |
| BN142 | 6,853 | 88,999 | 7.7 |
| BN014 | 10,566 | 157,776 | 6.697 |
| BN139 | 5,171 | 78,888 | 6.555 |
| BN018 | 4,722 | 74,429 | 6.344 |
| BN144 | 14,199 | 234,154 | 6.064 |

### 5.4 Share of region and community values that come from filled-in building cells

`energy_share_pct` = sum over hours and member buildings of |filled cell value| / sum of |cell value| (placeholders as 0). `hours_*` count hours (of 78,888) in which at least one member cell is filled, or in which filled cells make up more than 10 % / 50 % of the aggregate.

| scope | variable | energy_share_pct | hours_any_filled | hours_share_gt_10pct | hours_share_gt_50pct | max_hourly_share_pct |
|---|---|---|---|---|---|---|
| Region | Electricity | 0.6801 | 32,251 | 1,542 | 19 | 100.0 |
| CN01 | Electricity | 0.02118 | 23 | 21 | 19 | 100.0 |
| CN02 | Electricity | 0.09456 | 1,096 | 61 | 18 | 100.0 |
| CN03 | Electricity | 0.7942 | 29,514 | 2,354 | 19 | 100.0 |
| CN04 | Electricity | 0.07279 | 6,167 | 29 | 19 | 100.0 |
| Region | PV | 0.2714 | 14,955 | 834 | 191 | 100.0 |
| CN01 | PV | 0.01164 | 20 | 9 | 9 | 100.0 |
| CN02 | PV | 4.907 | 850 | 814 | 814 | 100.0 |
| CN03 | PV | 0.2398 | 257 | 215 | 20 | 100.0 |
| CN04 | PV | 36.68 | 14,153 | 6,506 | 6,506 | 100.0 |
| Region | Cooling | 0.3727 | 46,797 | 95 | 19 | 100.0 |
| CN01 | Cooling | 0.1686 | 152 | 150 | 26 | 100.0 |
| CN02 | Cooling | 1.963 | 27,868 | 6,035 | 617 | 100.0 |
| CN03 | Cooling | 0.2442 | 30,687 | 46 | 19 | 100.0 |
| CN04 | Cooling | 0.921 | 8,581 | 2,148 | 70 | 100.0 |
| Region | Heat | 0.6131 | 33,238 | 611 | 20 | 100.0 |
| CN01 | Heat | 0.03931 | 29 | 28 | 28 | 100.0 |
| CN02 | Heat | 0.7279 | 123 | 122 | 122 | 100.0 |
| CN03 | Heat | 0.6188 | 33,184 | 621 | 20 | 100.0 |
| CN04 | Heat | NaN | 0 | 0 | 0 | 0 |

Region-level filled share by year (%):

| variable | pct_2014 | pct_2015 | pct_2016 | pct_2017 | pct_2018 | pct_2019 | pct_2020 | pct_2021 | pct_2022 |
|---|---|---|---|---|---|---|---|---|---|
| Electricity | 0.05401 | 0.1938 | 0.2029 | 0.1493 | 0.1162 | 0.08563 | 1.091 | 2.32 | 2.156 |
| PV | 0.8741 | 0.9028 | 0.114 | 0.2438 | 0.06028 | 0.04812 | 0.02451 | 0.0941 | 0.0001027 |
| Cooling | 0.6245 | 0.6016 | 0.5983 | 0.3202 | 0.1841 | 0.124 | 0.5061 | 0.2849 | 0.1871 |
| Heat | 0.9959 | 0.7833 | 1.275 | 0.2037 | 0.3235 | 0.288 | 0.5151 | 0.4245 | 0.7733 |

Hours in which more than 50 % of region Electricity comes from filled cells (19), with the number of the 147 buildings whose raw Electricity cell is empty at that hour:

| timestamp | E_filled_share | buildings_raw_empty |
|---|---|---|
| 2016-03-23 16:00 | 0.9994 | 146 |
| 2016-05-23 02:00 | 0.769 | 82 |
| 2021-04-21 08:00 | 1 | 147 |
| 2021-04-21 09:00 | 1 | 147 |
| 2021-05-18 19:00 | 1 | 147 |
| 2021-05-18 20:00 | 1 | 147 |
| 2021-05-18 21:00 | 1 | 147 |
| 2021-05-18 22:00 | 1 | 147 |
| 2021-05-18 23:00 | 1 | 147 |
| 2021-05-19 00:00 | 1 | 147 |
| 2021-05-19 01:00 | 1 | 147 |
| 2021-05-19 02:00 | 1 | 147 |
| 2021-05-19 03:00 | 1 | 147 |
| 2021-05-19 04:00 | 1 | 147 |
| 2021-05-19 05:00 | 1 | 147 |
| 2021-05-19 06:00 | 1 | 147 |
| 2021-05-19 07:00 | 1 | 147 |
| 2021-05-19 08:00 | 1 | 147 |
| 2021-05-19 09:00 | 1 | 126 |

### 5.5 The paper's missing-point counts

Paper: energy consumption 795,852, PV 12,625, GHG 50,364, weather 8,356 missing points. Candidate counts from the raw files (`not_leading` excludes the leading run and whole-column runs that the authors set to -1):

| scope | variable | raw_empty | raw_code_le_minus0p01 | raw_empty_or_code | empty_or_code_not_leading | empty_not_leading |
|---|---|---|---|---|---|---|
| 147 BN | Electricity | 352,403 | 147,255 | 499,658 | 35,580 | 6,100 |
| 147 BN | PV | 352,403 | 7,627,812 | 7,980,215 | 1,085 | 1,072 |
| 147 BN | Cooling | 352,403 | 3,506,964 | 3,859,367 | 37,451 | 4,996 |
| 147 BN | Heat | 352,403 | 5,787,009 | 6,139,412 | 3,716 | 3,711 |
| 147 BN | Total Energy | 352,403 | 44,148 | 396,551 | 50,134 | 6,127 |
| 147 BN | Emission | 352,403 | 39,715 | 392,118 | 45,701 | 6,127 |
| 152 files | Electricity | 352,620 | 147,358 | 499,978 | 35,900 | 6,317 |
| 152 files | PV | 352,501 | 7,627,812 | 7,980,313 | 1,183 | 1,170 |
| 152 files | Cooling | 352,638 | 3,506,964 | 3,859,602 | 37,686 | 5,231 |
| 152 files | Heat | 589,119 | 5,787,016 | 6,376,135 | 3,775 | 3,763 |
| 152 files | Total Energy | 589,237 | 44,249 | 633,486 | 50,405 | 6,297 |
| 152 files | Emission | 589,237 | 39,816 | 629,053 | 45,972 | 6,297 |

Exact matches with the paper's numbers among these 76 candidates (the table plus the sums E+C+H and E+C+H+TE per column and scope): none.

### 5.6 Weather file

| column | raw_empty | filled | changed_valid |
|---|---|---|---|
| Temperature | 187 | 187 | 0 |
| Dew Point | 187 | 187 | 0 |
| Humidity | 187 | 187 | 0 |
| Wind Speed | 187 | 187 | 0 |
| Wind Gust | 187 | 187 | 0 |
| Pressure | 187 | 187 | 0 |
| Precip | 187 | 187 | 0 |

Filled weather cells: 1,309 (paper: 8,356). The raw Temperature column has 72 gaps (runs of empty hours); the longest is 29 h starting 2020-11-07 20:00.

### 5.7 How well would the paper-method fingerprints find the filled cells?

If no raw file existed, filled cells would have to be guessed. The guess below flags a cell when it equals (within 0.0005, the 3-decimal rounding) the mean of its neighbours at +/-1 h, +/-24 h, +/-168 h or +/-720 h. A cell inside a straight-line segment of 3 points is the same condition as the +/-1 h rule (x_t = (x_t-1 + x_t+1)/2), so it adds nothing and is not listed separately. The second rule drops trivial matches where the cell and both neighbours are identical (e.g. zeros at night). Scored against the exact mask (codes 1-3 = positive) over the building files, active (non -1) cells only:

| variable | rule | flagged | true_filled | TP | precision | recall |
|---|---|---|---|---|---|---|
| Electricity | neighbour-mean (+/-1, 24, 168, 720 h) | 589,757 | 49,932 | 29,975 | 0.05083 | 0.6003 |
| Electricity | same, excluding constant triples | 76,809 | 49,932 | 24,553 | 0.3197 | 0.4917 |
| PV | neighbour-mean (+/-1, 24, 168, 720 h) | 1,653,309 | 16,228 | 14,601 | 0.008831 | 0.8997 |
| PV | same, excluding constant triples | 67,750 | 16,228 | 6,850 | 0.1011 | 0.4221 |
| Cooling | neighbour-mean (+/-1, 24, 168, 720 h) | 1,070,129 | 81,068 | 57,351 | 0.05359 | 0.7074 |
| Cooling | same, excluding constant triples | 85,968 | 81,068 | 45,569 | 0.5301 | 0.5621 |
| Heat | neighbour-mean (+/-1, 24, 168, 720 h) | 2,411,691 | 57,897 | 50,924 | 0.02112 | 0.8796 |
| Heat | same, excluding constant triples | 383,376 | 57,897 | 29,452 | 0.07682 | 0.5087 |

### 5.8 Running the authors' code on the released raw data

`a05b_run_authors_code.py` copies `energy_data_cleaning.py`, `energy_data_aggregation.py`, `weather_data_cleaning.py` and `weather_data_aggregation.py` unmodified into a scratch folder with a copy of the raw files, and runs them with Python 3.12.1, pandas 2.2.0, numpy 1.26.4 (the paper used Python 3.11, pandas 2.1.4, numpy 1.24.3). Two set-up deviations were needed to run them at all: (1) energy and weather raw files go in separate `raw data` folders, because each cleaning script crashes on the other's columns; (2) the CRAC output folder `kmeans和倍比法修正后的文件`, which both aggregation scripts read but no script creates, is supplied as a copy of the TCCA output. In `energy_data_aggregation.py` the only use of that folder sits under `if ...index[0] == -1`, which a 0-based RangeIndex never satisfies. In the weather run, raw columns whose first value is empty (the other branch condition): none.

| script | returncode | seconds | stdout_lines |
|---|---|---|---|
| energy_data_cleaning.py | 0 | 1,460.3 | 152 |
| energy_data_aggregation.py | 0 | 118.5 | 0 |
| weather_data_cleaning.py | 0 | 2.7 | 0 |
| weather_data_aggregation.py | 0 | 1.8 | 0 |

Comparison with the published cleaned files (cells differing by more than 1e-9, and by more than 0.0015). `energy_tcca_stage` = output of `energy_data_cleaning.py` alone (values there are rounded to 2 decimals for Total Energy and Emission); `energy_final` = after `energy_data_aggregation.py`:

| stage | column | files_compared | files_identical | cells_differing | cells_differing_gt_0p0015 | max_abs_diff |
|---|---|---|---|---|---|---|
| energy_tcca_stage | Electricity | 152 | 147 | 394,071 | 394,071 | 108,835.4 |
| energy_tcca_stage | PV | 152 | 147 | 258,136 | 258,136 | 13,441.6 |
| energy_tcca_stage | Cooling | 152 | 147 | 378,430 | 378,430 | 13,243.2 |
| energy_tcca_stage | Heat | 152 | 148 | 292,307 | 292,306 | 23.14 |
| energy_tcca_stage | Emission | 152 | 0 | 10,275,449 | 8,226,281 | 60.53 |
| energy_tcca_stage | Total Energy | 152 | 0 | 10,229,919 | 8,047,160 | 380.3 |
| energy_final | Electricity | 152 | 152 | 0 | 0 | 0 |
| energy_final | PV | 152 | 152 | 0 | 0 | 0 |
| energy_final | Cooling | 152 | 152 | 0 | 0 | 0 |
| energy_final | Heat | 152 | 152 | 0 | 0 | 0 |
| energy_final | Emission | 152 | 152 | 0 | 0 | 0 |
| energy_final | Total Energy | 152 | 152 | 0 | 0 | 0 |
| weather_final | Temperature | 1 | 1 | 0 | 0 | 0 |
| weather_final | Dew Point | 1 | 1 | 0 | 0 | 0 |
| weather_final | Humidity | 1 | 1 | 0 | 0 | 0 |
| weather_final | Wind Speed | 1 | 1 | 0 | 0 | 0 |
| weather_final | Wind Gust | 1 | 1 | 0 | 0 | 0 |
| weather_final | Pressure | 1 | 1 | 0 | 0 | 0 |
| weather_final | Precip | 1 | 1 | 0 | 0 | 0 |

At the `energy_tcca_stage` the files that differ in Electricity, PV, Cooling and Heat are only the five aggregate files (CN01, CN02, CN03, CN04, Total); Total Energy and Emission differ in every file. `energy_data_aggregation.py` then recomputes Total Energy and Emission and rebuilds the aggregate files as sums of the building files.

Result: energy files identical in every cell (152 of 152 files identical in every column); weather file identical in every cell. In both aggregation runs the branch that copies values from the CRAC folder was not taken (energy: unreachable condition; weather: no raw column starts with an empty value), so the stand-in folder's content did not enter the output. The published files are therefore the output of the repository's TCCA cleaning and aggregation code with no k-means or ratio correction applied.

The cleaning script writes its own count of missing (`NA`) and outlier cells per file and column (`空值异常值统计.csv`, after its leading-gap and whole-column rules). Totals over the 152 energy files:

| type | Electricity | PV | Cooling | Heat | Emission |
|---|---|---|---|---|---|
| NA | 35,900 | 1,183 | 37,686 | 3,775 | 45,972 |
| outlier | 15,146 | 15,147 | 187,065 | 206,449 | 83,887 |

Paper: energy consumption 795,852, PV 12,625, GHG 50,364. Exact matches among NA, outlier and NA+outlier sums (E+C+H, PV, Emission; all files or BN only): none.

Interior -1 Electricity cells (Section 3.2) in the published files and in the re-run:

| file | interior_minus1_published | same_cells_minus1_in_rerun |
|---|---|---|
| BN018 | 15 | 15 |
| BN048 | 2 | 2 |
| BN053 | 744 | 744 |
| BN142 | 16 | 16 |

## 6. Hierarchy consistency

Cleaned files, every hour (78,888). Building and aggregate files store values rounded to 3 decimals, so differences up to about 0.001 are rounding; `share_gt_tol` uses 0.0015. Two placeholder rules are tested: -1 replaced by 0 before summing (for both the parts and the aggregate), and -1 kept as -1.

### 6.1 Rule '-1 treated as 0'

| check | variable | max_abs_diff | mean_abs_diff | share_gt_1e6 | share_gt_tol | max_rel_err |
|---|---|---|---|---|---|---|
| CN01 - sum(members) | Electricity | 6.821e-13 | 8.04e-14 | 0 | 0 | 4.608e-16 |
| CN02 - sum(members) | Electricity | 1.364e-12 | 1.54e-13 | 0 | 0 | 5.779e-16 |
| CN03 - sum(members) | Electricity | 3.638e-11 | 5.869e-12 | 0 | 0 | 1.616e-15 |
| CN04 - sum(members) | Electricity | 4.547e-13 | 7.796e-14 | 0 | 0 | 4.377e-16 |
| Total - sum(CN01..CN04) | Electricity | 7.276e-12 | 1.267e-12 | 0 | 0 | 3.357e-16 |
| Total - sum(BN001..BN147) | Electricity | 5.093e-11 | 7.296e-12 | 0 | 0 | 1.845e-15 |
| CN01 - sum(members) | PV | 0 | 0 | 0 | 0 | 0 |
| CN02 - sum(members) | PV | 0 | 0 | 0 | 0 | 0 |
| CN03 - sum(members) | PV | 2.728e-12 | 1.72e-13 | 0 | 0 | 6.946e-16 |
| CN04 - sum(members) | PV | 0 | 0 | 0 | 0 | 0 |
| Total - sum(CN01..CN04) | PV | 9.095e-13 | 6.624e-14 | 0 | 0 | 2.776e-16 |
| Total - sum(BN001..BN147) | PV | 3.638e-12 | 1.792e-13 | 0 | 0 | 8.532e-16 |
| CN01 - sum(members) | Cooling | 1.137e-13 | 8.99e-15 | 0 | 0 | 2.606e-16 |
| CN02 - sum(members) | Cooling | 2.274e-13 | 1.683e-14 | 0 | 0 | 4.39e-16 |
| CN03 - sum(members) | Cooling | 1.273e-11 | 1.083e-12 | 0 | 0 | 9.962e-16 |
| CN04 - sum(members) | Cooling | 4.547e-13 | 3.882e-14 | 0 | 0 | 4.115e-16 |
| Total - sum(CN01..CN04) | Cooling | 3.638e-12 | 3.459e-13 | 0 | 0 | 3.234e-16 |
| Total - sum(BN001..BN147) | Cooling | 1.455e-11 | 1.374e-12 | 0 | 0 | 1.064e-15 |
| CN01 - sum(members) | Heat | 0 | 0 | 0 | 0 | 0 |
| CN02 - sum(members) | Heat | 0 | 0 | 0 | 0 | 0 |
| CN03 - sum(members) | Heat | 7.105e-15 | 8.443e-16 | 0 | 0 | 8.479e-16 |
| CN04 - sum(members) | Heat | 0 | 0 | 0 | 0 | NaN |
| Total - sum(CN01..CN04) | Heat | 1.776e-15 | 2.003e-16 | 0 | 0 | 2.22e-16 |
| Total - sum(BN001..BN147) | Heat | 7.105e-15 | 8.909e-16 | 0 | 0 | 8.31e-16 |
| CN01 - sum(members) | Total Energy | 5.329e-15 | 5.317e-16 | 0 | 0 | 5.115e-16 |
| CN02 - sum(members) | Total Energy | 7.105e-15 | 7.853e-16 | 0 | 0 | 5.852e-16 |
| CN03 - sum(members) | Total Energy | 3.411e-13 | 3.916e-14 | 0 | 0 | 1.463e-15 |
| CN04 - sum(members) | Total Energy | 7.105e-15 | 7.455e-16 | 0 | 0 | 3.82e-16 |
| Total - sum(CN01..CN04) | Total Energy | 1.137e-13 | 8.723e-15 | 0 | 0 | 3.397e-16 |
| Total - sum(BN001..BN147) | Total Energy | 4.547e-13 | 4.907e-14 | 0 | 0 | 1.758e-15 |
| CN01 - sum(members) | Emission | 8.882e-16 | 1.094e-16 | 0 | 0 | 5.204e-16 |
| CN02 - sum(members) | Emission | 1.332e-15 | 1.37e-16 | 0 | 0 | 5.64e-16 |
| CN03 - sum(members) | Emission | 5.684e-14 | 5.979e-15 | 0 | 0 | 1.446e-15 |
| CN04 - sum(members) | Emission | 1.776e-15 | 1.223e-16 | 0 | 0 | 3.951e-16 |
| Total - sum(CN01..CN04) | Emission | 1.421e-14 | 1.404e-15 | 0 | 0 | 3.549e-16 |
| Total - sum(BN001..BN147) | Emission | 6.395e-14 | 7.672e-15 | 0 | 0 | 1.534e-15 |

### 6.2 Rule '-1 included as -1'

| check | variable | max_abs_diff | mean_abs_diff | share_gt_1e6 | share_gt_tol | max_rel_err |
|---|---|---|---|---|---|---|
| CN01 - sum(members) | Electricity | 1 | 0.3041 | 0.3041 | 0.3041 | 0.005393 |
| CN02 - sum(members) | Electricity | 1 | 0.5239 | 0.5239 | 0.5239 | 0.004106 |
| CN03 - sum(members) | Electricity | 18 | 4.555 | 1 | 1 | 0.004958 |
| CN04 - sum(members) | Electricity | 2 | 0.5091 | 0.4281 | 0.4281 | 0.0174 |
| Total - sum(CN01..CN04) | Electricity | 7.276e-12 | 1.267e-12 | 0 | 0 | 3.357e-16 |
| Total - sum(BN001..BN147) | Electricity | 22 | 5.893 | 1 | 1 | 0.004903 |
| CN01 - sum(members) | PV | 10 | 10 | 1 | 1 | 1,000.0 |
| CN02 - sum(members) | PV | 24 | 24 | 1 | 1 | 2,400.0 |
| CN03 - sum(members) | PV | 59 | 57.15 | 1 | 1 | 300.0 |
| CN04 - sum(members) | PV | 10 | 10 | 1 | 1 | 10,000.0 |
| Total - sum(CN01..CN04) | PV | 9.095e-13 | 6.624e-14 | 0 | 0 | 2.776e-16 |
| Total - sum(BN001..BN147) | PV | 103.0 | 101.1 | 1 | 1 | 420.8 |
| CN01 - sum(members) | Cooling | 9 | 8.284 | 1 | 1 | 450.0 |
| CN02 - sum(members) | Cooling | 15 | 13.53 | 1 | 1 | 16.05 |
| CN03 - sum(members) | Cooling | 41 | 35.96 | 1 | 1 | 0.1215 |
| CN04 - sum(members) | Cooling | 10 | 1.742 | 1 | 1 | 100.0 |
| Total - sum(CN01..CN04) | Cooling | 3.638e-12 | 3.459e-13 | 0 | 0 | 3.234e-16 |
| Total - sum(BN001..BN147) | Cooling | 75 | 59.52 | 1 | 1 | 0.1756 |
| CN01 - sum(members) | Heat | 10 | 10 | 1 | 1 | 1,000.0 |
| CN02 - sum(members) | Heat | 24 | 24 | 1 | 1 | 4,800.0 |
| CN03 - sum(members) | Heat | 58 | 57.49 | 1 | 1 | 356.2 |
| CN04 - sum(members) | Heat | 10 | 10 | 1 | 1 | 10 |
| Total - sum(CN01..CN04) | Heat | 2 | 1.284 | 1 | 1 | 3.333 |
| Total - sum(BN001..BN147) | Heat | 104.0 | 102.8 | 1 | 1 | 340.0 |
| CN01 - sum(members) | Total Energy | 5.329e-15 | 5.317e-16 | 0 | 0 | 5.115e-16 |
| CN02 - sum(members) | Total Energy | 7.105e-15 | 7.853e-16 | 0 | 0 | 5.852e-16 |
| CN03 - sum(members) | Total Energy | 3.411e-13 | 3.916e-14 | 0 | 0 | 1.463e-15 |
| CN04 - sum(members) | Total Energy | 7.105e-15 | 7.455e-16 | 0 | 0 | 3.82e-16 |
| Total - sum(CN01..CN04) | Total Energy | 1.137e-13 | 8.723e-15 | 0 | 0 | 3.397e-16 |
| Total - sum(BN001..BN147) | Total Energy | 4.547e-13 | 4.907e-14 | 0 | 0 | 1.758e-15 |
| CN01 - sum(members) | Emission | 8.882e-16 | 1.094e-16 | 0 | 0 | 5.204e-16 |
| CN02 - sum(members) | Emission | 1.332e-15 | 1.37e-16 | 0 | 0 | 5.64e-16 |
| CN03 - sum(members) | Emission | 5.684e-14 | 5.979e-15 | 0 | 0 | 1.446e-15 |
| CN04 - sum(members) | Emission | 1.776e-15 | 1.223e-16 | 0 | 0 | 3.951e-16 |
| Total - sum(CN01..CN04) | Emission | 1.421e-14 | 1.404e-15 | 0 | 0 | 3.549e-16 |
| Total - sum(BN001..BN147) | Emission | 6.395e-14 | 7.672e-15 | 0 | 0 | 1.534e-15 |

Summary by rule:

| placeholder_rule | max_of_max_abs_diff | checks_with_share_gt_tol_0 | n_checks |
|---|---|---|---|
| -1 included as -1 | 104.0 | 15 | 36 |
| -1 treated as 0 | 5.093e-11 | 36 | 36 |

Aggregate cells equal to -1, and whether all member buildings are -1 at those hours:

| file | variable | agg_eq_minus1_hours | members_all_minus1_hours | agg_minus1_and_members_all_minus1 |
|---|---|---|---|---|
| CN01 | Heat | 22,380 | 22,380 | 22,380 |
| CN04 | Heat | 78,888 | 78,888 | 78,888 |

### 6.3 Building-to-community assignment recovered from the data

Least-squares fit of each community series on all 147 building series (placeholders as 0, constant series dropped). If the paper's mapping holds, member coefficients are 1 and non-member coefficients 0:

| variable | community | n_members_claimed | n_members_with_data | member_coef_min | member_coef_max | nonmember_abs_coef_max | n_coef_gt_0p5 | resid_max_abs |
|---|---|---|---|---|---|---|---|---|
| Electricity | CN01 | 11 | 11 | 1 | 1 | 6.657e-13 | 11 | 5.025e-11 |
| Electricity | CN02 | 25 | 25 | 1 | 1 | 1.022e-12 | 25 | 1.303e-10 |
| Electricity | CN03 | 100 | 99 | 1 | 1 | 3.524e-13 | 99 | 8.731e-11 |
| Electricity | CN04 | 11 | 11 | 1 | 1 | 6.132e-13 | 11 | 6.73e-11 |
| Cooling | CN01 | 11 | 3 | 1 | 1 | 2.162e-13 | 3 | 2.728e-12 |
| Cooling | CN02 | 25 | 12 | 1 | 1 | 5.073e-13 | 12 | 2.615e-12 |
| Cooling | CN03 | 100 | 66 | 1 | 1 | 7.461e-14 | 66 | 3.456e-11 |
| Cooling | CN04 | 11 | 10 | 1 | 1 | 7.353e-13 | 10 | 1.728e-11 |

Buildings assigned (coefficient > 0.5) and agreeing with the paper's mapping: Electricity 146 of 146; Cooling 91 of 91.

### 6.4 The raw files: measured community totals vs sum of buildings

In the raw files, CN01-CN04 and Total are the totals the source publishes for each campus and for the university (`collect energy data.py` downloads building 'Total' of each campus). Below, raw member cells that are empty, negative codes or above 1e7 count as 0, and raw aggregate cells that are empty, <= 0 or above 1e7 are skipped. `pooled_sum_over_agg_pct` = sum of members / measured aggregate, over compared hours; `pct_<year>` = same, by year:

| variable | aggregate | n_members | raw_agg_cells_gt_1e7 | hours_compared | pooled_sum_over_agg_pct | median_hourly_ratio_pct | share_hours_within_1pct | pct_2014 | pct_2015 | pct_2016 | pct_2017 | pct_2018 | pct_2019 | pct_2020 | pct_2021 | pct_2022 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Electricity | CN01 | 11 | 0 | 78,857 | 99.19 | 99.16 | 0.6403 | 98.96 | 98.97 | 98.98 | 99.48 | 99.1 | 99.11 | 99.14 | 99.28 | 99.65 |
| Electricity | CN02 | 25 | 0 | 78,859 | 97.25 | 97.56 | 0.1677 | 96.65 | 96.59 | 99.5 | 97.6 | 97.62 | 97.2 | 97.55 | 96.22 | 96.15 |
| Electricity | CN03 | 100 | 0 | 78,740 | 99.84 | 99.39 | 0.1412 | 85.89 | 96.48 | 96.71 | 97.73 | 99.94 | 101.2 | 104.1 | 106.2 | 115.0 |
| Electricity | CN04 | 11 | 0 | 77,631 | 98.18 | 98.46 | 0.3025 | 95.47 | 97.69 | 97.79 | 97.66 | 99.43 | 99.27 | 98.91 | 98.95 | 99.05 |
| Electricity | Total | 147 | 13 | 78,754 | 99.66 | 99.29 | 0.154 | 87.72 | 96.63 | 97 | 97.82 | 100.4 | 100.7 | 103.1 | 104.7 | 112.1 |
| Electricity | Total vs CN01-04 | 4 | 13 | 78,754 | 100.0 | 100.0 | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Cooling | CN01 | 11 | 0 | 78,763 | 163.9 | 175.2 | 0.2803 | 99.99 | 108.4 | 134.0 | 193.8 | 183.4 | 176.9 | 173.0 | 215.0 | 197.2 |
| Cooling | CN02 | 25 | 0 | 78,052 | 124.0 | 126.0 | 0.03576 | 114.4 | 152.5 | 151.3 | 145.1 | 128.3 | 109.3 | 110.6 | 105.6 | 114.0 |
| Cooling | CN03 | 100 | 0 | 78,841 | 81.52 | 82.85 | 0.0002156 | 82.28 | 76.53 | 72.66 | 76.97 | 81.57 | 83.09 | 87.01 | 87.58 | 88.79 |
| Cooling | CN04 | 11 | 0 | 78,501 | 160.2 | 156.8 | 0.255 | 163.2 | 173.1 | 162.3 | 183.2 | 182.0 | 169.3 | 106.8 | 102.6 | 145.7 |
| Cooling | Total | 147 | 0 | 78,869 | 88.69 | 89.59 | 0.02905 | 88.51 | 85.25 | 80.91 | 86.25 | 90.3 | 91.89 | 89.85 | 90.57 | 95.99 |
| Cooling | Total vs CN01-04 | 4 | 0 | 78,869 | 100.0 | 100.0 | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Heat | CN01 | 11 | 0 | 0 | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN |
| Heat | CN02 | 25 | 0 | 0 | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN |
| Heat | CN03 | 100 | 0 | 78,851 | 83.77 | 87.73 | 0.05398 | 75.08 | 70.76 | 79.71 | 81.91 | 86.57 | 86.48 | 88.28 | 93.6 | 100.6 |
| Heat | CN04 | 11 | 0 | 0 | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN |
| Heat | Total | 147 | 10 | 78,852 | 82.26 | 89.53 | 0.05443 | 75.1 | 70.9 | 80.65 | 83.89 | 89.82 | 90.98 | 90.77 | 95.56 | 69.11 |
| Heat | Total vs CN01-04 | 4 | 10 | 78,852 | 96.06 | 100.0 | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 67.15 |
| PV | CN01 | 11 | 0 | 43,416 | 99.98 | 100.0 | 0.9374 | 99.98 | 99.8 | 100.0 | 100.0 | 99.98 | 99.97 | 100.0 | 100.0 | 100.0 |
| PV | CN02 | 25 | 0 | 56,413 | 2.238 | 3.015 | 0.2242 | 2.414 | 2.886 | 2.92 | 3.088 | 3.087 | 2.893 | 0.8387 | 1.237 | 0.07002 |
| PV | CN03 | 100 | 0 | 78,850 | 53.55 | 58.14 | 0.02406 | 52.64 | 54.58 | 54.76 | 57.28 | 54.56 | 51.78 | 50.59 | 51.26 | 54.29 |
| PV | CN04 | 11 | 0 | 49,244 | 0.547 | 0 | 0.1077 | 0.5332 | 0.05314 | 0.1518 | 1.06 | 1.386 | 0.4341 | 0.8738 | 0.1755 | 0.0099 |
| PV | Total | 147 | 0 | 78,868 | 37.94 | 45.99 | 0.03147 | 36.23 | 39.49 | 38.08 | 39.54 | 39.05 | 36.98 | 35.09 | 35.86 | 41.75 |
| PV | Total vs CN01-04 | 4 | 0 | 78,868 | 100.0 | 100.0 | 0.9981 | 100.0 | 100.0 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Cleaned aggregate files vs raw aggregate files at the same hours (raw value in (0, 1e7], cleaned value not -1). The cleaned aggregates are sums of the 147 cleaned building files, not the source's measured totals:

| variable | file | hours | raw_cells_gt_1e7 | raw_max | pooled_cleaned_over_raw_pct | median_hourly_ratio_pct | share_hours_equal |
|---|---|---|---|---|---|---|---|
| Electricity | Total | 78,754 | 13 | 1.29e+36 | 100.2 | 99.29 | 0 |
| Electricity | CN01 | 78,857 | 0 | 2,432.8 | 99.19 | 99.16 | 0.004261 |
| Electricity | CN02 | 78,859 | 0 | 3,998.9 | 97.17 | 97.56 | 0.0001014 |
| Electricity | CN03 | 78,740 | 0 | 577,201.1 | 100.5 | 99.42 | 1.27e-05 |
| Electricity | CN04 | 77,631 | 0 | 4,395.3 | 97.67 | 98.33 | 0.0001159 |
| Cooling | Total | 78,869 | 0 | 417,462.3 | 87.3 | 88.21 | 0 |
| Cooling | CN01 | 78,763 | 0 | 560.6 | 164.1 | 175.2 | 0.09253 |
| Cooling | CN02 | 78,052 | 0 | 1,193.2 | 117.4 | 125.6 | 0.0001153 |
| Cooling | CN03 | 78,841 | 0 | 416,458.1 | 80.53 | 81.31 | 0 |
| Cooling | CN04 | 78,501 | 0 | 2,902.3 | 156.0 | 156.0 | 0.1077 |
| Heat | Total | 78,852 | 10 | 8.44e+30 | 79.59 | 88.11 | 0.005491 |
| Heat | CN01 | 0 | 0 | NaN | NaN | NaN | NaN |
| Heat | CN02 | 0 | 0 | NaN | NaN | NaN | NaN |
| Heat | CN03 | 78,851 | 0 | 55.39 | 81.03 | 86.62 | 0.005491 |
| Heat | CN04 | 0 | 0 | NaN | NaN | NaN | NaN |
| PV | Total | 78,868 | 0 | 111,938.6 | 37.81 | 44.9 | 0.001598 |
| PV | CN01 | 43,416 | 0 | 68.33 | 99.98 | 100.0 | 0.7626 |
| PV | CN02 | 56,413 | 0 | 1,612.7 | 2.196 | 2.964 | 0.2114 |
| PV | CN03 | 78,850 | 0 | 109,640.2 | 53.51 | 58.14 | 0.001725 |
| PV | CN04 | 49,244 | 0 | 5,361.6 | 0.04275 | 0 | 0.07018 |

## 7. Derived variables

### 7.1 Total Energy

Residual = Total Energy in the cleaned file minus the formula applied to the same row's Electricity, Cooling and Heat, each clipped at 0 (so -1 placeholders contribute 0, as in the authors' code). Building files only (147 x 78,888 cells); cleaned values are rounded to 3 decimals.

| formula | factor_E | factor_C | max_abs_resid | mean_abs_resid | share_cells_gt_0p001 | files_all_within_0p001 | mean_rel_resid_pct |
|---|---|---|---|---|---|---|---|
| paper: E*3412/1e6 + C*3.51685*3412/1e6 + H | 0.003412 | 0.012 | 0.03457 | 0.0005421 | 0.09347 | 57 | 0.2064 |
| code: E*3.41/1000 + C*3.41/0.284/1000 + H | 0.00341 | 0.01201 | 0.0005 | 0.0002329 | 0 | 147 | 0.1964 |
| glossary: 1 kWh = 3.4 kBtu, 1 Ton-h = 11.972 kBtu | 0.0034 | 0.01197 | 0.1722 | 0.003532 | 0.5137 | 16 | 0.3872 |

Aggregate files, code formula applied to the aggregate's own Electricity/Cooling/Heat (their Total Energy is the sum of building Total Energy, Section 6):

| file | max_abs_resid_code_formula | mean_abs_resid | share_gt_0p01 |
|---|---|---|---|
| Total | 0.01558 | 0.002707 | 0.003461 |
| CN01 | 0.004114 | 0.0007444 | 0 |
| CN02 | 0.006143 | 0.001132 | 0 |
| CN03 | 0.0129 | 0.002238 | 0.0006718 |
| CN04 | 0.00608 | 0.0007433 | 0 |

Largest building residuals under the code formula:

| file | timestamp | Electricity | Cooling | Heat | TotalEnergy | code_formula |
|---|---|---|---|---|---|---|
| BN049 | 2021-07-25 02:00 | 5,650.0 | -1 | -1 | 19.27 | 19.27 |
| BN091 | 2019-02-20 05:00 | 2,050.0 | -1 | -1 | 6.99 | 6.991 |
| BN091 | 2016-07-21 13:00 | 3,050.0 | -1 | -1 | 10.4 | 10.4 |
| BN091 | 2021-01-22 18:00 | 2,450.0 | -1 | -1 | 8.354 | 8.354 |
| BN049 | 2018-12-23 12:00 | 2,650.0 | -1 | -1 | 9.036 | 9.037 |

Raw files (source's own 'Combined mmBTU'): least-squares fit of raw Total Energy on raw Electricity, Cooling and Heat over 5,323,410 valid building cells gives factors E 0.003412, C 0.012000, H 0.9996 (median |residual| 0.0026, p99 0.0086 mmBTU).

### 7.2 Emission

Factor from the paper's numbers: (1191.35 + 0.01913 x 21 + 0.01558 x 310) / 2204.62 = 0.542761 t CO2e per MWh. Two formulas, building files:

- own-building PV: Emission = (TotalEnergy x 1000/3.41 - max(PV,0)) / 1000 x factor (as in `energy_data_aggregation.py` lines 56-59);

- shared PV: the region's PV is split across buildings in proportion to their Total Energy and subtracted (as the paper's text describes).

| formula | max_abs_resid | mean_abs_resid | share_cells_gt_0p001 | files_all_within_0p001 |
|---|---|---|---|---|
| own-building PV (code) | 0.0005795 | 0.0002376 | 0 | 147 |
| region PV shared by consumption (paper text) | 0.9768 | 0.008138 | 0.3402 | 3 |

Region: formula applied to the region's Total Energy and PV vs the region's Emission column: max |diff| 0.0154 t, mean 0.00278 t (0.0099 % of mean emission). The formula is linear, so the region value equals the sum of building values up to rounding: each of the 147 building values is rounded to 3 decimals, which bounds the difference by 147 x 0.0005 = 0.0735 t.

Per building (147 with non-constant Emission): Pearson corr(Emission, Total Energy) min -0.0600, median 0.999839, 88 buildings above 0.999. corr(Emission, PV) over the 46 buildings with PV: min -0.999, median 0.139, max 0.473.

Emission / Total Energy by year [t per mmBTU]. For a building without PV the code formula gives the constant factor/3.41 = 0.159167. `raw_source_*` = the source's own 'Combined Tons Carbon' / 'Combined mmBTU' in the raw building files (valid cells):

| year | region_GHG_over_TE | noPV_buildings_GHG_over_TE | raw_source_GHG_over_TE_median | raw_source_GHG_over_TE_pooled |
|---|---|---|---|---|
| 2014 | 0.154461 | 0.159167 | 0.182692 | 0.182737 |
| 2015 | 0.154242 | 0.159169 | 0.182721 | 0.182757 |
| 2016 | 0.154380 | 0.159171 | 0.182705 | 0.182760 |
| 2017 | 0.154524 | 0.159167 | 0.182668 | 0.182734 |
| 2018 | 0.155216 | 0.159163 | 0.182724 | 0.182769 |
| 2019 | 0.154924 | 0.159162 | 0.182768 | 0.182803 |
| 2020 | 0.154449 | 0.159168 | 0.182692 | 0.182773 |
| 2021 | 0.154923 | 0.159165 | 0.182692 | 0.182758 |
| 2022 | 0.155045 | 0.159167 | 0.182648 | 0.182728 |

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

## 9. Statistical profile and real-world signals

### 9.1 Descriptive statistics (hourly values, -1 cells excluded)

Units: Electricity and PV kW, Cooling Ton, Heat and Total Energy mmBTU, Emission t.

| file | variable | n_minus1 | mean | std | min | p1 | p50 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|
| Total | Electricity | 0 | 25,784.4 | 5,201.6 | 1,631.6 | 16,309.6 | 24,904.6 | 39,254.1 | 45,834.4 |
| Total | PV | 0 | 1,500.1 | 2,037.6 | 0.24 | 1.04 | 65.84 | 6,562.3 | 7,677.2 |
| Total | Cooling | 0 | 7,328.1 | 4,095.9 | 353.2 | 1,712.0 | 6,476.7 | 17,309.1 | 20,680.4 |
| Total | Heat | 0 | 6.12 | 1.788 | 0.3 | 3.53 | 5.72 | 11.11 | 14.96 |
| Total | Total Energy | 0 | 182.0 | 63.23 | 10.49 | 93.95 | 167.4 | 341.4 | 402.0 |
| Total | Emission | 0 | 28.16 | 9.771 | 1.578 | 14.67 | 25.75 | 52.61 | 61.96 |
| CN01 | Electricity | 0 | 1,077.4 | 298.9 | 73.05 | 597.9 | 1,022.9 | 1,939.3 | 2,400.7 |
| CN01 | PV | 0 | 14.36 | 19.86 | 0 | 0 | 0.13 | 59.65 | 68.34 |
| CN01 | Cooling | 0 | 214.5 | 147.4 | 0 | 15.71 | 181.0 | 595.9 | 821.9 |
| CN01 | Heat | 22,380 | 0.1006 | 0.08185 | 0 | 0 | 0.08 | 0.34 | 0.55 |
| CN01 | Total Energy | 0 | 6.322 | 2.566 | 0.271 | 2.501 | 5.813 | 13.35 | 16.06 |
| CN01 | Emission | 0 | 0.9985 | 0.4043 | 0.043 | 0.397 | 0.918 | 2.106 | 2.534 |
| CN02 | Electricity | 0 | 1,561.2 | 401.0 | 0.88 | 883.1 | 1,512.8 | 2,577.8 | 3,299.4 |
| CN02 | PV | 0 | 8.111 | 13.53 | 0 | 0 | 0.4 | 47.71 | 49.74 |
| CN02 | Cooling | 0 | 250.8 | 201.5 | 0 | 17.67 | 186.6 | 798.3 | 1,088.0 |
| CN02 | Heat | 0 | 0.06222 | 0.08169 | 0 | 0 | 0.03 | 0.38 | 0.44 |
| CN02 | Total Energy | 0 | 8.397 | 3.515 | 0.003 | 3.624 | 7.577 | 18.08 | 23.14 |
| CN02 | Emission | 0 | 1.332 | 0.5568 | 0 | 0.576 | 1.202 | 2.865 | 3.683 |
| CN03 | Electricity | 0 | 21,739.0 | 4,795.8 | 1,210.1 | 12,524.1 | 21,009.0 | 33,920.8 | 39,515.0 |
| CN03 | PV | 0 | 1,477.3 | 2,007.3 | 0.19 | 0.66 | 63 | 6,464.8 | 7,562.5 |
| CN03 | Cooling | 0 | 6,084.8 | 3,352.3 | 279.9 | 1,431.8 | 5,461.2 | 13,988.5 | 16,528.0 |
| CN03 | Heat | 0 | 5.986 | 1.727 | 0.16 | 3.48 | 5.6 | 10.87 | 14.71 |
| CN03 | Total Energy | 0 | 153.2 | 53.03 | 8.594 | 77.79 | 141.8 | 282.0 | 336.6 |
| CN03 | Emission | 0 | 23.58 | 8.184 | 1.276 | 11.94 | 21.69 | 43.29 | 51.31 |
| CN04 | Electricity | 0 | 1,406.9 | 417.6 | 0 | 729.7 | 1,354.5 | 2,628.2 | 4,270.4 |
| CN04 | PV | 0 | 0.352 | 0.9426 | 0 | 0 | 0 | 4.45 | 5.2 |
| CN04 | Cooling | 0 | 778.0 | 613.5 | 0 | 2.35 | 596.0 | 2,359.6 | 2,960.7 |
| CN04 | Heat | 78,888 | NaN | NaN | NaN | NaN | NaN | NaN | NaN |
| CN04 | Total Energy | 0 | 14.14 | 7.294 | 0 | 4.716 | 12.18 | 33.49 | 41.52 |
| CN04 | Emission | 0 | 2.25 | 1.161 | 0 | 0.75 | 1.938 | 5.331 | 6.608 |

### 9.2 Annual totals and year-to-year changes

Sum of hourly values per year (-1 counted as 0): Electricity and PV in MWh, Cooling in thousand Ton-h, Heat and Total Energy in mmBTU, Emission in t. Year-to-year changes above 20 % in absolute value are listed after the table.

| file | variable | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---|---|---|---|---|---|---|---|---|---|
| Total | Electricity | 194,445 | 230,322 | 240,118 | 242,596 | 252,685 | 232,067 | 210,882 | 212,912 | 218,056 |
| Total | PV | 12,702 | 14,452 | 14,275 | 14,414 | 13,052 | 13,123 | 12,722 | 11,692 | 11,909 |
| Total | Cooling | 62,401 | 62,733 | 62,159 | 67,169 | 72,995 | 69,142 | 57,150 | 59,663 | 64,689 |
| Total | Heat | 52,460 | 53,650 | 52,424 | 50,974 | 55,712 | 58,136 | 57,915 | 53,311 | 48,200 |
| Total | Total Energy | 1,464,774 | 1,592,284 | 1,617,566 | 1,684,728 | 1,793,824 | 1,679,679 | 1,463,224 | 1,495,714 | 1,568,492 |
| Total | Emission | 226,250 | 245,597 | 249,720 | 260,331 | 278,430 | 260,223 | 225,993 | 231,721 | 243,187 |
| CN01 | Electricity | 8,151 | 8,233 | 8,844 | 10,593 | 10,961 | 10,942 | 9,054 | 9,378 | 8,838 |
| CN01 | PV | 126 | 126 | 129 | 126 | 126 | 125 | 124 | 124 | 127 |
| CN01 | Cooling | 1,195 | 1,353 | 1,095 | 2,311 | 2,475 | 2,455 | 2,111 | 1,823 | 2,106 |
| CN01 | Heat | 0 | 0 | 242 | 832 | 1,109 | 1,208 | 711 | 652 | 932 |
| CN01 | Total Energy | 42,141 | 44,322 | 43,542 | 64,706 | 68,204 | 67,999 | 56,931 | 54,526 | 56,362 |
| CN01 | Emission | 6,639 | 6,987 | 6,860 | 10,230 | 10,788 | 10,756 | 8,994 | 8,611 | 8,902 |
| CN02 | Electricity | 13,001 | 13,155 | 13,259 | 14,959 | 15,006 | 15,217 | 13,242 | 13,615 | 11,704 |
| CN02 | PV | 75 | 92 | 103 | 105 | 100 | 97 | 29 | 37 | 2 |
| CN02 | Cooling | 2,155 | 1,872 | 2,067 | 2,570 | 2,451 | 2,293 | 2,047 | 2,436 | 1,892 |
| CN02 | Heat | 1 | 111 | 353 | 386 | 983 | 1,640 | 804 | 465 | 164 |
| CN02 | Total Energy | 70,206 | 67,450 | 70,383 | 82,260 | 81,579 | 81,063 | 70,532 | 76,145 | 62,794 |
| CN02 | Emission | 11,134 | 10,686 | 11,149 | 13,036 | 12,931 | 12,849 | 11,211 | 12,100 | 9,994 |
| CN03 | Electricity | 159,416 | 197,118 | 206,078 | 204,914 | 214,128 | 193,389 | 176,528 | 177,449 | 185,925 |
| CN03 | PV | 12,495 | 14,233 | 14,043 | 14,180 | 12,822 | 12,894 | 12,564 | 11,530 | 11,781 |
| CN03 | Cooling | 52,082 | 51,863 | 51,012 | 54,319 | 59,370 | 55,311 | 51,328 | 52,433 | 52,299 |
| CN03 | Heat | 52,459 | 53,540 | 51,829 | 49,755 | 53,620 | 55,288 | 56,400 | 52,193 | 47,103 |
| CN03 | Total Energy | 1,221,412 | 1,348,438 | 1,367,063 | 1,400,719 | 1,496,654 | 1,378,865 | 1,274,661 | 1,286,858 | 1,309,065 |
| CN03 | Emission | 187,628 | 206,903 | 209,971 | 215,252 | 231,254 | 212,469 | 196,066 | 198,567 | 201,966 |
| CN04 | Electricity | 13,877 | 11,816 | 11,937 | 12,130 | 12,591 | 12,519 | 12,058 | 12,470 | 11,589 |
| CN04 | PV | 5 | 1 | 1 | 3 | 4 | 8 | 5 | 1 | 0 |
| CN04 | Cooling | 6,970 | 7,644 | 7,985 | 7,969 | 8,699 | 9,083 | 1,664 | 2,970 | 8,391 |
| CN04 | Heat | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CN04 | Total Energy | 131,014 | 132,074 | 136,578 | 137,043 | 147,387 | 151,752 | 61,100 | 78,184 | 140,270 |
| CN04 | Emission | 20,850 | 21,022 | 21,739 | 21,812 | 23,457 | 24,149 | 9,722 | 12,443 | 22,326 |

Changes above 20 % (38; totals in the same units as the table above):

| file | variable | from_year | to_year | change_pct | total_prev | total |
|---|---|---|---|---|---|---|
| CN01 | Cooling | 2016 | 2017 | 111.2 | 1,094.6 | 2,311.3 |
| CN01 | Heat | 2016 | 2017 | 244.0 | 241.9 | 832.2 |
| CN01 | Heat | 2017 | 2018 | 33.21 | 832.2 | 1,108.6 |
| CN01 | Heat | 2019 | 2020 | -41.13 | 1,207.6 | 711.0 |
| CN01 | Heat | 2021 | 2022 | 42.93 | 652.2 | 932.2 |
| CN01 | Total Energy | 2016 | 2017 | 48.61 | 43,542.0 | 64,705.9 |
| CN01 | Emission | 2016 | 2017 | 49.13 | 6,860.2 | 10,230.4 |
| CN02 | PV | 2014 | 2015 | 22.92 | 75.05 | 92.26 |
| CN02 | PV | 2019 | 2020 | -69.88 | 97.17 | 29.26 |
| CN02 | PV | 2020 | 2021 | 26.29 | 29.26 | 36.96 |
| CN02 | PV | 2021 | 2022 | -95.47 | 36.96 | 1.676 |
| CN02 | Cooling | 2016 | 2017 | 24.35 | 2,067.1 | 2,570.5 |
| CN02 | Cooling | 2021 | 2022 | -22.33 | 2,436.4 | 1,892.3 |
| CN02 | Heat | 2014 | 2015 | 8,740.8 | 1.25 | 110.5 |
| CN02 | Heat | 2015 | 2016 | 219.5 | 110.5 | 353.1 |
| CN02 | Heat | 2017 | 2018 | 154.5 | 386.3 | 983.0 |
| CN02 | Heat | 2018 | 2019 | 66.86 | 983.0 | 1,640.2 |
| CN02 | Heat | 2019 | 2020 | -50.96 | 1,640.2 | 804.4 |
| CN02 | Heat | 2020 | 2021 | -42.14 | 804.4 | 465.4 |
| CN02 | Heat | 2021 | 2022 | -64.69 | 465.4 | 164.3 |
| CN03 | Electricity | 2014 | 2015 | 23.65 | 159,415.6 | 197,117.9 |
| CN04 | PV | 2014 | 2015 | -79.61 | 4.835 | 0.9859 |
| CN04 | PV | 2015 | 2016 | -39.27 | 0.9859 | 0.5988 |
| CN04 | PV | 2016 | 2017 | 338.1 | 0.5988 | 2.623 |
| CN04 | PV | 2017 | 2018 | 65.4 | 2.623 | 4.339 |
| CN04 | PV | 2018 | 2019 | 75.38 | 4.339 | 7.61 |
| CN04 | PV | 2019 | 2020 | -32.96 | 7.61 | 5.101 |
| CN04 | PV | 2020 | 2021 | -71.76 | 5.101 | 1.441 |
| CN04 | PV | 2021 | 2022 | -83.57 | 1.441 | 0.2366 |
| CN04 | Cooling | 2019 | 2020 | -81.68 | 9,083.1 | 1,664.3 |
| CN04 | Cooling | 2020 | 2021 | 78.46 | 1,664.3 | 2,970.2 |
| CN04 | Cooling | 2021 | 2022 | 182.5 | 2,970.2 | 8,391.1 |
| CN04 | Total Energy | 2019 | 2020 | -59.74 | 151,751.9 | 61,100.0 |
| CN04 | Total Energy | 2020 | 2021 | 27.96 | 61,100.0 | 78,184.3 |
| CN04 | Total Energy | 2021 | 2022 | 79.41 | 78,184.3 | 140,269.6 |
| CN04 | Emission | 2019 | 2020 | -59.74 | 24,149.4 | 9,722.3 |
| CN04 | Emission | 2020 | 2021 | 27.98 | 9,722.3 | 12,442.7 |
| CN04 | Emission | 2021 | 2022 | 79.43 | 12,442.7 | 22,325.6 |

### 9.3 COVID-19 (March 2020 onwards)

Region (`Total_energy.csv`) monthly mean Electricity [kW], 2019-2021:

| month | E_2019 | E_2020 | E_2021 | change_2020_vs_2019_pct | change_2021_vs_2019_pct |
|---|---|---|---|---|---|
| 1 | 23,619.8 | 21,998.6 | 20,938.4 | -6.864 | -11.35 |
| 2 | 23,923.6 | 22,870.5 | 20,437.4 | -4.402 | -14.57 |
| 3 | 24,597.2 | 21,590.4 | 19,475.3 | -12.22 | -20.82 |
| 4 | 27,168.1 | 21,358.3 | 22,458.8 | -21.38 | -17.33 |
| 5 | 25,328.0 | 23,396.9 | 22,125.5 | -7.624 | -12.64 |
| 6 | 28,614.4 | 24,271.3 | 26,551.2 | -15.18 | -7.21 |
| 7 | 30,277.2 | 28,526.2 | 30,719.6 | -5.783 | 1.461 |
| 8 | 32,510.3 | 29,919.2 | 31,380.5 | -7.97 | -3.475 |
| 9 | 30,681.1 | 26,452.5 | 29,664.2 | -13.78 | -3.315 |
| 10 | 24,846.2 | 24,075.6 | 23,692.2 | -3.102 | -4.645 |
| 11 | 24,737.2 | 22,788.9 | 23,379.8 | -7.876 | -5.487 |
| 12 | 21,516.5 | 20,730.2 | 20,619.2 | -3.654 | -4.17 |

Mean change Jan-Feb 2020 vs 2019: -5.63 %; Mar-Dec 2020 vs 2019: -10.05 %; Apr-May 2020 vs 2019: -14.75 %. Mar-Dec 2020 vs Mar-Dec 2019 by file: Total -10.05 %, CN01 -19.64 %, CN02 -14.48 %, CN03 -9.51 %, CN04 -4.59 %.

Region Electricity, weekend mean / weekday mean by year:

| year | weekday_mean | weekend_mean | weekend_over_weekday |
|---|---|---|---|
| 2014 | 22,759.4 | 20,785.4 | 0.9133 |
| 2015 | 26,903.5 | 24,758.9 | 0.9203 |
| 2016 | 27,957.4 | 25,790.5 | 0.9225 |
| 2017 | 28,341.9 | 26,088.3 | 0.9205 |
| 2018 | 29,425.1 | 27,390.5 | 0.9309 |
| 2019 | 27,046.0 | 25,100.4 | 0.9281 |
| 2020 | 24,353.8 | 23,134.8 | 0.9499 |
| 2021 | 24,714.2 | 23,278.2 | 0.9419 |
| 2022 | 25,255.6 | 23,992.3 | 0.95 |

### 9.4 Autocorrelation (region)

| variable | lag_1 | lag_24 | lag_168 | lag_8760 |
|---|---|---|---|---|
| Electricity | 0.9745 | 0.9117 | 0.8854 | 0.7206 |
| PV | 0.9348 | 0.9487 | 0.9310 | 0.9260 |
| Emission | 0.9913 | 0.9641 | 0.9153 | 0.8670 |

## 10. Summary

| Check | Result | Severity | Evidence |
|---|---|---|---|
| File count | 153 per folder vs 152 claimed | minor | 152 energy + 1 weather per folder |
| Hourly grid, duplicates, gaps | complete | none | 306 files x 78,888 rows, 0 duplicates, 0 gaps |
| Record count 11,987,328 | one day short | minor | = 152 x 78,864; true 152 x 78,888 = 11,990,976 |
| Weekday column | consistent | none | 0 mismatches (Monday = 0) in cleaned and raw |
| Time zone / DST | local standard time, no DST | none | PV centroid - solar noon -0.21 to -0.06 h in every month; temperature min at 6:00, max at 16:00 |
| Energy-weather row alignment | aligned | none | identical Year/Month/Day/Hour sequence |
| Missing cells after cleaning | none | none | 0 NaN, 0 empty, 0 non-numeric |
| Placeholder coding | -1 in metered columns, 0 in Total Energy/Emission | major | 459,333 placeholder rows carry Total Energy = 0, indistinguishable from a measured 0 |
| Real readings converted to -1 ('not installed') | yes | major | Cooling 142,974 positive readings in 17 buildings, Heat 151,738 in 25; 37 of 44 affected columns have raw Q75 = 0 |
| Raw readings above 5 x Q75 replaced by imputed values | yes | major | 129,018 cells (E 15,098, PV 15,143, C 44,087, H 54,690) |
| Filled-in cells (empty, -0.01 or replaced) | located exactly | major | 205,125 building cells; region Electricity 0.68 % of energy; CN04 PV 36.7 % |
| Fully synthetic aggregate hours | present | minor | 19 hours with > 50 % of region Electricity filled (campus-wide raw gaps) |
| -1 inside active periods | present | minor | Electricity 777 cells in 4 files, Cooling 5,874 in 8 |
| Zero runs >= 24 h inside active periods | present | major | Electricity 583 runs, 284,760 h, 102 files; BN110, BN111, BN112, BN113 zero for 23,289 h (2019-08-01 04:00 to 2022-03-28 12:00); 93,088 of 93,156 raw cells are 0 |
| Non-zero flatlines >= 24 h | present | minor | Electricity 367 runs (1.35 % of active hours), Heat 2,478 runs |
| Negative loads | present | minor | Electricity 14 cells, Cooling 323 cells (min -0.5) |
| Negative emissions | present | minor | 236,678 cells in 27 buildings, all with PV; 0 at region level |
| PV at night | small | minor | region 0.24 % of PV energy at 20:00-05:59; 7 buildings > 1 % |
| Seasonality | as expected | none | cooling peak month 8, heat peak month 1 |
| Region-level spikes | none extreme | none | top-10 hours are <= 1.70 x the same month-hour median |
| Weather impossible values | present | minor | Temperature 0 F: 15 h; Pressure 0: 3 h; Humidity 0: 17 h; Dew Point 0: 119 h |
| Pressure label | station pressure, not sea level | minor | median 28.70 inHg; 97.1 % of hours < 29 |
| Weather source / solar radiation | Weather Underground KPHX; no radiation | minor | scraper URL fixed to KPHX for all four cities; 0 radiation columns |
| Hierarchy in cleaned files | exact with -1 as 0 | none | max \|diff\| 5.1e-11; with -1 kept, 21 of 36 checks fail |
| Aggregates vs source's measured totals | partial coverage | major | 147 buildings = 37.9 % of measured region PV, 88.7 % cooling, 82.3 % heat, 99.7 % electricity; CN01 cooling 163.9 % |
| Availability claims and Table 1 | do not match the data | major | Cooling 89 vs 97, Heat 45 vs 55, PV 46 vs 44 buildings implied by the paper's shares; 17 load-code mismatches with Table 1 |
| Total Energy formula | code factors differ from paper | minor | paper factors: max residual 0.035 mmBTU, mean relative 0.21 % |
| Emission method | own-building PV, not shared | major | own-PV formula fits 147/147 buildings, shared formula 3/147; source ratio 0.1828 vs published 0.1592 t/mmBTU |
| Paper's missing-point counts | not reproduced | minor | 795,852 / 12,625 / 50,364 / 8,356 match no count from the raw files or from the authors' own statistics file |
| CRAC (k-means + ratio) stage | described in the paper, not applied to the published files | major | 0 lines for KMeans / k=3 / epsilon=3000 / ratio correction; the folder it would write is read but never created; the published files are reproduced exactly without it (Section 5.8) |
| Re-running the authors' code on raw data | reproduces the published files exactly | none | energy: 0 published cells differ from the re-run by > 1e-9 (0 by > 0.0015) over 152 files x 6 columns; files identical in every column: 152 of 152; weather: 0 cells differ; scripts unmodified, two set-up deviations (Section 5.8) |
| Structural breaks > 20 % year to year | 38 at region/community level | minor | CN02 Heat 2014->2015 +8741 %; CN04 PV 2016->2017 +338 %; CN01 Heat 2016->2017 +244 % |
| COVID-19 signal | present | none | region Electricity Mar-Dec 2020 vs 2019 -10.1 %, Apr-May -14.7 % |
| Fingerprint-based imputation detection | unreliable | none | precision 0.08-0.53, recall 0.42-0.56 after excluding constant triples (Section 5.7); the raw diff is exact |

### Top 5 problems

1. **Real heat and cooling readings were turned into 'not installed'.** 44 building columns lost raw readings to the -1 placeholder: Cooling 142,974 positive hourly readings in 17 buildings, Heat 151,738 in 25 buildings (e.g. BN106 Cooling: 10,012 positive raw hours up to 525.6 Ton, all -1 in the cleaned file). 37 of these columns have a raw upper quartile of 0, so the 5 x Q75 outlier threshold is 0. As a result Cooling is present in 89 buildings (paper: 66.0 % = 97) and Heat in 45 (paper: 37.4 % = 55).
2. **Raw readings above the outlier threshold were overwritten by imputed values.** 129,018 raw readings above 5 x Q75 of their column were replaced (Electricity 15,098, PV 15,143, Cooling 44,087, Heat 54,690). BN144 PV: 14,135 of 78,888 hours replaced; 36.7 % of community CN04's PV energy comes from filled-in cells. In total 205,125 building cells are filled-in; their exact positions are in `results/audit/imputation_mask.npz`.
3. **The community and region series are sums of the building files, not the source's measured totals.** The cleaned CN01-CN04 and Total files are the sums of the 147 building files. Against the source's own totals in the raw files, those buildings make up 37.9 % of region PV, 88.7 % of region cooling, 82.3 % of region heat, 2.2 % of CN02 PV and 163.9 % of CN01 cooling.
4. **Emissions are not computed as the paper describes.** Each building's own PV is subtracted (147 of 147 buildings reproduced within 0.001 t), not a share of regional PV (3 of 147). This gives 236,678 negative hourly emission values in 27 buildings. The source's own emission series (raw files, Emission/Total Energy = 0.1828 t/mmBTU) was replaced by a recomputed one (0.1592 t/mmBTU for buildings without PV).
5. **Long zero stretches inside active electricity series.** 583 runs of >= 24 h of exact 0 between a building's first and last positive reading, 284,760 hours in 102 buildings. BN110, BN111, BN112, BN113 read 0 for the same 23,289 hours (2019-08-01 04:00 to 2022-03-28 12:00); in the raw files 93,088 of these 93,156 cells are 0 and 68 are empty. Zeros also stand for 'not installed' in Total Energy and Emission, so these cannot be told apart from outages without the metered columns.

## Scripts and outputs

Run from the repository root in the order of the table with `python -E -P -X utf8 src/audit/<script>` (`a05b` takes a scratch folder as argument; `common.py` is imported by the others). `results/audit/cache/` (about 1.2 GB) is rebuilt by `a00` and can be deleted.

| script | lines | purpose |
|---|---|---|
| `a00_build_cache.py` | 145 | Read every CSV once (cleaned + raw), never writing to the data folders. |
| `a_paper_tables.py` | 61 | Paper tables as machine-readable CSV. |
| `a01_inventory.py` | 260 | Section 1 - inventory of files, headers, dtypes, GitHub repo; claims 1-3. |
| `a02_time.py` | 211 | Section 2 - time index, weekday, DST/time-zone diagnostics, energy-weather alignment. |
| `a03_missing.py` | 324 | Section 3 - missing values, placeholder coding, flatlines, zero runs, availability; claims 5-9. |
| `a04_plausibility.py` | 183 | Section 4 - physical plausibility of energy and weather values. |
| `a05_imputation.py` | 292 | Section 5 - exact imputation mask from raw vs cleaned, fingerprint heuristic evaluated against it, temporal clustering; reconciliation with the paper's missing-point counts. |
| `a05b_run_authors_code.py` | 121 | Run the authors' GitHub cleaning code, unmodified, on the released raw data and compare its output with the released cleaned files. |
| `a05c_repro_summary.py` | 127 | Section 5.8 - summarise the run of the authors' code (a05b) against the published files. |
| `a06_hierarchy.py` | 171 | Section 6 - hierarchy consistency (community = sum of buildings, region = sum of communities). |
| `a07_derived.py` | 163 | Section 7 - derived variables: Total Energy and Emission formulas. |
| `a08_weather.py` | 104 | Section 8 - weather file. |
| `a09_stats.py` | 117 | Section 9 - statistical profile, annual totals, structural breaks, COVID-19, autocorrelation. |
| `a10_per_building.py` | 71 | Merge all per-file metrics into results/audit/per_building_summary.csv (one row per energy file + weather). |
| `a11_build_report.py` | 392 | Assemble HEEW_audit.md from the section outputs in results/audit/out (every number comes from those files). |
| `common.py` | 179 | Shared paths, names and helpers for the HEEW audit. |

Outputs: `results/audit/per_building_summary.csv` (one row per file, all per-file metrics); `results/audit/imputation_mask_summary.csv` (one row per building x metered variable: cell counts per category and filled-in cells per year); `results/audit/imputation_mask.npz` (exact cell categories, int8 arrays 147 x 78,888 per variable, codes in Section 5); `results/audit/region_filled_share_hourly.csv.gz` (hourly share of each region series that comes from filled-in cells); `results/audit/out/` (section tables in markdown/JSON/CSV); `results/audit/paper/` (paper text layer and the transcribed Tables 1 and 4).

## Appendix A. Full file listing

One row per file name (same names in both folders). Rows: data rows excluding the header. All value columns not listed as int64 are float64; all time columns are int64.

| file | bytes_cleaned | n_rows | n_cols | bytes_raw | n_cols_raw | int64_value_cols_cleaned |
|---|---|---|---|---|---|---|
| Total_energy.csv | 4,684,042 | 78888 | 11 | 4,508,720 | 11 | (none) |
| CN01_energy.csv | 4,040,738 | 78888 | 11 | 2,861,792 | 11 | (none) |
| CN02_energy.csv | 4,083,655 | 78888 | 11 | 3,045,917 | 11 | (none) |
| CN03_energy.csv | 4,643,947 | 78888 | 11 | 4,488,671 | 11 | (none) |
| CN04_energy.csv | 3,955,151 | 78888 | 11 | 3,077,615 | 11 | Heat |
| BN001_energy.csv | 3,651,330 | 78888 | 11 | 3,238,744 | 11 | PV |
| BN002_energy.csv | 3,800,203 | 78888 | 11 | 3,890,531 | 11 | Heat |
| BN003_energy.csv | 3,326,821 | 78888 | 11 | 3,886,583 | 11 | PV,Cooling,Heat |
| BN004_energy.csv | 3,330,907 | 78888 | 11 | 3,890,263 | 11 | PV,Cooling,Heat |
| BN005_energy.csv | 3,340,693 | 78888 | 11 | 3,900,693 | 11 | PV,Cooling,Heat |
| BN006_energy.csv | 3,297,140 | 78888 | 11 | 3,838,818 | 11 | PV,Cooling,Heat |
| BN007_energy.csv | 3,237,548 | 78888 | 11 | 3,803,656 | 11 | PV,Cooling,Heat |
| BN008_energy.csv | 3,391,208 | 78888 | 11 | 3,948,151 | 11 | PV,Cooling,Heat |
| BN009_energy.csv | 3,294,744 | 78888 | 11 | 3,875,504 | 11 | PV,Cooling,Heat |
| BN010_energy.csv | 3,548,897 | 78888 | 11 | 3,871,855 | 11 | PV,Heat |
| BN011_energy.csv | 3,381,718 | 78888 | 11 | 3,936,464 | 11 | PV,Cooling,Heat |
| BN012_energy.csv | 3,326,954 | 78888 | 11 | 3,892,582 | 11 | PV,Cooling,Heat |
| BN013_energy.csv | 3,298,262 | 78888 | 11 | 3,855,424 | 11 | PV,Cooling,Heat |
| BN014_energy.csv | 3,454,081 | 78888 | 11 | 3,785,591 | 11 | PV,Heat |
| BN015_energy.csv | 3,318,922 | 78888 | 11 | 3,879,108 | 11 | PV,Cooling,Heat |
| BN016_energy.csv | 3,302,042 | 78888 | 11 | 3,847,837 | 11 | PV,Cooling,Heat |
| BN017_energy.csv | 3,435,533 | 78888 | 11 | 3,762,357 | 11 | PV,Heat |
| BN018_energy.csv | 3,304,292 | 78888 | 11 | 2,715,972 | 11 | PV,Heat |
| BN019_energy.csv | 3,297,065 | 78888 | 11 | 3,855,533 | 11 | PV,Cooling,Heat |
| BN020_energy.csv | 3,677,586 | 78888 | 11 | 3,761,463 | 11 | PV |
| BN021_energy.csv | 3,384,929 | 78888 | 11 | 3,740,311 | 11 | PV,Heat |
| BN022_energy.csv | 3,358,056 | 78888 | 11 | 3,917,433 | 11 | PV,Cooling,Heat |
| BN023_energy.csv | 3,206,299 | 78888 | 11 | 3,752,589 | 11 | PV,Cooling,Heat |
| BN024_energy.csv | 3,386,331 | 78888 | 11 | 3,944,326 | 11 | PV,Cooling,Heat |
| BN025_energy.csv | 3,375,568 | 78888 | 11 | 3,928,264 | 11 | PV,Cooling,Heat |
| BN026_energy.csv | 3,557,582 | 78888 | 11 | 3,883,786 | 11 | PV,Heat |
| BN027_energy.csv | 3,275,496 | 78888 | 11 | 3,810,915 | 11 | PV,Cooling,Heat |
| BN028_energy.csv | 3,418,366 | 78888 | 11 | 3,737,280 | 11 | PV,Heat |
| BN029_energy.csv | 3,612,348 | 78888 | 11 | 3,938,832 | 11 | PV,Heat |
| BN030_energy.csv | 3,378,645 | 78888 | 11 | 3,934,060 | 11 | PV,Cooling,Heat |
| BN031_energy.csv | 3,373,493 | 78888 | 11 | 3,929,309 | 11 | PV,Cooling,Heat |
| BN032_energy.csv | 3,702,535 | 78888 | 11 | 3,796,704 | 11 | Heat |
| BN033_energy.csv | 3,531,419 | 78888 | 11 | 3,858,629 | 11 | PV,Heat |
| BN034_energy.csv | 3,569,806 | 78888 | 11 | 3,895,439 | 11 | PV,Heat |
| BN035_energy.csv | 3,323,540 | 78888 | 11 | 3,882,379 | 11 | PV,Cooling,Heat |
| BN036_energy.csv | 3,463,904 | 78888 | 11 | 3,789,781 | 11 | PV,Heat |
| BN037_energy.csv | 3,537,852 | 78888 | 11 | 3,590,256 | 11 | Cooling,Heat |
| BN038_energy.csv | 3,537,499 | 78888 | 11 | 3,725,717 | 11 | PV,Heat |
| BN039_energy.csv | 3,319,535 | 78888 | 11 | 3,887,073 | 11 | PV,Cooling,Heat |
| BN040_energy.csv | 4,024,733 | 78888 | 11 | 3,886,281 | 11 | (none) |
| BN041_energy.csv | 3,951,410 | 78888 | 11 | 3,815,521 | 11 | (none) |
| BN042_energy.csv | 3,975,797 | 78888 | 11 | 3,835,827 | 11 | (none) |
| BN043_energy.csv | 3,571,014 | 78888 | 11 | 2,839,494 | 11 | PV |
| BN044_energy.csv | 3,511,387 | 78888 | 11 | 3,686,442 | 11 | PV,Heat |
| BN045_energy.csv | 3,845,142 | 78888 | 11 | 3,692,006 | 11 | (none) |
| BN046_energy.csv | 3,592,751 | 78888 | 11 | 3,918,450 | 11 | PV,Heat |
| BN047_energy.csv | 3,790,290 | 78888 | 11 | 3,735,570 | 11 | Heat |
| BN048_energy.csv | 3,350,017 | 78888 | 11 | 3,666,823 | 11 | PV,Cooling,Heat |
| BN049_energy.csv | 3,532,132 | 78888 | 11 | 4,101,452 | 11 | PV,Cooling,Heat |
| BN050_energy.csv | 3,462,332 | 78888 | 11 | 3,485,391 | 11 | Cooling,Heat |
| BN051_energy.csv | 3,704,984 | 78888 | 11 | 3,795,235 | 11 | PV |
| BN052_energy.csv | 3,771,807 | 78888 | 11 | 3,621,357 | 11 | (none) |
| BN053_energy.csv | 3,393,383 | 78888 | 11 | 3,651,232 | 11 | PV,Cooling,Heat |
| BN054_energy.csv | 3,915,931 | 78888 | 11 | 3,768,868 | 11 | (none) |
| BN055_energy.csv | 3,548,427 | 78888 | 11 | 3,504,875 | 11 | Heat |
| BN056_energy.csv | 3,827,495 | 78888 | 11 | 3,683,420 | 11 | (none) |
| BN057_energy.csv | 3,731,689 | 78888 | 11 | 3,577,478 | 11 | (none) |
| BN058_energy.csv | 3,423,863 | 78888 | 11 | 3,595,703 | 11 | PV,Heat |
| BN059_energy.csv | 3,761,473 | 78888 | 11 | 3,850,832 | 11 | PV |
| BN060_energy.csv | 3,635,080 | 78888 | 11 | 3,724,178 | 11 | PV |
| BN061_energy.csv | 3,850,293 | 78888 | 11 | 3,942,160 | 11 | PV |
| BN062_energy.csv | 3,561,678 | 78888 | 11 | 3,664,536 | 11 | PV |
| BN063_energy.csv | 3,827,532 | 78888 | 11 | 3,680,427 | 11 | (none) |
| BN064_energy.csv | 3,503,532 | 78888 | 11 | 3,812,815 | 11 | Cooling,Heat |
| BN065_energy.csv | 3,626,701 | 78888 | 11 | 3,955,110 | 11 | PV,Heat |
| BN066_energy.csv | 3,550,809 | 78888 | 11 | 3,851,500 | 11 | Cooling,Heat |
| BN067_energy.csv | 3,781,746 | 78888 | 11 | 3,868,417 | 11 | PV |
| BN068_energy.csv | 3,113,138 | 78888 | 11 | 2,619,804 | 11 | PV,Cooling,Heat |
| BN069_energy.csv | 3,997,223 | 78888 | 11 | 3,855,789 | 11 | (none) |
| BN070_energy.csv | 3,985,649 | 78888 | 11 | 3,837,831 | 11 | (none) |
| BN071_energy.csv | 3,993,011 | 78888 | 11 | 3,848,331 | 11 | (none) |
| BN072_energy.csv | 3,697,543 | 78888 | 11 | 3,669,851 | 11 | Heat |
| BN073_energy.csv | 3,585,880 | 78888 | 11 | 3,910,491 | 11 | PV,Heat |
| BN074_energy.csv | 3,681,434 | 78888 | 11 | 3,625,255 | 11 | Heat |
| BN075_energy.csv | 3,058,417 | 78888 | 11 | 3,658,247 | 11 | Electricity,Cooling,Heat |
| BN076_energy.csv | 3,810,422 | 78888 | 11 | 3,660,695 | 11 | (none) |
| BN077_energy.csv | 3,091,512 | 78888 | 11 | 3,729,386 | 11 | PV,Cooling,Heat |
| BN078_energy.csv | 3,613,830 | 78888 | 11 | 3,711,931 | 11 | PV |
| BN079_energy.csv | 4,102,903 | 78888 | 11 | 3,965,703 | 11 | (none) |
| BN080_energy.csv | 3,908,432 | 78888 | 11 | 4,011,011 | 11 | PV |
| BN081_energy.csv | 3,776,648 | 78888 | 11 | 3,811,666 | 11 | PV |
| BN082_energy.csv | 3,447,806 | 78888 | 11 | 3,478,692 | 11 | Cooling,Heat |
| BN083_energy.csv | 3,780,566 | 78888 | 11 | 3,870,062 | 11 | PV |
| BN084_energy.csv | 3,616,164 | 78888 | 11 | 3,710,366 | 11 | PV |
| BN085_energy.csv | 3,756,308 | 78888 | 11 | 3,852,878 | 11 | PV |
| BN086_energy.csv | 3,648,916 | 78888 | 11 | 3,733,392 | 11 | PV |
| BN087_energy.csv | 3,294,738 | 78888 | 11 | 3,682,521 | 11 | PV,Cooling,Heat |
| BN088_energy.csv | 3,504,400 | 78888 | 11 | 3,678,702 | 11 | PV,Heat |
| BN089_energy.csv | 3,847,370 | 78888 | 11 | 3,938,448 | 11 | Heat |
| BN090_energy.csv | 3,648,703 | 78888 | 11 | 3,746,804 | 11 | PV |
| BN091_energy.csv | 3,653,330 | 78888 | 11 | 4,013,888 | 11 | Cooling,Heat |
| BN092_energy.csv | 3,785,002 | 78888 | 11 | 3,875,227 | 11 | PV |
| BN093_energy.csv | 3,473,862 | 78888 | 11 | 3,428,201 | 11 | PV,Heat |
| BN094_energy.csv | 3,956,281 | 78888 | 11 | 3,806,328 | 11 | (none) |
| BN095_energy.csv | 3,595,826 | 78888 | 11 | 3,692,792 | 11 | PV |
| BN096_energy.csv | 3,648,337 | 78888 | 11 | 3,741,293 | 11 | PV |
| BN097_energy.csv | 3,755,444 | 78888 | 11 | 3,848,224 | 11 | Heat |
| BN098_energy.csv | 3,494,127 | 78888 | 11 | 3,779,717 | 11 | Cooling,Heat |
| BN099_energy.csv | 3,492,801 | 78888 | 11 | 3,809,738 | 11 | Cooling,Heat |
| BN100_energy.csv | 3,797,145 | 78888 | 11 | 3,646,049 | 11 | (none) |
| BN101_energy.csv | 3,844,238 | 78888 | 11 | 3,934,399 | 11 | PV |
| BN102_energy.csv | 3,742,782 | 78888 | 11 | 3,845,812 | 11 | PV |
| BN103_energy.csv | 3,831,161 | 78888 | 11 | 3,679,988 | 11 | (none) |
| BN104_energy.csv | 3,801,152 | 78888 | 11 | 3,892,146 | 11 | PV |
| BN105_energy.csv | 3,537,058 | 78888 | 11 | 3,516,726 | 11 | Heat |
| BN106_energy.csv | 3,264,884 | 78888 | 11 | 3,472,959 | 11 | PV,Cooling,Heat |
| BN107_energy.csv | 3,261,346 | 78888 | 11 | 3,446,784 | 11 | PV,Cooling,Heat |
| BN108_energy.csv | 3,248,960 | 78888 | 11 | 3,435,560 | 11 | PV,Cooling,Heat |
| BN109_energy.csv | 3,262,732 | 78888 | 11 | 3,620,113 | 11 | PV,Cooling,Heat |
| BN110_energy.csv | 3,183,334 | 78888 | 11 | 3,469,262 | 11 | PV,Cooling,Heat |
| BN111_energy.csv | 3,150,513 | 78888 | 11 | 3,405,668 | 11 | PV,Cooling,Heat |
| BN112_energy.csv | 3,172,169 | 78888 | 11 | 3,454,871 | 11 | PV,Cooling,Heat |
| BN113_energy.csv | 3,159,000 | 78888 | 11 | 3,432,761 | 11 | PV,Cooling,Heat |
| BN114_energy.csv | 3,898,799 | 78888 | 11 | 3,758,445 | 11 | (none) |
| BN115_energy.csv | 4,051,458 | 78888 | 11 | 3,900,418 | 11 | (none) |
| BN116_energy.csv | 3,655,217 | 78888 | 11 | 3,741,883 | 11 | PV |
| BN117_energy.csv | 3,291,305 | 78888 | 11 | 3,671,879 | 11 | PV,Cooling,Heat |
| BN118_energy.csv | 3,616,305 | 78888 | 11 | 3,701,074 | 11 | PV |
| BN119_energy.csv | 3,737,415 | 78888 | 11 | 3,829,710 | 11 | Heat |
| BN120_energy.csv | 3,466,746 | 78888 | 11 | 3,652,101 | 11 | PV,Heat |
| BN121_energy.csv | 3,387,292 | 78888 | 11 | 3,955,434 | 11 | PV,Cooling,Heat |
| BN122_energy.csv | 3,445,322 | 78888 | 11 | 3,070,163 | 11 | PV,Heat |
| BN123_energy.csv | 3,333,285 | 78888 | 11 | 2,948,907 | 11 | PV,Heat |
| BN124_energy.csv | 3,426,935 | 78888 | 11 | 3,040,755 | 11 | PV,Heat |
| BN125_energy.csv | 3,285,396 | 78888 | 11 | 3,708,680 | 11 | PV,Cooling,Heat |
| BN126_energy.csv | 3,574,648 | 78888 | 11 | 3,752,367 | 11 | Cooling,Heat |
| BN127_energy.csv | 3,572,686 | 78888 | 11 | 3,751,651 | 11 | Cooling,Heat |
| BN128_energy.csv | 3,492,690 | 78888 | 11 | 3,819,224 | 11 | PV,Heat |
| BN129_energy.csv | 3,507,064 | 78888 | 11 | 3,835,878 | 11 | Cooling,Heat |
| BN130_energy.csv | 3,509,340 | 78888 | 11 | 3,826,415 | 11 | Cooling,Heat |
| BN131_energy.csv | 3,515,793 | 78888 | 11 | 3,835,095 | 11 | Cooling,Heat |
| BN132_energy.csv | 3,949,602 | 78888 | 11 | 3,802,225 | 11 | (none) |
| BN133_energy.csv | 3,526,823 | 78888 | 11 | 3,703,797 | 11 | PV,Heat |
| BN134_energy.csv | 3,270,653 | 78888 | 11 | 3,654,108 | 11 | PV,Cooling,Heat |
| BN135_energy.csv | 3,278,773 | 78888 | 11 | 3,653,072 | 11 | PV,Cooling,Heat |
| BN136_energy.csv | 3,659,202 | 78888 | 11 | 3,599,740 | 11 | Heat |
| BN137_energy.csv | 3,609,864 | 78888 | 11 | 3,938,536 | 11 | PV,Heat |
| BN138_energy.csv | 3,611,071 | 78888 | 11 | 3,940,968 | 11 | PV,Heat |
| BN139_energy.csv | 3,216,287 | 78888 | 11 | 3,711,567 | 11 | PV,Cooling,Heat |
| BN140_energy.csv | 3,567,641 | 78888 | 11 | 3,893,528 | 11 | PV,Heat |
| BN141_energy.csv | 3,572,509 | 78888 | 11 | 3,902,620 | 11 | PV,Heat |
| BN142_energy.csv | 3,323,900 | 78888 | 11 | 2,890,299 | 11 | PV,Heat |
| BN143_energy.csv | 3,427,190 | 78888 | 11 | 3,785,036 | 11 | PV,Heat |
| BN144_energy.csv | 3,701,364 | 78888 | 11 | 3,811,348 | 11 | Heat |
| BN145_energy.csv | 3,590,032 | 78888 | 11 | 3,868,826 | 11 | PV,Heat |
| BN146_energy.csv | 3,513,632 | 78888 | 11 | 3,788,215 | 11 | PV,Heat |
| BN147_energy.csv | 3,682,359 | 78888 | 11 | 3,863,610 | 11 | PV,Heat |
| Total_weather.csv | 3,842,018 | 78888 | 12 | 3,627,674 | 14 | (weather) |
