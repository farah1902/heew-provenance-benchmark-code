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
