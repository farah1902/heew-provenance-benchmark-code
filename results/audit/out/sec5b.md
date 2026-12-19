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
