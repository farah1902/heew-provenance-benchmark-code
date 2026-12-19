# HEEW-R and the provenance masks

Derived from HEEW (Dong et al., *Scientific Data* 12:1727, 2025; figshare doi:10.6084/m9.figshare.28425647.v1, file
`HEEW-20250912.zip`), CC BY 4.0; see `../DATA_LICENSE` for the attribution and the changes made.

| Folder | Content |
|---|---|
| `heew_r/npz/` | HEEW-R, exact arrays, one file per variable (`E`, `PV`, `C`, `H`) and `weather.npz` |
| `heew_r/csv/` | the same as wide CSV files: `heew_r_<variable>_value`, `_status`, `_completeness`, weather |
| `masks/npz/` | `provenance_codes.npz`, `fill_labels.npz`, and the flags per variable (`flags_<v>.npz`, `flags_hourly.npz`) |
| `masks/csv/` | `provenance_code_<variable>`, `fill_method_<variable>`, `measured_mask_<variable>`, `zero_run_flag_<variable>`, `campus_hour_flags` |

`SHA256SUMS` lists the SHA-256 of every file (check with `sha256sum -c SHA256SUMS` from this folder). Every CSV was read
back and compared with its array when it was written.

## Codebook

**Grid.** Every CSV has one row per hour, 2014-01-01 00:00 to 2022-12-31 23:00 (78,888 rows), with the hour labels of the original
files, and one column per series. `Total` is the region, `CN01`–`CN04` the communities, `BN001`–`BN147` the buildings. The
arrays hold the transpose: rows are series in that order, columns are hours. Files that cover buildings only have 147 rows.

**Variables.** `E` electricity and `PV` photovoltaic generation in kW, `C` cooling in tons, `H` heat in mmBTU.

**`heew_r_<variable>_value`**: the reading; empty (NaN) when there is none.
**`heew_r_<variable>_status`**: 0 present, 1 missing, 2 not installed, 3 filled by us (linear, gaps of up to 3 h).
**`heew_r_<variable>_completeness`**: for the region and communities, the share of installed member buildings with
a measured reading in that hour, weighted by their mean reading. An aggregate is the sum of the members that have a value:
use it with its completeness. Buildings whose whole published column was deleted are left out of the sums (`EX` in
`flags_*.npz`), so that the aggregates measure the same quantity as the published ones.
The arrays also hold `r5_outlier` (readings removed as gross outliers), `r5_threshold` and `member_weight`.
**`heew_r_weather_*`**: temperature, dew point, humidity, wind speed, wind gust, station pressure and precipitation.

**`provenance_code_<variable>`** (raw against published HEEW file):

| Code | Raw reading | Published value |
|---|---|---|
| 0 | valid | unchanged |
| 1 | empty | filled |
| 2 | error code (−0.01 or below) | filled |
| 3 | valid | replaced by another value |
| 4 | valid | deleted (set to −1) |
| 5 | empty | placeholder −1 |
| 6 | error code | placeholder −1 |

**`fill_method_<variable>`** (the cleaning step that produced the cell): 0 kept; 1, 2, 3, 4 mean of the neighbours at
±1 h, ±24 h, ±168 h, ±720 h; 5 random draw from the column; 6 leading gap set to −1; 7 empty column set to −1; 8 all-zero
column set to −1 after filling.

**`measured_mask_<variable>`**: 1 when the published value is a trusted measurement: unchanged from the raw file and
outside the questionable hours below. **`zero_run_flag_<variable>`**: 1 in runs of at least 24 h of exact zeros between
positive readings. **`campus_hour_flags`**: campus-wide data gaps (`gap_G`), the hours next to them (`boundary_B`) and
campus-wide dips (`dip_C`). The flags mark questionable data; they do not prove an error.

```python
import pandas as pd
load   = pd.read_csv("heew_r/csv/heew_r_electricity_value.csv.gz", index_col="datetime", parse_dates=True)
status = pd.read_csv("heew_r/csv/heew_r_electricity_status.csv.gz", index_col="datetime", parse_dates=True)
code   = pd.read_csv("masks/csv/provenance_code_electricity.csv.gz", index_col="datetime", parse_dates=True)
measured_only = load.where(status == 0)
```
