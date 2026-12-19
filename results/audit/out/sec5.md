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
