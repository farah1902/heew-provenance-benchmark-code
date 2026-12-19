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
