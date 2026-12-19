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
