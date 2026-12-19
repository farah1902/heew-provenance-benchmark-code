# Transfer protocol: NB6, BDG2 (D62)

Every component of the BDG2 transfer, with its status, fixed **before** any injection on BDG2 (2026-12-13):

- **frozen**: the HEEW setting or code is used unchanged;
- **re-estimated**: the same procedure, with its parameter estimated again on BDG2 (from training data only);
- **adapted**: changed because BDG2 differs (structure, years, metadata); the change is stated.

Data: BDG2 Zenodo v1.0 only (D12), `data/raw/bdg2/v1.0/…/data/`. Decisions: D62 (accepted 2026-12-13); D63 (Eagle's timestamp rule, row 35). Guide §11, §15.
No setting below was chosen from a BDG2 injection result or a BDG2 forecasting score.

## Part (i): injection and cleaners

| # | Component | Status | HEEW (NB3, D36) | BDG2 (NB6) |
|---|---|---|---|---|
| 1 | Meter types | adapted | Electricity, PV, Cooling, Heat | electricity, chilled water (the two types HEEW and BDG2 share at scale) |
| 2 | Sites and meters | adapted | 4 communities, Tier A buildings | Bull, Eagle, Fox, Hog, Moose; qualifying meters only: valid raw reading in ≥ 90 % of the hours of 2016 and of 2017, a positive reading in each year; 514 electricity and 369 chilled-water meters (`tools/nb6_site_selection.py`) |
| 3 | Valid raw reading | frozen | `provenance.valid_raw` (> −0.01 and < 1e7) | same |
| 4 | Truth mask M | adapted | from the provenance codes (M = 1: measured, unchanged) | valid raw reading, minus electricity zero runs ≥ 24 h inside the span of positive readings (`provenance.zero_runs`, the Z rule, unchanged). BDG2 has no provenance codes |
| 5 | Groups | adapted | communities CN01–CN04 | the five sites |
| 6 | Eligible cells | adapted | members with M = 1 at the community's Magg = 1 hours | qualifying meters with M = 1 at the hours where every qualifying meter of the site (same type) has M = 1 |
| 7 | Years | adapted | test seeds: 2014–2022 | 2016–2017 (BDG2's whole period) |
| 8 | Gap model | frozen | per variable, from HEEW's raw gaps (`gap_model.json`) | HEEW Electricity's model for electricity, HEEW Cooling's for chilled water; recomputed from the HEEW raw file with the same code and checked against `gap_model.json`. The injected gaps are HEEW-shaped by design (§11 fairness statement) |
| 9 | Generator | frozen | `injection.inject_nested`, rates 0.5, 2, 8 % nested, redraw limit 1,000 | same; a group can stop short of a rate (reported as the realised rate, as NB3) |
| 10 | Random streams | adapted | `SeedSequence([seed, variable, community])` | `SeedSequence([seed, 6, type, site])` (6 marks NB6; type 0 electricity, 1 chilled water; site index in the order of row 2) |
| 11 | Seeds | adapted | development 100–104 (settings), test 0–9 (once) | test seeds 0–9, run once; no development seeds, because no setting is chosen on BDG2. A code smoke test uses seed 100 on one site, writes to a scratch folder, and fixes nothing |
| 12 | Hard-case tags | frozen | daily peak (`injection.daily_peak`), US federal holiday (pandas `USFederalHolidayCalendar`), season edge (months 3, 4, 10, 11) | same functions and calendar, on BDG2's timestamps (row 21) |
| 13 | Holiday targeted placement | frozen | D33 result: 0.5 % for every variable; 40 holiday gaps per seed | 0.5 % for both types; 40 holiday gaps per seed and type; groups = sites |
| 14 | C0, C-lin, C-snaive | frozen | `cleaners.run` | same code |
| 15 | C-HEEW | frozen (code); adapted (window) | `tcca.tcca_column` per building, 2014–2022 | same code per meter on its 2016–2017 raw values; so θ = 5 × Q75 and the ±720 h fills use two years. Input and output changes only |
| 16 | C-BDG2 | frozen | `cbdg2.clean_matrix`, HEEW timestamps | same code with BDG2's timestamps (`t_ns`), as in the D25 gate (`tools/check_cbdg2.py`) |
| 17 | Fill-error scale (Eq. 7, 13) | re-estimated | mean \|r_t − r_{t−168}\| over M = 1 pairs, 2014–2016 | same formula over M = 1 pairs of 2016 (all years if none) |
| 18 | Measures | frozen | FE results A and B by gap-length bin; all cells and truth > 0; tags; coverage; realised rates; C-HEEW fill-method split | same (no PV, so no daytime subset) |
| 19 | VRR reference | adapted | M = 1 or code 3, minus R5, minus G, B, C hours, minus injected cells | the valid raw readings of the qualifying meters minus injected cells (D62); also its M = 1 part. BDG2 has no codes, R5 or G, B, C flags, so the code-3 split does not exist |
| 20 | Tests across seeds | frozen | Wilcoxon signed-rank across the 10 seeds; Holm within a family (D39) | same |
| 21 | Timestamps | adapted | Arizona time, no DST | as released: a regular hourly grid of 17,544 h (2016-01-01 00:00 to 2017-12-31 23:00), no DST gap or repeat; read as local dates for the calendar tags. Observation, not corrected (D12: the release as published): at Eagle, the meter load lags the site's air temperature by 2–4 h, against −3 to 0 h at the other sites (best lag of the hourly anomalies; electricity peak hour 19 h, chilled water 20 h). A possible timestamp offset of Eagle's meters; it affects every cleaner and version alike |

## Part (ii): forecasting (LightGBM only)

| # | Component | Status | HEEW (NB4) | BDG2 (NB6) |
|---|---|---|---|---|
| 22 | Model | frozen | LightGBM 4.6.0 | same |
| 23 | Hyperparameters other than rounds | frozen | V1-selected configuration per (variable, level, horizon) | HEEW's V1 configuration of Electricity buildings for electricity, of Cooling buildings for chilled water, per horizon |
| 24 | Boosting rounds | re-estimated | development fold: early stopping; test folds: the development refit's round count | early stopping on 2016-Q4 (fit 2016-01 to 2016-09, validation 2016-10 to 2016-12), then a refit on all of 2016 with that round count |
| 25 | Seeds | frozen | 0–1 (D58) | 0–1 |
| 26 | Folds | adapted | dev, A (test 2018–2019), B (test 2020–2022) | one fold: train 2016, test 2017 |
| 27 | Features | frozen (code) | `forecast.design`: target lags 24, 48, 168, 336; issue lags 0–3; rolling means 24, 168; calendar; lead; series code | same code |
| 28 | Calendar | frozen | hour, weekday, month, US federal holiday | same, on BDG2's timestamps (row 21) |
| 29 | Weather | adapted | 7 columns: Temperature, Dew Point, Humidity, Wind Speed, Wind Gust, Pressure, Precip | per site from `weather.csv`: airTemperature, dewTemperature, windSpeed, seaLvlPressure, precipDepth1HR; humidity and gust are absent. Each site has 2 repeated timestamps: their mean is used |
| 30 | Input scaling | re-estimated | each version's own scale over the training years | each version's own scale over 2016 |
| 31 | Versions | adapted | V0 (published), V1 (raw-masked), V2 (rules), V3 (C-BDG2) | B-HEEW (C-HEEW output on 2016–2017, −1 → NaN; the V0 analogue), B-raw (invalid → NaN, electricity Z → NaN, no fill; the V1 analogue), B-rel (the released cleaned file; the V3 analogue) |
| 32 | Evaluation sets | adapted | E^all, E^meas, E^rep, E^del (D30, D43) | E^all-B (own values), E^meas-B, E^rep-B (minus R5's gross cells), E^del-B, E^rem-B (cells the release removes; new) |
| 33 | Metric and tests | frozen | MASE (Eq. 7), median over series; Wilcoxon across series with Holm (D54) | same |
| 34 | Not run | — | deep models, aggregates, D53 decomposition | not run (compute; BDG2 has no site totals) |
| 35 | Eagle's timestamps (part ii) | adapted (conditional) | Arizona time, checked (audit) | D63, pre-stated: alignment test on 2016 only (`tools/nb6_alignment.py`). Shift Eagle's meters by D h (x'_t = x_{t+D}, both types, every version and mask) if D = L*_Eagle − L*_HEEW ∈ {2, 3, 4}, month-consistent (≥ 10 of 12 months within 1 h), within 1 h of the offset against the other four sites' median lag, and Eagle's temperature peak hour within 1 h of KPHX's; otherwise Eagle is left out of part (ii). Part (i) unchanged. **Result (2026-12-13): D = 5 h (month-consistent, the same against the other sites, weather local), outside {2, 3, 4}: Eagle left out of part (ii); four sites, 414 electricity and 290 chilled-water meters** (`results/nb6_bdg2/alignment_2016.json`) |

## Order and gates

1. Part (i) may start now (D62). The smoke test (seed 100, one site) checks the code and writes to a scratch folder.
2. Part (i), seeds 0–9, run once: `tools/nb6_injection_run.py`. **Done 2026-12-14 03:06 (988 checks true; F42): NB6 test seeds spent.**
3. Before any part (ii) fit: the Eagle alignment test (row 35, D63), 2016 only.
4. Part (ii) runs, but **no forecasting score is computed or opened before the NB4 scoring pass of D60**.
   **Started 2026-12-14 08:20 (D64; `tools/nb6_forecast_run.py`, four sites, predictions only).** Implementation
   readings (D64 item 2): B-rel = B-raw with the release's removals → NaN (the release equals raw wherever it has a
   value: 0 changed, 0 added values in the 704 meters, checked by the tool); early stopping with HEEW's patience (100)
   and cap (3,000), metric l1, one early-stopping fit per seed. Smoke test passed (Moose, 30 rounds, scratch).
