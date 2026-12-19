# Methods (as implemented)

This file describes the method exactly as the code implements it, in paper-ready form. It is filled from P4 (NB1)
onwards. The equations are those of `docs/research_guide.md` §6, as corrected by `docs/decisions.md`.

## Data access (`src/heew_io.py`)

**Source.** `HEEW-20250912.zip` (SHA-256 `6e206eec…2726`) is extracted to `data/raw/HEEW-20250912/` by
`tools/get_data.py`.

**Reading.** Every CSV is read with pandas' default reader, as in the authors' code. Each file must have 78,888
rows whose Year/Month/Day/Hour columns equal the hourly grid 2014-01-01 00:00 … 2022-12-31 23:00. A column holding
a non-numeric string is coerced to numeric, and the number of coerced cells is logged in the cache metadata.

**Array layout.** Energy arrays have shape (152, 78,888), with rows Total, CN01–CN04, BN001–BN147. Communities:

| Community | Buildings |
|---|---|
| CN01 | BN001–011 |
| CN02 | BN012–036 |
| CN03 | BN037–136 |
| CN04 | BN137–147 |

## Provenance codes 0–6 (`src/provenance.py::mask_codes`)

The codes come from the raw value r and the published value p of each building cell:

| Code | Name | Raw value r | Published value p |
|---|---|---|---|
| 0 | unchanged | valid (r > −0.01) | \|p − r\| ≤ 10⁻⁶ |
| 1 | filled from empty | empty | ≠ −1 |
| 2 | filled from code | r ≤ −0.01 | ≠ −1 |
| 3 | replaced | valid | ≠ r and ≠ −1 |
| 4 | deleted | valid | −1 |
| 5 | placeholder over empty | empty | −1 |
| 6 | placeholder over code | r ≤ −0.01 | −1 |

**Families.** M = {0}, S = {1, 2, 3}, D = {4}, P = {5, 6}.

**Check.** The codes are identical to the P0 audit mask in every cell (NB1 §1).

## Flags

- **Z (guide Eq. 3).** A run of exactly 0 lasting at least 24 h that lies strictly between the first and the last
  positive value of the published series. Computed on all 152 series. It counts as a flag only for Cooling and
  Heat. Measured truth is M = 1[m = 0] · (1 − Z) (Eq. 2).
- **A (guide Eq. 4).** For an aggregate with members C:

  φ_t = Σ_{s∈C} |p_{s,t}| · 1[m_{s,t} ∈ {1,2,3}] / Σ_{s∈C} |p_{s,t}|

  with p = −1 counted as 0. It is computed for Total and CN01–CN04, for every hour, and pooled by year as energy
  shares. The yearly *deleted share* is D / (Σ |p| + D), where D is the sum of the raw values r > 0 of the members'
  code-4 cells.
- **W.** `filled` = the raw weather cell is empty and the published cell is present. `impossible` = Temperature,
  Dew Point and Humidity are all exactly 0 in the same hour, or Pressure is exactly 0.

## HEEW cleaning re-implemented (`src/tcca.py`, D14)

The function applies these steps to one raw building column, in this order (from `energy_data_cleaning.py`,
commit 3d8575f):

1. Values ≤ −0.01 become NaN.
2. If every value is NaN, the column becomes −1 everywhere and the remaining steps are skipped.
3. Otherwise, a leading run of NaN becomes −1.
4. The threshold is θ = 5 · Q75, with Q75 the numpy linear-interpolation percentile over the non-NaN cells (the −1
   cells of step 3 included). Values > θ become NaN ("outliers").
5. NaN cells are filled one by one in time order, so a filled value can serve later fills. For k = 1, 24, 168, 720 h
   in turn, the first pair (t − k, t + k) with both values present and inside the series gives the mean of the
   pair, rounded to 3 decimals (`np.round`).
6. If no such pair exists, one value is drawn from the column's current non-NaN cells with pandas
   `Series.sample(1, random_state=77)`. The −1 cells are part of this pool. The position drawn depends only on the
   number of non-NaN cells.
7. A column whose values are all close to 0 (`np.isclose`) becomes −1 everywhere.
8. The aggregation script rounds every value to 3 decimals (`published_value`).

**Cell labels.** Each cell is labelled with the step that produced it:

| Label | Meaning |
|---|---|
| 0 | kept |
| 1–4 | filled from the ±1 / ±24 / ±168 / ±720 h pair |
| 5 | random draw |
| 6 | leading run set to −1 |
| 7 | all-empty column set to −1 |
| 8 | all-zero column set to −1 |

**Check.** The output equals every published building value (F12).

## Episode catalogue (NB1 §10, D13)

| Episode | Definition |
|---|---|
| K1 | The run of hours with region Electricity φ > 0.5 that contains the longest run of hours where every building is raw-empty |
| K2 | Every other hour with region Electricity φ > 0.5 |
| K3 | BN144 PV code-3 cells |
| K4 | BN106, BN037 and BN082 Cooling |
| K5 | The longest Z run of BN110–BN113 Electricity |
| K6 | −1 cells inside the span of each Electricity column that is not −1 |
| K7 | Impossible weather hours |
| K8 | Sum of raw building Electricity / raw region total, pooled by year, over hours with a valid total (0 < r < 10⁷) |

The check made for each episode is listed in `results/nb1_provenance/episodes.csv`.

## Figures (NB1)

- **Fig 1.** Each cell is a building-day, coloured by the most severe family among its 24 hours: D > S > Q
  (zero run on a code-0 cell) > M > P.
- **Fig 2.** Yearly synthetic and deleted shares (above) on one log axis; years with a share of 0 are not drawn.
- **Fig 3.** Raw vs published values for K1 (region sum), K3 (the week with the most replaced cells) and K4
  (daily mean from 2014 until six months after the last positive reading).

## Flags G, B, C and EX (NB2 §1, §4, §5; D15, D17, D19, D20)

- **Valid raw sum.** S_t = sum over the 147 buildings of the raw Electricity readings with −0.01 < r < 10⁷ (Eq. 1).
- **Active building** (D15): hour t lies between the building's first and last valid raw Electricity reading.
- **G** (Eq. 3b): at least 50 % of the active buildings are raw-missing (empty or ≤ −0.01) in Electricity.
- **B** (Eq. 3b): within ±1 h of a G hour and not itself G.
- **C** (Eq. 3c): S_t < 0.5 · S_{t−168} and S_t < 0.5 · max(S_{t−1}, S_{t+1}), and not B and not G (D19).
- G, B and C apply to every building cell (all four metered variables) and every aggregate at that hour.
- **EX** (D20): a building whose published column is entirely −1 although its raw column has valid readings. EX
  members are left out of every aggregate sum and membership check in V1–V3; their cells keep their own status.
- **Truth** (Eq. 2, D19): M = 1[m = 0] · (1 − Z) · (1 − G) · (1 − B) · (1 − C). Z counts for Electricity and PV; for
  Cooling and Heat it is a flag only (D18). Aggregate truth Magg (D20): every non-EX member M = 1 or not installed,
  not all non-EX members not installed, and not a G, B or C hour.

## Data versions V0–V3 (NB2 §5; guide §7; D18–D22)

Built by `src/versions.py::build_all` from the archive files only. Cell status: present, missing, not installed (NI),
filled by us (S). NI = the leading run before a building's first valid raw reading, or the whole column (R2).

| Version | Buildings | Aggregates (Total, CN01–CN04) |
|---|---|---|
| V0 | published values, unchanged | published, unchanged |
| V1 | raw; NaN where v = 0 or Z (Electricity, PV); code 4 cells keep their valid raw reading (D47; before D47 they were NaN) | sum of the non-EX members when every non-EX member is present or NI; else missing; missing at B and C hours |
| V2 | raw with R1 (empty, ≤ −0.01 → missing), R3 (−0.01 < r < 0 → missing), R5 (≥ 10⁷ or > 10 × p99.9 of the positive valid readings → missing; code 4 readings are not missing since D47), R6 (runs ≤ 3 h with values on both sides → linear interpolation, S); Z, B, C cells keep their value | R7 over the non-EX members: sum of members with a value; completeness = Σ w (measured members) / Σ w (installed members), w = mean valid raw reading of the member; missing at B and C hours |
| V3 | V1 plus the C-BDG2 removals (below) → NaN | as V1 |

**C-BDG2 (V3, NB3, NB6; D22, D23, D28; `src/cbdg2.py`).** BDG2's released cleaning (the released files match the
outlier-only output, F25; D23), run on the valid raw values of each building column (Eq. 1; other cells NaN):
S-H-ESD as R `AnomalyDetection::ad_ts(max_anoms = 0.02, direction = 'both')` on the non-NaN values in time order,
detected on the raw values: period from the gap between the last two timestamps (≥ 1 day → 7, ≥ 1 h → 24);
max_anoms raised to 1/n if smaller; R's errors (n ≤ 2 periods; trunc(n · max_anoms) = 0) give no anomaly; STL with a
periodic seasonal, robust (1 inner, 15 outer iterations), trend window 37 h with jump 4; residual = x − seasonal −
median(x); no guard (D28; the D24 guard is superseded); generalized ESD with median and MAD (× 1.4826; stop when MAD = 0), two-sided, alpha = 0.05, at most
trunc(n · max_anoms) anomalies; among equal largest deviations the earliest time is taken. One pass over the whole
series (longterm = FALSE). Every raw value equal to 9999 is also removed (`removeAnoms`). Removed values become NaN;
nothing is filled. No zero rules (D23): BDG2's documented zero rules (every Electricity zero; zero runs with
cnt > 24, cnt = run length − 1) are kept in the module only to document the difference (`documented_zero_rules`).
The periodic STL seasonal is computed in closed form (equal to statsmodels' STL to about 1e-5). **Numeric path
(D28):** float64 throughout, the closed-form STL, numpy median/MAD and `scipy.stats.t.ppf`; each column on its own, so
serial and parallel runs give the same cells. **Rounding-level columns (D28 diagnostic):** a column whose residual,
rounded to its reading precision q (smallest non-zero difference between distinct values; r_q = round(r / q) · q), has
MAD 0, or that has one distinct value. They are cleaned like any other column; they are counted (`rounding_level`,
and `at_cap` when the ESD returns trunc(n · max_anoms) anomalies), because there the ESD runs on rounding noise.

**C-BDG2 check against BDG2's release (D25; `tools/check_cbdg2.py`, `tools/diagnose_cbdg2.py`).** For each of BDG2's
8 meters, the raw file is cleaned with C-BDG2, with the documented zero rules alone, and with both, and compared cell
by cell with the released `<meter>_cleaned.csv` (agree: both NaN, or |diff| ≤ 1e-9 · max(1, |value|)). The gate
uses the C-BDG2 variant on the columns the release cleaned (all but the 140 listed in
`release_uncleaned_columns.csv`): ≥ 99.5 % of cells with a raw value agree and ≥ 97 % of the release's removals
found, per meter type (all must pass) and pooled. Differing columns get one cause: release_uncleaned (excluded),
rounding_level (D28), degenerate_mad (MAD < 1e-6 × std but not 0 at the reading precision), margin. For information
only (the D28 residual), the same table is given separately for the rounding-level and the other cleaned columns
(`gate_by_column_kind.csv`), with their extra and missed cells (`summary.json` → `residual_D28_cleaned_columns`).

**V1 fold rule (D20; `src/versions.py::v1_aggregate_folds`).** For each aggregate and fold (dev: 2014–2016; test
year Y: 2014 to Y − 1), present share = hours with V1 status *present* / all hours of the training years; the
aggregate enters the V1 training arm of that fold only if the share is ≥ 0.5.

**Weather.** V0 published; V1 and V3 raw; V2 rule R8: T, Td and RH all 0 → those three missing; pressure 0 →
missing; gaps ≤ 3 h interpolated (S); `Pressure` renamed `StationPressure`.

**Reproducibility.** Every array's SHA-256 (dtype, shape and bytes) is stored in
`results/nb2_versions/versions_manifest.json`. `tools/rebuild_versions.py` checks the archive SHA-256 and the CRC-32 of
each extracted CSV against the archive, parses the CSV files again, rebuilds and compares every hash.

**Mostly-zero columns (F29; `tools/mostly_zero_columns.py`).** For each HEEW building column with valid raw values:
TCCA's threshold θ = 5 · Q75 computed as `tcca_column` does (values ≤ −0.01 empty; a leading empty run set to −1
first), and, from V3, whether the S-H-ESD residual is at rounding level and the ESD returned its cap, with the
removed cells split into zeros and cells among the column's highest values (≥ the (1 − cap/n) quantile). For BDG2,
every raw column more than 50 % one value gets the S-H-ESD residual (STL only, no ESD) to find the rounding-level
columns, and the release's removals there are split the same way. The 50 % filter loses no column: it finds the same
337 rounding-level columns as `tools/check_cbdg2.py`.

## NB3 — injection benchmark (guide §11; D27 accepted with D29; `src/injection.py`, `src/cleaners.py`)

**Gap model (D27).** Per variable, from HEEW's raw data (all years): building gaps = interior runs of raw-missing cells
(empty or ≤ −0.01) between a building's first and last valid reading; campus-wide episodes = runs of hours where ≥ 50 %
of the active buildings are raw-missing (the G rule of D15 applied to the variable); p_sim = episodes / (episodes +
building gaps that touch no episode hour). A building event draws its length from the solo building-gap lengths, a
simultaneous event from the episode lengths, each with its empirical frequency.

**Source stretches and eligible cells.** Groups = CN01–CN04. Eligible cells = non-EX members with M = 1 at the
group's Magg hours. Development seeds use 2014–2017 only (D29b); test seeds 0–9 will use 2014–2022.

**Injection (D29a).** Per (seed, variable, community), a NumPy generator seeded with SeedSequence([seed, variable
index, community index]) draws events until 8 % of the eligible cells are injected: with probability p_sim a
simultaneous event (uniform start where no member is injected over the length; every eligible member is hit), else a
uniformly drawn member, a length and a uniform start where the member is eligible and not yet injected for the whole
length. A length that fits nowhere is redrawn (counted). The 0.5 % and 2 % masks are the shortest prefixes of the
sequence that reach their targets, so 0.5 % ⊂ 2 % ⊂ 8 %.

**Gaps and tags (D29c).** A gap is a contiguous injected run in one building column. Tags: peak (covers an hour that
holds the building's highest M = 1 value of its calendar day; ties count), holiday (an hour on a US federal holiday,
pandas `USFederalHolidayCalendar`), season edge (an hour in March, April, October or November). Length bins: 1, 2–3,
4–24, > 24 h.

**Cleaners.** Each runs on the variable's whole raw building matrix (2014–2022) with the injected cells emptied: C0
(none); C-lin (linear fill of NaN runs ≤ 3 h with values on both sides, as R6); C-snaive (t − 168 k for the smallest
k with a value, else t + 168 k); C-HEEW (`tcca_column` per column on the raw values with codes; its −1 output is read
as deleted); C-BDG2 (`cbdg2.clean_matrix`, D23, D28).

**Measures (Eq. 13; D29d).** Per injected cell, |filled − true| / scale, scale = mean |r_t − r_{t−168}| over the
building's M = 1 pairs in 2014–2016 (all years if none). FE mean and median on the common cells (filled by C-lin,
C-snaive and C-HEEW, in buildings with a scale), by length bin and by tag; coverage per cleaner. For information, FE
on the cells filled by both C-snaive and C-HEEW. False-outlier rate (smoke run; replaced by the VRR, D31) = changed cells / M = 1 cells that are not
injected (all years, and 2014–2017), with deleted and replaced cells counted apart.

**Evaluation set E^rep (D30; `src/versions.py::rep_cells`, `rep_aggregate_hours`; `tools/evaluation_sets.py`).**
Building cells: provenance code m = 3 (raw valid and different from the published value, not −1) and not removed by
R5 (V2's `r5_outlier`). Truth is the raw value. Aggregate hours, through the members: every non-EX member is M = 1,
E^rep or not installed, at least one member is E^rep, and the hour is not G, B or C; truth is the sum of the members'
raw values. Scored apart from E^meas (never pooled). H2(a) uses the top 1 % of M = 1 cells, H2(b) E^rep.
**Valid-reading removal rate (VRR; D31; `src/versions.py::reference_cells`).** Reference cells = M = 1 or code 3,
minus R5 cells, minus G/B/C hours; in NB3 minus the injected cells. VRR = (reference cells the cleaner deletes or
replaces) / (reference cells), per cleaner × variable × rate × seed, in total and split into the M = 1 and code-3
parts; for all years and for 2014–2017. A cell is "changed" when it had a valid value in the cleaner's input and the
output is NaN (deleted) or differs from it (replaced; C-HEEW: relative tolerance 1e-9).
**NB3 on the development seeds (D31–D33; `tools/make_nb3_injection.py`).** Seeds 100–104, injection in 2014–2017.
Per seed the masks are drawn as above (seed 100 reproduces the smoke run's masks; checked against their SHA-256).
Each cleaner runs on each (variable, rate) matrix. FE per injected cell as above; **main result A** on the cells
filled by C-lin, C-snaive and C-HEEW (bins 1, 2–3 h), **main result B** on the cells filled by C-snaive and C-HEEW
(bins 1, 2–3, 4–24, > 24 h); each on all cells, truth > 0, and for PV daytime cells (the (month, hour) pairs where
≥ 50 % of the M = 1 PV cells of 2014–2016 are > 0). Per seed: FE mean and median; pooled over the seeds: mean and
sample s.d. of the per-seed values. VRR per cleaner (D31). Realised rate = injected / eligible cells.
**NB3 settings, frozen (D36, 2026-12-06; confirmed by the author before the test seeds 0–9, D08).** Numbered as in
the list the author confirmed (items 1–13 listed 2026-12-05; item 14 added by D36).
1. Seeds: development 100–104 (run, 2014–2017); test 0–9, run once, on 2014–2022 (D08, D29b).
2. Target groups: communities CN01–CN04; eligible cells = non-EX members with M = 1 at the community's Magg hours
   (D27).
3. Gap model: interior raw-missing runs per building; campus episodes by the G rule per variable; p_sim = event share
   (E 0.0030, PV 0.0816, C 0.0012, H 0.0635); lengths drawn from the empirical lists (D27).
4. Rates 0.5 %, 2 %, 8 % of eligible cells; nested masks from one event sequence per (seed, variable, community),
   `SeedSequence([seed, variable index, community index])`; no overlap; redraw when a length fits nowhere (D29a).
5. Gap = contiguous injected run per building column; length bins 1, 2–3, 4–24, > 24 h; tags peak, holiday (US
   federal), season edge (March, April, October, November) (D29c).
6. Holiday targeted placement at 0.5 % for E, PV, C and H (the D33 result on the development seeds, not recomputed
   on the test seeds): extra building gaps on a copy of the main mask until each seed has 40 holiday gaps,
   `SeedSequence([seed, variable index, 10 + rate index])`; holiday FE only (D33).
7. Cleaners: C0; C-lin (≤ 3 h); C-snaive (t − 168 k, then t + 168 k); C-HEEW (`tcca_column`, −1 read as deleted);
   C-BDG2 (S-H-ESD, `max_anoms` 0.02, both directions, no guard) (D14, D23, D28, D29).
8. FE = |fill − truth| / scale (Eq. 13); scale = mean |r_t − r_{t−168}| over M = 1 pairs in 2014–2016 (all years if
   none); buildings without a scale left out.
9. Main result A: C-lin / C-snaive / C-HEEW on their common cells, bins 1 and 2–3 h (D32).
10. Main result B: C-snaive / C-HEEW on their common cells, bins 1, 2–3, 4–24, > 24 h (D32).
11. Cell subsets: all; truth > 0; PV daytime = (month, hour) with ≥ 50 % of the M = 1 PV cells of 2014–2016 > 0
    (D32, D35).
12. VRR: reference cells = (M = 1 ∪ code 3) − R5 − G/B/C hours − injected cells; total, M = 1 and code-3 parts
    (D31); all years (the development seeds also report 2014–2017).
13. Reporting: per seed FE mean and median, coverage, VRR, realised rate; pooled as mean ± s.d. over seeds; test
    seeds add the paired Wilcoxon signed-rank test across seeds (C-HEEW vs C-snaive for results A and B, C-HEEW vs
    C-lin for result A; two-sided, `scipy.stats.wilcoxon`; on the per-seed FE mean and FE median).
14. Result B split by C-HEEW fill method (D36): each injected cell (building with a scale) is grouped by C-HEEW's
    output: interpolated ±1 h (TCCA label 1), interpolated ±24/168/720 h (labels 2–4), random draw (label 5), −1 =
    deleted (output −1, any label); per gap-length bin and cell subset: each group's share of the cells, its
    result-B cells, and the FE mean and median of C-snaive and C-HEEW on them (`*_fill_error_by_method.csv`).
**C-HEEW's VRR on code-3 cells is close to circular on HEEW (D36).** The code-3 cells are the valid raw readings that
HEEW's published data replaced, i.e. the cells C-HEEW's own rule changed; re-running C-HEEW on the raw data changes
them again by construction (up to injection effects on the threshold and the fills). A high C-HEEW VRR on code 3 is
therefore not evidence about C-HEEW. The informative comparisons are C-HEEW against C-BDG2 on HEEW (a different rule
on the same cells), and both cleaners on BDG2 (NB6), where neither rule defined the data.
**Redraw limit with 2014–2022 injection years (D36).** `inject_nested` stops after 10,000 redraws in total per
(seed, variable, community) and keeps what was drawn. On a dry run with development seeds on 2014–2022, Heat CN02 at
8 % stopped short in 2 of 5 seeds (6.25 %, 5.49 %): Heat building gaps are long (up to 2,208 h) and CN02's eligible
runs are short. The test phase lists such groups (`targets_not_reached`) and reports the realised rates.
**NB3 phases (`tools/make_nb3_injection.py --phase dev|test`).** The same code path. `dev` writes
`notebooks/NB3_injection.ipynb` and the `dev_*` outputs, `gap_lengths.csv`, `gap_model.json`, `source_stretches.csv`,
`pv_daytime.csv` and `summary.json` (executed 2026-12-05 at commit 8fd13cd, before setting 14 existed; not re-run).
`test` writes `notebooks/NB3_test_seeds.ipynb` and the `test_*` outputs; it reads the development-phase files and
checks that its gap model and PV daytime table equal them and that the holiday targeting equals the D33 result; it
refuses to run if `test_summary.json` exists (test seeds spent, D37).
**Scoring of E^rep and E^del (D34).** Every model, whatever its training version (V0–V3), is scored on E^rep and
E^del against the raw value; never against published values.
**PV daytime (D35).** One definition everywhere: the (month, hour) pairs where ≥ 50 % of the 2014–2016 M = 1 PV cells
are > 0 (`results/nb3_injection/pv_daytime.csv`). Used for NB3's PV daytime fill error and for the PV daytime nMAE
(Eq. 7) in NB4 and NB5.

## NB3 test seeds — post-hoc reporting (D39; `tools/nb3_posthoc.py`)

These additions read the saved test files only. No mask is re-drawn and no NB3 setting changes (D37).

- **Holm.** For each family, sort its m non-NaN p-values in ascending order and set
  p_holm(i) = max over j ≤ i of min(1, (m − j + 1) · p(j)). A family is one comparison × one rate × one result, across
  variables, bins and subsets; FE-mean and FE-median tests form separate families. With 10 seeds the exact two-sided
  Wilcoxon p is at least 2/2^10 = 0.00195, so p_holm ≥ m · 0.00195 for the smallest p, which is above 0.05 when
  m ≥ 26.
- **Counterfactual decomposition.** In a bin with result-B cells N = Σ n_g over the method groups g (±1 h;
  ±24/168/720 h; random draw; −1 cells have no C-HEEW fill and are not result-B cells):
  - FE_HEEW = Σ (n_g / N) · FE_HEEW,g and FE_snaive = Σ (n_g / N) · FE_snaive,g.
  - Replacing group g's C-HEEW values by C-snaive's values gives FE* = FE_HEEW − (n_g / N)(FE_HEEW,g − FE_snaive,g).
  - The contributions (n_g / N)(FE_HEEW,g − FE_snaive,g) add up to FE_HEEW − FE_snaive.
  - The script rebuilds the saved per-seed FE of both cleaners from the groups (< 1e-9).
- **Real random-draw share.** The share of label 5 (random draw) among published codes 1–3 in the 147 building columns,
  per run-length bin of the run of codes 1–3. Random draws that produced −1 (codes 4–6) are outside codes 1–3 and
  are counted separately.
- **Classifying a real random draw.** TCCA fills in time order, so t − k is always present unless it falls before
  the series start; a random draw means that for every k in (1, 24, 168, 720), t + k is still NaN or beyond the end.
  Each random-draw cell is classified by t + 720 h:
  - in the same run of TCCA-NaN cells (labels 1–5): the gap continues ≥ 720 h ahead;
  - another TCCA-NaN cell: a removed or missing reading in another gap;
  - beyond the series end, or (for t − 720) before the series start.

## NB4 — forecasting (guide §8; design D38, proposed; `src/forecast.py`, `tools/make_nb4_forecast.py`)

**Versions as a user would see them.** For training version V, inputs and targets are V's own values
(`forecast.version_series`): V0 published with −1 → NaN, every non-NaN cell a target; V1 and V3 PRESENT cells as
targets; V2 PRESENT cells as targets, its R6 fills as inputs only. Weather is V's weather (V2: R8), at the target
hour (perfect forecast). Calendar: hour, weekday, month, US federal holiday (`injection.holiday_hours`).

**Samples and features** (`forecast.samples`, `forecast.design`). A sample is (series, issue hour τ, lead L), target
hour t = τ + L. h = 1: τ = t − 1. Day-ahead: τ = 23:00 of day D, L = 1…24 (00:00–23:00 of day D + 1). Features: y at
τ, τ − 1, τ − 2, τ − 3; y at t − 24, t − 48, t − 168, t − 336; NaN-aware means of y over the 24 h and 168 h ending
at τ; the 7 weather columns at t; the 4 calendar columns at t; the lead (day-ahead); the series index (categorical).
y and the target are divided by the series' own-version scale: mean |y_t − y_{t−168}| over pairs where both are
version targets and t is in the training years (`forecast.weekly_scale`). A series is in a version's scope when it
has a training target and an own scale.

**LightGBM** (4.6.0). One global model per variable × level. Datasets are binned once per version (max_bin 255,
row-wise, deterministic, 8 threads) and reused for every configuration and seed. 20 configurations
(`forecast.lgbm_configs`, seed 38; D38 item 7), each trained with up to 3,000 rounds and early stopping after 100
rounds on the version's own 2017 targets (validation L1 on the scaled target). Selection: the lowest series-mean
own-scale MASE on the version's own 2017 targets. The selected configuration is refitted with bagging and
feature-fraction seeds 1–4 (seed 0 = the search fit).

**Scores** (`forecast.mase_table`; guide Eq. 7). MASE scale = mean |r_t − r_{t−168}| over the series' M = 1 pairs with
t in the training years (identical for every version; series without it are not scored). Per evaluation set
(E^all: published truth; E^meas, E^rep, E^del: raw truth, D34): the series-mean MASE over series with ≥ 1 cell, the
median over series, and the cell-pooled scaled MAE; on the series in both versions' scope; mean ± s.d. over seeds.

## Gross-fault candidates before an R5 revision (F34; `tools/gross_fault_rules.py`; analysis only)

**Cells.** The rules run on raw valid building cells (v = 1: numeric, > −0.01, < 1e7), for all 147 buildings,
2014–2022, and the four metered variables. No data version is changed.

**Rule A (part > whole).** A cell is flagged when the reading is greater than its community's raw measured total at the
same hour, and that total is valid and > 0. The communities are CN01–CN04 (`heew_io.CN_MEMBERS`). The decision
variables are Electricity and PV; Cooling and Heat are reported only as information, because there the measured totals
do not cover the metered buildings (F07). For each flagged cell two quantities are kept:
- the ratio of the reading to the total;
- the total relative to its usual value: the median of the valid > 0 totals at the same hour of day on the 14 days
  before and after.

**Rule B (robust scale).** A cell is flagged when the reading is above median + k·IQR of the building's positive valid
raw readings (2014–2022; numpy linear percentiles), with k = 20 and k = 50. Columns whose positive readings have
IQR = 0 are counted separately.

**Comparisons.** Each rule is compared with:
- code 3, the valid raw readings TCCA replaced;
- code 0 and code 4;
- the current R5 (`versions.r5_gross_outliers`): sentinels ≥ 1e7 and readings > 10 × the column's p99.9. It is
  recomputed and checked against the stored V2 mask.

The script also writes the 10 buildings with the most flags, and the overlaps B-not-A and A-and-B.

**BN139 (Electricity).**
- The code-3 cells: raw value, published value, and the CN04 raw total at the same hours.
- The steps at the start and end of each run of code-3 hours, for BN139 and for CN04. Only hours where both hours of
  the pair are valid and the CN04 total is > 0 are used.
- CN04's usual step at the same hour of day: the mean step over pairs of hours outside the runs, weighted by the
  hour-of-day mix of the starts (or ends).
- Fig S-bn139 shows four panels:
  - raw values 2014–2022 on a log scale, with the code-3 cells marked;
  - published values on the same scale;
  - the week of 2017 with the most code-3 hours;
  - the CN04 total in that week.
- 14 checks; about 13 s.

## NB4 — search subset, compute estimate and Chronos-Bolt timing (D40)

**Search subset** (`forecast.search_subset`; `tools/nb4_search_subsets.py`):
- Since D44: the fixed 30 % subset applies to buildings only; the aggregates search on every aggregate series of the variable.
- ceil(0.3 n) series are drawn without replacement with NumPy `default_rng(38)` from the sorted universe of a
  variable × level, and returned sorted.
- Universe: buildings with ≥ 1 positive valid raw reading in 2014–2016, and the aggregates of guide §8. It is
  raw-based, so the subset is the same for every version.
- At run time the subset is intersected with each comparison's scope.

**Compute estimate** (`tools/nb4_compute_estimate.py`). Projections are linear in the stated driver; the machine has
8 threads; versions V0–V2; two horizons; the series counts of guide §8.
- **LightGBM**, from the NB4 smoke test:
  - search time × (subset size / 139) + 20 predictions, plus 5 refits on all series + 5 predictions;
  - time per prediction = (notebook runtime − fits) / 50;
  - test folds: 5 seeds × 5 folds, fit time × training years / 3.
- **Ridge**: the median time of one scikit-learn Ridge fit on a random 26,280 × 300 design.
- **MSTL + AutoETS** (statsforecast 2.1.1; the model was dropped in D42 on this evidence): fit + 24-step forecast on BN002 Electricity (V0) for each season set ×
  window × damped option of D38 item 7. One fit per series and issue time: 365 per year day-ahead, 8,760 for h = 1.
- **Chronos-Bolt**: from the timing check below.
- **N-HiTS and PatchTST**: fit counts only.

**Chronos-Bolt timing** (`tools/chronos_timing.py`):
- Zero-shot; Tier A (Electricity and Cooling, every building and aggregate row); V0.
- Day-ahead: issued at 23:00 for the next day's 24 hours, for target days in 2017.
- The context is the version's values up to the issue hour (NaN where it has none; the pipeline masks NaN), at most
  the context length. A (series, issue hour) is forecast only when its context has ≥ 1 value. The point forecast is
  the 0.5 quantile.
- Batches of 256 on CPU with 8 torch threads. 7 issue days are timed and the time is projected linearly in the number
  of contexts; h = 1 needs 24 times the contexts.
- Sanity check only: MASE (guide scale) on the E^meas cells of the Electricity buildings in those 7 days, against the
  daily seasonal naive.
- Environment: chronos-forecasting 1.5.3, transformers 4.49.0 and torch 2.2.0, in a separate virtual environment;
  the stored Hugging Face token is not sent (public model).

## NB4 — series universe per fold and the E^del split (D43)
- `tools/nb4_universe.py` (about 10 s).
- **Universe** per fold (dev: 2014–2016; test fold Y: 2014 to Y − 1) and variable: the buildings with a valid raw
  reading > 0 in the training years, and the aggregates of guide §8.
- **Present in a version:** at least one usable training target. V0: a value other than −1. V1–V3: status PRESENT.
  For aggregates, V1 and V3 also need the D20 rule (≥ 50 % of the training hours present).
- A comparison uses the universe series present in all the compared versions.
- **E^del-col** = code-4 cells of EX columns (D20). **E^del-cell** = code-4 cells of the other columns. Both are
  counted per evaluation year where the raw reading is valid.
- **D47:** V1–V3 keep the code 4 readings, so the EX buildings of the universe are present in V1–V3 and absent from
  V0. E^del-col is scored for V1- and V2-trained models on the series present in V1 and V2 (scope V1V2), with a
  scale from the EX column's valid raw readings in the training years (no M = 1 cell exists there); for V0 the
  report writes the cell and building counts ("no series, not forecastable"). Development-loop units carry an
  input-array hash and are rerun only when it changes.
- **D48 (scoring rows):**
  - *Zero scale:* `src/forecast.py::weekly_scale_parts` returns the scale and the number of pairs; `scale_status`
    labels a series `ok`, `zero` (every training pair equal) or `no_pairs`. A `zero` or `no_pairs` series is left out
    of MASE. The universe tool lists them per fold, variable and level from the fold's training years
    (`eval_scale_status.csv`); the development report lists them with the series a unit left out for a zero
    own-version scale (`series_left_out.csv`).
  - *E^del-col:* coverage first (`coverage_E_del_col.csv`: per version, buildings and cells, positive cells, series
    held; V0 "no series, not forecastable"). Accuracy second: MASE on the cells with a positive raw reading only, for
    V1 and V2 (scope V1V2), with the cell count; status "no positive cells" where there is none.
  - *Rows:* every score row carries `set`, `subset` (`all`, `truth>0`, `daytime`), `metric` (MASE, nMAE), `role`
    (`headline`, `secondary`) and `status` (`scored`, `no cells`, `no positive cells`). Headline: MASE, all cells, for
    E^all, E^meas, E^rep and E^del-cell; PV: daytime nMAE (D35). Secondary: Heat and Cooling truth > 0 for E^all,
    E^meas and E^rep (truth = the set's truth: published for E^all, raw otherwise); PV MASE on all cells (subset
    `all, includes night zeros`) for the four sets; E^del-col raw > 0.
  - *EX-column years:* `ex_column_positive_years.csv`: first and last year with a positive valid raw reading, positive
    hours per year, maximum and Q75 of the valid raw readings (2014–2022).

## NB4 — deep-model timing check on a Colab GPU (D45; prepared)
- **Code:** `src/deep.py` (numpy helpers; neuralforecast 3.0.2 only inside `make_model` and `fit_predict`);
  `tools/make_nb4_deep_timing.py` → `notebooks/NB4_deep_timing.ipynb`; `tools/nb4_deep_bundle.py` (bundle,
  manifest, `--sync`); `tools/nb4_deep_pull.py` (copy back, projection).
- **Inputs:**
  - y = V0 value / the building's own V0 scale.
  - Missing inputs are filled with the filled value 168 h earlier, else 24 h earlier, else 0. A `filled` channel
    flags them (historical exogenous column; N-HiTS only).
  - `available_mask` = V0 targets, so the training and validation losses skip other cells.
  - Future exogenous columns (N-HiTS): sine and cosine of hour, weekday and month; the US federal holiday flag; V0
    weather with gaps interpolated, z-scored on 2014–2016.
- **Windows:** h = 1 uses step 1. Day-ahead uses 24 steps issued at 23:00 (step 24; input 336 h). `val_size` = 8,760
  (2017). After the fit, `set_test_size(8,760)` and `predict(step_size)` give every 2017 hour from windows whose
  inputs end at the issue hour.
- **Window memory (2026-12-07):** the models run with `deep._create_windows_lowmem`, a copy of neuralforecast
  3.0.2's `_create_windows` (same cut-offs, padding and training-window filter). It returns an object that builds
  only the windows neuralforecast indexes: the 1,024 sampled per training step, and the inference chunks in
  validation and prediction. neuralforecast's own code first builds every window of a batch of 32 series (h = 1,
  2014–2016: 32 × 25,968 windows × 337 hours × 17 columns, 17.7 GiB), more than a T4's 14.6 GiB. Same random draws,
  same values: `tests/test_deep_lowmem.py` gets identical predictions and loss trajectories from both codes (CPU;
  N-HiTS and PatchTST, h = 1 and day-ahead).
- **Configurations** (`deep.TIMING_CONFIGS`):
  - N-HiTS: input 336, learning rate 1e-3, batch 32 series, 1,024 windows, scaler "identity", pooling [2, 2, 1],
    downsampling [168, 24, 1].
  - PatchTST: input 336, learning rate 1e-3, batch 32, 1,024 windows, hidden 128, 16 heads, patch 16, stride 8,
    RevIN, scaler "identity".
  - Both: MAE loss, 1,000 steps, validation every 100 steps, early stopping off.
- **Scope and budget (D49):** N-HiTS at h = 1 and day-ahead, PatchTST day-ahead only; Electricity and Cooling,
  buildings and aggregates, V0–V2. The search runs on the building subset only; the aggregates are refitted (seeds
  0–4) with the configuration chosen for the buildings of the same model, variable, horizon and version. Every fit
  runs 1,000 steps. `deep.budget_stats(valid_traj)` gives the step with the lowest validation loss, the slope of the
  loss over the last 100 steps (per step) and `improving` = slope < 0.
- **Projection** (`nb4_deep_pull.py`, the D45 plan; `nb4_deep_projection.py`, the D49 plan and its 10-configuration
  variant):
  - fit(n) = a + b·n and predict(n) = p0 + p1·n, from the subset (n = 42) and all-series (n = 139) fits.
  - Development fold, per variable (E, C) × level × horizon × version (V0–V2): 20 search fits on the search subset
    plus 5 refits on all series, each with a 2017 prediction.
  - Test folds: 5 folds × 5 seeds × (a + predict(n)) (no validation).
  - Series counts from `universe_counts.csv`.

## NB4 — deep models on the development fold (D49, D50; run 2026-12-08 to 2026-12-12, 540 units)
- **Code:** `tools/nb4_deep_dev_bundle.py` (inputs, manifest, `--sync`); `tools/make_nb4_deep_dev.py` →
  `notebooks/NB4_deep_dev.ipynb` (the loop, run on a Colab GPU); `tools/nb4_deep_dev_pull.py` (checks, copy back,
  status); `src/deep.py`.
- **Inputs:** per variable (E, C) × level × version (V0–V2), the series, values, targets, weather and own scales of
  `tools/nb4_dev_run.py` (the same input hash as the CPU units); inputs as in the timing check (own-scaled values,
  seasonal-naive filled inputs with a `filled` channel for N-HiTS, calendar and the version's weather as future
  columns for N-HiTS; PatchTST univariate).
- **Groups:** (model, variable, horizon, version) for N-HiTS × {h = 1, day-ahead} and PatchTST × {day-ahead}: 18.
  Per group: 20 search fits on the building subset (seed 0; `deep.dev_configs`), selection by the series-mean MASE on
  the version's own 2017 targets (own scale; ties to the lowest index), 5 refits (seeds 0–4) on all buildings, and 5
  refits of the same configuration on the aggregates. 540 units.
- **Fit:** 1,000 steps, MAE loss, a validation check every 100 steps on 2017 (the version's targets), no early
  stopping; `deep.best_weights_callback` restores the weights of the check with the lowest validation loss before the
  2017 prediction (Lightning's step-0 sanity check is not a candidate). Windows built on demand
  (`_create_windows_lowmem`).
- **Recorded per unit:** settings, bundle-file hash, `deep.py` hash, GPU and package versions, times, steps, the
  validation trajectory, the restored step and loss, `deep.budget_stats` (best step, last-100-step slope, improving),
  the own-target MASE; refits also save the 2017 prediction (kW).
- **Resuming:** a unit is skipped when its JSON (and, for a refit, its prediction) exists with the same settings and
  bundle-file hash; files are written under a temporary name and renamed; a session starts no unit after
  `STOP_AFTER_H` hours.
- **Pull:** `tools/nb4_deep_dev_pull.py` from the Drive folder, or `--zip` (a download of `out/`; only
  `out/units/*.json`, `*.npz` and `out/summary.json` accepted) with `--notebook`; checks the bundle hash, GPU and
  that no test year was used; status with the pace against the D49 projection and the software per unit.
- **Report (D49 item 4):** `tools/nb4_dev_report.py` joins the deep refits when all 540 units are there: their 2017
  predictions are scored with the same evaluation sets, scopes, rows and statistics as the CPU models (mean and s.d.
  over seeds 0–4); `scores.csv` marks them `budget_capped`; `lowest_median.csv` gives the lowest-median model per
  headline row (F36's ranking rule) over all models scored in the row; `deep_budget.csv` the improving fits and GPU
  time per family × horizon × part; `selected.csv` the building selection per group (aggregates reuse it). Checks:
  the deep refits have the same series as the CPU units of the same variable, level, horizon and version, and the
  deep rows have the same series and cells as LightGBM's.
