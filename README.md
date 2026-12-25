# Cleaned is not measured: code, data and results

Code, derived data and stored results for the article *Curated but unmarked: how the cleaning of a public
building-energy dataset affects load-forecasting evaluation* ([authors; journal reference and DOI to be added]).

HEEW (Dong et al., *Scientific Data* 12:1727, 2025) is a campus dataset of 147 buildings, released with its raw files,
its cleaned files and its cleaning code. This repository:

1. records the **provenance of every building cell**: measured, filled, replaced, deleted or placeholder, with the fill
   method (`data/masks/`);
2. provides **HEEW-R**, a version rebuilt from the raw files in which every cell has a status and nothing is filled
   silently (`data/heew_r/`);
3. holds the **code and the stored results** behind every figure and table of the article and its supplement, including
   the transfer of the cleaning to BDG2 (Miller et al., *Scientific Data* 7:368, 2020).

The original HEEW and BDG2 archives are **not** included. `tools/get_data.py` downloads them and checks their SHA-256.

## Folder map

| Folder | Content |
|---|---|
| `src/` | library code: HEEW loading, provenance codes, data versions V0–V3 and HEEW-R rules, the HEEW and BDG2 cleanings re-implemented, gap injection, forecasting models, scoring |
| `src/audit/` | audit of the published HEEW files against the raw files and the authors' code |
| `tools/` | one script per step; `tools/make_nb*.py` generate the notebooks |
| `notebooks/` | the executed notebooks NB1–NB7 (generated; do not edit by hand) |
| `tests/` | unit tests |
| `results/` | stored outputs of every step: provenance, versions, injection, forecasting scores, tests, summaries; the inputs of every figure and table |
| `data/heew_r/`, `data/masks/` | HEEW-R and the provenance masks (`npz/` exact arrays, `csv/` wide CSV files); codebook in `data/README.md`; hashes in `data/SHA256SUMS` |
| `docs/` | `methods.md` (the method as implemented), `data_dictionary.md` (every output file and column), `transfer_protocol.md` (HEEW to BDG2), `reporting_checklist.md` |

Codes such as D36 or F49 in comments and file names refer to entries of the project's decision and finding logs, which
are not part of this repository; `docs/methods.md` describes what each step does.

## Environment

- **CPU runs:** Python 3.12.1 with the pinned packages: `pip install -r requirements.txt`. Recorded on a laptop with an
  Intel Core i5-1145G7 (4 cores, 8 threads) and 16 GB of RAM, Windows 11.
- **Deep models (N-HiTS, PatchTST):** Google Colab, one NVIDIA Tesla T4; versions in `requirements-deep.txt` (recorded in
  every run summary). The local CPU checks of the deep-model code (`tests/test_deep_*.py`) use a separate environment,
  also described there; without it those tests are skipped.
- Run every command from the repository root with `python -E -P -X utf8` (UTF-8 output on Windows).

## Reproduce the figures and tables from the stored results (about 2 minutes)

```bash
python -E -P -X utf8 tools/make_nb7_figures.py
python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB7_figures.ipynb --ExecutePreprocessor.timeout=1800
python -E -P -X utf8 tools/make_nb7_supplement.py
python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB7_supplement.ipynb --ExecutePreprocessor.timeout=1800
```

They write the article's figures and tables, each with its data as CSV, to `paper/figures/`, `paper/tables/`,
`paper/supplementary/figures/` and `paper/supplementary/tables/`, and a manifest with the hash of every input and output.
Each notebook asserts the key numbers of the article and stops if one differs. Unit tests:
`python -E -P -X utf8 -m unittest discover -s tests -v`.

## Reproduce everything from the original archives

Archives (checked by `tools/get_data.py` before anything is extracted):

| Archive | Source | Bytes | SHA-256 |
|---|---|---|---|
| `HEEW-20250912.zip` | figshare, doi:10.6084/m9.figshare.28425647.v1 | 244,469,660 | `6e206eec75566888b80e29cb254fd3214ac16b8675099c2f493a2dcab9032726` |
| `building-data-genome-project-2-v1.0.zip` | Zenodo v1.0, doi:10.5281/zenodo.3887306 | 595,266,464 | `50ef5178c5d4ce18b0d0480140e83349d1b058f10b4b1e59b9e8698a7b8e417b` |

The script also clones the HEEW authors' cleaning code (github.com/hanjiang98/HEEW-dataset, commit 3d8575f; used by the
audit to re-run it) and downloads the HEEW article PDF (used only by `src/audit/a_paper_tables.py`). Nothing is
redistributed. Run times below were recorded on the hardware above; the steps marked *once* were run a single time with
settings frozen beforehand, and the stored results are those runs.

```bash
# 1. data (about 1 min with local copies: --zip, --code, --paper, --bdg2-zip)
python -E -P -X utf8 tools/get_data.py --bdg2
# 2. audit of the published files (a00 about 5 min; a05b, the authors' code re-run, about 23 min)
#    order: a00_build_cache, a_paper_tables, a01 ... a09, a05b_run_authors_code data/interim/repro, a05c, a10, a11
python -E -P -X utf8 src/audit/a00_build_cache.py
# 3. NB1 provenance codes and fill methods (about 7 min); results/nb1_provenance/
python -E -P -X utf8 tools/make_nb1_provenance.py
python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB1_provenance.ipynb --ExecutePreprocessor.timeout=1800
# 4. NB2 data versions V0-V3 and HEEW-R (about 6 min), then rebuild and compare every content hash (about 5 min)
python -E -P -X utf8 tools/make_nb2_versions.py
python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB2_versions.ipynb --ExecutePreprocessor.timeout=3600
python -E -P -X utf8 tools/rebuild_versions.py
#    data/heew_r/npz/<v>.npz equals data/versions/V2/<v>.npz byte for byte; data/masks/npz holds NB1's provenance_codes.npz,
#    fill_labels.npz and NB2's data/versions/flags/*.npz (hashes in data/SHA256SUMS and results/nb2_versions/versions_manifest.json)
# 5. BDG2's released cleaning re-implemented and checked against its cleaned files (about 9 min); evaluation sets
python -E -P -X utf8 tools/check_cbdg2.py
python -E -P -X utf8 tools/diagnose_cbdg2.py
python -E -P -X utf8 tools/evaluation_sets.py
# 6. NB3 gap injection: development seeds 100-104 (about 1.5 h), test seeds 0-9 (once; 165 min), post-hoc tables
python -E -P -X utf8 tools/make_nb3_injection.py --phase dev
python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB3_injection.ipynb --ExecutePreprocessor.timeout=14400
python -E -P -X utf8 tools/make_nb3_injection.py --phase test
python -E -P -X utf8 -m jupyter nbconvert --to notebook --execute --inplace notebooks/NB3_test_seeds.ipynb --ExecutePreprocessor.timeout=21600
python -E -P -X utf8 tools/nb3_posthoc.py
# 7. NB4 forecasting, CPU models (naive, ridge, LightGBM 4.6.0; 8 threads): series universe and search subsets (minutes),
#    development fold (about a day), test folds A (train 2014-2017, test 2018-2019) and B (train 2014-2019, test 2020-2022)
#    (once; about 1.3-1.7 days), then the swapped-input predictions for the training/input split
python -E -P -X utf8 tools/nb4_universe.py
python -E -P -X utf8 tools/nb4_search_subsets.py
python -E -P -X utf8 -W ignore tools/nb4_dev_run.py
python -E -P -X utf8 tools/nb4_dev_report.py
python -E -P -X utf8 -W ignore tools/nb4_fold_run.py --families naive,ridge,lgbm --versions V0,V1,V2 --folds dev,A,B --seeds 0,1
python -E -P -X utf8 -W ignore tools/nb4_dev_run.py --families lgbm --versions V3 --config-from V1 --seeds 0
python -E -P -X utf8 -W ignore tools/nb4_fold_run.py --families lgbm --versions V3 --folds dev,A,B --seeds 0
python -E -P -X utf8 tools/d69_sample.py
python -E -P -X utf8 -W ignore tools/nb4_version_effect.py --fold A --predict-only --seeds 0 --threads 4
python -E -P -X utf8 -W ignore tools/nb4_version_effect.py --fold B --predict-only --seeds 0 --threads 4
# 8. NB4 deep models on a Colab T4 (development fold about 16 GPU-hours, test folds once, 24.9 GPU-hours): build the bundle,
#    copy it to Google Drive, run the notebook on Colab (resumable), then pull and check the outputs
python -E -P -X utf8 tools/make_nb4_deep_dev.py
python -E -P -X utf8 tools/nb4_deep_dev_bundle.py --sync "<Google Drive folder>"
python -E -P -X utf8 tools/nb4_deep_dev_pull.py
python -E -P -X utf8 tools/nb4_deep_test_bundle.py --sync "<Google Drive folder>"
python -E -P -X utf8 tools/make_nb4_deep_test.py --sync "<Google Drive folder>"
python -E -P -X utf8 tools/nb4_deep_test_pull.py
# 9. forecasting on injected gaps (HEEW) and the BDG2 transfer: BDG2 site selection and timestamp check, BDG2 injection
#    (once; 5.0 h on one thread), predictions on HEEW's injected cells (CPU, 4 threads; N-HiTS on Colab) and BDG2 forecasts
#    (about 30 h on 4 threads)
python -E -P -X utf8 tools/nb3_forecast_plan.py
python -E -P -X utf8 tools/nb6_site_selection.py
python -E -P -X utf8 tools/nb6_alignment.py
python -E -P -X utf8 -W ignore tools/nb6_injection_run.py --workers 1
python -E -P -X utf8 -W ignore tools/nb3_forecast_run.py --predict --threads 4
python -E -P -X utf8 -W ignore tools/nb3_forecast_nhits_bundle.py
python -E -P -X utf8 tools/make_nb3_forecast_nhits.py
python -E -P -X utf8 tools/nb3_forecast_nhits_pull.py
python -E -P -X utf8 -W ignore tools/nb6_forecast_run.py --threads 4
# 10. the scoring pass (once; about 1.5 h): every score and test of folds A and B, the injected-gap and BDG2 measures,
#     into results/nb5/test/; it refuses to run unless every input check passes
python -E -P -X utf8 tools/d60_scoring_pass.py --check
python -E -P -X utf8 tools/d60_scoring_pass.py --run
# 11. tables from the stored scores and predictions (minutes to about 40 min per fold): review tables, evidence tables,
#     robust Diebold-Mariano test at one hour and R by fill type, plausibility classes of the replaced readings
python -E -P -X utf8 -W ignore tools/d60_review.py
python -E -P -X utf8 tools/d75_review_evidence.py
python -E -P -X utf8 -W ignore tools/nb5_analysis.py --fold A --scoring-pass --dm-lag nw --parts tau,dm,versions --horizons h1 --dm-boot-check 0.02 --out results/nb5/test/robust_dm/A
python -E -P -X utf8 -W ignore tools/nb5_analysis.py --fold B --scoring-pass --dm-lag nw --parts tau,dm,versions --horizons h1 --dm-boot-check 0.02 --out results/nb5/test/robust_dm/B
python -E -P -X utf8 -W ignore tools/nb5_analysis.py --fold A --scoring-pass --ratio-groups fill-method-by-code --parts ratio --levels building --out results/nb5/test/R_by_code/A
python -E -P -X utf8 -W ignore tools/nb5_analysis.py --fold B --scoring-pass --ratio-groups fill-method-by-code --parts ratio --levels building --out results/nb5/test/R_by_code/B
python -E -P -X utf8 tools/d76_analyses.py
python -E -P -X utf8 tools/d77_plausibility.py
bash results/nb5/test/plausibility/run_classes.sh
python -E -P -X utf8 tools/d77_class_scores.py
bash results/nb5/test/plausibility_nw/run_classes_nw.sh
python -E -P -X utf8 tools/d79_robust_counts.py
# 12. figures and tables: the four NB7 commands above
```

The individual predictions are not stored here because of their size; the scores, tests and summaries computed from
them are, under `results/`. Deep-model results on a GPU may differ slightly from run to run.

## Licences

- **Code:** MIT (`LICENSE`), except **`src/cbdg2.py`, licensed under the GNU General Public License, version 3**
  (`LICENSES/GPL-3.0.txt`), because it re-implements the GPL-3 R package AnomalyDetection. One function of `src/deep.py`
  is adapted from neuralforecast (Apache-2.0, `LICENSES/Apache-2.0.txt`). Details: `THIRD_PARTY_NOTICES.md`.
- **Data and results** (`data/heew_r/`, `data/masks/`, `results/`): CC BY 4.0, derived from HEEW and BDG2 (both CC BY
  4.0). Attributions and the changes made: `DATA_LICENSE`.

## Citation

If you use this repository, please cite the article, the archived release and the original datasets
(`CITATION.cff`):

- Article: [authors], "Curated but unmarked: how the cleaning of a public building-energy dataset affects
  load-forecasting evaluation", [journal, volume, pages, year], doi:[paper DOI to be added].
- This release: [authors], Zenodo, doi:[Zenodo DOI to be added].
- HEEW: Dong H. et al., *Scientific Data* 12:1727 (2025), doi:10.1038/s41597-025-06010-8; data
  doi:10.6084/m9.figshare.28425647.v1.
- BDG2: Miller C. et al., *Scientific Data* 7:368 (2020), doi:10.1038/s41597-020-00712-x; data
  doi:10.5281/zenodo.3887306.
