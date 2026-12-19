# Third-party code and data used in this repository

Checked 2026-12-16 from the sources.

## Code adapted from or modelled on third-party code

| File | Third-party source | Licence | What we did | Obligation |
|---|---|---|---|---|
| `src/deep.py`, function `_create_windows_lowmem` | neuralforecast 3.0.2, `BaseModel._create_windows` (Nixtla; github.com/Nixtla/neuralforecast) | Apache License 2.0 (text: `LICENSES/Apache-2.0.txt`; "Copyright 2024 Nixtla") | Modified copy: same cut-offs, padding and window filter, but returns lazy windows instead of one tensor of every window (memory); the function's docstring states the change | Keep this notice and the licence text; mark the change (done in the docstring) |
| `src/cbdg2.py` (S-H-ESD part) | R package AnomalyDetection (Twitter; hrbrmstr fork 2.0.1, commit 27bd9d0): `ad_ts`, `detect_anoms`, `get_gran` | **GPL-3** (both repositories' DESCRIPTION files and GitHub licence records) | Python re-implementation written against the R source so that it reproduces the R package's output (period rule, ESD with median/MAD, ties) | **Distributed under GPL-3**: header in `src/cbdg2.py` and notice in `src/cbdg2.py.license`, licence text in `LICENSES/GPL-3.0.txt`; the rest of the code stays MIT |
| `src/cbdg2.py` (cleaning steps) | BDG2 notebooks `05_Anomaly-detection.ipynb` and `10_Cleaned-dataset.ipynb` (Zenodo v1.0, doi:10.5281/zenodo.3887306) | CC BY 4.0 (Zenodo record) | Re-implemented in Python (outliers to NaN, no fill) | Attribution: Miller et al. (2020), the Zenodo DOI |
| `src/tcca.py` | HEEW cleaning code (github.com/hanjiang98/HEEW-dataset, commit 3d8575f) | MIT, "Copyright (c) 2025 Hanjiang DONG" | Cell-by-cell re-implementation that reproduces the published files exactly and labels each cell | Keep the copyright and permission notice (below) |

The HEEW cleaning code itself is not redistributed: `tools/get_data.py` clones it for the reproduction check
(`src/audit/a05b_run_authors_code.py`).

### MIT licence of the HEEW code

    MIT License

    Copyright (c) 2025 Hanjiang DONG

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of
    the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
    WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
    COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Data

| Dataset | Version | Licence | Used as |
|---|---|---|---|
| HEEW (Dong et al., *Scientific Data* 12:1727, 2025, doi:10.1038/s41597-025-06010-8) | figshare doi:10.6084/m9.figshare.28425647.v1, file `HEEW-20250912.zip` (MD5 `b3ad8aa2ba8c40d74f001d483963cea9`) | CC BY 4.0 | input; derived files (HEEW-R, provenance masks, results) are released under CC BY 4.0 with attribution and a statement of changes (`DATA_LICENSE`) |
| BDG2 (Miller et al., *Scientific Data* 7:368, 2020) | Zenodo v1.0, doi:10.5281/zenodo.3887306, file `building-data-genome-project-2-v1.0.zip` (MD5 `44393dc4cf61e84dec105e955368c890`) | CC BY 4.0 (the Zenodo record; the GitHub copy states CC BY-SA and is not used) | input; derived results released under CC BY 4.0 with attribution |

Neither dataset's raw files are redistributed: `tools/get_data.py` downloads them and checks their hashes.
