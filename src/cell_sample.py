"""D69 (2026-12-15, the author; compute-driven, no score seen): the fixed 10 % cell sample of the test folds.

For each (fold, variable, level), once: per series of the fold's universe (results/nb4_forecast/universe_series.csv.gz,
every version) and per test year, round(0.10 x hours of the year) hours drawn without replacement from the whole
test-year grid (the sample does not look at any evaluation set). One NumPy generator, default_rng(38), drawn in this
fixed order: folds A, B; variables E, C, H, PV; levels building, aggregate; series sorted by name; years ascending.
The SAME sample is used by every model, version, swap arm, seed and cleaner.

Used by (D69): the D61 measures outside the injected cells (R's comparison cells, the cleaners' changed cells, ref vs
V2) and the decomposition's E_all and E_meas (tools/nb5_analysis.py); the D61 Cooling files and the swapped-input
predictions written after D69 predict only the cells they are scored on (tools/nb3_forecast_run.py,
tools/nb4_version_effect.py). The main NB4 test-fold scores stay on all cells.

Files: results/nb5/sample/sample_<fold>_<variable>_<level>.npz (names, packed bits, shape) and sample_manifest.json
(content hash per file: SHA-256 of the names and the packed bits). load() checks the hash.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heew_io import YEAR

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / "results" / "nb5" / "sample"
SEED, SHARE = 38, 0.10
FOLD_YEARS = {"A": (2018, 2019), "B": (2020, 2021, 2022), "dev": (2017,)}
ORDER_FOLDS, ORDER_VARS, ORDER_LEVELS = ("A", "B"), ("E", "C", "H", "PV"), ("building", "aggregate")


def fold_hours(fold: str) -> np.ndarray:
    """bool (NT,): the fold's test-year hours (the columns of a fold prediction, in time order)."""
    return np.isin(YEAR, FOLD_YEARS[fold])


def universe_names(fold: str, k: str, level: str) -> list[str]:
    U = pd.read_csv(REPO / "results" / "nb4_forecast" / "universe_series.csv.gz", dtype={"fold": str})
    return sorted(str(s) for s in U[(U.fold == fold) & (U.variable == k) & (U.level == level)].series.unique())


def draw(folds=ORDER_FOLDS, seed: int = SEED, share: float = SHARE) -> dict:
    """{(fold, k, level): (names, S bool (n, fold hours))}, drawn in the fixed order (module docstring)."""
    rng = np.random.default_rng(seed)
    out = {}
    for fold in folds:
        yh = YEAR[fold_hours(fold)]
        cols_y = [np.flatnonzero(yh == y) for y in FOLD_YEARS[fold]]
        for k in ORDER_VARS:
            for level in ORDER_LEVELS:
                names = universe_names(fold, k, level)
                S = np.zeros((len(names), len(yh)), bool)
                for i in range(len(names)):
                    for cols in cols_y:
                        m = int(np.floor(share * len(cols) + 0.5))
                        S[i, rng.choice(cols, size=m, replace=False)] = True
                out[(fold, k, level)] = (names, S)
    return out


def content_hash(names, S) -> str:
    h = hashlib.sha256(json.dumps(list(names)).encode())
    h.update(f"{S.shape}".encode())
    h.update(np.packbits(S, axis=None).tobytes())
    return h.hexdigest()


def save(samples: dict, d: Path = DIR) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    man = dict(decision="D69", seed=SEED, share=SHARE, order="folds A, B; variables E, C, H, PV; levels building, "
               "aggregate; series sorted; years ascending; one default_rng(38)", files={})
    for (fold, k, level), (names, S) in samples.items():
        fn = f"sample_{fold}_{k}_{level}.npz"
        np.savez_compressed(d / fn, names=np.array(names), bits=np.packbits(S, axis=None), shape=np.array(S.shape))
        man["files"][fn] = dict(fold=fold, variable=k, level=level, series=len(names), hours=int(S.shape[1]),
                                cells=int(S.sum()), share=float(S.mean()) if S.size else 0.0,
                                sha256=content_hash(names, S))
    (d / "sample_manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    return man


_CACHE: dict = {}


def load(fold: str, k: str, level: str, d: Path = DIR) -> tuple[list[str], np.ndarray]:
    key = (str(d), fold, k, level)
    if key not in _CACHE:
        fn = f"sample_{fold}_{k}_{level}.npz"
        man = json.loads((d / "sample_manifest.json").read_text(encoding="utf-8"))
        z = np.load(d / fn)
        shape = tuple(int(x) for x in z["shape"])
        S = np.unpackbits(z["bits"], count=int(np.prod(shape))).astype(bool).reshape(shape)
        names = [str(x) for x in z["names"]]
        assert content_hash(names, S) == man["files"][fn]["sha256"], f"{fn}: content differs from the manifest"
        _CACHE[key] = (names, S)
    return _CACHE[key]


def rows_for(fold: str, k: str, level: str, names, d: Path = DIR) -> np.ndarray:
    """(len(names), fold hours) bool: the sample rows of the given series, in the given order (False for a name that
    is not in the fold's universe)."""
    un, S = load(fold, k, level, d)
    pos = {n: i for i, n in enumerate(un)}
    out = np.zeros((len(names), S.shape[1]), bool)
    for j, n in enumerate(names):
        if n in pos:
            out[j] = S[pos[n]]
    return out
