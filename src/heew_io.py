"""HEEW file access: names, hierarchy, time grid and array loaders.

Arrays are (n_entities, 78888) float64 with NaN for an empty cell, rows in ENTITIES order
(Total, CN01-CN04, BN001-BN147), columns = hours 2014-01-01 00:00 ... 2022-12-31 23:00.
Values are parsed with pandas' default CSV reader, as the authors' code does. A cache of the parsed
arrays is kept in data/interim/ (git-ignored), keyed by the archive's SHA-256.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "raw" / "HEEW-20250912"
FOLDERS = {"raw": DATA / "raw data", "published": DATA / "cleaned data"}
INTERIM = REPO / "data" / "interim"
ARCHIVE_SHA256 = "6e206eec75566888b80e29cb254fd3214ac16b8675099c2f493a2dcab9032726"

BN = [f"BN{i:03d}" for i in range(1, 148)]
CN = [f"CN{i:02d}" for i in range(1, 5)]
ENTITIES = ["Total"] + CN + BN
IDX = {e: i for i, e in enumerate(ENTITIES)}
BN_ROWS = [IDX[b] for b in BN]
CN_MEMBERS = {
    "CN01": [f"BN{i:03d}" for i in range(1, 12)],
    "CN02": [f"BN{i:03d}" for i in range(12, 37)],
    "CN03": [f"BN{i:03d}" for i in range(37, 137)],
    "CN04": [f"BN{i:03d}" for i in range(137, 148)],
}
AGG_MEMBERS = {"Total": BN, **CN_MEMBERS}
VARS = {"E": "Electricity", "PV": "PV", "C": "Cooling", "H": "Heat", "TE": "Total Energy", "GHG": "Emission"}
METERED = ["E", "PV", "C", "H"]
UNITS = {"E": "kW", "PV": "kW", "C": "Ton", "H": "mmBTU", "TE": "mmBTU", "GHG": "t"}
WVARS = ["Temperature", "Dew Point", "Humidity", "Wind Speed", "Wind Gust", "Pressure", "Precip"]

GRID = pd.date_range("2014-01-01 00:00", "2022-12-31 23:00", freq="h")
NT = len(GRID)
YEAR = GRID.year.values
YEARS = list(range(2014, 2023))


def _read(path: Path, cols: list[str]) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(path)
    if len(df) != NT:
        raise ValueError(f"{path.name}: {len(df)} rows, expected {NT}")
    t = pd.to_datetime(dict(year=df.Year, month=df.Month, day=df.Day, hour=df.Hour))
    if not (t.values == GRID.values).all():
        raise ValueError(f"{path.name}: time index differs from the hourly grid")
    n_coerced = 0
    out = {}
    for c in cols:
        s = df[c]
        if s.dtype == object:                       # a non-numeric string somewhere
            num = pd.to_numeric(s, errors="coerce")
            n_coerced += int((num.isna() & s.notna()).sum())
            s = num
        out[c] = s.to_numpy(dtype=float)
    return pd.DataFrame(out), n_coerced


def load_energy(kind: str, refresh: bool = False) -> dict[str, np.ndarray]:
    """{'E','PV','C','H','TE','GHG'} -> (152, NT) arrays for kind 'raw' or 'published'."""
    cache = INTERIM / f"heew_{kind}_energy.npz"
    meta = INTERIM / f"heew_{kind}_energy.json"
    if cache.exists() and meta.exists() and not refresh:
        if json.loads(meta.read_text())["archive_sha256"] == ARCHIVE_SHA256:
            with np.load(cache) as z:
                return {k: z[k] for k in VARS}
    arrs = {k: np.empty((len(ENTITIES), NT)) for k in VARS}
    coerced = {}
    for i, e in enumerate(ENTITIES):
        df, n = _read(FOLDERS[kind] / f"{e}_energy.csv", list(VARS.values()))
        coerced[e] = n
        for k, c in VARS.items():
            arrs[k][i] = df[c].values
    INTERIM.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **arrs)
    meta.write_text(json.dumps(dict(archive_sha256=ARCHIVE_SHA256, non_numeric_cells=coerced), indent=1))
    return arrs


def load_weather(kind: str) -> pd.DataFrame:
    """Weather file as a frame indexed by GRID (numeric columns only)."""
    df, _ = _read(FOLDERS[kind] / "Total_weather.csv", WVARS)
    df.index = GRID
    return df


def runs_of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start indices and lengths of True-runs in a 1-D boolean array."""
    m = np.concatenate(([False], np.asarray(mask, bool), [False]))
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    return starts, np.flatnonzero(d == -1) - starts
