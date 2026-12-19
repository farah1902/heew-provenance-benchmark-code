"""Shared paths, names and helpers for the HEEW audit.

Nothing in this package writes to the original data folders. All outputs go to
results/audit/cache (regenerable numeric cache, git-ignored), results/audit/out
(per-section markdown + json) and results/audit/*.csv.

Ported from the P0 audit folder on 2026-12-04; only paths changed (docs/decisions.md D10).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]              # repository root
ROOT = REPO / "data" / "raw"                            # archive + extracted folder (tools/get_data.py)
DATA = ROOT / "HEEW-20250912"
SETS = {"cleaned": DATA / "cleaned data", "raw": DATA / "raw data"}
GH = REPO / "data" / "external" / "HEEW-dataset-github"
PAPER = REPO / "data" / "external" / "s41597-025-06010-8.pdf"
AUDIT = REPO / "results" / "audit"                      # outputs
SRC = Path(__file__).resolve().parent                   # the audit scripts
CACHE = AUDIT / "cache"
OUT = AUDIT / "out"
FIG = AUDIT / "figures"
for _d in (CACHE, OUT, FIG):
    _d.mkdir(parents=True, exist_ok=True)

# ---- file names ---------------------------------------------------------
BN = [f"BN{i:03d}" for i in range(1, 148)]
CN = [f"CN{i:02d}" for i in range(1, 5)]
ENTITIES = ["Total"] + CN + BN                      # 152 energy entities, fixed order
ENERGY_FILES = [f"{e}_energy.csv" for e in ENTITIES]
WEATHER_FILE = "Total_weather.csv"
IDX = {e: i for i, e in enumerate(ENTITIES)}        # entity -> row in cached arrays

# paper's claimed hierarchy (claim 4)
CN_MEMBERS = {
    "CN01": [f"BN{i:03d}" for i in range(1, 12)],
    "CN02": [f"BN{i:03d}" for i in range(12, 37)],
    "CN03": [f"BN{i:03d}" for i in range(37, 137)],
    "CN04": [f"BN{i:03d}" for i in range(137, 148)],
}
BN2CN = {b: c for c, bs in CN_MEMBERS.items() for b in bs}

# energy variables: key -> header string in the files
EVARS = {
    "E": "Electricity",
    "PV": "PV",
    "C": "Cooling",
    "H": "Heat",
    "TE": "Total Energy",
    "GHG": "Emission",
}
LOADS = ["E", "C", "H"]            # metered loads
METERED = ["E", "PV", "C", "H"]    # metered columns (TE, GHG are derived)
WVARS = ["Temperature", "Dew Point", "Humidity", "Wind Speed", "Wind Gust", "Pressure", "Precip"]
TIME_COLS = ["Year", "Month", "Day", "Hour"]

# canonical hourly grid claimed by the paper (claim 2)
GRID = pd.date_range("2014-01-01 00:00", "2022-12-31 23:00", freq="h")
NT = len(GRID)                      # 78,888
YEAR = GRID.year.values
MONTH = GRID.month.values
HOUR = GRID.hour.values
YEARS = list(range(2014, 2023))


def load(kind: str, var: str, mmap: bool = True) -> np.ndarray:
    """(152, 78888) float64 array of one energy variable; NaN = empty cell."""
    return np.load(CACHE / f"{kind}_{var}.npy", mmap_mode="r" if mmap else None)


def load_weather(kind: str) -> pd.DataFrame:
    return pd.read_pickle(CACHE / f"{kind}_weather.pkl")


def ts(i: int) -> str:
    return GRID[i].strftime("%Y-%m-%d %H:00")


# ---- results store ------------------------------------------------------
def save_json(name: str, obj) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        raise TypeError(type(o))
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8")


def load_json(name: str):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


class MD:
    """Tiny markdown accumulator for one report section."""

    def __init__(self, name: str):
        self.name = name
        self.parts: list[str] = []

    def h(self, level: int, text: str):
        self.parts.append("#" * level + " " + text + "\n")

    def p(self, text: str):
        self.parts.append(text.rstrip() + "\n")

    def table(self, df: pd.DataFrame, index: bool = False, floatfmt: str | None = None):
        d = df.copy()
        if index:
            d = d.reset_index()
        cols = [str(c) for c in d.columns]
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        plain = [("year" in c.lower()) or c.lower() in ("month", "hour", "rank", "lag_hours", "t4", "n_rows") or
                 c.lower().startswith("peak_hour") for c in cols]
        for row in d.itertuples(index=False):
            cells = []
            for v, pl in zip(row, plain):
                if pl and isinstance(v, (int, float, np.integer, np.floating)) and not (isinstance(v, float) and np.isnan(v))                         and float(v).is_integer():
                    cells.append(str(int(v)))
                else:
                    cells.append(fmt(v, floatfmt))
            lines.append("| " + " | ".join(cells) + " |")
        self.parts.append("\n".join(lines) + "\n")

    def save(self):
        (OUT / f"{self.name}.md").write_text("\n".join(self.parts), encoding="utf-8")


def fmt(v, floatfmt: str | None = None) -> str:
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "NaN"
        if floatfmt:
            return format(v, floatfmt)
        a = abs(v)
        if a == 0:
            return "0"
        if a >= 1e6 or a < 1e-3:
            return f"{v:.4g}"
        if a >= 100:
            return f"{v:,.1f}"
        return f"{v:.4g}"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def runs_of(mask: np.ndarray):
    """Start indices and lengths of True-runs in a 1-D boolean array."""
    m = np.concatenate(([False], mask.astype(bool), [False]))
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return starts, ends - starts


def equal_runs(x: np.ndarray, valid: np.ndarray):
    """Runs of identical consecutive values among positions where valid is True
    (a run is broken by an invalid position). Returns (starts, lengths, values)."""
    n = len(x)
    same = np.zeros(n, dtype=bool)
    same[1:] = (x[1:] == x[:-1]) & valid[1:] & valid[:-1]
    # a run = maximal stretch where same[k] True for k in (s, e]; run start = s
    st, ln = runs_of(same)
    starts = st - 1
    lengths = ln + 1
    return starts, lengths, x[starts] if len(starts) else np.array([])
