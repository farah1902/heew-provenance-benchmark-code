"""BDG2 loading for NB6 (D62; docs/transfer_protocol.md): Zenodo v1.0 only (D12).

The qualifying meters of the selected sites, BDG2's time grid, the truth mask M and the calendar tags. The rules are
those of `tools/nb6_site_selection.py` (qualifying meter) and of the frozen HEEW code (valid raw reading, Z rule, US
federal holidays, season-edge months); only the time grid differs (protocol rows 3, 4, 12, 21).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from provenance import valid_raw, zero_run_flags

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "bdg2" / "v1.0" / "buds-lab-building-data-genome-project-2-3d0cbaf" / "data"
SITES = ("Bull", "Eagle", "Fox", "Hog", "Moose")          # D62, accepted 2026-12-13
TYPES = ("electricity", "chilledwater")
HEEW_VAR = {"electricity": "E", "chilledwater": "C"}      # the HEEW gap model and configuration of each type
COV = 0.90                                                # qualifying meter: valid share of the hours of each year
NT_B = 17544
SEASON_EDGE_MONTHS = (3, 4, 10, 11)                       # = injection.SEASON_EDGE_MONTHS (D29c)


def load_raw(meter: str, cleaned: bool = False) -> pd.DataFrame:
    sub = ("cleaned", f"{meter}_cleaned.csv") if cleaned else ("raw", f"{meter}.csv")
    r = pd.read_csv(DATA / "meters" / sub[0] / sub[1], index_col=0, parse_dates=True)
    assert len(r) == NT_B and r.index[0] == pd.Timestamp("2016-01-01 00:00") and r.index.is_monotonic_increasing
    return r


def qualifying(r: pd.DataFrame) -> pd.Series:
    """The D62 rule (as tools/nb6_site_selection.py): valid (present, >= 0) in >= 90 % of the hours of 2016 and of 2017,
    and a positive reading in each year."""
    y = r.index.year
    ok = r.notna() & (r >= 0)
    return ((ok[y == 2016].mean() >= COV) & (ok[y == 2017].mean() >= COV)
            & (r[y == 2016] > 0).any() & (r[y == 2017] > 0).any())


def selected(meter: str, sites=SITES) -> dict:
    """Qualifying meters of the selected sites, ordered by site (SITES order), then as in the release file.
    Returns grid, names, site (per row), rows per site, raw (n, NT_B) float."""
    r = load_raw(meter)
    q = qualifying(r)
    site = r.columns.str.split("_").str[0]
    names, rows, start = [], {}, 0
    for s in sites:
        cols = [c for c, ss, ok in zip(r.columns, site, q.values) if ss == s and ok]
        names += cols
        rows[s] = np.arange(start, start + len(cols))
        start += len(cols)
    raw = r[names].to_numpy(float).T
    return dict(grid=r.index, names=names, site=np.repeat(list(sites), [len(rows[s]) for s in sites]), rows=rows,
                raw=raw)


def truth_mask(raw: np.ndarray, meter: str) -> np.ndarray:
    """M (protocol row 4): valid raw reading, minus electricity zero runs >= 24 h inside the span of positive readings."""
    M = valid_raw(raw)
    if meter == "electricity":
        Z, _ = zero_run_flags(np.where(M, raw, np.nan))
        M &= ~Z
    return M


def holiday_hours(grid: pd.DatetimeIndex) -> np.ndarray:
    """(NT,) bool: hours on a US federal holiday; the calendar of injection.holiday_hours, on BDG2's grid."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    days = USFederalHolidayCalendar().holidays(grid[0].normalize(), grid[-1].normalize())
    return np.asarray(grid.normalize().isin(days))


def season_edge_hours(grid: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(grid.month.isin(SEASON_EDGE_MONTHS))


def t_ns(grid: pd.DatetimeIndex) -> np.ndarray:
    return grid.values.astype("datetime64[ns]").astype(np.int64)
