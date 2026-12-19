"""NB3 injection (guide §11): gap model from HEEW's raw gaps, source stretches, seeded gap injection, hard-case tags.

Definitions (D27, accepted with D29):
- Building gap: a run of raw-missing cells (empty or <= -0.01; R1) strictly between the building's first and last
  valid raw reading of that variable (interior runs; leading runs are "not installed", trailing runs are not bounded
  by readings).
- Campus-wide episode of variable k: a run of hours where >= 50 % of the active buildings (between their first and
  last valid raw reading of k) are raw-missing in k: the G rule of D15 applied to k (for Electricity it is G).
- p_sim (event share): campus-wide episodes / (campus-wide episodes + building gaps that touch no campus-wide hour).
- Target groups: the four communities CN01-CN04 (disjoint; their union is the region). Source stretches of a group:
  maximal runs of hours with Magg = 1 for that community (every non-EX member M = 1 or not installed; not G, B, C).
  Eligible cells: members with M = 1 at those hours.
- Injection at rate r: events are drawn until the injected cells reach r x the eligible cells of the group.
  With probability p_sim an event is simultaneous: length from the campus-wide episode lengths, every eligible member
  of the group over those hours. Otherwise one member, length from the building gap lengths, placed uniformly among
  the positions where that member is eligible for the whole length. Events never overlap; a length that fits nowhere
  is redrawn (the redraws are counted, so the truncation of long gaps is visible).
- Nested masks (D29a): one event sequence per (seed, variable, community) is drawn up to the largest rate; the mask at
  a smaller rate is the shortest prefix of that sequence whose injected cells reach the smaller rate's target.
- Years (D29b): development seeds inject in 2014-2017 only (the caller restricts the eligible cells).
- Gap (D29c): one contiguous injected run in one building column (a simultaneous event gives one gap per member column
  it covers; adjacent events in a column form one gap). Tags, not exclusive: peak (the gap covers the building's
  highest M = 1 hour of a calendar day it touches), holiday (an hour on a US federal holiday, pandas
  USFederalHolidayCalendar; guide §8 fallback), season_edge (an hour in March, April, October or November).
- Targeted placement for the holiday tag (D33): only for the (variable, rate) pairs whose holiday gaps, pooled over
  the development seeds, are fewer than 200. For such a pair and seed, extra building gaps are added to a copy of the
  main mask until the seed has HOLIDAY_GAPS_PER_SEED holiday gaps: community drawn in proportion to its eligible
  cells, member uniform, length from the building gap lengths, start uniform among the positions where the member is
  eligible for the whole length, the gap covers at least one holiday hour, and it neither overlaps nor touches an
  injected cell (so each extra event is one gap). Used only for the holiday tag's fill error and gap count; the main
  masks and every other result are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from heew_io import GRID, runs_of
from provenance import active_span, campus_gap_flags, valid_raw

GROUPS = ("CN01", "CN02", "CN03", "CN04")
RATES = (0.005, 0.02, 0.08)
DEV_SEEDS = (100, 101, 102, 103, 104)
TEST_SEEDS = tuple(range(10))          # run once, after the design is frozen (D08); never here
DEV_YEARS = (2014, 2017)               # D29b: development seeds inject only here
TEST_YEARS = (2014, 2022)              # D29b: test seeds (not run yet)
SEASON_EDGE_MONTHS = (3, 4, 10, 11)    # D29c
LENGTH_BINS = ("1", "2-3", "4-24", ">24")
HOLIDAY_GAPS_POOLED_MIN = 200          # D33: pooled over the development seeds, per variable x rate
HOLIDAY_GAPS_PER_SEED = -(-HOLIDAY_GAPS_POOLED_MIN // len(DEV_SEEDS))   # 40: target per seed when placement is targeted


def raw_missing(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, float)
    with np.errstate(invalid="ignore"):
        return np.isnan(raw) | (raw <= -0.01)


def campus_episodes(raw_b: np.ndarray) -> np.ndarray:
    """Hours of campus-wide gaps of one variable (G rule of D15 on that variable's raw data). (NT,) bool."""
    return campus_gap_flags(raw_b).G.values


def building_gaps(raw_b: np.ndarray, campus: np.ndarray) -> pd.DataFrame:
    """Interior raw-missing runs per building: row, start, length, touches_campus (overlaps a campus-wide hour)."""
    miss = raw_missing(raw_b)
    act = active_span(raw_b)
    rows = []
    for i in range(raw_b.shape[0]):
        st, ln = runs_of(miss[i] & act[i])
        for s, L in zip(st, ln):
            rows.append((i, int(s), int(L), bool(campus[s:s + L].any())))
    return pd.DataFrame(rows, columns=["row", "start", "length", "touches_campus"])


def gap_model(raw_b: np.ndarray) -> dict:
    """Empirical gap model of one variable (D27)."""
    campus = campus_episodes(raw_b)
    gaps = building_gaps(raw_b, campus)
    st, ln = runs_of(campus)
    solo = gaps[~gaps.touches_campus]
    n_sim, n_solo = len(ln), len(solo)
    return dict(building_lengths=solo.length.to_numpy(), sim_lengths=ln.astype(int),
                sim_starts=st.astype(int), p_sim=n_sim / (n_sim + n_solo) if n_sim + n_solo else 0.0,
                n_building_gaps=int(len(gaps)), n_building_gaps_solo=int(n_solo), n_campus_episodes=int(n_sim),
                cells_building_gaps=int(gaps.length.sum()), cells_solo=int(solo.length.sum()),
                cells_campus_hours=int(campus.sum()), gaps=gaps)


def eligible_cells(M: np.ndarray, magg_row: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(len(rows), NT) bool: members with M = 1 at the group's Magg hours."""
    return M[rows] & np.asarray(magg_row, bool)[None, :]


def stretches(magg_row: np.ndarray) -> pd.DataFrame:
    st, ln = runs_of(magg_row)
    return pd.DataFrame(dict(start=st, length=ln, start_time=GRID[st].strftime("%Y-%m-%d %H:00")))


def _place(rng: np.random.Generator, free: np.ndarray, L: int) -> int | None:
    """Uniform start s with free[s:s+L] all True, or None."""
    st, ln = runs_of(free)
    ok = ln >= L
    if not ok.any():
        return None
    w = (ln[ok] - L + 1).astype(float)
    j = rng.choice(np.flatnonzero(ok), p=w / w.sum())
    return int(st[j] + rng.integers(0, ln[j] - L + 1))


def inject_nested(rng: np.random.Generator, elig: np.ndarray, rates, model: dict, max_redraw: int = 1000
                  ) -> tuple[dict, list[dict], dict]:
    """Inject gaps into one group with nested masks (D29a). elig: (n_members, NT) bool.

    Returns ({rate: mask}, events, info). Each event carries its order, kind, member (-1 = simultaneous), start,
    length, cells and cum_cells; info has the targets, the redraws and whether each target was reached."""
    rates = sorted(rates)
    n_mem, nt = elig.shape
    total = int(elig.sum())
    targets = {r: int(round(r * total)) for r in rates}
    mask = np.zeros_like(elig)
    masks, events = {}, []
    group_hours = elig.any(0)
    redraws = 0
    done = 0
    pending = list(rates)
    while pending and done >= targets[pending[0]]:          # a target of 0 cells: empty mask
        masks[pending.pop(0)] = mask.copy()
    has_sim, has_bld = len(model["sim_lengths"]) > 0, len(model["building_lengths"]) > 0
    while pending and (has_sim or has_bld):
        if redraws > max_redraw * 10:
            break
        if has_sim and (not has_bld or rng.random() < model["p_sim"]):
            L = int(rng.choice(model["sim_lengths"]))
            free = group_hours & ~mask.any(0)
            s = _place(rng, free, L)
            if s is None:
                redraws += 1
                continue
            hit = elig[:, s:s + L] & ~mask[:, s:s + L]
            mask[:, s:s + L] |= hit
            c = int(hit.sum())
            ev = dict(kind="simultaneous", member=-1, start=s, length=L, cells=c)
        else:
            L = int(rng.choice(model["building_lengths"]))
            i = int(rng.integers(0, n_mem))
            s = _place(rng, elig[i] & ~mask[i], L)
            if s is None:
                redraws += 1
                continue
            mask[i, s:s + L] = True
            c = L
            ev = dict(kind="building", member=i, start=s, length=L, cells=c)
        done += c
        ev.update(order=len(events), cum_cells=done, redraws_so_far=redraws)
        events.append(ev)
        while pending and done >= targets[pending[0]]:
            masks[pending.pop(0)] = mask.copy()
    reached = {r: r in masks for r in rates}
    for r in pending:                                        # not reached (redraw limit): keep what was drawn
        masks[r] = mask.copy()
    sizes = {r: int(masks[r].sum()) for r in rates}
    for e in events:
        e["redraws_total"] = redraws
        e["first_rate"] = _first_rate(e, sizes, rates)
    return masks, events, dict(targets=targets, eligible=total, redraws=redraws, reached=reached)


def _first_rate(e: dict, sizes: dict, rates) -> float:
    """Smallest rate whose mask contains this event (its order is within that rate's prefix). sizes: cells per mask."""
    for r in rates:
        if e["cum_cells"] <= sizes[r]:
            return r
    return rates[-1]


def inject(rng: np.random.Generator, elig: np.ndarray, rate: float, model: dict, max_redraw: int = 1000
           ) -> tuple[np.ndarray, list[dict]]:
    """Inject gaps into one group at one rate. elig: (n_members, NT) bool. Returns (mask, events)."""
    masks, events, _ = inject_nested(rng, elig, (rate,), model, max_redraw)
    return masks[rate], events


def inject_targeted(rng: np.random.Generator, groups: list, mask: np.ndarray, model: dict, hours: np.ndarray,
                    n_gaps: int, max_redraw: int = 1000) -> tuple[np.ndarray, list[dict], dict]:
    """Targeted placement of n_gaps extra building gaps that each cover at least one hour of `hours` (D33).

    groups: list of (rows, elig) with rows indexing the full matrix and elig (len(rows), NT) bool; mask: (n, NT) bool,
    the injected cells already in place (left unchanged). Returns (extra mask, events, info)."""
    extra = np.zeros_like(mask)
    w = np.array([el.sum() for _, el in groups], float)
    hours = np.asarray(hours, bool)
    ch = np.r_[0, np.cumsum(hours)]
    lengths = np.asarray(model["building_lengths"])
    events, redraws = [], 0
    if n_gaps <= 0 or w.sum() == 0 or len(lengths) == 0:
        return extra, events, dict(n_gaps=max(n_gaps, 0), placed=0, redraws=0, reached=n_gaps <= 0)
    while len(events) < n_gaps and redraws <= max_redraw * 10:
        gi = int(rng.choice(len(groups), p=w / w.sum()))
        rows, el = groups[gi]
        i = int(rng.integers(0, len(rows)))
        L = int(rng.choice(lengths))
        row = int(rows[i])
        taken = mask[row] | extra[row]
        near = taken.copy()
        near[1:] |= taken[:-1]
        near[:-1] |= taken[1:]
        free = el[i] & ~near
        nt = len(free)
        if L > nt:
            redraws += 1
            continue
        cf = np.r_[0, np.cumsum(free)]
        s = np.arange(nt - L + 1)
        cand = np.flatnonzero((cf[s + L] - cf[s] == L) & (ch[s + L] - ch[s] > 0))
        if not len(cand):
            redraws += 1
            continue
        s0 = int(rng.choice(cand))
        extra[row, s0:s0 + L] = True
        events.append(dict(order=len(events), kind="building", group=gi, member=i, row=row, start=s0, length=L,
                           cells=L, redraws_so_far=redraws))
    return extra, events, dict(n_gaps=n_gaps, placed=len(events), redraws=redraws, reached=len(events) >= n_gaps)


def mask_from_gaps(gaps: pd.DataFrame, shape: tuple) -> np.ndarray:
    """Inverse of gap_runs: (n, NT) bool with the cells of every gap (row, start, length)."""
    m = np.zeros(shape, bool)
    for row, s, L in gaps[["row", "start", "length"]].itertuples(index=False):
        m[row, s:s + L] = True
    return m


def gap_runs(mask: np.ndarray) -> pd.DataFrame:
    """Gaps (D29c): contiguous injected runs per row of mask. Columns: row, start, length."""
    rows = []
    for i in np.flatnonzero(mask.any(1)):
        st, ln = runs_of(mask[i])
        rows += [(int(i), int(s), int(L)) for s, L in zip(st, ln)]
    return pd.DataFrame(rows, columns=["row", "start", "length"])


def length_bin(L) -> np.ndarray:
    L = np.asarray(L)
    return np.select([L == 1, L <= 3, L <= 24], LENGTH_BINS[:3], LENGTH_BINS[3])


def daily_peak(values: np.ndarray, M: np.ndarray) -> np.ndarray:
    """(n, NT) bool: the M = 1 hours holding the building's highest value of their calendar day (ties: all)."""
    n, nt = values.shape
    assert nt % 24 == 0 and GRID[0].hour == 0               # whole days (Arizona time, no DST)
    v = np.where(M, values, -np.inf).reshape(n, nt // 24, 24)
    mx = v.max(2, keepdims=True)
    return (M.reshape(n, nt // 24, 24) & (v == mx) & np.isfinite(mx)).reshape(n, nt)


def holiday_hours() -> np.ndarray:
    """(NT,) bool: hours on a US federal holiday (pandas USFederalHolidayCalendar; guide §8 fallback, D29c)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    days = USFederalHolidayCalendar().holidays(GRID[0].normalize(), GRID[-1].normalize())
    return np.asarray(GRID.normalize().isin(days))


def season_edge_hours() -> np.ndarray:
    return np.asarray(GRID.month.isin(SEASON_EDGE_MONTHS))


def hard_case_tags(gaps: pd.DataFrame, peak: np.ndarray, holiday: np.ndarray, season_edge: np.ndarray
                   ) -> pd.DataFrame:
    """Add the D29c tags to gap_runs output. peak: (n, NT) from daily_peak; holiday, season_edge: (NT,)."""
    g = gaps.copy()
    cp = np.concatenate([np.zeros((peak.shape[0], 1), int), np.cumsum(peak, 1)], 1)
    ch = np.r_[0, np.cumsum(holiday)]
    cs = np.r_[0, np.cumsum(season_edge)]
    r, s, e = g.row.to_numpy(), g.start.to_numpy(), (g.start + g.length).to_numpy()
    g["peak"] = (cp[r, e] - cp[r, s]) > 0
    g["holiday"] = (ch[e] - ch[s]) > 0
    g["season_edge"] = (cs[e] - cs[s]) > 0
    g["length_bin"] = length_bin(g.length.to_numpy())
    return g
