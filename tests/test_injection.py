"""Unit tests for the NB3 gap generator (src/injection.py) and cleaners (src/cleaners.py)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cleaners  # noqa: E402
import injection as inj  # noqa: E402

nan = np.nan


class GapModel(unittest.TestCase):
    def test_interior_runs_only_and_campus_episodes(self):
        x = np.ones((4, 40))
        x[0, :5] = nan                  # leading: not a gap
        x[0, 10:13] = nan               # interior gap of 3
        x[1, 20:22] = -0.01             # code: a gap of 2
        x[2, 35:] = nan                 # trailing: not a gap
        x[:, 30] = nan                  # campus-wide hour (all 4 missing)
        m = inj.gap_model(x)
        self.assertEqual(m["n_campus_episodes"], 1)
        self.assertEqual(m["sim_lengths"].tolist(), [1])
        self.assertEqual(sorted(m["building_lengths"].tolist()), [2, 3])     # the hour-30 runs touch the episode
        self.assertAlmostEqual(m["p_sim"], 1 / 3)


class Inject(unittest.TestCase):
    def model(self, p_sim=0.0):
        return dict(p_sim=p_sim, building_lengths=np.array([1, 2, 5]), sim_lengths=np.array([3]))

    def test_rate_eligibility_and_no_overlap(self):
        elig = np.zeros((5, 1000), bool)
        elig[:, 100:900] = True
        elig[2, 400:500] = False
        mask, ev = inj.inject(np.random.default_rng(100), elig, 0.08, self.model(0.2))
        self.assertTrue((mask <= elig).all())                                 # only eligible cells
        self.assertGreaterEqual(mask.sum(), round(0.08 * elig.sum()))
        self.assertLess(mask.sum(), round(0.08 * elig.sum()) + 5 * 3 + 1)    # overshoot at most one event
        self.assertEqual(sum(e["cells"] for e in ev), mask.sum())           # events never overlap
        self.assertTrue(any(e["kind"] == "simultaneous" for e in ev))

    def test_same_seed_same_mask(self):
        elig = np.ones((3, 500), bool)
        a, _ = inj.inject(np.random.default_rng(101), elig, 0.02, self.model(0.1))
        b, _ = inj.inject(np.random.default_rng(101), elig, 0.02, self.model(0.1))
        c, _ = inj.inject(np.random.default_rng(102), elig, 0.02, self.model(0.1))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_lengths_that_fit_nowhere_are_redrawn(self):
        elig = np.zeros((1, 100), bool)
        elig[0, 10:13] = True                                               # only 3 eligible hours in a row
        m = dict(p_sim=0.0, building_lengths=np.array([1, 50]), sim_lengths=np.array([]))
        mask, ev = inj.inject(np.random.default_rng(103), elig, 0.5, m)
        self.assertTrue(all(e["length"] == 1 for e in ev))


class Cleaners(unittest.TestCase):
    def test_seasonal_naive_takes_the_previous_week_first(self):
        x = np.arange(600.0)
        x[400] = nan
        x[50] = nan                                                          # no earlier week: next week
        y = cleaners.seasonal_naive(x)
        self.assertEqual(y[400], 400 - 168)
        self.assertEqual(y[50], 50 + 168)

    def test_seasonal_naive_equals_the_reference_loop(self):
        def loop(x, period):                       # the first implementation (D27), kept here as the reference
            x = np.atleast_2d(np.array(x, float)); n = x.shape[1]; src = x.copy(); out = x.copy(); todo = np.isnan(out)
            for direction in (-1, 1):
                k = 1
                while todo.any() and k * period < n:
                    sh = direction * k * period; cand = np.full_like(src, np.nan)
                    if sh < 0:
                        cand[:, -sh:] = src[:, :n + sh]
                    else:
                        cand[:, :n - sh] = src[:, sh:]
                    take = todo & ~np.isnan(cand); out[take] = cand[take]; todo &= ~take; k += 1
            return out
        rng = np.random.default_rng(5)
        for period, n in ((7, 100), (24, 24 * 9 + 5), (168, 168 * 6 + 1)):
            x = rng.random((6, n)); x[rng.random(x.shape) < 0.6] = np.nan
            x[0] = np.nan; x[1, :] = np.nan; x[1, -1] = 3.0
            np.testing.assert_array_equal(cleaners.seasonal_naive(x, period), loop(x, period))
            np.testing.assert_array_equal(cleaners.seasonal_naive(x[2], period), loop(x[2], period)[0])

    def test_c_lin_fills_short_gaps_only(self):
        x = np.arange(20.0)[None, :]
        x[0, 3:5] = nan
        x[0, 10:14] = nan
        y, ch = cleaners.run("C-lin", x, "E")
        self.assertEqual(y[0, 3:5].tolist(), [3.0, 4.0])
        self.assertTrue(np.isnan(y[0, 10:14]).all())
        self.assertFalse(ch.any())

    def test_c_heew_reports_replaced_values(self):
        x = np.tile(np.r_[np.full(23, 10.0), 100.0], 30)[None, :]           # 100 > 5 x Q75 = 50: replaced
        y, ch = cleaners.run("C-HEEW", x, "E")
        self.assertTrue(ch[0, 23] and not ch[0, 0])
        self.assertEqual(y[0, 23], 10.0)


if __name__ == "__main__":
    unittest.main()


class NestedAndTags(unittest.TestCase):
    """D29: nested masks, gaps, hard-case tags; C-HEEW -1 read as deleted."""

    def setUp(self):
        self.elig = np.ones((6, 2400), bool)
        self.elig[2, 1000:1500] = False
        self.model = dict(p_sim=0.2, sim_lengths=np.array([3, 5]), building_lengths=np.array([1, 2, 4, 30]))

    def test_masks_are_nested_and_reach_their_targets(self):
        masks, ev, info = inj.inject_nested(np.random.default_rng(100), self.elig, (0.08, 0.005, 0.02), self.model)
        a, b, c = masks[0.005], masks[0.02], masks[0.08]
        self.assertTrue((a <= b).all() and (b <= c).all() and (c <= self.elig).all())
        for r, m in masks.items():
            self.assertGreaterEqual(int(m.sum()), info["targets"][r])
            self.assertTrue(info["reached"][r])
        # the smaller mask is the shortest prefix of the event sequence that reaches its target
        k = max(e["order"] for e in ev if e["first_rate"] == 0.005)
        self.assertLess(ev[k - 1]["cum_cells"] if k else -1, info["targets"][0.005])
        self.assertEqual(ev[k]["cum_cells"], int(a.sum()))

    def test_single_rate_inject_equals_nested_prefix_seed(self):
        m1, _ = inj.inject(np.random.default_rng(104), self.elig, 0.02, self.model)
        m2, _, _ = inj.inject_nested(np.random.default_rng(104), self.elig, (0.02,), self.model)
        self.assertTrue(np.array_equal(m1, m2[0.02]))

    def test_gap_runs_merge_adjacent_events_per_column(self):
        m = np.zeros((2, 50), bool)
        m[0, 3:5] = m[0, 5:8] = True
        m[1, 10] = True
        g = inj.gap_runs(m)
        self.assertEqual(g.values.tolist(), [[0, 3, 5], [1, 10, 1]])
        self.assertEqual(inj.length_bin(np.array([1, 2, 3, 4, 24, 25])).tolist(), ["1", "2-3", "2-3", "4-24", "4-24", ">24"])

    def test_hard_case_tags(self):
        from heew_io import GRID, NT
        v = np.tile(np.r_[np.zeros(17), 5.0, np.zeros(6)], NT // 24)[None, :].astype(float)
        v[0, 41] = 5.0                                   # day 2: a tie at 17:00 and 41 % 24 = 17 -> same hour
        M = np.ones_like(v, bool)
        pk = inj.daily_peak(v, M)
        self.assertTrue(pk[0, 17] and pk[0, 41] and not pk[0, 16])
        hol, se = inj.holiday_hours(), inj.season_edge_hours()
        self.assertTrue(hol[0] and hol[23] and not hol[24])          # 2014-01-01 New Year's Day
        self.assertEqual(int(hol[:24 * 365].sum()) // 24, 10)        # 10 federal holidays in 2014
        march = int(np.flatnonzero(GRID.month == 3)[0])
        self.assertTrue(se[march] and not se[march - 1])
        g = inj.hard_case_tags(inj.gap_runs(np.r_[np.zeros(15, bool), np.ones(3, bool), np.zeros(NT - 18, bool)][None, :]),
                               pk, hol, se)
        self.assertEqual((bool(g.peak[0]), bool(g.holiday[0]), bool(g.season_edge[0]), g.length_bin[0]), (True, True, False, "2-3"))

    def test_c_heew_minus_one_is_deleted_not_filled(self):
        x = np.r_[np.full(48, np.nan), np.ones(200) * 3.0]
        y, changed = cleaners.run("C-HEEW", x[None, :], "E")
        self.assertTrue(np.isnan(y[0, :48]).all())                    # leading run: -1 in HEEW -> NaN here
        self.assertFalse(changed[0, :48].any())                       # those cells had no value


class TargetedHoliday(unittest.TestCase):
    """D33: targeted placement for the holiday tag."""

    def test_extra_gaps_cover_a_holiday_and_never_touch_injected_cells(self):
        n, nt = 8, 2000
        hours = np.zeros(nt, bool); hours[[100, 101, 900, 1500]] = True; hours[::97] = True   # room for 25 gaps
        mask = np.zeros((n, nt), bool); mask[0, 95:100] = True; mask[3, 890:905] = True
        el = np.ones((4, nt), bool); el[1, :] = False
        groups = [(np.arange(4), el), (np.arange(4, 8), np.ones((4, nt), bool))]
        model = dict(building_lengths=np.array([1, 3, 12]))
        extra, ev, info = inj.inject_targeted(np.random.default_rng(7), groups, mask, model, hours, 25)
        self.assertTrue(info["reached"]); self.assertEqual(len(ev), 25)
        self.assertFalse((extra & mask).any())
        g = inj.gap_runs(mask | extra)
        g_extra = inj.gap_runs(extra)
        self.assertEqual(len(g), len(inj.gap_runs(mask)) + len(g_extra))       # each extra event is its own gap
        self.assertEqual(len(g_extra), 25)
        ch = np.r_[0, np.cumsum(hours)]
        self.assertTrue(all(ch[s + L] - ch[s] > 0 for s, L in zip(g_extra.start, g_extra.length)))
        self.assertFalse(extra[1].any())                                         # row 1 is never eligible
        extra2, _, _ = inj.inject_targeted(np.random.default_rng(7), groups, mask, model, hours, 25)
        self.assertTrue(np.array_equal(extra, extra2))
        self.assertTrue(np.array_equal(inj.mask_from_gaps(g, mask.shape), mask | extra))

    def test_nothing_needed(self):
        mask = np.zeros((2, 50), bool)
        extra, ev, info = inj.inject_targeted(np.random.default_rng(1), [(np.arange(2), np.ones((2, 50), bool))],
                                              mask, dict(building_lengths=np.array([2])), np.ones(50, bool), 0)
        self.assertFalse(extra.any()); self.assertEqual(ev, []); self.assertTrue(info["reached"])
        self.assertEqual(inj.HOLIDAY_GAPS_PER_SEED, 40)


class HeewFillMethod(unittest.TestCase):
    """D36, setting 14: C-HEEW fill-method groups."""

    def test_groups_from_labels_and_minus_one(self):
        lab = np.array([0, 1, 2, 3, 4, 5, 5, 6, 8])
        minus1 = np.array([False, False, False, False, False, False, True, True, True])
        got = cleaners.heew_fill_method(lab, minus1).tolist()
        self.assertEqual(got, ["kept", "interp_1h", "interp_24_168_720", "interp_24_168_720", "interp_24_168_720",
                               "random_draw", "deleted_minus1", "deleted_minus1", "deleted_minus1"])

    def test_run_c_heew_matches_run(self):
        x = np.tile(np.r_[np.full(23, 10.0), 100.0], 60)[None, :]
        x[0, 50] = nan; x[0, 300:303] = nan
        y, ch, lab, m1 = cleaners.run_c_heew(x)
        y2, ch2 = cleaners.run("C-HEEW", x, "E")
        np.testing.assert_array_equal(y, y2); np.testing.assert_array_equal(ch, ch2)
        self.assertEqual(lab[0, 50], 1)                 # single empty hour: the +-1 h pair
        self.assertEqual(lab[0, 301], 2)                # inside a 3-h gap the +-1 h pair is missing: +-24 h
        self.assertFalse(m1.any())

