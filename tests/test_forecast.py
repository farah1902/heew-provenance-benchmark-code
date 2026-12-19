"""Unit tests for src/forecast.py (NB4 features, samples, scales, MASE; D38 proposed)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forecast as fc  # noqa: E402
from heew_io import GRID, NT, WVARS  # noqa: E402

nan = np.nan


class Samples(unittest.TestCase):
    def test_h1_issue_is_previous_hour(self):
        period = np.zeros(NT, bool); period[100:110] = True
        tau, lead = fc.samples(period, "h1")
        np.testing.assert_array_equal(tau + lead, np.arange(100, 110))
        self.assertTrue((lead == 1).all())

    def test_day_ahead_issued_at_23_for_next_day(self):
        period = np.asarray(GRID.year == 2017)
        tau, lead = fc.samples(period, "da")
        t = tau + lead
        self.assertTrue((np.asarray(GRID.hour)[tau] == 23).all())
        self.assertEqual(len(t), period.sum())                      # every 2017 hour exactly once
        self.assertEqual(len(np.unique(t)), len(t))
        np.testing.assert_array_equal(np.asarray(GRID.hour)[t], lead - 1)   # lead 1 = 00:00 ... lead 24 = 23:00
        self.assertTrue(((GRID[t].normalize() - GRID[tau].normalize()).days == 1).all())


class Design(unittest.TestCase):
    def setUp(self):
        self.y = np.arange(NT, dtype=float)[None, :].repeat(2, 0)
        self.y[1] *= 2
        self.w = np.zeros((NT, len(WVARS)))
        self.cal = fc.calendar(np.zeros(NT, bool))

    def test_no_value_after_issue_hour(self):
        """Every y-based feature uses hours <= tau (the arange series makes the hour visible in the value)."""
        period = np.asarray(GRID.year == 2017)
        tau, lead = fc.samples(period, "da")
        X, t = fc.design(self.y, np.array([0]), tau, lead, self.w, self.cal, "da")
        names = fc.feature_names("da")
        ycols = [i for i, n in enumerate(names) if n.startswith(("y_", "mean"))]
        self.assertTrue((X[:, ycols] <= tau[:, None] + 1e-3).all())
        self.assertTrue(np.allclose(X[:, names.index("y_tau_m0")], tau))
        self.assertTrue(np.allclose(X[:, names.index("y_t_m24")], t - 24))
        self.assertTrue(np.allclose(X[:, names.index("mean24_tau")], tau - 11.5))
        np.testing.assert_array_equal(X[:, names.index("lead")], lead)
        np.testing.assert_array_equal(X[:, names.index("hour")], np.asarray(GRID.hour)[t])

    def test_h1_lags_and_series_code(self):
        period = np.zeros(NT, bool); period[1000:1003] = True
        tau, lead = fc.samples(period, "h1")
        X, t = fc.design(self.y, np.array([0, 1]), tau, lead, self.w, self.cal, "h1", series_codes=np.array([7, 9]))
        names = fc.feature_names("h1")
        self.assertEqual(X.shape, (6, len(names)))
        np.testing.assert_array_equal(X[:, names.index("y_tau_m0")], [999, 1000, 1001, 1998, 2000, 2002])
        np.testing.assert_array_equal(X[:, names.index("y_t_m168")], [832, 833, 834, 1664, 1666, 1668])
        np.testing.assert_array_equal(X[:, names.index("series")], [7, 7, 7, 9, 9, 9])
        np.testing.assert_array_equal(t, [1000, 1001, 1002] * 2)

    def test_lags_before_start_are_nan(self):
        period = np.zeros(NT, bool); period[5] = True
        tau, lead = fc.samples(period, "h1")
        X, _ = fc.design(self.y, np.array([0]), tau, lead, self.w, self.cal, "h1")
        names = fc.feature_names("h1")
        self.assertTrue(np.isnan(X[0, names.index("y_t_m24")]))
        self.assertEqual(X[0, names.index("y_tau_m3")], 1.0)

    def test_rolling_mean_ignores_nan(self):
        y = np.array([[1.0, nan, 3.0, nan, nan]])
        np.testing.assert_allclose(fc._rolling_mean_upto(y, 2), [[1.0, 1.0, 3.0, 3.0, nan]])


class ScalesAndMase(unittest.TestCase):
    def test_weekly_scale_uses_only_ok_pairs_in_selection(self):
        y = np.zeros((1, 400)); y[0, 168:] = 2.0; y[0, 200] = 100.0
        ok = np.ones_like(y, bool); ok[0, 200] = False
        sel = np.zeros(400, bool); sel[168:300] = True
        sc = fc.weekly_scale(np.pad(y, ((0, 0), (0, NT - 400))), np.pad(ok, ((0, 0), (0, NT - 400))),
                             np.pad(sel, (0, NT - 400)))
        self.assertAlmostEqual(sc[0], 2.0)

    def test_scale_status_zero_and_no_pairs(self):
        """D48: a constant training series has scale 0 (left out of MASE, counted); no pair is told apart."""
        y = np.zeros((3, NT)); y[0, :] = 5.0; y[1, ::2] = 1.0
        ok = np.ones_like(y, bool); ok[2] = False
        sel = np.zeros(NT, bool); sel[:1000] = True
        s, n = fc.weekly_scale_parts(y, ok, sel)
        self.assertEqual(list(fc.scale_status(s, n)), ["zero", "zero", "no_pairs"])   # lag 168 is even: equal pairs
        y[1, 1000 - 168] = 3.0
        s, n = fc.weekly_scale_parts(y, ok, sel)
        self.assertEqual(list(fc.scale_status(s, n)), ["zero", "ok", "no_pairs"])
        self.assertTrue(np.isnan(fc.weekly_scale(y, ok, sel)[[0, 2]]).all())

    def test_mase_series_mean_and_pooled(self):
        truth = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        pred = np.array([[2.0, 1.0, 1.0], [1.0, 1.0, nan]])
        cells = np.ones_like(truth, bool)
        r = fc.mase_table(pred, truth, cells, np.array([1.0, 2.0]))
        self.assertEqual(r["cells"], 5)
        self.assertAlmostEqual(r["MASE_series_mean"], (1 / 3 + 0.5) / 2)
        self.assertAlmostEqual(r["scaled_MAE_pooled"], (1 + 0.5 + 0.5) / 5)

    def test_series_without_scale_not_scored(self):
        r = fc.mase_table(np.ones((2, 2)), np.zeros((2, 2)), np.ones((2, 2), bool), np.array([1.0, nan]))
        self.assertEqual(r["series"], 1); self.assertEqual(r["series_without_scale_with_cells"], 1)


class SearchSubset(unittest.TestCase):
    def test_fixed_size_sorted_and_reproducible(self):
        names = [f"BN{i:03d}" for i in range(1, 140)]
        s = fc.search_subset(names)
        self.assertEqual(len(s), 42)                       # ceil(0.3 x 139)
        self.assertEqual(s, sorted(s))
        self.assertTrue(set(s) <= set(names))
        self.assertEqual(s, fc.search_subset(list(reversed(names))))   # order of the input list does not matter

    def test_small_levels_keep_at_least_one(self):
        self.assertEqual(len(fc.search_subset(["CN03"])), 1)
        self.assertEqual(len(fc.search_subset(["Total", "CN01", "CN02", "CN03", "CN04"])), 2)


class Configs(unittest.TestCase):
    def test_twenty_fixed_configurations_inside_the_space(self):
        a, b = fc.lgbm_configs(20, 38), fc.lgbm_configs(20, 38)
        self.assertEqual(a, b); self.assertEqual(len(a), 20); self.assertEqual(a[0], fc.LGBM_REFERENCE)
        s = fc.LGBM_SPACE
        for c in a[1:]:
            self.assertTrue(s["learning_rate"][0] <= c["learning_rate"] <= s["learning_rate"][1])
            self.assertIn(c["num_leaves"], s["num_leaves"]); self.assertIn(c["objective"], s["objective"])
            self.assertTrue(0.5 <= c["feature_fraction"] <= 1 and 0.5 <= c["bagging_fraction"] <= 1)


if __name__ == "__main__":
    unittest.main()


class NaiveRidge(unittest.TestCase):
    def test_naive_takes_nearest_finite_period_and_falls_back(self):
        x = np.full((1, NT), nan)
        x[0, 1000 - 48] = 2.0; x[0, 1000 - 72] = 3.0
        f, fb = fc.seasonal_naive(x, 24, 7, np.array([1000, 5000]), np.array([9.0]))
        self.assertEqual(f[0, 0], 2.0)                               # t-24 missing -> t-48
        self.assertEqual(f[0, 1], 9.0)                               # nothing within 7 days -> fallback
        np.testing.assert_array_equal(fb[0], [False, True])

    def test_naive_never_reads_after_issue_hour(self):
        x = np.arange(NT, dtype=float)[None, :]
        tau, lead = fc.samples(np.asarray(GRID.year == 2017), "da")
        t = tau + lead
        for period, k in fc.NAIVE.values():
            f, _ = fc.seasonal_naive(x, period, k, t, np.array([nan]))
            self.assertTrue((f[0] <= tau).all())

    def test_tao_terms_shape_and_one_hots(self):
        t = np.arange(24 * 14)
        X = fc.tao_terms(t, np.linspace(-1, 1, NT))
        self.assertEqual(X.shape, (len(t), 292))
        np.testing.assert_array_equal(X[:, 1:13].sum(1), 1)          # month
        np.testing.assert_array_equal(X[:, 13:181].sum(1), 1)        # hour x weekday

    def test_ridge_path_matches_closed_form(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 5)); y = X @ np.arange(5) + 3 + rng.normal(size=200)
        Xv = rng.normal(size=(10, 5))
        P = fc.ridge_path(X, y, Xv, np.array([0.0, 10.0]))
        Z = (X - X.mean(0)) / X.std(0); Zv = (Xv - X.mean(0)) / X.std(0)
        for j, a in enumerate((0.0, 10.0)):
            b = np.linalg.solve(Z.T @ Z + a * np.eye(5), Z.T @ (y - y.mean()))
            np.testing.assert_allclose(P[:, j], Zv @ b + y.mean(), rtol=1e-8, atol=1e-8)

    def test_loo_range(self):
        lo, hi = fc.loo_range(np.array([1.0, 2.0, 3.0, nan]))
        self.assertEqual((lo, hi), (1.5, 2.5))
