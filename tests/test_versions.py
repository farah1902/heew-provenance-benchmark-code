"""Unit tests for the HEEW-R rules R1-R8, the V1/V3 aggregate rule, EX members, flags B and C, and C-BDG2 (NB2 gate).

Run from the repository root:  python -E -P -X utf8 -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cbdg2  # noqa: E402
import versions as vs  # noqa: E402
from provenance import campus_dip_flags, campus_gap_flags  # noqa: E402
from versions import MISSING, NI, PRESENT, SYNTH  # noqa: E402

nan = np.nan


class R1Missing(unittest.TestCase):
    def test_empty_and_codes_are_missing(self):
        got = vs.r1_missing(np.array([nan, -0.01, -1.0, -0.02, 0.0, 5.0, -0.005]))
        self.assertEqual(got.tolist(), [True, True, True, True, False, False, False])


class R2NotInstalled(unittest.TestCase):
    def test_leading_run_only(self):
        miss = np.array([True, True, False, True, False])
        self.assertEqual(vs.r2_not_installed(miss).tolist(), [True, True, False, False, False])

    def test_whole_column_and_rows(self):
        miss = np.array([[True, True, True], [False, True, True], [True, False, False]])
        self.assertEqual(vs.r2_not_installed(miss).tolist(),
                         [[True, True, True], [False, False, False], [True, False, False]])

    def test_trailing_and_interior_runs_stay_missing(self):
        miss = np.array([False, True, True, False, True])
        self.assertFalse(vs.r2_not_installed(miss).any())


class R3Negative(unittest.TestCase):
    def test_small_negative_values_only(self):
        got = vs.r3_negative(np.array([-0.005, -0.0099, -0.01, -1.0, 0.0, 2.0, nan]))
        self.assertEqual(got.tolist(), [True, True, False, False, False, False, False])


class R4ZeroRuns(unittest.TestCase):
    def test_interior_runs_of_24h_or_more(self):
        x = np.r_[1.0, np.zeros(30), 2.0, np.zeros(23), 3.0, np.zeros(40)]
        z = vs.r4_zero_flags(x)
        self.assertEqual(int(z.sum()), 30)
        self.assertTrue(z[1:31].all())
        self.assertFalse(z[32:55].any())          # 23 h: too short
        self.assertFalse(z[56:].any())            # after the last positive value

    def test_leading_zeros_are_not_flagged(self):
        x = np.r_[np.zeros(50), 1.0, 2.0]
        self.assertFalse(vs.r4_zero_flags(x).any())


class R5GrossOutliers(unittest.TestCase):
    def test_sentinels_and_ten_times_p999(self):
        x = np.r_[np.arange(1.0, 10_001.0), 1.29e36, 1e7, 500_000.0, 20_000.0]
        mask, thr = vs.r5_gross_outliers(x[None, :])
        self.assertTrue(mask[0, 10_000] and mask[0, 10_001] and mask[0, 10_002])
        self.assertFalse(mask[0, 10_003])          # a real peak at 2 x max is kept
        self.assertFalse(mask[0, :10_000].any())
        self.assertTrue(90_000 < thr[0] < 110_000)  # 10 x p99.9 of the positive valid readings

    def test_row_without_positive_values(self):
        mask, thr = vs.r5_gross_outliers(np.array([[0.0, 0.0, nan, -0.01]]))
        self.assertFalse(mask.any())
        self.assertTrue(np.isinf(thr[0]))


class R6ShortGaps(unittest.TestCase):
    def test_linear_fill_of_gaps_up_to_3h(self):
        x = np.array([1.0, nan, nan, 4.0, nan, nan, nan, nan, 9.0, nan])
        y, S = vs.r6_fill_short_gaps(x, 3)
        np.testing.assert_allclose(y[:4], [1, 2, 3, 4])
        self.assertTrue(np.isnan(y[4:8]).all())    # 4 h gap stays missing
        self.assertTrue(np.isnan(y[9]))            # no value on the right
        self.assertEqual(S.tolist(), [False, True, True] + [False] * 7)

    def test_leading_gap_and_unfillable_cells(self):
        x = np.array([nan, 2.0, nan, 4.0, nan, 6.0])
        fillable = np.array([True, True, True, True, False, True])
        y, S = vs.r6_fill_short_gaps(x, 3, fillable)
        self.assertTrue(np.isnan(y[0]))
        self.assertEqual(y[2], 3.0)
        self.assertTrue(np.isnan(y[4]))
        self.assertEqual(S.tolist(), [False, False, True, False, False, False])


class R7Aggregate(unittest.TestCase):
    def test_sum_completeness_and_status(self):
        values = np.array([[1.0, 2.0, nan, nan, nan], [10.0, nan, 5.0, nan, nan], [nan, nan, nan, nan, 7.0]])
        status = np.array([[PRESENT, PRESENT, MISSING, NI, NI],
                           [PRESENT, MISSING, SYNTH, NI, NI],
                           [NI, NI, NI, NI, PRESENT]])
        w = np.array([1.0, 3.0, 2.0])
        val, comp, st = vs.r7_aggregate(values, status, w)
        np.testing.assert_allclose(val[[0, 1, 2, 4]], [11.0, 2.0, 5.0, 7.0])
        self.assertTrue(np.isnan(val[3]))
        np.testing.assert_allclose(comp[[0, 1, 2, 4]], [1.0, 0.25, 0.0, 1.0])
        self.assertEqual(st.tolist(), [PRESENT, PRESENT, PRESENT, NI, PRESENT])

    def test_missing_when_no_member_has_a_value(self):
        values = np.array([[nan], [nan]])
        status = np.array([[MISSING], [NI]])
        val, comp, st = vs.r7_aggregate(values, status, np.array([1.0, 1.0]))
        self.assertEqual(st.tolist(), [MISSING])
        self.assertTrue(np.isnan(val[0]))


class R8Weather(unittest.TestCase):
    def test_impossible_values_fill_and_rename(self):
        n = 12
        df = pd.DataFrame({c: np.arange(1.0, n + 1) for c in vs.WVARS})
        df.loc[3, ["Temperature", "Dew Point", "Humidity"]] = 0.0     # impossible hour -> missing -> filled
        df.loc[5, "Pressure"] = 0.0                                    # impossible -> missing -> filled
        df.loc[6:9, "Wind Speed"] = nan                                # 4 h gap stays missing
        df.loc[0, "Precip"] = 0.0                                      # a real 0 stays
        v, st = vs.r8_weather(df)
        self.assertIn("StationPressure", v.columns)
        self.assertNotIn("Pressure", v.columns)
        self.assertEqual(v.loc[3, "Temperature"], 4.0)
        self.assertEqual(st.loc[3, "Temperature"], SYNTH)
        self.assertEqual(v.loc[5, "StationPressure"], 6.0)
        self.assertTrue(v.loc[6:9, "Wind Speed"].isna().all())
        self.assertTrue((st.loc[6:9, "Wind Speed"] == MISSING).all())
        self.assertEqual(v.loc[0, "Precip"], 0.0)

    def test_zero_temperature_alone_is_kept(self):
        df = pd.DataFrame({c: [5.0, 0.0, 5.0] for c in vs.WVARS})
        df["Dew Point"] = [5.0, 3.0, 5.0]
        v, st = vs.r8_weather(df)
        self.assertEqual(v.loc[1, "Temperature"], 0.0)
        self.assertEqual(st.loc[1, "Temperature"], PRESENT)


class V1Aggregate(unittest.TestCase):
    def test_complete_members_only(self):
        values = np.array([[1.0, 1.0, nan, nan], [2.0, nan, nan, 3.0]])
        status = np.array([[PRESENT, PRESENT, NI, NI], [PRESENT, MISSING, NI, PRESENT]])
        val, st = vs.complete_aggregate(values, status)
        self.assertEqual(st.tolist(), [PRESENT, MISSING, NI, PRESENT])
        np.testing.assert_allclose(val[[0, 3]], [3.0, 3.0])
        self.assertTrue(np.isnan(val[1]) and np.isnan(val[2]))


class FlagsBC(unittest.TestCase):
    def test_gap_and_boundary_hours(self):
        raw = np.ones((4, 8))
        raw[:, 3] = nan                      # all 4 active buildings missing -> G
        raw[:3, 4] = -0.01                   # 3 of 4 -> G
        raw[:1, 6] = nan                     # 1 of 4 -> not G
        f = campus_gap_flags(raw)
        self.assertEqual(f.G.tolist(), [False, False, False, True, True, False, False, False])
        self.assertEqual(f.B.tolist(), [False, False, True, False, False, True, False, False])

    def test_dip_needs_both_conditions_and_not_B_or_G(self):
        n = 168 + 6
        raw = np.full((2, n), 10.0)
        raw[:, 168 + 2] = 2.0                # one-hour dip: below week-earlier and neighbours -> C
        raw[:, 168 + 4:] = 3.0               # step down: the next hour is as low, so (b) fails
        B = np.zeros(n, bool)
        f = campus_dip_flags(raw, B)
        self.assertTrue(f.C[168 + 2])
        self.assertFalse(f.C[168 + 5])
        self.assertFalse(f.C[:168].any())    # no week-earlier value
        B[168 + 2] = True
        self.assertFalse(campus_dip_flags(raw, B).C[168 + 2])
        G = np.zeros(n, bool)
        G[168 + 2] = True
        self.assertFalse(campus_dip_flags(raw, np.zeros(n, bool), G).C[168 + 2])


class ExcludedMembers(unittest.TestCase):
    def test_whole_column_deletions_only(self):
        raw = np.array([[1.0, 2.0, 0.0], [nan, nan, nan], [1.0, 2.0, 3.0], [-0.01, nan, nan]])
        pub = np.array([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, 2.0, 3.0], [-1.0, -1.0, -1.0]])
        self.assertEqual(vs.excluded_members(raw, pub).tolist(), [True, False, False, False])

    def test_aggregate_rows_drop_ex(self):
        ex = np.zeros(147, bool)
        ex[[0, 5]] = True                    # BN001, BN006 are CN01 members
        rows = vs.aggregate_rows("CN01", ex)
        self.assertEqual(rows.tolist(), [1, 2, 3, 4, 6, 7, 8, 9, 10])
        self.assertEqual(len(vs.aggregate_rows("Total", ex)), 145)


class V1Folds(unittest.TestCase):
    def test_fifty_percent_rule_per_fold(self):
        st = np.full((vs.N_AGG, vs.NT), vs.MISSING, np.int8)
        st[0, vs.YEAR <= 2015] = vs.PRESENT  # Total: 2014-2015 present
        st[1, vs.YEAR <= 2016] = vs.PRESENT  # CN01: 2014-2016 present
        rows = {(r["aggregate"], r["fold"]): r for r in vs.v1_aggregate_folds("E", st)}
        self.assertTrue(rows["Total", "dev"]["passes"])        # 17,520 of 26,304 h
        self.assertFalse(rows["Total", "test2018"]["passes"])  # 17,520 of 35,064 h (2016 is a leap year): 49.97 %
        self.assertTrue(rows["CN01", "test2020"]["passes"])    # 26,304 of 52,608 h: exactly 50 %
        self.assertFalse(rows["CN01", "test2021"]["passes"])
        self.assertEqual(rows["Total", "test2022"]["train_end"], 2021)


class CBDG2(unittest.TestCase):
    def test_electricity_zeros(self):
        self.assertEqual(cbdg2.electricity_zeros(np.array([0.0, 1.0, nan, 0.0])).tolist(), [True, False, False, True])

    def test_zero_gaps_as_coded(self):
        x = np.r_[1.0, np.zeros(26), 1.0, np.zeros(25), 1.0, np.zeros(30)]
        z = cbdg2.zero_gaps(x)
        self.assertTrue(z[1:27].all())                  # 26 zeros: cnt = 25 > 24, whole run
        self.assertFalse(z[28:53].any())                # 25 zeros: cnt = 24, kept
        self.assertTrue(z[54:83].all() and not z[83])   # trailing run keeps its last zero
        y = np.r_[np.zeros(20), nan, np.zeros(20)]      # a NaN ends a run
        self.assertFalse(cbdg2.zero_gaps(y).any())

    def test_esd_ties_go_to_the_earliest_timestamp(self):
        rng = np.random.default_rng(2)
        r = np.r_[rng.normal(0, 1, 300), 8.0, 8.0, rng.normal(0, 1, 300), -8.0]
        idx = cbdg2.esd_ties_first(r, 5)
        self.assertEqual(idx[:3].tolist(), [300, 301, 602])

    def test_ad_ts_finds_spikes_and_reads_the_period(self):
        rng = np.random.default_rng(0)
        t = np.arange(24 * 60)
        x = 100 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, len(t))
        x[500] += 60
        x[900] -= 60
        t_ns = t.astype(np.int64) * 3600 * 10**9
        idx, status = cbdg2.ad_ts(x, t_ns)
        self.assertTrue({500, 900} <= set(idx.tolist()))
        self.assertLessEqual(len(idx), int(0.02 * len(x)))
        self.assertEqual(cbdg2._period(t_ns), 24)
        self.assertEqual(cbdg2._period(np.r_[t_ns, t_ns[-1] + 2 * 86400 * 10**9]), 7)

    def test_short_or_constant_series(self):
        t_ns = np.arange(500, dtype=np.int64) * 3600 * 10**9
        self.assertEqual(len(cbdg2.ad_ts(np.ones(500), t_ns)[0]), 0)
        self.assertTrue(cbdg2.ad_ts(np.arange(48.0), t_ns[:48])[1].startswith("error"))

    def test_near_constant_column_is_cleaned_as_in_R(self):
        # D28 (D24 superseded): > 50 % exact zeros at 0.01 precision: the residual MAD is 0 at that precision
        # (rounding level), and the ESD still runs, as in R
        t = np.arange(24 * 60)
        x = np.zeros(len(t))
        x[::3] = 0.5 + 0.01 * (t[::3] % 7)
        x[700] = 50.0
        t_ns = t.astype(np.int64) * 3600 * 10**9
        idx, status, info = cbdg2._ad_ts(x, t_ns)
        self.assertEqual(status, "ok")
        self.assertIn(700, idx.tolist())
        self.assertTrue(info["rounding_level"])
        self.assertEqual(info["cap"], int(0.02 * len(x)))
        self.assertEqual(cbdg2.ad_ts(x, t_ns)[0].tolist(), idx.tolist())
        idx_c, status_c, info_c = cbdg2._ad_ts(np.full(500, 3.0), t_ns[:500])
        self.assertEqual((len(idx_c), status_c, info_c["rounding_level"]), (0, "none", True))

    def test_rounding_level_false_on_ordinary_columns(self):
        rng = np.random.default_rng(5)
        t = np.arange(24 * 60)
        x = np.round(100 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, len(t)), 2)
        x[500] += 60
        idx, status, info = cbdg2._ad_ts(x, t.astype(np.int64) * 3600 * 10**9)
        self.assertEqual(status, "ok")
        self.assertIn(500, idx.tolist())
        self.assertFalse(info["rounding_level"])
        self.assertFalse(info["at_cap"])

    def test_numeric_path_is_deterministic(self):
        # D28: float64, closed-form STL; serial, parallel and repeated runs give the same cells
        rng = np.random.default_rng(7)
        t = np.arange(24 * 60)
        X = np.zeros((4, len(t)))
        X[0, ::3] = 0.5 + 0.01 * (t[::3] % 7)
        X[1] = np.round(100 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, len(t)), 2)
        X[2] = np.where(rng.random(len(t)) < 0.7, 0.0, np.round(rng.gamma(2, 3, len(t)), 1))
        X[3] = X[1] * 0.1
        X[1, 300:340] = np.nan
        t_ns = t.astype(np.int64) * 3600 * 10**9
        m1 = cbdg2.outliers(X, t_ns, workers=1)[0]
        m2 = cbdg2.outliers(X, t_ns, workers=2)[0]
        self.assertTrue(np.array_equal(m1, m2))
        self.assertTrue(np.array_equal(m1, cbdg2.outliers(X, t_ns, workers=1)[0]))
        res = cbdg2.clean_matrix(X, "C", t_ns, workers=1)
        self.assertEqual(res["value"].dtype, np.float64)
        self.assertTrue(np.array_equal(res["removed"], m1))

    def test_clean_matrix_removes_outliers_only(self):
        # D23: no zero rule: zeros (Electricity) and zero runs stay
        rng = np.random.default_rng(3)
        t = np.arange(24 * 60)
        x = np.round(100 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, len(t)), 2)
        x[100:140] = 0.0
        x[800] += 300                                   # larger than the zero block, so first under the 2 % cap
        t_ns = t.astype(np.int64) * 3600 * 10**9
        for var in ("E", "C"):
            res = cbdg2.clean_matrix(x[None, :], var, t_ns, workers=1)
            self.assertTrue(res["removed"][0, 800])
            self.assertEqual(np.isnan(res["value"]).sum(), res["removed"].sum())
        self.assertTrue(cbdg2.documented_zero_rules(x[None, :], "C")[0, 100:140].all())

    def test_9999_is_removed_everywhere(self):
        X = np.array([np.r_[np.ones(100), 9999.0], np.r_[np.ones(100), 5.0]])
        t_ns = np.arange(101, dtype=np.int64) * 3600 * 10**9
        mask = cbdg2.outliers(X, t_ns, workers=1)[0]
        self.assertTrue(mask[0, 100])


class STLPeriodic(unittest.TestCase):
    def test_stl_periodic_matches_statsmodels(self):
        from statsmodels.tsa.seasonal import STL
        rng = np.random.default_rng(1)
        t = np.arange(24 * 40)
        x = 50 + 0.01 * t + 10 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, len(t))
        x[100] += 40
        s, tr = vs.stl_periodic(x)
        n = len(x)
        f = STL(x, period=24, seasonal=10 * n + 1, seasonal_deg=0, trend=37, trend_jump=4,
                robust=True).fit(inner_iter=1, outer_iter=15)
        self.assertLess(np.abs(s - f.seasonal).max(), 1e-4)
        self.assertLess(np.abs(tr - f.trend).max(), 1e-4)


class Hashing(unittest.TestCase):
    def test_content_hash_depends_on_dtype_shape_values(self):
        a = np.arange(6.0)
        self.assertEqual(vs.array_sha256(a), vs.array_sha256(a.copy()))
        self.assertNotEqual(vs.array_sha256(a), vs.array_sha256(a.reshape(2, 3)))
        self.assertNotEqual(vs.array_sha256(a), vs.array_sha256(a.astype(np.float32)))

    def test_object_arrays_are_refused(self):
        with self.assertRaises(TypeError):
            vs.array_sha256(np.array(pd.Index(["a", "b"])))

    def test_weather_column_names_are_strings(self):
        df = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in vs.WVARS})
        w = vs.build_weather(df, df)
        for V in vs.VERSIONS:
            self.assertEqual(w[V]["columns"].dtype.kind, "U")
            vs.array_sha256(w[V]["columns"])


if __name__ == "__main__":
    unittest.main()


class EvaluationSets(unittest.TestCase):
    """D30 (E^rep) and D31 (VRR reference cells)."""

    def test_rep_cells_are_code_3_minus_r5(self):
        m = np.array([0, 3, 3, 4, 1, 3])
        r5 = np.array([False, False, True, False, False, False])
        self.assertEqual(vs.rep_cells(m, r5).tolist(), [False, True, False, False, False, True])

    def test_rep_aggregate_hours_through_members(self):
        n, T = 147, 5
        M = np.ones((n, T), bool); rep = np.zeros((n, T), bool); ni = np.zeros((n, T), bool)
        ex = np.zeros(n, bool); gbc = np.zeros(T, bool)
        cn01 = vs.MEMBER_ROWS["CN01"]
        a, b = cn01[0], cn01[1]
        M[a, 1] = False; rep[a, 1] = True                      # hour 1: one E^rep member, others M = 1 -> in
        M[a, 2] = False; rep[a, 2] = True; M[b, 2] = False      # hour 2: another member neither M, E^rep nor NI -> out
        M[a, 3] = False; rep[a, 3] = True; gbc[3] = True        # hour 3: G/B/C hour -> out
        M[a, 4] = False; rep[a, 4] = True; M[b, 4] = False; ni[b, 4] = True   # hour 4: NI member allowed -> in
        got = vs.rep_aggregate_hours(M, rep, ni, ex, gbc)
        j = vs.AGGS.index("CN01")
        self.assertEqual(got[j].tolist(), [False, True, False, False, True])
        self.assertEqual(got[vs.AGGS.index("Total")].tolist(), [False, True, False, False, True])
        self.assertFalse(got[vs.AGGS.index("CN02")].any())
        ex2 = ex.copy(); ex2[b] = True; M[b, 2] = False         # EX member left out: hour 2 comes in
        self.assertTrue(vs.rep_aggregate_hours(M, rep, ni, ex2, gbc)[j, 2])

    def test_reference_cells(self):
        M = np.array([[True, False, False, True, False]])
        m = np.array([[0, 3, 3, 0, 4]])
        r5 = np.array([[False, False, True, False, False]])
        gbc = np.array([False, False, False, True, False])
        self.assertEqual(vs.reference_cells(M, m, r5, gbc).tolist(), [[True, True, False, False, False]])
