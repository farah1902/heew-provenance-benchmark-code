"""src/deep.py: the low-memory windows give the same fit and predictions as neuralforecast's own window code; the
D49 budget statistics (BudgetStats, numpy only, runs everywhere).

The window tests need neuralforecast 3.0.2 (the separate environment, requirements-deep.txt); skipped without it. CPU, synthetic series:
3 series (2 per batch, so a fit sees several batches), a block with no target cell (the training-window filter drops
windows), N-HiTS with future and historical exogenous columns, PatchTST univariate, h = 1 (step 1) and day-ahead
(step 24), validation and prediction in several window chunks.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import deep  # noqa: E402

HAS_NF = importlib.util.find_spec("neuralforecast") is not None


def data(T=1680, n=3, seed=1):
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2016-01-01", periods=T, freq="h")
    t = np.arange(T)
    x = 1 + 0.5 * np.sin(2 * np.pi * t / 24)[None] + 0.1 * rng.standard_normal((n, T))
    x[1, 300:340] = np.nan                                   # missing inputs: filled, flagged
    y_in, filled = deep.snaive_fill(x)
    target = np.isfinite(x)
    target[2, 500:900] = False                               # a block without targets: windows dropped
    futr = deep.calendar_features(ds, np.zeros(T))
    return ds, y_in, target, futr, filled


@unittest.skipUnless(HAS_NF, "neuralforecast not installed (separate environment)")
class LowMemSameAsLibrary(unittest.TestCase):
    def run_pair(self, model, hz):
        ds, y_in, target, futr, filled = data()
        names = ["a", "b", "c"]
        cfg = dict(deep.TIMING_CONFIGS[model], input_size=48, batch_size=2, windows_batch_size=64,
                   inference_windows_batch_size=50)
        if model == "NHITS":
            cfg.update(n_freq_downsample=[4, 2, 1])
        fc, hc = (list(futr.columns), ["filled"]) if model == "NHITS" else ([], [])
        df = deep.long_frame(names, ds, y_in, target, futr if model == "NHITS" else None,
                             filled if model == "NHITS" else None)
        out = {}
        for lowmem in (False, True):
            m = deep.make_model(model, hz, cfg, 0, fc, hc, 6, 2, -1, "cpu", lowmem=lowmem)
            out[lowmem] = deep.fit_predict(m, df, names, val_size=240, pred_hours=240)
        a, b = out[False], out[True]
        np.testing.assert_array_equal(a["pred"], b["pred"])
        self.assertEqual(a["train_traj"], b["train_traj"])
        self.assertEqual(a["valid_traj"], b["valid_traj"])
        self.assertEqual(len(a["train_traj"]), 6)                # 6 steps (steps = index of the last, 5)
        self.assertTrue(a["valid_traj"] and np.isfinite(a["pred"]).all())

    def test_nhits_h1(self):
        self.run_pair("NHITS", "h1")

    def test_nhits_day_ahead(self):
        self.run_pair("NHITS", "da")

    def test_patchtst_h1(self):
        self.run_pair("PatchTST", "h1")

    def test_patchtst_day_ahead(self):
        self.run_pair("PatchTST", "da")


class BudgetStats(unittest.TestCase):                       # numpy only: runs in every environment
    def test_still_improving(self):
        r = deep.budget_stats([(0, 2.0), (100, 1.0), (200, 0.9), (300, 0.8)])
        self.assertEqual((r["best_step"], r["last_step"], r["improving"]), (300, 300, True))
        self.assertAlmostEqual(r["slope_last"], -0.001)

    def test_best_before_the_end(self):
        r = deep.budget_stats([(0, 2.0), (100, 0.7), (200, 0.75)])
        self.assertEqual((r["best_step"], r["improving"]), (100, False))
        self.assertAlmostEqual(r["slope_last"], 0.0005)

    def test_no_window(self):
        self.assertIsNone(deep.budget_stats([(0, 1.0)])["improving"])
        self.assertIsNone(deep.budget_stats([])["best_step"])


@unittest.skipUnless(HAS_NF, "neuralforecast not installed (separate environment)")
class WindowsIndexing(unittest.TestCase):
    def test_same_values_as_flattened_unfold(self):
        import torch
        temporal = torch.arange(2 * 3 * 40, dtype=torch.float32).reshape(2, 3, 40)
        view = temporal.unfold(-1, 10, 3)                                       # [2, 3, Ws, 10]
        full = view.permute(0, 2, 3, 1).flatten(0, 1).unsqueeze(-1)            # the library's tensor
        w = deep._Windows(view, None)
        self.assertEqual(len(w), full.shape[0])
        idx = np.array([0, 5, full.shape[0] - 1, 7, 7])
        self.assertTrue(torch.equal(w[idx], full[idx]))
        keep = torch.tensor([1, 4, 9, 20])
        self.assertTrue(torch.equal(deep._Windows(view, keep)[np.array([3, 0])], full[keep][[3, 0]]))


if __name__ == "__main__":
    unittest.main()
