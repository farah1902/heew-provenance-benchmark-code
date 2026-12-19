"""src/deep.py, development-fold loop (D49, D50): the 20 configurations per model; every configuration fits; the best
validation check's weights are restored without changing the training.

DevConfigs runs everywhere (numpy only); the fit tests need neuralforecast 3.0.2 (the separate environment) and are
skipped without it (CPU, synthetic series, a few steps).
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep  # noqa: E402

HAS_NF = importlib.util.find_spec("neuralforecast") is not None


class DevConfigs(unittest.TestCase):
    def test_twenty_fixed_and_in_space(self):
        for m in ("NHITS", "PatchTST"):
            C = deep.dev_configs(m)
            self.assertEqual(len(C), 20)
            self.assertEqual(C[0], deep.TIMING_CONFIGS[m])
            self.assertEqual(C, deep.dev_configs(m))                         # drawn once, same every time
            s = deep.DEV_SPACE[m]
            for c in C:
                self.assertIn(c["input_size"], s["input_size"])
                self.assertTrue(1e-4 <= c["learning_rate"] <= 1e-2)
                self.assertIn(c["batch_size"], s["batch_size"])
                self.assertIn(c["windows_batch_size"], s["windows_batch_size"])
                if m == "NHITS":
                    self.assertEqual(c["scaler_type"], "identity")           # D45 a
                    self.assertIn(c["n_pool_kernel_size"], s["n_pool_kernel_size"])
                    self.assertIn(c["n_freq_downsample"], s["n_freq_downsample"])
                else:
                    self.assertEqual(c["stride"], 8)
                    self.assertIn(c["scaler_type"], s["scaler_type"])
            self.assertGreater(len({str(sorted(c.items())) for c in C}), 15)


@unittest.skipUnless(HAS_NF, "neuralforecast not installed (separate environment)")
class DevFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_deep_lowmem import data
        ds, y_in, target, futr, filled = data(T=1800)
        cls.names = ["a", "b", "c"]
        cls.df = {"NHITS": deep.long_frame(cls.names, ds, y_in, target, futr, filled),
                  "PatchTST": deep.long_frame(cls.names, ds, y_in, target, None, None)}
        cls.fc = list(futr.columns)

    def fit(self, model, hz, cfg, steps, check, keep_best):
        fc, hc = (self.fc, ["filled"]) if model == "NHITS" else ([], [])
        m = deep.make_model(model, hz, cfg, 0, fc, hc, steps, check, -1, "cpu", keep_best=keep_best)
        return deep.fit_predict(m, self.df[model], self.names, val_size=240, pred_hours=240)

    def test_every_configuration_fits(self):
        for model, hzs in (("NHITS", ("h1", "da")), ("PatchTST", ("da",))):
            for i, cfg in enumerate(deep.dev_configs(model)):
                for hz in hzs:
                    r = self.fit(model, hz, cfg, 2, 2, True)
                    self.assertTrue(np.isfinite(r["pred"]).all(), (model, hz, i))
                    self.assertEqual(r["best_restored_step"], 2, (model, hz, i))

    def test_best_weights_restored_training_unchanged(self):
        for model, hz in (("NHITS", "h1"), ("PatchTST", "da")):
            cfg = dict(deep.TIMING_CONFIGS[model], input_size=48, batch_size=2, windows_batch_size=64,
                       learning_rate=5e-3)
            if model == "NHITS":
                cfg.update(n_freq_downsample=[4, 2, 1])
            last = self.fit(model, hz, cfg, 12, 2, False)
            best = self.fit(model, hz, cfg, 12, 2, True)
            self.assertEqual(last["valid_traj"], best["valid_traj"])          # the callback does not change training
            self.assertEqual(last["train_traj"], best["train_traj"])
            b = deep.budget_stats(best["valid_traj"])
            self.assertEqual(best["best_restored_step"], b["best_step"])
            self.assertAlmostEqual(best["best_restored_loss"], b["best_loss"])
            self.assertIsNone(last["best_restored_step"])
            if b["best_step"] == b["last_step"]:
                np.testing.assert_array_equal(last["pred"], best["pred"])
            else:
                self.assertFalse(np.array_equal(last["pred"], best["pred"]))


if __name__ == "__main__":
    unittest.main()
