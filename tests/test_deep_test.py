"""src/deep.py, test-fold path (D59 as amended): fit on every training hour (no validation, final weights), prediction
of the test hours; no look-ahead; the last training hours are trained on; saved weights reload to the same predictions
(swapped inputs, D56); the weather pipeline can be re-applied.

WeatherPipeline runs everywhere (numpy, pandas); the fit tests need neuralforecast 3.0.2 (the separate environment)
and are skipped without it (CPU, synthetic series, a few steps).
"""
import importlib.util
import io
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep  # noqa: E402

HAS_NF = importlib.util.find_spec("neuralforecast") is not None


class WeatherPipeline(unittest.TestCase):
    def test_apply_equals_features(self):
        rng = np.random.default_rng(3)
        w = rng.normal(20, 5, (500, 3))
        w[10:20, 0] = np.nan
        w[:, 2] = 7.0                                              # constant column: s.d. 0 -> 1
        train = np.arange(500) < 300
        names = ["temp", "rh", "wind speed"]
        ref = deep.weather_features(w, train, names)
        got = deep.weather_apply(w, *deep.weather_params(w, train), names)
        pd.testing.assert_frame_equal(ref, got)


@unittest.skipUnless(HAS_NF, "neuralforecast not installed (separate environment)")
class FoldFits(unittest.TestCase):
    """T hours; the last TEST hours are the 'test years'; the fit gets the hours before them (val_size 0, D59 amended)."""
    T, TEST = 1800, 240

    @classmethod
    def setUpClass(cls):
        from test_deep_lowmem import data
        cls.ds, cls.y_in, cls.target, cls.futr, cls.filled = data(T=cls.T)
        cls.names = ["a", "b", "c"]

    def frames(self, model, y_in=None):
        y = self.y_in if y_in is None else y_in
        nb = model == "NHITS"
        df_all = deep.long_frame(self.names, self.ds, y, self.target, self.futr if nb else None,
                                 self.filled if nb else None)
        df_fit = df_all[df_all["ds"] <= self.ds[self.T - self.TEST - 1]].reset_index(drop=True)
        return df_fit, df_all

    def model(self, model, hz, steps=12, keep_best=False):
        cfg = dict(deep.TIMING_CONFIGS[model], input_size=48, batch_size=2, windows_batch_size=64, learning_rate=5e-3)
        if model == "NHITS":
            cfg.update(n_freq_downsample=[4, 2, 1])
        fc, hc = (list(self.futr.columns), ["filled"]) if model == "NHITS" else ([], [])
        return deep.make_model(model, hz, cfg, 0, fc, hc, steps, steps, -1, "cpu", keep_best=keep_best)

    def test_no_look_ahead_and_fit_sees_no_test_hour(self):
        for model, hz in (("NHITS", "h1"), ("NHITS", "da"), ("PatchTST", "da")):
            df_fit, df_all = self.frames(model)
            r = deep.fit_predict_fold(self.model(model, hz), df_fit, df_all, self.names, 0, self.TEST)
            self.assertTrue(np.isfinite(r["pred"]).all())
            self.assertEqual(r["valid_traj"], [])                   # no validation (D59 amended)
            self.assertIsNone(r["best_restored_step"])              # the final weights predict
            self.assertEqual(r["steps"], 11)                        # 12 steps (0-11)
            cut = 120                                              # test hour from which the values are changed
            y2 = self.y_in.copy()
            y2[:, self.T - self.TEST + cut:] += 5.0
            df_fit2, df_all2 = self.frames(model, y2)
            pd.testing.assert_frame_equal(df_fit, df_fit2)
            r2 = deep.fit_predict_fold(self.model(model, hz), df_fit2, df_all2, self.names, 0, self.TEST)
            self.assertEqual(r["train_traj"], r2["train_traj"])     # the fit is the same
            self.assertEqual(r["valid_traj"], r2["valid_traj"])
            keep = cut + 1 if hz == "h1" else cut                  # h = 1: hour cut uses values up to cut - 1
            np.testing.assert_array_equal(r["pred"][:, :keep], r2["pred"][:, :keep])
            self.assertFalse(np.array_equal(r["pred"][:, keep:], r2["pred"][:, keep:]))

    def test_saved_weights_reload_to_the_same_prediction(self):
        import torch
        for model, hz in (("NHITS", "h1"), ("PatchTST", "da")):
            df_fit, df_all = self.frames(model)
            r = deep.fit_predict_fold(self.model(model, hz), df_fit, df_all, self.names, 0, self.TEST)
            buf = io.BytesIO()
            torch.save(r["model"].state_dict(), buf)
            buf.seek(0)
            m2 = self.model(model, hz, keep_best=False)
            m2.load_state_dict(torch.load(buf, map_location="cpu"))
            p2, _ = deep.predict_frame(m2, df_all, self.names, self.TEST)
            np.testing.assert_array_equal(r["pred"], p2)

    def test_last_training_hours_are_trained_on(self):
        """With val_size 0 the training windows reach the last training hour: changing only the values of the last
        240 training hours changes the fit (with val_size 240 they would be held out)."""
        for model, hz in (("NHITS", "h1"), ("PatchTST", "da")):
            df_fit, df_all = self.frames(model)
            r = deep.fit_predict_fold(self.model(model, hz, steps=40), df_fit, df_all, self.names, 0, self.TEST)
            y2 = self.y_in.copy()
            y2[:, self.T - self.TEST - 240:self.T - self.TEST] *= 3.0
            df_fit2, df_all2 = self.frames(model, y2)
            r2 = deep.fit_predict_fold(self.model(model, hz, steps=40), df_fit2, df_all2, self.names, 0, self.TEST)
            self.assertNotEqual(r["train_traj"], r2["train_traj"])

    def test_predict_frame_equals_the_development_path(self):
        """The prediction step of `fit_predict` (on neuralforecast's stored dataset) = `predict_frame` (a dataset built
        from the frame). neuralforecast fits a deep copy of the model it is given, so the fitted one is nf.models[0]."""
        from neuralforecast import NeuralForecast
        df = deep.long_frame(self.names, self.ds, self.y_in, self.target, self.futr, self.filled)
        nf = NeuralForecast(models=[self.model("NHITS", "h1")], freq="h")
        nf.fit(df=df, val_size=self.TEST)
        m = nf.models[0]
        m.set_test_size(self.TEST)
        ref = m.predict(nf.dataset, step_size=m.step_size)[:, 0].reshape(len(self.names), self.TEST)
        p, _ = deep.predict_frame(m, df, self.names, self.TEST)
        np.testing.assert_array_equal(ref, p)


if __name__ == "__main__":
    unittest.main()
