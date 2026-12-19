"""nb4_models.ridge_fit: the gesvd fallback gives the same ridge estimator as the default gesdd path."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import nb4_models as nbm  # noqa: E402


class RidgeFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(400, 12))
        self.X[:, 5] = self.X[:, 4] * 2.0 + 1e-12 * rng.normal(size=400)     # nearly collinear columns
        self.y = self.X[:, :3].sum(1) + rng.normal(size=400)
        self.alphas = nbm.RIDGE_ALPHAS_D52

    def test_default_path_is_gesdd_and_matches_the_formula(self):
        m = nbm.ridge_fit(self.X, self.y, self.alphas)
        self.assertEqual(m["svd"], "gesdd")
        Z = (self.X - m["mu"]) / m["sd"]
        for j in (0, 10, 19):
            a = self.alphas[j]
            ref = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (self.y - m["ym"]))
            np.testing.assert_allclose(Z @ m["coef"][:, j], Z @ ref, rtol=0, atol=1e-8)

    def test_fallback_when_gesdd_does_not_converge(self):
        ref = nbm.ridge_fit(self.X, self.y, self.alphas)

        def fail(*a, **k):
            raise np.linalg.LinAlgError("SVD did not converge")
        with mock.patch.object(np.linalg, "svd", side_effect=fail):
            m = nbm.ridge_fit(self.X, self.y, self.alphas)
        self.assertEqual(m["svd"], "gesvd")
        Z = (self.X - m["mu"]) / m["sd"]
        np.testing.assert_allclose(Z @ m["coef"], Z @ ref["coef"], rtol=0, atol=1e-8)
        self.assertTrue(np.array_equal(m["mu"], ref["mu"]) and np.array_equal(m["sd"], ref["sd"]))


if __name__ == "__main__":
    unittest.main()
