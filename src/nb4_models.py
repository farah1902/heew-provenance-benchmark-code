"""NB4 fitted models that are kept (D52, D53): Ridge with its coefficients, so a fitted model can be applied to other
inputs later without refitting. The arithmetic is that of forecast.ridge_path (columns standardised on the training
rows, unpenalised intercept, one SVD), split into a fit and a prediction."""
from __future__ import annotations

import numpy as np

RIDGE_ALPHAS_D52 = np.logspace(-5, 5, 20)          # D52: 20 values, 1e-5 ... 1e5 (was 1e-3 ... 1e3)


def ridge_fit(X: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> dict:
    """Coefficients for every alpha: mu, sd (p,), coef (p, len(alphas)), ym (float); svd: the LAPACK driver used.

    The SVD is numpy's (LAPACK gesdd). If gesdd does not converge (seen once: Heat BN084, V1, fold B, a nearly
    singular design, condition number 4.8e15), the same thin SVD is computed with LAPACK gesvd (scipy): the same
    ridge estimator. Fits where gesdd converges are unchanged."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    ym = y.mean()
    try:
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        driver = "gesdd"
    except np.linalg.LinAlgError:
        import scipy.linalg
        U, s, Vt = scipy.linalg.svd(Z, full_matrices=False, lapack_driver="gesvd")
        driver = "gesvd"
    coef = Vt.T @ ((s / (s ** 2 + np.asarray(alphas)[:, None])) * (U.T @ (y - ym))).T
    return dict(mu=mu, sd=sd, coef=coef, ym=float(ym), svd=driver)


def ridge_predict(m: dict, Xv: np.ndarray) -> np.ndarray:
    """Predictions on Xv for every alpha, (len(Xv), len(alphas)); the same expression as forecast.ridge_path."""
    return ((Xv - m["mu"]) / m["sd"]) @ m["coef"] + m["ym"]
