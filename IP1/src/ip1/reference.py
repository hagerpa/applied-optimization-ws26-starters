"""Objective values and a dual lower bound for the lasso."""

import numpy as np
from scipy.optimize import minimize


def objective(A, y, lam, beta):
    """Return ‖Aβ − y‖²/(2n) + λ‖β‖₁."""
    r = A @ beta - y
    return r @ r / (2 * len(y)) + lam * np.abs(beta).sum()


def reference(A, y, lam):
    """Return L and δ with L ≤ min F_λ ≤ L + δ, up to rounding.

    Write β = v − w with v,w ≥ 0 and minimize n F_λ using the penalty
    nλ sum(v + w). Rescale the residual to obtain a dual feasible point.
    """
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lambda must be finite and positive.")
    n, d = A.shape
    if np.linalg.norm(A.T @ y, np.inf) <= n * lam:
        return objective(A, y, lam, np.zeros(d)), 0.

    def value_and_gradient(z):
        r = A @ (z[:d] - z[d:]) - y
        g = A.T @ r
        return r @ r / 2 + n * lam * z.sum(), np.concatenate((g, -g)) + n * lam

    result = minimize(value_and_gradient, np.zeros(2 * d), jac=True, method="L-BFGS-B",
                      bounds=[(0., None)] * (2 * d), options={"ftol": 1e-15, "gtol": 1e-12})
    beta = result.x[:d] - result.x[d:]
    r = A @ beta - y
    u = r / max(n, np.linalg.norm(A.T @ r, np.inf) / lam)
    lower = -n * (u @ u) / 2 - y @ u
    upper = objective(A, y, lam, beta)
    gap = upper - lower
    if not -1e-14 <= gap <= 1e-8:
        raise RuntimeError(f"Reference objective is too imprecise. Duality gap {gap:.2g}.")
    return min(lower, upper), max(0., gap)
