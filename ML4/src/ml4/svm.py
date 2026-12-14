"""Primal and dual objectives for the soft-margin support vector machine."""

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import cdist


def kernel(X, sigma, Z=None):
    """Return Kᵢⱼ = exp(−‖xᵢ − zⱼ‖²/(2σ²)), with Z = X by default."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("The kernel width must be positive and finite.")
    distances = cdist(X, X if Z is None else Z, "sqeuclidean")
    return np.exp(-distances / (2 * sigma**2))


def primal(K, y, lam, alpha, b):
    """Return f(α,b), the mean hinge loss plus λ αᵀKα/2."""
    scores = K @ alpha
    return np.maximum(1 - y * (scores + b), 0).mean() + lam / 2 * (alpha @ scores)


def dual(K, y, lam, mu):
    """Return D(μ) for μ in M, allowing for rounding in yᵀμ."""
    if not (np.all((0 <= mu) & (mu <= 1 / len(y))) and abs(y @ mu) <= 1e-10):
        raise ValueError("The duality gap requires a feasible μ.")
    v = y * mu
    return mu.sum() - v @ (K @ v) / (2 * lam)


def gradient(K, y, lam, mu):
    """Return ∇D(μ) = 1 − YKYμ/λ."""
    return 1 - y * (K @ (y * mu)) / lam


def project(v, y):
    """Project v onto M by choosing t so that yᵀμ(t) = 0."""
    upper = 1 / len(y)

    def mu(t):
        return np.clip(v - t * y, 0, upper)

    radius = np.max(np.abs(v)) + upper
    t = brentq(lambda t: y @ mu(t), -radius, radius, xtol=1e-15)
    return mu(t)


def recover(K, y, lam, mu):
    """Return α = Yμ/λ and a minimizer of b ↦ f(α,b) for two classes."""
    alpha = y * mu / lam
    points = np.sort(y - K @ alpha)
    p = np.count_nonzero(y == 1)
    if p == 0 or p == len(y):
        raise ValueError("The fitting set must contain both classes.")
    return alpha, (points[p - 1] + points[p]) / 2
