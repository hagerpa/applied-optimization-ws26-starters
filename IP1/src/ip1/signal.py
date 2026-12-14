"""Cosine signals observed at a random subset of points."""

import numpy as np


def generate(d, n, s, sigma, seed):
    """Return U, A, y, J, β⋆ and x⋆ with A = U[J] and zero-based indices J."""
    if not 1 <= s <= n < d:
        raise ValueError("Choose 1 <= s <= n < d.")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative.")

    j = np.arange(d)[:, None]
    ell = np.arange(d)[None, :]
    U = np.sqrt(2 / d) * np.cos(np.pi * (j + 0.5) * ell / d)
    U[:, 0] = 1 / np.sqrt(d)

    rng = np.random.Generator(np.random.PCG64(seed))
    beta_star = np.zeros(d)
    support = rng.choice(d, size=s, replace=False)
    beta_star[support] = rng.choice([-1., 1.], size=s) * rng.uniform(0.5, 1.5, size=s)
    J = np.sort(rng.choice(d, size=n, replace=False))
    A = U[J]
    y = A @ beta_star + sigma * rng.standard_normal(n)
    return U, A, y, J, beta_star, U @ beta_star
