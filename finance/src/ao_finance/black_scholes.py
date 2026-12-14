"""Simulated prices in the discretized Black–Scholes model."""

import numpy as np


def price_paths(S0, sigma, T, N, n, seed, *, r=0.0):
    """Return n rows of prices at k T/N, k = 0, ..., N, with drift r."""
    if not np.all(np.isfinite([S0, sigma, T, r])) or S0 <= 0 or sigma < 0 or T <= 0:
        raise ValueError("Use finite parameters with S0 > 0, sigma >= 0 and T > 0.")
    if any(not isinstance(size, (int, np.integer)) or size < 1 for size in (N, n)):
        raise ValueError("N and n must be positive integers.")
    dt = T / N
    Z = np.random.default_rng(seed).standard_normal((n, N))
    increments = (r - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * Z
    paths = np.empty((n, N + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(np.cumsum(increments, axis=1))
    return paths
