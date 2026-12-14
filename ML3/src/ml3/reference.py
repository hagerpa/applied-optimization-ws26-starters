"""Binomial reference with exercise at t_k = k T / N only."""

import numpy as np


def reference_tree(S0, r, sigma, T, N, g, substeps):
    """Return the binomial tree estimate of V_0(S_0) and the values of waiting.

    For k = 0, ..., N-1, wait[k] pairs stock prices at t_k with the values of waiting.
    Between exercise dates the stock moves up or down by a factor exp(±sigma sqrt(dt)).
    The probability of an up move gives an expected growth factor exp(r dt).
    """
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (N, substeps)):
        raise ValueError("N and substeps must be positive integers.")
    if not np.all(np.isfinite([S0, sigma, T, r])) or min(S0, sigma, T) <= 0:
        raise ValueError("Use positive S0, sigma and T and a finite interest rate.")
    steps = N * substeps
    dt = T / steps
    h = sigma * np.sqrt(dt)
    p = np.expm1(r * dt + h) / np.expm1(2 * h)
    if not 0 < p < 1:
        raise ValueError("Increase substeps so the up probability lies between zero and one.")
    discount = np.exp(-r * dt)

    def stock(j):
        return S0 * np.exp(h * (2 * np.arange(j + 1) - j))

    values = g(stock(steps))
    wait = {}
    for j in range(steps - 1, -1, -1):
        values = discount * ((1 - p) * values[:-1] + p * values[1:])
        if j % substeps == 0:
            s = stock(j)
            wait[j // substeps] = s, values
            values = np.maximum(g(s), values)
    return float(values[0]), wait
