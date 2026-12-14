"""Simulation and normalized call prices for a given leverage function L."""

import numpy as np

from ao_finance.bergomi import simulate as simulate_paths
from ao_finance.pricing import call_estimates


def simulate(L, T, n_paths, max_dt, seed):
    """Return times, S and v, with S[j, i] and v[j, i] on path i at time t_j.

    Every maturity in T is a simulation date. No step exceeds max_dt years.
    """
    dates = np.unique(T)
    if not dates.size or not np.all(np.isfinite(dates) & (dates > 0)):
        raise ValueError("Provide at least one finite, positive maturity.")
    if not np.isfinite(max_dt) or max_dt <= 0:
        raise ValueError("max_dt must be finite and positive.")
    times = [0.0]
    for end in dates:
        steps = int(np.ceil((end - times[-1]) / max_dt))
        times.extend(np.linspace(times[-1], end, steps + 1)[1:])
    times = np.asarray(times)
    S, v = simulate_paths(L, times, n_paths, seed)
    return times, S, v


def price(L, K, T, n_paths, max_dt, seed):
    """Estimate C_L(K_j,T_j) and its sampling standard error in observation order.

    Each path supplies S_T at all maturities. The log Euler steps preserve E[S_T] = 1,
    so we use the bounded observations 1 - min(S_T, K).
    """
    K, T = np.asarray(K, dtype=float), np.asarray(T, dtype=float)
    if K.ndim != 1 or K.shape != T.shape or not np.all(np.isfinite(K) & (K > 0)):
        raise ValueError("Provide one positive strike per maturity.")
    times, S, _ = simulate(L, T, n_paths, max_dt, seed)
    prices, errors = np.empty_like(K), np.empty_like(K)
    for maturity in np.unique(T):
        at_date = T == maturity
        j = np.searchsorted(times, maturity)
        prices[at_date], errors[at_date] = call_estimates(S[j], K[at_date])
    return prices, errors
