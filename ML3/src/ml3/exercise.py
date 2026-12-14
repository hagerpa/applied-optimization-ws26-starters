"""First exercise dates and discounted payments on simulated price paths."""

import numpy as np


def evaluate(q, paths, g, r, T):
    """Return each first exercise time t_k and payment exp(-r t_k) g(S_k).

    q[k](s) is the fitted value of waiting at t_k, including the constant q[0].
    Each row of paths contains S_0, ..., S_N.
    """
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or not len(paths) or paths.shape[1] < 2:
        raise ValueError("Supply one row with N + 1 prices per path.")
    n, dates = paths.shape
    N = dates - 1
    if set(q) != set(range(N)):
        raise ValueError("Supply one fitted function for each date k = 0, ..., N - 1.")
    if not np.all(np.isfinite(paths) & (paths > 0)) or not np.isfinite([r, T]).all() or T <= 0:
        raise ValueError("Use finite positive prices, a finite rate and a positive maturity.")

    stop = np.full(n, N)
    for k in range(N):
        active = np.flatnonzero(stop == N)
        if not len(active):
            break
        s = paths[active, k]
        wait = np.broadcast_to(q[k](s), s.shape)
        if not np.all(np.isfinite(wait)):
            raise ValueError(f"The fitted value of waiting is not finite at date {k}.")
        stop[active[g(s) >= wait]] = k

    times = stop * (T / N)
    payments = g(paths[np.arange(n), stop])
    return times, np.exp(-r * times) * payments
