"""Euler discretization of X¹, X² and log S in the two-factor Bergomi model."""

import numpy as np


XI0 = 0.04
ETA = 1.5
KAPPA = np.array([2.0, 12.0])
WEIGHTS = np.array([0.35, 0.65])
# Order of the Brownian increments: W¹, W², B.
CORRELATION = np.array([[1.0, 0.3, -0.7], [0.3, 1.0, -0.4], [-0.7, -0.4, 1.0]])
CHOLESKY = np.linalg.cholesky(CORRELATION)


def time_grid(times):
    """Return the simulation dates 0 = t_0 < ... < t_N."""
    times = np.array(times, dtype=float, copy=True)
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0
            or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)):
        raise ValueError("times must start at zero and increase to a positive maturity")
    return times


class BergomiPaths:
    """Values of S_t, v_t and the factors X¹_t, X²_t on all paths at time t."""

    def __init__(self, n_paths, seed):
        if not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
            raise ValueError("n_paths must be a positive integer")
        self.stock = np.ones(n_paths)
        self.variance = np.full(n_paths, XI0)
        self._factors = np.zeros((n_paths, 2))
        self._covariance = np.zeros((2, 2))
        self._rng = np.random.default_rng(seed)

    def advance(self, dt, leverage):
        """Advance from t to t + dt using leverage = L(t, S_t) on each path."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        leverage = np.broadcast_to(np.asarray(leverage, dtype=float), self.stock.shape)
        if np.any(~np.isfinite(leverage) | (leverage <= 0)):
            raise ValueError("leverage must be finite and positive on every path")

        draws = self._rng.standard_normal((len(self.stock), 3))
        dw = np.sqrt(dt) * (draws @ CHOLESKY.T)
        vol = leverage * np.sqrt(self.variance)
        self.stock = self.stock * np.exp(vol * dw[:, 2] - 0.5 * vol**2 * dt)

        decay = 1.0 - KAPPA * dt
        self._factors = decay * self._factors + dw[:, :2]
        # Use the covariance of the discretized factors so that E[v_t] = XI0.
        self._covariance = np.outer(decay, decay) * self._covariance + dt * CORRELATION[:2, :2]
        y = self._factors @ WEIGHTS
        var_y = WEIGHTS @ self._covariance @ WEIGHTS
        self.variance = XI0 * np.exp(ETA * y - 0.5 * ETA**2 * var_y)


def simulate(leverage, times, n_paths, seed):
    """For fixed L(t, s), return S[j, i] and v[j, i] at time t_j on path i."""
    times = time_grid(times)
    paths = BergomiPaths(n_paths, seed)
    stock = np.empty((len(times), n_paths))
    variance = np.empty_like(stock)
    stock[0], variance[0] = paths.stock, paths.variance
    for j, dt in enumerate(np.diff(times)):
        paths.advance(dt, leverage(times[j], paths.stock))
        stock[j + 1], variance[j + 1] = paths.stock, paths.variance
    return stock, variance
