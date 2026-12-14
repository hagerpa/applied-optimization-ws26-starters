"""Fit m(t, s) = E[v_t | S_t = s] by least squares on simulated paths."""

import numpy as np

from ao_finance.bergomi import XI0
# Initial variance v_0.
from ao_finance.bergomi import BergomiPaths
# Advance S and v by one step.
from ao_finance.bergomi import time_grid
# Check that the dates increase from zero.
from mf2.example import main
# Load the target, fit L and evaluate on independent paths.


# Choose a dataset ("synthetic_moderate", "synthetic_pronounced", "market_1" or "market_2").
CASE = "synthetic_moderate"
N_FIT, N_TEST = 16384, 65536
FIT_SEED, TEST_SEED = 1701, 9092
STEPS = 40      # Time steps per path.
N_BINS = 12     # Stock price intervals per regression.


def fit_bins(stock, variance, n_bins=N_BINS):
    """Return the least-squares predictor of v_t, constant on each interval of S_t."""
    stock = np.asarray(stock, dtype=float)
    variance = np.asarray(variance, dtype=float)
    if stock.ndim != 1 or stock.shape != variance.shape or not stock.size:
        raise ValueError("stock and variance must be nonempty vectors of equal length")
    if np.any(~np.isfinite(stock) | ~np.isfinite(variance) | (stock <= 0) | (variance <= 0)):
        raise ValueError("stock and variance must be finite and positive")
    if not isinstance(n_bins, (int, np.integer)) or not 1 <= n_bins <= len(stock):
        raise ValueError("n_bins must be between one and the number of paths")
    ordered = np.sort(stock)
    cuts = np.arange(1, n_bins) * len(stock) // n_bins
    edges = np.unique(ordered[cuts])
    edges = edges[edges > ordered[0]]
    groups = np.searchsorted(edges, stock, side="right")
    means = np.bincount(groups, weights=variance) / np.bincount(groups)
    return lambda s: means[np.searchsorted(edges, s, side="right")]


def fit_model(sigma_D, times, n_paths, seed, *, fit_mean=fit_bins):
    """Return L = sigma_D / sqrt(m_theta) and the fitted mean m_theta.

    On [t_j, t_{j+1}) use the fit at t_j. At maturity use the last fit.
    """
    times = time_grid(times)
    fits = [lambda s: np.full_like(s, XI0, dtype=float)]

    def mean(t, s):
        if not 0 <= t <= times[-1]:
            raise ValueError("t lies outside the calibration period")
        j = np.searchsorted(times[:-1], t, side="right") - 1
        return fits[j](s)

    def leverage(t, s):
        return sigma_D(t, s) / np.sqrt(mean(t, s))

    paths = BergomiPaths(n_paths, seed)
    for j, dt in enumerate(np.diff(times)):
        if j > 0:
            fits.append(fit_mean(paths.stock, paths.variance))
        paths.advance(dt, leverage(times[j], paths.stock))

    return leverage, mean


if __name__ == "__main__":
    main(fit_model, case=CASE, n_fit=N_FIT, n_test=N_TEST, steps=STEPS,
         fit_seed=FIT_SEED, test_seed=TEST_SEED)
