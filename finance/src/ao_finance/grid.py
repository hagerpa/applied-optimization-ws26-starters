"""Grids for bounds and penalties on positive functions of time and stock price."""

import numpy as np


def volatility_values(sigma, t, stocks):
    """Evaluate the positive function sigma(t, s) at all stock prices in one row."""
    stocks = np.asarray(stocks, dtype=float)
    try:
        values = sigma(t, stocks)
    except (TypeError, ValueError):
        # Scalar-only functions accept one stock price at a time.
        values = [sigma(t, float(stock)) for stock in stocks]
    values = np.broadcast_to(np.asarray(values, dtype=float), stocks.shape)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"sigma must be finite and positive on the stock-price grid at t={t:g}")
    return values


def evaluation_grid(K, T):
    """Return the sorted distinct times in {0} ∪ T and states in K as two axes."""
    strikes = np.asarray(K, dtype=float)
    maturities = np.asarray(T, dtype=float)
    if not strikes.size or not np.all(np.isfinite(strikes) & (strikes > 0)):
        raise ValueError("Strikes must be finite and positive, with at least one observation.")
    if not maturities.size or not np.all(np.isfinite(maturities) & (maturities >= 0)):
        raise ValueError("Maturities must be finite and nonnegative, with at least one observation.")
    return np.union1d(0.0, maturities), np.unique(strikes)


def volatility_grid(sigma, times, states):
    """Evaluate sigma with one row per time and one column per stock price."""
    times, states = np.asarray(times, dtype=float), np.asarray(states, dtype=float)
    if times.ndim != 1 or states.ndim != 1 or not times.size or not states.size:
        raise ValueError("Pass the two nonempty axes returned by evaluation_grid.")
    if np.any(~np.isfinite(times) | (times < 0)) or np.any(~np.isfinite(states) | (states <= 0)):
        raise ValueError("The grid requires finite times t >= 0 and stock prices s > 0.")
    values = np.empty((len(times), len(states)))
    for i, t in enumerate(times):
        values[i] = volatility_values(sigma, t, states)
    return values


def log_differences(sigma, times, states):
    """Return differences of log sigma on consecutive times and consecutive stock prices."""
    log_vol = np.log(volatility_grid(sigma, times, states))
    return np.diff(log_vol, axis=0), np.diff(log_vol, axis=1)


def roughness(sigma, times, states):
    """Sum squared changes in log volatility between neighboring grid points."""
    time_changes, stock_changes = log_differences(sigma, times, states)
    return float(np.sum(time_changes ** 2) + np.sum(stock_changes ** 2))
