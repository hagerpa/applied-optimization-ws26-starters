"""Normalized call prices with initial stock price 1 and zero interest."""

import numpy as np


def implied_volatility(prices, K, T):
    """Return the Black volatility in [0, 5] for each normalized call price.

    Inputs broadcast together. At T > 0, the intrinsic value gives zero
    volatility. An expired option or a price outside the range gives NaN.
    """
    from locsvol.pricing import implied_volatility as black_implied_volatility

    calls = np.asarray(prices, dtype=float)
    strikes = np.asarray(K, dtype=float)
    # For K < 1, put-call parity gives the put price C - (1 - K).
    time_value = calls - np.maximum(1 - strikes, 0)
    maximum = 5.0
    tolerance = 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        # Allow one solver tolerance for roundoff in prices at the upper endpoint.
        vols = black_implied_volatility(time_value, T, np.log(strikes), is_call=strikes >= 1,
                                        maximum_volatility=maximum + tolerance,
                                        volatility_tolerance=tolerance)
    result = np.where(calls < 1, np.minimum(vols, maximum), np.nan)
    return result[()] if result.ndim == 0 else result


def call_estimates(terminal, strikes):
    """Estimate C_L(K, T) and its sampling standard error for fixed L and time grid.

    Since E[S_T] = 1, C_L(K, T) = 1 - E[min(S_T, K)]. The minimum is bounded.
    """
    terminal = np.asarray(terminal, dtype=float)
    if terminal.ndim != 1 or len(terminal) < 2:
        raise ValueError("Use at least two evaluation paths for a standard error.")
    if not np.all(np.isfinite(terminal) & (terminal >= 0)):
        raise ValueError("Terminal stock prices must be finite and nonnegative.")
    capped = np.minimum(terminal[:, None], strikes)
    return 1 - capped.mean(axis=0), capped.std(axis=0, ddof=1) / np.sqrt(len(terminal))
