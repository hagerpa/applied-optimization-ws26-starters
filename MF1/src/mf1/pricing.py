"""Normalized European calls with initial stock price 1 and zero interest."""

import numpy as np
from scipy.linalg import solve_banded

from ao_finance.grid import volatility_values
from ao_finance.pricing import implied_volatility

__all__ = ["implied_volatility", "price"]


def price(sigma, K, T, *, space_steps=512, steps_per_year=128, log_width=None):
    """Return E[max(S(T) - K, 0)] under dS = S sigma(t,S) dB, S(0) = 1.

    K > 0 and T >= 0 broadcast together. One forward solve prices them all.
    At each time, sigma(t,s) can return a constant or one value per stock
    price. Set sigma.breakpoints to any known jump times of sigma.

    Increase space_steps and steps_per_year to refine the grid. log_width
    sets the log-strike interval [-log_width, log_width].
    """
    strikes, maturities = np.broadcast_arrays(np.asarray(K, float), np.asarray(T, float))
    if not np.all(np.isfinite(strikes) & (strikes > 0)):
        raise ValueError("K must contain finite positive normalized strikes")
    if not np.all(np.isfinite(maturities) & (maturities >= 0)):
        raise ValueError("T must contain finite nonnegative maturities")
    if not isinstance(space_steps, (int, np.integer)) or space_steps < 4:
        raise ValueError("space_steps must be an integer of at least four")
    if not isinstance(steps_per_year, (int, np.integer)) or steps_per_year < 1:
        raise ValueError("steps_per_year must be a positive integer")

    result = np.array(np.maximum(1 - strikes, 0))
    if not np.any(maturities > 0):
        return result[()] if result.ndim == 0 else result

    horizon = maturities.max()
    outer_strike = np.max(np.abs(np.log(strikes)))
    if log_width is None:
        log_width = max(4.0, 4 * np.sqrt(horizon), outer_strike + 1)
    if not np.isfinite(log_width) or log_width <= outer_strike:
        raise ValueError("log_width must be finite and enclose all log strikes")

    half_steps = (space_steps + 1) // 2
    position = np.arange(-half_steps, half_steps + 1) / half_steps
    # A uniform grid in this coordinate puts strike 1 exactly on the grid.
    stretch = 0.15
    grid = np.exp(stretch * np.sinh(np.arcsinh(log_width / stretch) * position))
    stocks = grid[1:-1]
    gaps = np.diff(grid)
    left, right = gaps[:-1], gaps[1:]
    lower = stocks**2 / (left * (left + right))
    upper = stocks**2 / (right * (left + right))
    atm = half_steps - 1
    time_value = np.zeros_like(grid)

    # The forward equation is dC/dT = (K sigma)^2 (d²C/dK²)/2.
    # Solve for C - max(1-K, 0) with zero boundary values. The kink at K=1
    # contributes the source term in rhs[atm].
    def advance(start, end, implicit_weight):
        dt = end - start
        vol = volatility_values(sigma, (start + end) / 2, stocks)
        variance_dt = vol**2 * dt
        lo, hi = variance_dt * lower, variance_dt * upper
        current = time_value[1:-1]
        rhs = current + (1 - implicit_weight) * (
            lo * (time_value[:-2] - current) + hi * (time_value[2:] - current)
        )
        rhs[atm] += variance_dt[atm] / (left[atm] + right[atm])
        bands = np.zeros((3, len(stocks)))
        bands[0, 1:] = -implicit_weight * hi[:-1]
        bands[1] = 1 + implicit_weight * (lo + hi)
        bands[2, :-1] = -implicit_weight * lo[1:]
        current[:] = solve_banded((1, 1), bands, rhs, check_finite=False)

    # Shorter initial steps resolve the kink of the payoff at strike 1.
    dates = np.unique(maturities[maturities > 0])
    root_time_scale = 2 * steps_per_year * max(1.0, np.sqrt(horizon))
    root_time = np.arange(1, np.ceil(root_time_scale * np.sqrt(horizon))) / root_time_scale
    breaks = np.asarray(getattr(sigma, "breakpoints", ()), dtype=float)
    if breaks.ndim > 1 or not np.all(np.isfinite(breaks)):
        raise ValueError("sigma.breakpoints must contain finite times")
    times = np.union1d(root_time**2, np.r_[dates, breaks[(breaks > 0) & (breaks < horizon)]])
    start = 0.0
    next_date = 0
    for end in times:
        if start == 0:
            # Two implicit Euler half steps, then Crank–Nicolson.
            advance(start, end / 2, 1.0)
            advance(end / 2, end, 1.0)
        else:
            advance(start, end, 0.5)
        if next_date < len(dates) and end == dates[next_date]:
            mask = maturities == end
            result[mask] += np.interp(strikes[mask], grid, time_value)
            next_date += 1
        start = end
    return result[()] if result.ndim == 0 else result
