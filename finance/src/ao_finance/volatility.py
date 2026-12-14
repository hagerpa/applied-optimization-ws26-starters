"""Local volatility tables and synthetic mixtures of lognormal distributions."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import expit


# Each triple specifies the first weight and the two Black volatilities.
MIXTURES = {
    "synthetic_moderate": (0.7, 0.16, 0.32),
    "synthetic_pronounced": (0.5, 0.12, 0.32),
}


def reference_grid():
    """Return eleven strikes at each of two maturities, 30 days and six months."""
    n = 11
    K = np.concatenate((np.linspace(0.94, 1.06, n), np.linspace(0.8, 1.2, n)))
    return K, np.repeat([30 / 365, 0.5], n)


def _coordinates(t, s):
    t, s = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(s, dtype=float))
    if not np.all(np.isfinite(t) & (t >= 0) & np.isfinite(s) & (s > 0)):
        raise ValueError("Local volatility requires finite t >= 0 and s > 0.")
    return t, np.log(s)


def mixture_target(case):
    """Return sigma_D and call prices for a mixture of two lognormal distributions.

    If p_i is the density of S_t in component i, average the two variances
    with weights proportional to weight * p_1(t, s) and (1 - weight) * p_2(t, s).
    """
    weight, vol1, vol2 = MIXTURES[case]
    variances = np.square([vol1, vol2])

    def sigma_D(t, s):
        t, x = _coordinates(t, s)
        # At t = 0 use the limit of (log s)² / t as t decreases to zero.
        with np.errstate(over="ignore"):
            x2_over_t = np.divide(x**2, t, out=np.where(x == 0, 0.0, np.inf), where=t > 0)
        log_ratio = (np.log(weight * vol2 / ((1 - weight) * vol1))
                     - 0.5 * (1 / variances[0] - 1 / variances[1]) * x2_over_t
                     - (variances[0] - variances[1]) * t / 8)
        return np.sqrt(variances[1] + expit(log_ratio) * (variances[0] - variances[1]))

    from locsvol.pricing import black_price

    K, T = reference_grid()
    prices = sum(mass * np.asarray(black_price(vol**2 * T, np.log(K), True))
                 for mass, vol in ((weight, vol1), (1 - weight, vol2)))
    return sigma_D, K, T, prices


def tabulated_volatility(times, log_states, volatility, *, increasing=False):
    """Interpolate sigma(t,s) in (t, log s) and use the boundary values outside the grid."""
    times = np.asarray(times, dtype=float)
    log_states = np.asarray(log_states, dtype=float)
    volatility = np.asarray(volatility, dtype=float)
    for axis in (times, log_states):
        if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
            raise ValueError("The grid requires finite, nonempty coordinate vectors.")
        if increasing and (axis.size < 2 or not np.all(np.diff(axis) > 0)):
            raise ValueError("The market table needs two increasing coordinate axes.")
    if volatility.shape != (times.size, log_states.size):
        raise ValueError("The table needs one row per time and one column per log price.")
    if not np.all(np.isfinite(volatility) & (volatility > 0)):
        raise ValueError("Local volatilities must be finite and positive.")
    interpolate = RegularGridInterpolator((times, log_states), volatility)
    times, log_states = interpolate.grid

    def sigma(t, s):
        t, x = _coordinates(t, s)
        return interpolate((np.clip(t, times[0], times[-1]),
                            np.clip(x, log_states[0], log_states[-1])))

    return sigma
