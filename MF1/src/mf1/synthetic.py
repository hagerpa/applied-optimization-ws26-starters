"""The two noiseless synthetic quote sets for MF1."""

import numpy as np

from .pricing import price


def _interpolated_volatility(t, s):
    """Interpolate log volatility on three times and three log stock prices."""
    log_nodes = np.array([-0.35, 0.0, 0.35])
    time_weight = np.interp(t, [0.0, 0.5, 1.0], [0.0, 1.0, 0.0])
    state_weight = np.interp(np.log(s), log_nodes, np.exp(-(log_nodes / 0.25) ** 2))
    return 0.20 * np.exp(0.15 * time_weight * state_weight)


def _smooth_volatility(t, s):
    """A smooth local volatility function that varies in time and stock price."""
    return 0.20 * np.exp(0.15 * np.sin(2 * np.pi * t) * np.exp(-(np.log(s) / 0.25) ** 2))


SYNTHETIC_CASES = {"synthetic_1": _interpolated_volatility, "synthetic_2": _smooth_volatility}


def synthetic_quotes(case):
    """Return (K, T, bid, ask, sigma_ref) with bid = ask = C(K,T).

    Compute C with sigma_ref on a finer grid than the default pricing grid.
    """
    if case not in SYNTHETIC_CASES:
        raise ValueError(f"Unknown synthetic case {case!r}. Choose from {', '.join(SYNTHETIC_CASES)}.")

    # Use strikes closer to 1 for the shorter maturity.
    strikes = np.r_[np.linspace(0.94, 1.06, 13), np.tile(np.linspace(0.70, 1.30, 13), 4)]
    maturities = np.repeat([30 / 365, 0.25, 0.50, 0.75, 1.0], 13)
    sigma_ref = SYNTHETIC_CASES[case]
    reference = price(sigma_ref, strikes, maturities, space_steps=1024, steps_per_year=256)
    return strikes, maturities, reference.copy(), reference, sigma_ref
