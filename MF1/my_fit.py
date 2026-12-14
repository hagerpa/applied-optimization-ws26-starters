"""Fit local volatility as a function of stock price and plot the implied volatilities."""

import argparse
from time import perf_counter
# Measure elapsed time in seconds.

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import LinearConstraint
# Bound log volatility at the endpoints.
from scipy.optimize import minimize
# Minimize the objective subject to the bounds.

from ao_finance.grid import evaluation_grid
# Build the time and stock price grid.
from ao_finance.grid import roughness
# Sum squared changes in log volatility.
from ao_finance.pricing import implied_volatility
# Convert call prices to implied volatilities.
from mf1 import load_quotes
# Load quotes and their reference volatility.
from mf1 import price
# Compute call prices for a given volatility function.


# Fit both synthetic cases by default. Use --market for the two sets of SPX quotes.
MARKET_CASES = ("market_1", "market_2")
SYNTHETIC_CASES = ("synthetic_1", "synthetic_2")
SIGMA_MIN, SIGMA_MAX = 0.05, 1.0
EPS_C = 1e-4  # minimum half-spread in normalized price units
PENALTY_WEIGHT = 1e-3
THETA0 = (np.log(0.20), 0.0)  # initial (log v, b)
TARGET_MATURITIES = (30 / 365, 0.75)  # years


def load_cases(cases):
    """Use all strikes and maturities from both datasets for the common grid."""
    quote_sets = [load_quotes(case) for case in cases]
    K = np.concatenate([quotes[0] for quotes in quote_sets])
    T = np.concatenate([quotes[1] for quotes in quote_sets])
    return quote_sets, evaluation_grid(K, T)


def local_volatility(theta):
    """Return sigma(t, s) = v s^b for theta = (log v, b)."""
    log_v, b = theta
    return lambda t, s: np.exp(log_v + b * np.log(s))


def fit_model(quotes, grid=None, *, eps_C=EPS_C, penalty_weight=PENALTY_WEIGHT):
    """Minimize the scaled pricing loss plus the grid penalty and return the fit and sigma."""
    K, T, bid, ask, _ = quotes
    if grid is None:
        grid = evaluation_grid(K, T)
    times, states = grid

    # At the two endpoints, log(sigma) equals log(v) + b * log(s).
    endpoints = [[1, np.log(states[0])], [1, np.log(states[-1])]]
    constraint = LinearConstraint(endpoints, np.log(SIGMA_MIN), np.log(SIGMA_MAX))
    mid = (bid + ask) / 2
    scale = np.maximum((ask - bid) / 2, eps_C)

    pricing_calls = 0

    def objective(theta):
        nonlocal pricing_calls
        sigma = local_volatility(theta)
        pricing_calls += 1
        errors = (price(sigma, K, T) - mid) / scale
        return np.mean(errors ** 2) + penalty_weight * roughness(sigma, times, states)

    fit = minimize(objective, x0=THETA0, method="SLSQP", constraints=[constraint])
    fit.pricing_calls = pricing_calls
    return fit, local_volatility(fit.x)


def plot_smile(ax, case, quotes, sigma_fit, target_T=TARGET_MATURITIES[-1]):
    """Compare implied volatilities at the quoted maturity closest to target_T."""
    K, T, bid, ask, sigma_ref = quotes
    maturity = T[np.argmin(np.abs(T - target_T))]
    rows = np.flatnonzero(T == maturity)
    rows = rows[np.argsort(K[rows])]
    strikes, times = K[rows], T[rows]

    def iv(prices):
        return 100 * implied_volatility(prices, strikes, times)

    if case in SYNTHETIC_CASES:
        ax.plot(strikes, iv(bid[rows]), "o-", color="#155476", markersize=4, label="Synthetic quotes")
    else:
        low, high = iv(bid[rows]), iv(ask[rows])
        mid = iv((bid[rows] + ask[rows]) / 2)
        ax.errorbar(strikes, mid, yerr=[mid - low, high - mid], fmt="k.", markersize=1.5,
                    ecolor="teal", elinewidth=0.8, capsize=1.6, capthick=0.8,
                    label="Quote midpoint and bid–ask", zorder=3)
        ax.plot(strikes, iv(price(sigma_ref, strikes, times)), label="Benchmark")
    ax.plot(strikes, iv(price(sigma_fit, strikes, times)), color="#c35919", label="Fitted model")
    ax.set(title=f"{case} · {round(365 * maturity)} days to maturity", xlabel="Normalized strike")


def compare(cases, figure_path):
    """Fit each dataset on the common grid and compare prices at two maturities."""
    quote_sets, grid = load_cases(cases)
    fig, axes = plt.subplots(len(TARGET_MATURITIES), len(quote_sets), squeeze=False,
                             sharex="row", sharey="row", figsize=(10, 7), layout="constrained")
    for case, quotes, column in zip(cases, quote_sets, axes.T):
        start = perf_counter()
        fit, sigma_fit = fit_model(quotes, grid)
        seconds = perf_counter() - start
        if not fit.success:
            raise RuntimeError(fit.message)
        # A least-squares solver returns the residual vector in fit.fun.
        value = fit.fun if np.ndim(fit.fun) == 0 else np.sum(fit.fun ** 2)
        print(f"{case}: theta={fit.x}, objective {value:.3f}, "
              f"{fit.pricing_calls} pricing calls in {seconds:.2f} s")
        for ax, target_T in zip(column, TARGET_MATURITIES):
            plot_smile(ax, case, quotes, sigma_fit, target_T)
    for ax in axes[:, 0]:
        ax.set_ylabel("Implied volatility (%)")
    axes[0, 0].legend()
    fig.savefig(figure_path, dpi=180)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--market", action="store_true", help="fit both sets of SPX quotes in data/")
    cases.add_argument("--synthetic", action="store_true", help="fit both synthetic cases (default)")
    args = parser.parse_args()
    if args.market:
        compare(MARKET_CASES, "market-implied-volatility.png")
    else:
        compare(SYNTHETIC_CASES, "synthetic-implied-volatility.png")
