"""Fit a positive leverage function directly to normalized call prices."""

import numpy as np
from scipy.optimize import OptimizeResult
# Store the final iterate, objective value and stopping reason.

from ao_finance.grid import evaluation_grid
# Form the grid of times and stock prices.
from ao_finance.grid import log_differences
# Compute changes in log L between neighboring points.
from mf3 import price
# Estimate call prices and their sampling errors.
from mf3.example import main
# Load the quotes, fit L and evaluate on independent paths.


# Choose "synthetic_moderate" for synthetic prices or "spx" for the supplied SPX quotes.
CASE = "synthetic_moderate"
N_FIT, MAX_DT = 16384, 1 / 48
FIT_SEED, TEST_SEED = 2104, 3104
TEST_PATH_FACTOR = 8      # Multiply N_FIT for evaluation.
TEST_STEP_FACTOR = 4      # Divide MAX_DT for evaluation.

L_MIN, L_MAX = 0.25, 4.0
L_START = 1.0
EPS_C = 2e-4              # Minimum half-spread.
PENALTY_WEIGHT = 1e-3

STEPS = 20
H = 1e-5                  # Finite difference step.
ALPHA = 1.0               # Initial gradient step size.
MAX_TRIALS = 30           # Step sizes tried per iteration.


def leverage(theta, knots):
    """Interpolate log L(t, s) linearly in s and use the nearest endpoint value outside the grid."""
    return lambda t, s: np.exp(np.interp(s, knots, theta))


def projected_gradient(f, x0, bounds, steps=STEPS, h=H, max_trials=MAX_TRIALS, alpha=ALPHA):
    """Approximate the gradient by one-sided differences and project onto the box."""
    lower, upper = bounds
    x = np.array(x0, dtype=float)
    value = f(x)
    for k in range(steps):
        g = np.empty_like(x)
        for i in range(len(x)):
            delta = h if x[i] + h <= upper else -h
            y = x.copy()
            y[i] += delta
            g[i] = (f(y) - value) / delta

        for _ in range(max_trials):
            y = np.clip(x - alpha * g, lower, upper)
            if np.array_equal(y, x):
                return OptimizeResult(x=x, fun=value, nit=k, message="Projection left x unchanged.")
            trial = f(y)
            if trial < value:
                x, value = y, trial
                break
            alpha /= 2
        else:
            return OptimizeResult(x=x, fun=value, nit=k, message="No decrease found.")
    return OptimizeResult(x=x, fun=value, nit=steps, message=f"Completed {steps} steps.")


def fit_model(quotes, n_paths, max_dt, seed, *, eps_C=EPS_C, penalty_weight=PENALTY_WEIGHT):
    """Fit the three values of log L by bounded nonlinear least squares."""
    if not np.isfinite(eps_C) or eps_C <= 0 or not np.isfinite(penalty_weight) or penalty_weight < 0:
        raise ValueError("Use a positive spread floor and a nonnegative penalty weight.")
    K, T, bid, ask = quotes
    times, states = evaluation_grid(K, T)
    knots = [states[0], states[np.argmin(abs(states - 1))], states[-1]]
    mid = (bid + ask) / 2
    scale = np.maximum((ask - bid) / 2, eps_C)
    pricing_calls = 0

    def residuals(theta):
        nonlocal pricing_calls
        L = leverage(theta, knots)
        prices, _ = price(L, K, T, n_paths, max_dt, seed)
        pricing_calls += 1
        time_changes, stock_changes = log_differences(L, times, states)
        return np.concatenate((
            (prices - mid) / (np.sqrt(len(K)) * scale),
            np.sqrt(penalty_weight) * time_changes.ravel(),
            np.sqrt(penalty_weight) * stock_changes.ravel(),
        ))

    def objective(theta):
        r = residuals(theta)
        return r @ r

    theta0 = np.full(len(knots), np.log(L_START))
    bounds = np.log([L_MIN, L_MAX])
    fit = projected_gradient(objective, theta0, bounds)
    fit.pricing_calls = pricing_calls
    return fit, leverage(fit.x, knots)


if __name__ == "__main__":
    main(fit_model, case=CASE, n_fit=N_FIT, max_dt=MAX_DT,
         fit_seed=FIT_SEED, test_seed=TEST_SEED,
         test_path_factor=TEST_PATH_FACTOR, test_step_factor=TEST_STEP_FACTOR)
