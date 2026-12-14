"""Fit a neural network trading rule by gradient descent."""

from time import process_time
# Measure CPU time in seconds.

import jax
import jax.numpy as jnp
import numpy as np

from ao_finance.black_scholes import price_paths
# Simulate stock prices at the trading dates.
from ml2 import Model
# Set the option parameters and holding bounds.
from ml2 import hedge
# Return the mean squared payment error and trades.
from ml2 import hedge_and_grad
# Also compute the gradient with respect to theta.
from ml2 import clipped_delta
# Clip u'_k(S_k) to the holding interval.
from ml2.example import plot_history
# Plot the fitting objective against CPU time.
from ml2.example import plot_holdings
# Plot both rules' holdings and portfolio values.


MODEL = Model(S0=100.0, K=100.0, sigma=0.2, T=1.0, N=20, h_min=0.0, h_max=1.0)
KAPPAS = (0.0, 0.001)
N_TRAIN, N_VALIDATION, N_TEST = 8192, 4096, 32768
TRAIN_SEED, VALIDATION_SEED, TEST_SEED = 302, 303, 304
WIDTH, INITIAL_SEED = 8, 301
STEPS = 80
STEP_SIZES = (0.005, 0.02)
PLOT_PATHS = (3, 0)  # Rows of the test sample.


def draw_paths(n, seed):
    return price_paths(MODEL.S0, MODEL.sigma, MODEL.T, MODEL.N, n, seed)


def initial_theta(seed=INITIAL_SEED, width=WIDTH):
    """Return the coefficients of a neural network with four inputs and one hidden layer."""
    if not isinstance(width, int) or width < 1:
        raise ValueError("Use a positive number of hidden units.")
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(width, 4)) / 2
    output = rng.normal(size=width) / np.sqrt(width)
    return np.concatenate((weights.ravel(), np.zeros(width), output, [0.0]))


def holding(theta, k, S, W, previous, model):
    """Return h_theta(t_k, S_k, W_k, h_{k-1}) for each path."""
    width, remainder = divmod(theta.size - 1, 6)
    if width < 1 or remainder:
        raise ValueError("This neural network needs 6 coefficients per hidden unit and one bias.")
    A, b, v, c = jnp.split(theta, [4 * width, 5 * width, 6 * width])
    scale = model.K * model.sigma * np.sqrt(model.T)
    x = jnp.stack((jnp.full_like(S, k / model.N), (S - model.K) / scale, W / scale, previous))
    hidden = jnp.tanh(A.reshape(width, 4) @ x + b[:, None])
    return model.h_min + (model.h_max - model.h_min) * jax.nn.sigmoid(v @ hidden + c[0])


def fit_model(holding, theta0, paths, kappa, alpha, steps=STEPS):
    """Return the fitted coefficients and pairs of f(theta) and elapsed CPU time."""
    theta = theta0.copy()
    history = []
    start = process_time()
    for _ in range(steps):
        (f, _), gradient = hedge_and_grad(holding, theta, paths, kappa, MODEL)
        history.append((float(f), process_time() - start))
        theta -= alpha * np.asarray(gradient)

    f, _ = hedge(holding, theta, paths, kappa, MODEL)
    history.append((float(f), process_time() - start))
    return theta, np.array(history)


def compare(fit_model, holding, theta0):
    """Select the step size on validation paths and compare both rules on test paths."""
    train = draw_paths(N_TRAIN, TRAIN_SEED)
    validation = draw_paths(N_VALIDATION, VALIDATION_SEED)
    test = draw_paths(N_TEST, TEST_SEED)

    # Compile both evaluations before timing the fits.
    hedge(holding, theta0, train, KAPPAS[0], MODEL)[0].block_until_ready()
    hedge_and_grad(holding, theta0, train, KAPPAS[0], MODEL)[1].block_until_ready()

    histories = {}
    for kappa in KAPPAS:
        print(f"Cost rate {kappa:g}")
        fits, errors = {}, {}
        for alpha in STEP_SIZES:
            theta, history = fit_model(holding, theta0.copy(), train, kappa, alpha)
            histories[kappa, alpha] = history
            fits[alpha] = theta
            error, _ = hedge(holding, theta, validation, kappa, MODEL)
            errors[alpha] = float(error)
            print(f"  alpha = {alpha:g}, f: {history[0, 0]:.4f} to {history[-1, 0]:.4f}, "
                  f"CPU time {history[-1, 1]:.3f} s, validation error {errors[alpha]:.4f}")

        best = min(errors, key=errors.get)
        print(f"  Selected alpha = {best:g} on {len(validation)} validation paths")
        print(f"  Evaluation on {len(test)} independent paths")
        strategies = {}
        for label, rule, theta in [("Neural network", holding, fits[best]),
                                   ("Clipped derivative", clipped_delta, None)]:
            error, trades = hedge(rule, theta, test, kappa, MODEL)
            strategies[label] = trades
            cost = np.asarray(trades.costs).mean()
            print(f"  {label}: mean squared payment error {float(error):.4f}, mean cost {cost:.4f}")
        if kappa == KAPPAS[-1]:
            plot_holdings(test, strategies, MODEL, kappa, PLOT_PATHS)

    plot_history(histories, KAPPAS, STEP_SIZES)


if __name__ == "__main__":
    compare(fit_model, holding, initial_theta())
