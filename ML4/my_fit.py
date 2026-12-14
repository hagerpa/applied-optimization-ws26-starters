"""ML4. Fit a kernel classifier by projected gradient ascent."""

import numpy as np

from time import perf_counter
# Measure elapsed time in seconds.
from ml4 import load_data
# Load the fitting, validation and test observations.
from ml4 import kernel
# Evaluate the Gaussian kernel between two sets of points.
from ml4 import gradient
# Compute ∇D(μ).
from ml4 import project
# Project onto M.
from ml4 import recover
# Compute α and b from μ.
from ml4 import primal
# Evaluate f(α,b).
from ml4 import dual
# Evaluate D(μ) for feasible μ.
from ml4.plotting import plot_gap
# Plot the duality gap against elapsed time.


FEATURES = [0, 1]  # Variance and skewness.
SIGMA, LAM = 1., 0.01
TOL = 1e-4
CHECK_EVERY = 20
MAX_STEPS = 10000


def fit(X, y, sigma, lam):
    """Maximize D from μ = 0 and record the time and gap every CHECK_EVERY steps."""
    if lam <= 0:
        raise ValueError("λ must be positive.")
    start = perf_counter()
    K = kernel(X, sigma)
    step = lam / K.sum(axis=1).max()
    mu = np.zeros(len(y))
    history = []

    for k in range(MAX_STEPS + 1):
        if k > 0:
            mu = project(mu + step * gradient(K, y, lam, mu), y)
        if k % CHECK_EVERY == 0 or k == MAX_STEPS:
            alpha, b = recover(K, y, lam, mu)
            gap = primal(K, y, lam, alpha, b) - dual(K, y, lam, mu)
            history.append((perf_counter() - start, gap))
            if gap <= TOL:
                return alpha, b, k, np.array(history)
    raise RuntimeError(f"Duality gap {gap:.2g} still exceeds {TOL}.")


def predict(X, sigma, alpha, b, Z):
    """Predict the labels of Z using the fit at X."""
    return np.where(kernel(Z, sigma, X) @ alpha + b >= 0, 1, -1)


if __name__ == "__main__":
    (X, y), (X_val, y_val), _ = load_data()
    X, X_val = X[:, FEATURES], X_val[:, FEATURES]
    alpha, b, steps, history = fit(X, y, SIGMA, LAM)
    labels = predict(X, SIGMA, alpha, b, X_val)
    print(f"{steps} steps in {history[-1, 0]:.3f} s, gap {history[-1, 1]:.3g}")
    print(f"Validation error {np.mean(labels != y_val):.2%}")
    plot_gap(history, TOL)
