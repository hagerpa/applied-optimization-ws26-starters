"""IP1. Recover a signal by proximal gradient."""

import numpy as np

from time import process_time
# Measure CPU time in seconds.
from ip1 import generate
# Draw the signal and the observations.
from ip1 import objective
# Evaluate F_lambda at one coefficient vector.
from ip1 import reference
# Bound the minimum of F_lambda.
from ip1.plotting import plot_results
# Show the reconstruction and the objective values during the fit.


D, N, S = 256, 128, 8
SIGMA, SEED = 0.02, 3101
LAMBDA_FRACTION = 0.05
STEP = N / 2
STEPS = 80
ZERO_TOL = 1e-9
SHOW = 48  # Number of points in the signal plot.


def fit(A, y, lam, step, steps):
    """Return β₀,…,βₖ and the elapsed CPU time at each iteration."""
    betas = np.zeros((steps + 1, A.shape[1]))
    seconds = np.zeros(steps + 1)
    start = process_time()
    for k in range(steps):
        grad = A.T @ (A @ betas[k] - y) / len(y)
        z = betas[k] - step * grad
        betas[k + 1] = np.sign(z) * np.maximum(np.abs(z) - step * lam, 0)
        seconds[k + 1] = process_time() - start
    return betas, seconds


if __name__ == "__main__":
    U, A, y, J, beta_star, x_star = generate(D, N, S, SIGMA, SEED)
    lam_max = np.linalg.norm(A.T @ y, np.inf) / N
    lam = LAMBDA_FRACTION * lam_max
    betas, seconds = fit(A, y, lam, STEP, STEPS)

    lower, bound = reference(A, y, lam)
    values = np.array([objective(A, y, lam, b) for b in betas])
    beta = betas[-1]
    error = U @ beta - x_star
    missing = np.setdiff1d(np.arange(D), J)
    print(f"Reference value {lower:.12g}, error bound {bound:.2g}")
    print(f"Fitted objective {values[-1]:.12g}, CPU time {seconds[-1]:.6g} s")
    print(f"Fitting error {np.linalg.norm(A @ beta - y):.5f}")
    print(f"Nonzero coefficients {np.count_nonzero(np.abs(beta) > ZERO_TOL)}")
    print(f"Relative reconstruction error {np.linalg.norm(error) / np.linalg.norm(x_star):.2%}")
    print(f"Root mean squared error at unobserved points {np.sqrt(np.mean(error[missing]**2)):.5f}")
    plot_results(U, beta, y, J, beta_star, x_star, seconds, values - lower, bound, SHOW)
