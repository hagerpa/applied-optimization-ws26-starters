"""OT1 · Estimating a rainfall image by optimal transport."""

import numpy as np

from time import process_time
# Measure CPU time in seconds.
from ot1 import load_data
# Load the endpoint weights and centers and the observed middle image.
from ot1 import cost
# Compute the squared distances between cell centers.
from ot1 import errors
# Find the largest absolute row and column errors.
from ot1 import objective
# Evaluate the regularized transport cost.
from ot1 import midpoint
# Place each share halfway between its two cells.
from ot1.plotting import plot_images
# Show the estimate beside the three radar images.


R, EPSILON = 16, 0.02
TOL, MAX_STEPS = 1e-6, 10000


def sinkhorn(a, b, C, epsilon, tol, max_steps):
    """Scale rows and columns until both errors are at most tol."""
    if epsilon <= 0:
        raise ValueError("Choose ε > 0.")
    P = np.outer(a, b) * np.exp(-C / epsilon)
    if np.any(P == 0):
        raise FloatingPointError("Some entries of K rounded to zero. Use logarithms or increase ε.")
    for k in range(1, max_steps + 1):
        P *= (a / P.sum(axis=1))[:, None]
        P *= b / P.sum(axis=0)
        if max(errors(P, a, b)) <= tol:
            return P, k
    raise RuntimeError(f"Tolerance {tol:g} not reached in {max_steps} steps.")


if __name__ == "__main__":
    a, b, x, y, c = load_data(R)
    start = process_time()
    C = cost(x, y)
    P, steps = sinkhorn(a, b, C, EPSILON, TOL, MAX_STEPS)
    print(f"{steps} steps in {process_time() - start:.4f} s of CPU time")

    row, col = errors(P, a, b)
    print(f"Row error {row:.2e}, column error {col:.2e}")
    print(f"Objective {objective(P, a, b, C, EPSILON):.8f}")
    estimate = midpoint(P, x, y, R)
    print(f"Image error {np.abs(estimate - c).sum():.5f}")
    plot_images(R, estimate)
