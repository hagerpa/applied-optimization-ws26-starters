"""Cost, objective and constraint errors in OT1."""

import numpy as np


def cost(x, y):
    """Return Cᵢⱼ = ‖xᵢ − yⱼ‖²."""
    return ((x[:, None] - y[None, :])**2).sum(axis=2)


def objective(P, a, b, C, epsilon):
    """Evaluate f_ε(P), with 0 log 0 = 0, also before the sums match a and b."""
    if np.any(P < 0):
        raise ValueError("Transport shares must be nonnegative.")
    reference = np.outer(a, b)
    positive = P > 0
    log_ratio = np.log(P[positive]) - np.log(reference[positive])
    divergence = P[positive] @ log_ratio - P.sum() + reference.sum()
    return (P * C).sum() + epsilon * divergence


def errors(P, a, b):
    """Return the largest absolute errors in the row sums and the column sums."""
    return np.max(np.abs(P.sum(axis=1) - a)), np.max(np.abs(P.sum(axis=0) - b))
