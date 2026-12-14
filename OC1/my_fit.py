"""OC1 · Finding a path around obstacles."""

import numpy as np

from time import process_time
# Measure CPU time in seconds.
from oc1 import Problem
# Construct the motion equations, objective and constraints.
from oc1.plotting import plot_path
# Compare the starting path with the last iterate.


N, T = 40, 4.
START, TARGET = (-2., 0.), (2., 0.)
VMAX, AMAX = 2., 2.
CENTERS, RADII = [(0., 0.)], [0.5]
# Choose upper, lower, straight or perturbed. Only perturbed uses SEED.
STARTING_PATH, SEED = "upper", 1
RHO, STEP, STEPS = 5., 0.1, 100


def solve(problem, z, rho, step, steps):
    """Take projected steps for J(z) + ρ ∑ᵢ max(gᵢ(z), 0)."""
    A, b = problem.A, problem.b
    B = np.linalg.solve(A @ A.T, A).T
    for _ in range(steps):
        _, grad = problem.objective(z)
        g, G = problem.inequalities(z)
        z = z - step * (grad + rho * G[g > 0].sum(axis=0))
        z = z - B @ (A @ z - b)
    return z


if __name__ == "__main__":
    problem = Problem(N, T, START, TARGET, VMAX, AMAX, CENTERS, RADII)
    z0 = problem.starting_point(STARTING_PATH, SEED)
    print(f"Starting cost {problem.objective(z0)[0]:.5f}")
    start = process_time()
    z = solve(problem, z0, RHO, STEP, STEPS)
    print(f"CPU time {process_time() - start:.4f} s")

    J, _ = problem.objective(z)
    g, _ = problem.inequalities(z)
    print(f"J = {J:.5f}")
    print(f"Penalty = {RHO * np.maximum(g, 0).sum():.2e}")
    print(f"Maximum equality error {np.max(np.abs(problem.A @ z - problem.b)):.2e}")
    print(f"Maximum inequality violation {max(0., g.max()):.2e}")
    print(f"Minimum clearance {problem.clearance(z):.3e}")
    plot_path(problem, z0, z)
