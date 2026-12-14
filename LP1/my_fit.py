"""LP1. Minimum-cost flow by a primal–dual iteration."""

import numpy as np

from time import process_time
# Measure CPU time in seconds.
from lp1 import grid
# Generate B, b, c, u and a feasible initial flow.
from lp1.example import plot_flows
# Show the flows before and after the last capacity change.


R = 4
SEED = 700 + R
D0, C_DIR = 10, 100
CLOSURES = (0.05, 0.10)
EDGE = 34  # From vertex 10 to vertex 14 when R = 4.
DELTA_U = (-1., -5.)
BLOCK = 500
MAX_BLOCKS = 250
TOL = 1e-8


def solve(B, b, c, u, x, pi):
    """Minimize cᵀx subject to Bx = b and 0 ≤ x ≤ u, starting from x and π."""
    if np.any(u < 0):
        raise ValueError("Capacities must be nonnegative.")
    BT = B.T
    max_degree = abs(B).sum(axis=1).max()
    # Each column of B has a +1 and a −1, so ||B||₂² ≤ 2 max_degree.
    step = 1 / np.sqrt(1 + 2 * max_degree)
    x = np.clip(x, 0., u)

    for k in range(1, MAX_BLOCKS + 1):
        sum_x, sum_pi = np.zeros(x.shape), np.zeros(pi.shape)
        for _ in range(BLOCK):
            x_new = np.clip(x + step * (BT @ pi - c), 0, u)
            pi = pi + step * (b - B @ (2 * x_new - x))
            x = x_new
            sum_x += x
            sum_pi += pi

        # Restart from the mean of the last BLOCK iterates.
        x, pi = sum_x / BLOCK, sum_pi / BLOCK
        mu = np.maximum(BT @ pi - c, 0)
        gap = c @ x - (b @ pi - u @ mu)
        if np.max(np.abs(B @ x - b)) <= TOL and abs(gap) <= TOL:
            return x, pi, mu, k * BLOCK
    raise RuntimeError("The balance error or the duality gap still exceeds TOL.")


if __name__ == "__main__":
    net = grid(R, 0, D0, C_DIR, SEED)
    B, b, c, u = net.B, net.b, net.c, net.u
    x0, pi0 = net.x0, np.zeros_like(b)
    x, pi, mu, steps = solve(B, b, c, u, x0, pi0)
    print(f"p = 0, cost {c @ x:.6f}, direct flow {x[net.direct].sum():.6f}, {steps} steps")

    previous_x, previous_pi = x, pi
    for p in CLOSURES:
        closed = grid(R, p, D0, C_DIR, SEED)
        t0 = process_time()
        cold_x, _, _, cold_steps = solve(B, b, c, closed.u, x0, pi0)
        t1 = process_time()
        previous_x, previous_pi, _, warm_steps = solve(
            B, b, c, closed.u, previous_x, previous_pi)
        t2 = process_time()
        print(f"p = {p}, cost {c @ cold_x:.6f}, direct flow {cold_x[net.direct].sum():.6f}, "
              f"from scratch {cold_steps} steps in {t1 - t0:.4f} s, "
              f"warm start {warm_steps} steps in {t2 - t1:.4f} s")

    if EDGE not in net.grid:
        raise ValueError("Choose an edge in net.grid.")
    print(f"Edge {EDGE}, capacity {u[EDGE]:g}, multiplier {mu[EDGE]:.5f}")
    for delta in DELTA_U:
        changed_u = u.copy()
        changed_u[EDGE] += delta
        changed_x, _, _, _ = solve(B, b, c, changed_u, x, pi)
        predicted = -mu[EDGE] * delta
        actual = c @ (changed_x - x)
        print(f"Capacity {changed_u[EDGE]:g}, predicted change {predicted:.5f}, "
              f"actual change {actual:.5f}")

    if len(DELTA_U):
        plot_flows(net, EDGE, x, changed_x, changed_u[EDGE], TOL)
