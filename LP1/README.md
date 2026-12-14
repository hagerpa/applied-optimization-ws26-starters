# LP1 · Minimum-cost flow with changing capacity

[LP1 project description (PDF)](project_LP1.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install LP1. Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c lp1-yourname
cd LP1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `LP1/` and activate `.venv` again.

## A basic solution using a primal–dual method

In [my_fit.py](my_fit.py) we use the primal–dual hybrid gradient method (PDHG). We introduce multipliers $`\pi`$ for $`Bx=b`$ and keep the bounds $`0\leq x\leq u`$. This gives the Lagrangian

```math
L(x,\pi)=c^\top x+\pi^\top(b-Bx).
```

We take a gradient descent step in $`x`$ and project the result onto $`[0,u]`$ using `np.clip`. For the ascent step in $`\pi`$, we evaluate $`b-Bx`$ at `2 * x_new - x`. After each block of 500 steps we restart from the average of the pairs $`(x,\pi)`$ in that block.

For a given $`\pi`$, the smallest nonnegative $`\mu`$ satisfying the dual inequalities is $`\mu=(B^\top\pi-c)_+`$. We stop when both the largest absolute entry of $`Bx-b`$ and the absolute difference between the primal and dual objective values are at most `TOL`.

```python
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
```

From `LP1/`, run `python my_fit.py`. For each increase in $`p`$, the first run starts from the supplied flow `net.x0` and $`\pi=0`$. The second starts from the preceding $`(x,\pi)`$, with $`x`$ projected onto the new bounds. This is the *warm start*.

| $`p`$ | $`c^\top x`$ | Direct flow | Steps from scratch | Steps with a warm start |
|---:|---:|---:|---:|---:|
| 0 | 1009 | 6 | 4000 | — |
| 0.05 | 1090 | 7 | 4500 | 4000 |
| 0.10 | 1090 | 7 | 5000 | 500 |

**Changing one capacity.** At $`p=0`$, the edge from vertex 10 to vertex 14 has capacity $`u_{34}=9`$. The multiplier $`\mu_{34}\approx 1.25`$ predicts a cost increase of about 1.25 if we reduce $`u_{34}`$ by one unit. Solving again gives an increase of 2.

![Optimal flows for capacities 9 and 4 on the purple edge from vertex 10 to vertex 14. The minimum cost rises from 1009 to 1269.](flow.png)

The numbers on the arrows are the flows $`x_e`$. We draw the same source $`s`$ on both sides. Reducing $`u_{34}`$ to 4 sends three more units directly from $`s`$ to vertex 14. At $`c_{\mathrm{dir}}=100`$ this costs an additional 300, while the cost on the grid falls by 40.

## What to improve

**Develop or replace the solver.** In [my_fit.py](my_fit.py), modify the primal–dual iteration in `solve` or replace it with an LP solver of your choice. Compare your method with the example on the same networks, both from scratch and with a warm start.

```python
def solve(B, b, c, u, x, pi):
```

The arguments $`x`$ and $`\pi`$ are starting values. The function returns the computed $`x,\pi,\mu`$ and the iteration count. If your method uses different information for a warm start, adapt what you return and pass on to the next call.

```python
        cold_x, _, _, cold_steps = solve(B, b, c, closed.u, x0, pi0)
        t1 = process_time()
        previous_x, previous_pi, _, warm_steps = solve(
            B, b, c, closed.u, previous_x, previous_pi)
```

Explain how your method works and when it stops. Compare CPU times at the same tolerances for constraint violations and the duality gap. To try the larger grids in [LP1, *Data and starting point*](project_LP1.pdf), change `R`.

```python
R = 4
SEED = 700 + R
```

If you develop the iteration further, you could try different step sizes $`\tau`$ and $`\sigma`$ for the two updates. For example, doubling the first step size and halving the second preserves the condition $`\tau\sigma\lVert B\rVert_2^2<1`$.

```python
            x_new = np.clip(x + step * (BT @ pi - c), 0, u)
            pi = pi + step * (b - B @ (2 * x_new - x))
```

**Investigate the prediction.** Two solvers can give the same minimum cost and different optimal multipliers. For any optimal multiplier $`\mu_e`$, the prediction $`-\mu_e\Delta u_e`$ is a lower bound on the change in minimum cost. Try different edges and capacity changes to see when this bound is attained.

```python
EDGE = 34  # From vertex 10 to vertex 14 when R = 4.
DELTA_U = (-1., -5.)
```

Choose $`e`$ from `net.grid` and use $`\Delta u_e\geq-u_e`$. You could plot these two values against $`\Delta u_e`$.

```python
        predicted = -mu[EDGE] * delta
        actual = c @ (changed_x - x)
```

## Committing your work

From `LP1/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare LP1 solvers and capacity changes"
```

To share your commits on your fork, run `git push -u origin HEAD`.
