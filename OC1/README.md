# OC1 · Finding a path around obstacles

[OC1 project description (PDF)](project_OC1.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install OC1. Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c oc1-yourname
cd OC1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `OC1/` and activate `.venv` again.

## A basic solution using a penalty

In [my_fit.py](my_fit.py) we start from the upper path shown in OC1. The [code](src/oc1/model.py) writes the motion equations and endpoint conditions as $`Az=b`$. The entries of $`g(z)`$ are $`\|v_k\|_2^2-v_{\max}^2`$, $`\|a_k\|_2^2-a_{\max}^2`$ and $`R_j^2-\|p_k-c_j\|_2^2`$ for the indices in the project description.

We penalize violations of $`g_i(z)\leq 0`$ and obtain the problem

```math
\min_{Az=b}\; J(z)+\rho\sum_i\max(g_i(z),0).
```

Row $`i`$ of `G` is $`\nabla g_i(z)^\top`$. At each of the 100 steps we add $`\rho\nabla g_i(z)`$ to $`\nabla J(z)`$ for every $`i`$ with $`g_i(z)>0`$. At $`g_i(z)=0`$ we take the contribution of that term to be zero. After each step we project back onto $`Az=b`$ by subtracting $`B(Az-b)`$, where $`B=A^\top(AA^\top)^{-1}`$.

```python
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
```

From `OC1/`, run `python my_fit.py`.

![The upper starting path and the path after 100 steps, with the two acceleration components over time.](path.png)

The cost fell from 2.72 to 2.00188 and the final penalty was zero. The [clearance check](src/oc1/clearance.py) finds the closest point to the center of the disk along each quadratic arc. The minimum distance was 0.50577, giving a clearance of 0.00577. A negative clearance means the path enters a disk.

## What to improve

**Choose your optimization method.** In [my_fit.py](my_fit.py), develop your own method for solving the constrained optimization problem in OC1. You could explore different penalty functions, consider an augmented Lagrangian method or try sequential quadratic programming (SQP).

```python
    z = solve(problem, z0, RHO, STEP, STEPS)
```

You can also use the motion equations to express the positions and velocities in terms of the accelerations. This reduces the number of optimization variables from $`6N+4`$ to $`2N`$. Return the full vector $`z`$ in the order given in [OC1, *Optimization problem*](project_OC1.pdf) so that you can check the constraints and plot the path.

**If you change the penalty**, adapt its contribution to the step in `solve`.

```python
        z = z - step * (grad + rho * G[g > 0].sum(axis=0))
```

Change the line below to report the value of your penalty at the final iterate separately from $`J(z)`$. If your method uses no penalty, omit this line.

```python
    print(f"Penalty = {RHO * np.maximum(g, 0).sum():.2e}")
```

**Compare starting paths and grid sizes.** Change `STARTING_PATH` to `"lower"`, `"straight"` or `"perturbed"`. The last choice adds random perturbations to the accelerations of the upper path. Increase `N` at fixed `T`. For the supplied starting paths, choose a multiple of four for `N`.

```python
STARTING_PATH, SEED = "upper", 1
```

```python
N, T = 40, 4.
```

Compare costs and CPU times at a common feasibility tolerance and check the clearance between grid points for each path.

## Committing your work

From `OC1/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare OC1 paths and optimization methods"
```

To share your commits on your fork, run `git push -u origin HEAD`.
