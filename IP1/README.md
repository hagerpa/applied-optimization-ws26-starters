# IP1 · Recovering a signal from incomplete observations

[IP1 project description (PDF)](project_IP1.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install IP1. Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c ip1-yourname
cd IP1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `IP1/` and activate `.venv` again.

## A basic solution using proximal gradient

In [my_fit.py](my_fit.py) we start from $`\beta_0=0`$. At each iteration we take a gradient step of length $`h`$ for the squared error and apply soft thresholding at $`h\lambda`$. Since the rows of $`A`$ are orthonormal, the gradient has Lipschitz constant $`1/n`$. For this first fit we take 80 steps with $`h=n/2`$.

```python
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
```

From `IP1/`, run `python my_fit.py`. We time the iterations and then evaluate the objective at each iterate. The [reference solver](src/ip1/reference.py) returns a lower bound $`L`$ and an error bound $`\delta`$ such that

```math
L\leq \min_\beta F_\lambda(\beta)\leq L+\delta.
```

![Signal and measurements at the first 48 points, true and fitted cosine coefficients, and objective difference against CPU time.](recovery.png)

At $`j=19`$ we have no measurement. The estimate is 0.266 and the true value is 0.289. The relative reconstruction error over all 256 points is 8.30%. The fit selects 13 cosine functions with coefficients above `ZERO_TOL` in absolute value. These include all eight used to generate the signal.

The [plotting code](src/ip1/plotting.py) numbers points from 1, so $`j=19`$ corresponds to `x_star[18]` in Python.

## What to improve

**Choose your optimization method.** In [my_fit.py](my_fit.py), change the update in `fit`. For example, accelerated proximal gradient (FISTA) takes the step from a point extrapolated from the two most recent iterates. You could also try a different method such as coordinate descent.

```python
        grad = A.T @ (A @ betas[k] - y) / len(y)
        z = betas[k] - step * grad
        betas[k + 1] = np.sign(z) * np.maximum(np.abs(z) - step * lam, 0)
```

Try different step sizes and use the optimality conditions for zero and nonzero coefficients to decide when to stop. If you write a separate solver, call it here and return the iterates and their elapsed CPU times.

```python
    betas, seconds = fit(A, y, lam, STEP, STEPS)
```

For the same $`A,y,\lambda`$ and starting point $`\beta_0=0`$, compare the time needed to bring $`F_\lambda(\beta_k)-L`$ below a common tolerance. Choose it well above $`\delta`$ and repeat the timings.

**Improve the reconstruction.** The $`\ell_1`$ penalty helps select the cosine functions, but it tends to shrink even the coefficients you want to estimate. One idea is to use the penalized fit to select the cosine functions and then estimate their coefficients by least squares.

```python
    beta = betas[-1]
    error = U @ beta - x_star
```

After computing `beta`, fit `y` using only the columns of `A` selected by `np.abs(beta) > ZERO_TOL`. Store the new coefficients in a separate vector of length `D`, with zeros elsewhere.

You can also formulate your own optimization problem, for example by giving different weights to the terms in the penalty. The reference bound applies only to the original $`F_\lambda`$.

Vary $`\lambda/\lambda_{\max}`$ and compare the reconstruction errors on the same signal, particularly at the unobserved points. For the experiments in [IP1, *Methodology*](project_IP1.pdf), change `N`, `SIGMA` and `SEED`.

```python
D, N, S = 256, 128, 8
SIGMA, SEED = 0.02, 3101
LAMBDA_FRACTION = 0.05
```

## Committing your work

From `IP1/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare IP1 optimization methods and signal reconstructions"
```

To share your commits on your fork, run `git push -u origin HEAD`.
