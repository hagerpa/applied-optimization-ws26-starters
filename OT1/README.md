# OT1 · Estimating a rainfall image by optimal transport

[OT1 project description (PDF)](project_OT1.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install OT1. Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c ot1-yourname
cd OT1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `OT1/` and activate `.venv` again.

## A basic solution using Sinkhorn’s method

In [my_fit.py](my_fit.py) we start with $`r=16`$ and $`\varepsilon=0.02`$. The [three radar images](DATA.md) are included in the package. Only the first and last enter the optimization.

To see why Sinkhorn’s method scales rows and columns, let $`K`$ be the matrix in [OT1, *Methodology*](project_OT1.pdf). With Lagrange multipliers $`\lambda_i`$ for the row sums and $`\mu_j`$ for the column sums, the first-order conditions at a positive solution give

```math
\varepsilon\log(P_{ij}/K_{ij})=\lambda_i+\mu_j,
\qquad P_{ij}=u_i K_{ij}v_j,
```

where $`u_i=\exp(\lambda_i/\varepsilon)`$ and $`v_j=\exp(\mu_j/\varepsilon)`$. We start with $`P=K`$ and multiply each row by its required sum divided by its current sum. We then do the same for the columns. Since this can change the row sums again, we check both errors after each step.

```python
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
```

From `OT1/`, run `python my_fit.py`. The timer includes the construction of $`C`$ and $`K`$. After 197 steps, the largest absolute row and column errors were $`9.79\times10^{-7}`$ and $`2.78\times10^{-17}`$, respectively. The objective was $`0.05008920`$.

![Radar images at 17:00 and 17:20 with the estimated and observed 17:10 images side by side.](rainfall.png)

*Based on [data from Deutscher Wetterdienst](DATA.md), cropped, aggregated and normalized.*

At 17:10 the darkest cell accounted for 10.94% of the rainfall in the image. Our estimate for that cell was 8.44%. Over all cells, $`\|\widehat c(P)-c\|_1=0.47861`$.

## What to improve

In [my_fit.py](my_fit.py), investigate how to speed up Sinkhorn’s method at a given accuracy. You can focus on either of the following two approaches.

**Reducing the cost per iteration.** The following lines update every entry of $`P`$ twice per iteration. Try updating only the vectors $`u`$ and $`v`$. Check both errors using $`K,u,v`$ and form $`P`$ only at the end.

```python
        P *= (a / P.sum(axis=1))[:, None]
        P *= b / P.sum(axis=0)
        if max(errors(P, a, b)) <= tol:
            return P, k
```

**Reducing the number of iterations.** One idea is *overrelaxation*. Raise each row and column scaling factor to a power $`\omega`$ before applying it. With $`\omega=1`$ you recover the original method. Try values between 1 and 2 and investigate whether you reach the same tolerance in fewer iterations.

**Compare the methods.** Whichever approach you choose, call your implementation here and return the matrix $`P`$ and the number of iterations.

```python
    P, steps = sinkhorn(a, b, C, EPSILON, TOL, MAX_STEPS)
```

Compare your method with the example at the same `R`, `EPSILON` and `TOL`. Report the objective, both errors, the number of iterations and the average CPU time per iteration. Include the construction of $`C,K`$ and the final $`P`$ in the total CPU time. Measure peak memory use in a separate run, for example with Python’s `tracemalloc`. Repeat for different tolerances.

```python
R, EPSILON = 16, 0.02
TOL, MAX_STEPS = 1e-6, 10000
```

**Compare the images.** Use `from ot1 import images` and `first, middle, last = images(R)` to obtain the complete grids. Compare the error below with the error of the cellwise average of `first` and `last`. Repeat the comparison for $`\varepsilon=0.005`$ and on the $`32\times32`$ grid.

```python
    estimate = midpoint(P, x, y, R)
    print(f"Image error {np.abs(estimate - c).sum():.5f}")
```

## Committing your work

From `OT1/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare OT1 optimization methods and rainfall estimates"
```

To share your commits on your fork, run `git push -u origin HEAD`.
