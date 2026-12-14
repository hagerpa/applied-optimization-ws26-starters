# ML4 · Classifying banknotes with a kernel method

[ML4 project description (PDF)](project_ML4.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install ML4. Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c ml4-yourname
cd ML4
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `ML4/` and activate `.venv` again.

## Background on the data

![Sections of three banknotes showing the same printed eye in different degrees of sharpness.](specimens.png)

*Image sections of a genuine banknote specimen (left) and two forgeries. [Source](https://jmlr.org/papers/volume21/20-345/20-345.pdf#page=32).*

Notice how the sharpness of the printed lines differs across the images. A *wavelet transform* captures such differences by comparing the brightness of neighbouring pixels and, at larger scales, neighbouring groups of pixels.

The **variance**, **skewness** and **kurtosis** of the resulting coefficients describe their spread, asymmetry and tendency to take extreme values, respectively. The fourth measurement, **entropy**, describes how the brightness values are distributed across the image.

These four quantities, after [standardization](DATA.md), constitute the observation $`x_i\in\mathbb R^4`$ for each image.

The plot shows the standardized variance and skewness of the 818 observations in the fitting set. The two points inside the circle almost coincide, yet their labels differ.

![Standardized variance and skewness for the fitting set, with rows 360 and 584 circled.](observations.png)

| Fitting row | Variance | Skewness | Kurtosis | Entropy | Label |
|:---|---:|---:|---:|---:|---:|
| `X[360]` | 0.094 | 0.553 | −0.093 | 0.378 | −1 |
| `X[584]` | 0.087 | 0.557 | −1.548 | −2.301 | +1 |

In [my_fit.py](my_fit.py) we start with variance and skewness.

## A basic solution using projected gradient ascent

We use the Gaussian kernel with $`\sigma=1`$ and set $`\lambda=0.01`$. Starting at $`\mu=0`$, we take a step in the direction of $`\nabla D(\mu)`$ and project back onto $`M`$. We use $`h=\lambda/r`$, where $`r`$ is the largest row sum of $`K`$, since $`r/\lambda`$ is a Lipschitz constant for $`\nabla D`$.

Every 20 steps we compute $`(\alpha,b)`$ from $`\mu`$ and check the duality gap. [The dual problem](dual.md) explains how to obtain $`D`$, project onto $`M`$ and choose $`b`$.

```python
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
```

From `ML4/`, run `python my_fit.py`. The timer starts before we construct $`K`$.

![Duality gap against elapsed time using variance and skewness.](classification.png)

After 1,000 steps the gap was $`9.95\times 10^{-5}`$. The classifier misclassified 29 of the 281 validation observations (10.32%).

## What to improve

**Choose your optimization method.** In [my_fit.py](my_fit.py), try a different step size or replace the update in `fit`. You could accelerate projected gradient ascent or update two coordinates at a time so that $`y^\top\mu=0`$ still holds.

```python
    step = lam / K.sum(axis=1).max()
```

```python
            mu = project(mu + step * gradient(K, y, lam, mu), y)
```

If you write a separate solver, call it here. Each row of `history` gives the elapsed time and the duality gap at one check.

```python
    alpha, b, steps, history = fit(X, y, SIGMA, LAM)
```

Compare methods at the same $`(\sigma,\lambda)`$ and gap tolerance. Include the time spent choosing the step size.

**Choose a stopping tolerance.** Investigate how the runtime and validation error change as you reduce the tolerance for the duality gap.

```python
TOL = 1e-4
```

**Try additional measurements.** Change `FEATURES` to include kurtosis (column 2) or entropy (column 3). Compare your results with the fit using all four measurements.

```python
FEATURES = [0, 1]  # Variance and skewness.
```

**Choose the kernel width and penalty.** Start by varying $`\sigma`$ at fixed $`\lambda`$. Investigate how the eigenvalues of $`K`$ and the convergence of your method change.

```python
SIGMA, LAM = 1., 0.01
```

Use the validation error to choose the measurements and $`(\sigma,\lambda)`$. The third pair returned by `load_data()` is the test set. Select the same columns from it and evaluate your chosen classifier once.

```python
    (X, y), (X_val, y_val), _ = load_data()
```

## Committing your work

From `ML4/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare optimization methods and kernel widths for ML4"
```

To share your commits on your fork, run `git push -u origin HEAD`.
