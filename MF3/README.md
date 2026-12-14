# MF3 · Direct calibration of a local–stochastic volatility model

[MF3 project description (PDF)](project_MF3.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install MF3 and the [shared finance package](../finance/). Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c mf3-yourname
cd MF3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../finance -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above and keep the supplied market files in `data/` local.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `MF3/` and activate `.venv` again.

## A basic solution using projected gradient descent

In [my_fit.py](my_fit.py), we take $`L_\theta(t,s)`$ to depend only on $`s`$. The three coefficients in $`\theta`$ are the values of $`\log L_\theta`$ at the smallest strike, the strike closest to 1 and the largest strike. We interpolate linearly between these points and use the nearest endpoint value outside this interval. The bounds on the grid then reduce to $`\log(0.25)\leq\theta_i\leq\log(4)`$.

```python
import numpy as np
from scipy.optimize import OptimizeResult
# Store the final iterate, objective value and stopping reason.

from ao_finance.grid import evaluation_grid
# Form the grid of times and stock prices.
from ao_finance.grid import log_differences
# Compute changes in log L between neighboring points.
from mf3 import price
# Estimate call prices and their sampling errors.
from mf3.example import main
# Load the quotes, fit L and evaluate on independent paths.


# Choose "synthetic_moderate" for synthetic prices or "spx" for the supplied SPX quotes.
CASE = "synthetic_moderate"
N_FIT, MAX_DT = 16384, 1 / 48
FIT_SEED, TEST_SEED = 2104, 3104
TEST_PATH_FACTOR = 8      # Multiply N_FIT for evaluation.
TEST_STEP_FACTOR = 4      # Divide MAX_DT for evaluation.

L_MIN, L_MAX = 0.25, 4.0
L_START = 1.0
EPS_C = 2e-4              # Minimum half-spread.
PENALTY_WEIGHT = 1e-3

STEPS = 20
H = 1e-5                  # Finite difference step.
ALPHA = 1.0               # Initial gradient step size.
MAX_TRIALS = 30           # Step sizes tried per iteration.


def leverage(theta, knots):
    """Interpolate log L(t, s) linearly in s and use the nearest endpoint value outside the grid."""
    return lambda t, s: np.exp(np.interp(s, knots, theta))


def projected_gradient(f, x0, bounds, steps=STEPS, h=H, max_trials=MAX_TRIALS, alpha=ALPHA):
    """Approximate the gradient by one-sided differences and project onto the box."""
    lower, upper = bounds
    x = np.array(x0, dtype=float)
    value = f(x)
    for k in range(steps):
        g = np.empty_like(x)
        for i in range(len(x)):
            delta = h if x[i] + h <= upper else -h
            y = x.copy()
            y[i] += delta
            g[i] = (f(y) - value) / delta

        for _ in range(max_trials):
            y = np.clip(x - alpha * g, lower, upper)
            if np.array_equal(y, x):
                return OptimizeResult(x=x, fun=value, nit=k, message="Projection left x unchanged.")
            trial = f(y)
            if trial < value:
                x, value = y, trial
                break
            alpha /= 2
        else:
            return OptimizeResult(x=x, fun=value, nit=k, message="No decrease found.")
    return OptimizeResult(x=x, fun=value, nit=steps, message=f"Completed {steps} steps.")


def fit_model(quotes, n_paths, max_dt, seed, *, eps_C=EPS_C, penalty_weight=PENALTY_WEIGHT):
    """Fit the three values of log L by bounded nonlinear least squares."""
    if not np.isfinite(eps_C) or eps_C <= 0 or not np.isfinite(penalty_weight) or penalty_weight < 0:
        raise ValueError("Use a positive spread floor and a nonnegative penalty weight.")
    K, T, bid, ask = quotes
    times, states = evaluation_grid(K, T)
    knots = [states[0], states[np.argmin(abs(states - 1))], states[-1]]
    mid = (bid + ask) / 2
    scale = np.maximum((ask - bid) / 2, eps_C)
    pricing_calls = 0

    def residuals(theta):
        nonlocal pricing_calls
        L = leverage(theta, knots)
        prices, _ = price(L, K, T, n_paths, max_dt, seed)
        pricing_calls += 1
        time_changes, stock_changes = log_differences(L, times, states)
        return np.concatenate((
            (prices - mid) / (np.sqrt(len(K)) * scale),
            np.sqrt(penalty_weight) * time_changes.ravel(),
            np.sqrt(penalty_weight) * stock_changes.ravel(),
        ))

    def objective(theta):
        r = residuals(theta)
        return r @ r

    theta0 = np.full(len(knots), np.log(L_START))
    bounds = np.log([L_MIN, L_MAX])
    fit = projected_gradient(objective, theta0, bounds)
    fit.pricing_calls = pricing_calls
    return fit, leverage(fit.x, knots)


if __name__ == "__main__":
    main(fit_model, case=CASE, n_fit=N_FIT, max_dt=MAX_DT,
         fit_seed=FIT_SEED, test_seed=TEST_SEED,
         test_path_factor=TEST_PATH_FACTOR, test_step_factor=TEST_STEP_FACTOR)
```

The squared norm of `residuals(theta)` estimates $`f(\theta)`$. The grid pairs each strike with time zero and every maturity. The [Bergomi simulator](../finance/src/ao_finance/bergomi.py) uses the fixed parameters from [MF3, *Model*](project_MF3.pdf). We use `FIT_SEED` to draw the same Brownian increments at every evaluation of $`f`$. With `TEST_SEED` we draw new increments for the comparison of the fitted model with $`L=1`$.

Starting at $`\theta=0`$ (so $`L=1`$), we take up to 20 projected gradient steps. We approximate each partial derivative by a forward difference with $`h=10^{-5}`$, switching to a backward difference near the upper bound. We project with `np.clip` and halve the step size until the objective decreases. The next iteration starts with the accepted step size.

From `MF3/`, run `python my_fit.py` for `synthetic_moderate`. We use the [synthetic call prices](../finance/src/ao_finance/volatility.py) as both bid and ask, so $`b_j=a_j=C_{\mathrm D}(K_j,T_j)`$. To fit the supplied SPX quotes at 30 and 194 days, put `spx.csv` in `data/` and run `python my_fit.py --case spx`.

![Synthetic target, Bergomi and fitted implied volatilities at 30 days and six months](synthetic_moderate-smile.png)

Both panels show the same fit. The 20 steps took 96 price evaluations, each with 16,384 paths and a maximum time step of 1/48 year. The table gives the root mean squared price error across the eleven strikes at each maturity, estimated on 131,072 new paths with a maximum step of 1/192 year.

| Maturity | Bergomi ($`L=1`$) | Fitted $`L_\theta`$ |
|---|---:|---:|
| 30 days | 0.00124 | 0.00049 |
| 6 months | 0.00399 | 0.00149 |

The [pricing code](../finance/src/ao_finance/pricing.py) uses $`C_\theta(K,T)=1-\mathbb E[\min(S_T,K)]`$ since $`\mathbb E[S_T]=1`$. Each observation is bounded. The reported standard errors are for fixed $`L_\theta`$ and a fixed time grid. To inspect the paths, import `simulate` from `mf3` and call `times, S, v = simulate(L, T, n_paths, max_dt, seed)`.

## What to improve

**Improve the optimization method.** Each gradient estimate in this example costs three additional price evaluations. Can you reduce the estimated objective further with the same number of simulated paths? In [my_fit.py](my_fit.py), replace this call in `fit_model` with a method of your choice.

```python
    fit = projected_gradient(objective, theta0, bounds)
```

For example, a Gauss–Newton method would linearize `residuals(theta)` and solve a least-squares problem for the step, subject to the bounds on the new coefficients. The [comparison code](src/mf3/example.py) accepts either a residual vector or a scalar objective value in `fit.fun`.

For the comparison in [MF3, *Methodology*](project_MF3.pdf), use `--paths` and `--max-dt` to override `N_FIT` and `MAX_DT` (in years). Both changes also apply to the independent evaluation through `TEST_PATH_FACTOR` and `TEST_STEP_FACTOR`. The script counts all paths used during fitting, including those for finite differences and rejected steps.

**Choose your own leverage function.** In `my_fit.py`, these lines specify the three strikes and the interpolation.

```python
    knots = [states[0], states[np.argmin(abs(states - 1))], states[-1]]
```

```python
def leverage(theta, knots):
    """Interpolate log L(t, s) linearly in s and use the nearest endpoint value outside the grid."""
    return lambda t, s: np.exp(np.interp(s, knots, theta))
```

You could let the coefficients vary with time or use a different function of $`(t,s)`$. Adapt the starting vector and the constraints to your choice. For example, if $`\log L_\theta`$ is a polynomial, the bounds at the grid points give linear inequalities in its coefficients.

## Committing your work

**Do not commit the supplied market files in `data/` or push them to a public repository.**

From `MF3/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare direct calibration methods for MF3"
```

To share your commits on your fork, run `git push -u origin HEAD`.
