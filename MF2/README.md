# MF2 · Calibrating a local–stochastic volatility model by regression

[MF2 project description (PDF)](project_MF2.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install MF2 and the [shared finance package](../finance/). Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c mf2-yourname
cd MF2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../finance -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above and keep the supplied market files in `data/` local.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `MF2/` and activate `.venv` again.

## A basic solution using one mean per interval

At a fixed time $`t_j`$, `fit_bins` in [my_fit.py](my_fit.py) groups the simulated stock prices into $`d`$ intervals $`I_1,\ldots,I_d`$ with about the same number of paths in each. We set $`d`$ with `N_BINS` and fit the linear predictor

```math
m_\theta(t_j,s)=\Phi(s)^\top\theta,\qquad \Phi_k(s)=\mathbf{1}_{I_k}(s).
```

On $`I_k`$ the predictor is the constant $`\theta_k`$. As in the lecture example *Location estimation*, its least-squares estimate is the sample mean of the corresponding $`v_{t_j}^{(i)}`$. The two calls to `np.bincount` compute their sum and their count in each interval.

The [Bergomi simulator](../finance/src/ao_finance/bergomi.py) uses the fixed parameters from [MF2, *Model*](project_MF2.pdf) and Euler steps for $`X^1`$, $`X^2`$ and $`\log S`$.

```python
import numpy as np

from ao_finance.bergomi import XI0
# Initial variance v_0.
from ao_finance.bergomi import BergomiPaths
# Advance S and v by one step.
from ao_finance.bergomi import time_grid
# Check that the dates increase from zero.
from mf2.example import main
# Load the target, fit L and evaluate on independent paths.


# Choose a dataset ("synthetic_moderate", "synthetic_pronounced", "market_1" or "market_2").
CASE = "synthetic_moderate"
N_FIT, N_TEST = 16384, 65536
FIT_SEED, TEST_SEED = 1701, 9092
STEPS = 40      # Time steps per path.
N_BINS = 12     # Stock price intervals per regression.


def fit_bins(stock, variance, n_bins=N_BINS):
    """Return the least-squares predictor of v_t, constant on each interval of S_t."""
    stock = np.asarray(stock, dtype=float)
    variance = np.asarray(variance, dtype=float)
    if stock.ndim != 1 or stock.shape != variance.shape or not stock.size:
        raise ValueError("stock and variance must be nonempty vectors of equal length")
    if np.any(~np.isfinite(stock) | ~np.isfinite(variance) | (stock <= 0) | (variance <= 0)):
        raise ValueError("stock and variance must be finite and positive")
    if not isinstance(n_bins, (int, np.integer)) or not 1 <= n_bins <= len(stock):
        raise ValueError("n_bins must be between one and the number of paths")
    ordered = np.sort(stock)
    cuts = np.arange(1, n_bins) * len(stock) // n_bins
    edges = np.unique(ordered[cuts])
    edges = edges[edges > ordered[0]]
    groups = np.searchsorted(edges, stock, side="right")
    means = np.bincount(groups, weights=variance) / np.bincount(groups)
    return lambda s: means[np.searchsorted(edges, s, side="right")]


def fit_model(sigma_D, times, n_paths, seed, *, fit_mean=fit_bins):
    """Return L = sigma_D / sqrt(m_theta) and the fitted mean m_theta.

    On [t_j, t_{j+1}) use the fit at t_j. At maturity use the last fit.
    """
    times = time_grid(times)
    fits = [lambda s: np.full_like(s, XI0, dtype=float)]

    def mean(t, s):
        if not 0 <= t <= times[-1]:
            raise ValueError("t lies outside the calibration period")
        j = np.searchsorted(times[:-1], t, side="right") - 1
        return fits[j](s)

    def leverage(t, s):
        return sigma_D(t, s) / np.sqrt(mean(t, s))

    paths = BergomiPaths(n_paths, seed)
    for j, dt in enumerate(np.diff(times)):
        if j > 0:
            fits.append(fit_mean(paths.stock, paths.variance))
        paths.advance(dt, leverage(times[j], paths.stock))

    return leverage, mean


if __name__ == "__main__":
    main(fit_model, case=CASE, n_fit=N_FIT, n_test=N_TEST, steps=STEPS,
         fit_seed=FIT_SEED, test_seed=TEST_SEED)
```

From `MF2/`, run `python my_fit.py` for `synthetic_moderate` or `python my_fit.py --case synthetic_pronounced` for the more pronounced smile. For the market cases, put the supplied `market_1.npz` and `market_2.npz` in `data/` and run the script with `--case market_1` or `--case market_2`.

![Target, Bergomi and fitted implied volatilities for synthetic_moderate at 30 days and six months](synthetic_moderate-smile.png)

With `FIT_SEED`, we simulate `N_FIT` paths and update $`L`$ at each time step. With `TEST_SEED` we draw new Brownian increments for `N_TEST` paths and use them for both the fitted $`L`$ and $`L=1`$. For `synthetic_moderate`, the table gives the root mean squared price error across the eleven strikes at each maturity.

| Maturity | Bergomi ($`L=1`$) | Fitted $`L`$ |
|---|---:|---:|
| 30 days | 0.00126 | 0.00017 |
| 6 months | 0.00426 | 0.00049 |

Since $`\mathbb E[S_T]=1`$, the [pricing code](../finance/src/ao_finance/pricing.py) uses $`C_L(K,T)=1-\mathbb E[\min(S_T,K)]`$. This gives a bounded observation on each path. The standard errors are for fixed $`L`$ and a fixed time grid.

With these settings, both market cases give a slightly negative price estimate at $`T=0.5`$ and $`K=1.2`$. The script prints the estimate and its standard error, but there is no corresponding implied volatility to plot.

For the comparisons in [MF2, *Methodology*](project_MF2.pdf), import `load_target` and `simulate` from `mf2` and `simulation_grid` from [`mf2.example`](src/mf2/example.py). Get the target prices with `sigma_D, K, T, C_D = load_target(CASE)` and the simulation dates with `times, _ = simulation_grid(T, STEPS)`.

**First compare the regressions.** Fix $`L`$, for example by setting `leverage = lambda t, s: 1.0`. Call `S, v = simulate(leverage, times, N_FIT, FIT_SEED)` once. At each regression date $`t_j`$, give both methods the same observations `(S[j], v[j])`. Generate a second sample with `N_TEST` and `TEST_SEED` and use it to evaluate both predictors.

**Then compare the calibrations.** Run `my_fit.py` with each regression, using the same seeds, path counts and time grid. This gives both methods the same Brownian increments. Each method now updates $`L`$ as it fits, so the stock paths can differ. The script evaluates each fitted $`L`$ on new paths. Vary the sample sizes and time step with `--fit-paths`, `--test-paths` and `--steps`.

## What to improve

In [my_fit.py](my_fit.py), replace `fit_bins` with your own routine for fitting $`m_\theta`$. These two lines fit one constant per interval and evaluate the resulting function.

```python
    means = np.bincount(groups, weights=variance) / np.bincount(groups)
    return lambda s: means[np.searchsorted(edges, s, side="right")]
```

**If you fit separately at each date**, define `fit_regression(stock, variance)` above `fit_model`. It should return a function that takes an array of stock prices $`s`$ and evaluates your fitted $`m_\theta(t_j,s)`$ at each entry. You could, for instance, interpolate between positive fitted values or use the exponential of a polynomial.

To run the example with your regression, change `fit_mean=fit_bins` to `fit_mean=fit_regression` in this line.

```python
def fit_model(sigma_D, times, n_paths, seed, *, fit_mean=fit_bins):
```

**If you fit jointly across dates**, replace the separate fits in this loop with a regression on the observations collected across dates. At each step, the observations are `times[j]`, `paths.stock` and `paths.variance`.

```python
        if j > 0:
            fits.append(fit_mean(paths.stock, paths.variance))
        paths.advance(dt, leverage(times[j], paths.stock))
```

In `mean(t, s)`, replace these two lines with a call to the fitted function of $`(t,s)`$.

```python
        j = np.searchsorted(times[:-1], t, side="right") - 1
        return fits[j](s)
```

## Committing your work

**Do not commit the supplied market files in `data/` or push them to a public repository.**

From `MF2/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare regression methods for MF2"
```

To share your commits on your fork, run `git push -u origin HEAD`.
