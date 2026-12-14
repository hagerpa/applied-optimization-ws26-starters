# MF1 · Calibrating a local volatility model to option prices

[MF1 project description (PDF)](project_MF1.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install MF1 and the [shared finance package](../finance/). Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c mf1-yourname
cd MF1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../finance -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above and keep the supplied market files in `data/` and any plots of these quotes local.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `MF1/` and activate `.venv` again.

## A basic solution with a power curve

In [my_fit.py](my_fit.py), we fit $`\sigma_{v,b}(s)=v s^b`$. Since the initial stock price is 1, $`v`$ is its volatility today. The exponent $`b`$ determines the shape. A negative exponent gives higher volatility at lower stock prices, and $`b=0`$ gives constant volatility.

The penalty `roughness(sigma, times, states)` sums the squared changes in log volatility between neighboring times and between neighboring stock prices. The function `load_cases` builds one grid from the strikes and maturities in both datasets. The objective adds this penalty, weighted by $`\lambda=10^{-3}`$, to the mean squared, scaled pricing error. The functions `log_differences` and `roughness` are supplied in [grid.py](../finance/src/ao_finance/grid.py).

```python
import numpy as np
from scipy.optimize import LinearConstraint
# Bound log volatility at the endpoints.
from scipy.optimize import minimize
# Minimize the objective subject to the bounds.

from ao_finance.grid import evaluation_grid
# Build the time and stock price grid.
from ao_finance.grid import volatility_grid
# Evaluate volatility at each grid point.
from mf1 import load_quotes
# Load quotes and their reference volatility.
from mf1 import price
# Compute call prices for a given volatility function.


# Fit both synthetic cases by default. Use --market for the two sets of SPX quotes.
MARKET_CASES = ("market_1", "market_2")
SYNTHETIC_CASES = ("synthetic_1", "synthetic_2")
SIGMA_MIN, SIGMA_MAX = 0.05, 1.0
EPS_C = 1e-4  # minimum half-spread in normalized price units
PENALTY_WEIGHT = 1e-3
THETA0 = (np.log(0.20), 0.0)  # initial (log v, b)
TARGET_MATURITIES = (30 / 365, 0.75)  # years


def load_cases(cases):
    """Use all strikes and maturities from both datasets for the common grid."""
    quote_sets = [load_quotes(case) for case in cases]
    K = np.concatenate([quotes[0] for quotes in quote_sets])
    T = np.concatenate([quotes[1] for quotes in quote_sets])
    return quote_sets, evaluation_grid(K, T)


def log_differences(sigma, times, states):
    """Return differences of log sigma on consecutive times and consecutive stock prices."""
    log_vol = np.log(volatility_grid(sigma, times, states))
    return np.diff(log_vol, axis=0), np.diff(log_vol, axis=1)


def roughness(sigma, times, states):
    """Sum squared changes in log volatility between neighboring grid points."""
    time_changes, stock_changes = log_differences(sigma, times, states)
    return float(np.sum(time_changes ** 2) + np.sum(stock_changes ** 2))


def local_volatility(theta):
    """Return sigma(t, s) = v s^b for theta = (log v, b)."""
    log_v, b = theta
    return lambda t, s: np.exp(log_v + b * np.log(s))


def fit_model(quotes, grid=None, *, eps_C=EPS_C, penalty_weight=PENALTY_WEIGHT):
    """Minimize the scaled pricing loss plus the grid penalty and return the fit and sigma."""
    K, T, bid, ask, _ = quotes
    if grid is None:
        grid = evaluation_grid(K, T)
    times, states = grid

    # At the two endpoints, log(sigma) equals log(v) + b * log(s).
    endpoints = [[1, np.log(states[0])], [1, np.log(states[-1])]]
    constraint = LinearConstraint(endpoints, np.log(SIGMA_MIN), np.log(SIGMA_MAX))
    mid = (bid + ask) / 2
    scale = np.maximum((ask - bid) / 2, eps_C)

    pricing_calls = 0

    def objective(theta):
        nonlocal pricing_calls
        sigma = local_volatility(theta)
        pricing_calls += 1
        errors = (price(sigma, K, T) - mid) / scale
        return np.mean(errors ** 2) + penalty_weight * roughness(sigma, times, states)

    fit = minimize(objective, x0=THETA0, method="SLSQP", constraints=[constraint])
    fit.pricing_calls = pricing_calls
    return fit, local_volatility(fit.x)
```

The optimization variables are $`(\log v,b)`$. At each grid point the bounds are $`\log(0.05)\le \log v+b\log s\le \log(1)`$. It suffices to check the smallest and largest grid stock prices because the expression is linear in $`\log s`$. Starting from $`v=0.20`$ and $`b=0`$, SLSQP estimates the gradient by repricing and chooses its steps using a quadratic approximation to the objective with these linear constraints. [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html)

From `MF1/`, run `python my_fit.py`. It fits one power curve to each of the two [synthetic datasets](src/mf1/synthetic.py), using all five maturities in each fit. Here `bid` and `ask` are equal to the price computed with `sigma_ref`.

![Implied volatilities of the synthetic quotes and the fitted power curves at 30 days and nine months](synthetic-implied-volatility.png)

The dots show the implied volatilities of the quotes, the constant volatilities that reproduce their prices in the Black formula. The orange lines show the fitted model. For `synthetic_1`, the fitted curve lies about one percentage point above the quotes at 30 days and misses the peak near $`K=1`$ at nine months.

For the market comparison, put `market_1.csv`, `market_2.csv`, `market_1_ref.npz` and `market_2_ref.npz` in `data/` and run `python my_fit.py --market`. Each reference table gives the volatility function calibrated to the corresponding quotes. The plot also shows the bid–ask intervals.

<details>
<summary>Code for plotting and running both fits</summary>

```python
import argparse
from time import perf_counter
# Measure elapsed time in seconds.

import matplotlib.pyplot as plt

from ao_finance.pricing import implied_volatility
# Convert call prices to implied volatilities.


def plot_smile(ax, case, quotes, sigma_fit, target_T=TARGET_MATURITIES[-1]):
    """Compare implied volatilities at the quoted maturity closest to target_T."""
    K, T, bid, ask, sigma_ref = quotes
    maturity = T[np.argmin(np.abs(T - target_T))]
    rows = np.flatnonzero(T == maturity)
    rows = rows[np.argsort(K[rows])]
    strikes, times = K[rows], T[rows]

    def iv(prices):
        return 100 * implied_volatility(prices, strikes, times)

    if case in SYNTHETIC_CASES:
        ax.plot(strikes, iv(bid[rows]), "o-", color="#155476", markersize=4, label="Synthetic quotes")
    else:
        low, high = iv(bid[rows]), iv(ask[rows])
        mid = iv((bid[rows] + ask[rows]) / 2)
        ax.errorbar(strikes, mid, yerr=[mid - low, high - mid], fmt="k.", markersize=1.5,
                    ecolor="teal", elinewidth=0.8, capsize=1.6, capthick=0.8,
                    label="Quote midpoint and bid–ask", zorder=3)
        ax.plot(strikes, iv(price(sigma_ref, strikes, times)), label="Benchmark")
    ax.plot(strikes, iv(price(sigma_fit, strikes, times)), color="#c35919", label="Fitted model")
    ax.set(title=f"{case} · {round(365 * maturity)} days to maturity", xlabel="Normalized strike")


def compare(cases, figure_path):
    """Fit each dataset on the common grid and compare prices at two maturities."""
    quote_sets, grid = load_cases(cases)
    fig, axes = plt.subplots(len(TARGET_MATURITIES), len(quote_sets), squeeze=False,
                             sharex="row", sharey="row", figsize=(10, 7), layout="constrained")
    for case, quotes, column in zip(cases, quote_sets, axes.T):
        start = perf_counter()
        fit, sigma_fit = fit_model(quotes, grid)
        seconds = perf_counter() - start
        if not fit.success:
            raise RuntimeError(fit.message)
        # A least-squares solver returns the residual vector in fit.fun.
        value = fit.fun if np.ndim(fit.fun) == 0 else np.sum(fit.fun ** 2)
        print(f"{case}: theta={fit.x}, objective {value:.3f}, "
              f"{fit.pricing_calls} pricing calls in {seconds:.2f} s")
        for ax, target_T in zip(column, TARGET_MATURITIES):
            plot_smile(ax, case, quotes, sigma_fit, target_T)
    for ax in axes[:, 0]:
        ax.set_ylabel("Implied volatility (%)")
    axes[0, 0].legend()
    fig.savefig(figure_path, dpi=180)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--market", action="store_true", help="fit both sets of SPX quotes in data/")
    cases.add_argument("--synthetic", action="store_true", help="fit both synthetic cases (default)")
    args = parser.parse_args()
    if args.market:
        compare(MARKET_CASES, "market-implied-volatility.png")
    else:
        compare(SYNTHETIC_CASES, "synthetic-implied-volatility.png")
```

</details>

## What to improve

**Choose the volatility function.** In [my_fit.py](my_fit.py), replace the power curve by your own function of $`(t,s)`$. For example, you could interpolate log volatility, use a polynomial or fit a neural network. For each coefficient vector `theta`, return a function `sigma(t, s)` that accepts an array of stock prices.

```python
def local_volatility(theta):
    """Return sigma(t, s) = v s^b for theta = (log v, b)."""
    log_v, b = theta
    return lambda t, s: np.exp(log_v + b * np.log(s))
```

Choose a starting vector with one entry per coefficient.

```python
THETA0 = (np.log(0.20), 0.0)  # initial (log v, b)
```

Adapt the constraints so that the bounds hold at every point of the grid `(times, states)`. For the power curve, the two endpoint inequalities suffice.

```python
    endpoints = [[1, np.log(states[0])], [1, np.log(states[-1])]]
    constraint = LinearConstraint(endpoints, np.log(SIGMA_MIN), np.log(SIGMA_MAX))
```

**Explore the penalty.** Try several nonnegative values of `PENALTY_WEIGHT`, including zero. How does the weight affect the fit to prices and the difference between the volatility functions fitted to `market_1` and `market_2` on the common grid?

```python
PENALTY_WEIGHT = 1e-3
```

**Choose the optimization methods.** For the power curve you can plot the objective over feasible pairs $`(v,b)`$. Mark the fitted pair and the best constant fit along $`b=0`$. Use the structure of your chosen model to find two suitable methods. This is the solver call to adapt.

```python
    fit = minimize(objective, x0=THETA0, method="SLSQP", constraints=[constraint])
```

Explain how each method chooses its steps and when it stops. Compare objective values, runtime and pricing calls using the same starting parameters, grid, penalty weight and pricing accuracy. Include the pricing calls used to estimate derivatives.

**Examples for models with coefficient bounds**

- **Coordinate descent.** Hold the other coefficients fixed and minimize along the feasible interval for one coefficient at a time.
- **Projected gradient descent.** Take a gradient step and project back onto the feasible set. With separate bounds on each coefficient, the projection clips each coefficient to its interval.
- **Bounded Gauss–Newton.** Use $`(C_\theta(K_j,T_j)-m_j)/(s_j\sqrt n)`$ as the pricing residuals and append $`\sqrt\lambda`$ times each neighboring log-volatility difference. Linearize the residuals and solve the resulting bounded least-squares problem.

## Committing your work

**Keep the supplied market files in `data/` and `market-implied-volatility.png` local. Do not commit them or push them to a public repository.**

From `MF1/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare local volatility fits across dates"
```

To share your commits on your fork, run `git push -u origin HEAD`.
