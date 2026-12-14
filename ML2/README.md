# ML2 · Hedging with transaction costs

[ML2 project description (PDF)](project_ML2.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install ML2 and the [shared finance package](../finance/). Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c ml2-yourname
cd ML2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../finance -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `ML2/` and activate `.venv` again.

## A basic solution using gradient descent

In [my_fit.py](my_fit.py), `holding` defines the trading rule $`h_\theta`$ and `initial_theta` gives its starting coefficients. The neural network has four inputs, one hidden layer with eight units and 49 coefficients. The sigmoid in the last line of `holding` ensures that $`h_k\in H`$.

At the start of `compare`, we [simulate](../finance/src/ao_finance/black_scholes.py) three independent samples, `train`, `validation` and `test`. We draw them once, before the loops over cost rates and step sizes. Every fit uses the same 8,192 training paths for all 80 gradient steps.

```python
from time import process_time
# Measure CPU time in seconds.

import jax
import jax.numpy as jnp
import numpy as np

from ao_finance.black_scholes import price_paths
# Simulate stock prices at the trading dates.
from ml2 import Model
# Set the option parameters and holding bounds.
from ml2 import hedge
# Return the mean squared payment error and trades.
from ml2 import hedge_and_grad
# Also compute the gradient with respect to theta.
from ml2 import clipped_delta
# Clip u'_k(S_k) to the holding interval.
from ml2.example import plot_history
# Plot the fitting objective against CPU time.
from ml2.example import plot_holdings
# Plot both rules' holdings and portfolio values.


MODEL = Model(S0=100.0, K=100.0, sigma=0.2, T=1.0, N=20, h_min=0.0, h_max=1.0)
KAPPAS = (0.0, 0.001)
N_TRAIN, N_VALIDATION, N_TEST = 8192, 4096, 32768
TRAIN_SEED, VALIDATION_SEED, TEST_SEED = 302, 303, 304
WIDTH, INITIAL_SEED = 8, 301
STEPS = 80
STEP_SIZES = (0.005, 0.02)
PLOT_PATHS = (3, 0)  # Rows of the test sample.


def draw_paths(n, seed):
    return price_paths(MODEL.S0, MODEL.sigma, MODEL.T, MODEL.N, n, seed)


def initial_theta(seed=INITIAL_SEED, width=WIDTH):
    """Return the coefficients of a neural network with four inputs and one hidden layer."""
    if not isinstance(width, int) or width < 1:
        raise ValueError("Use a positive number of hidden units.")
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(width, 4)) / 2
    output = rng.normal(size=width) / np.sqrt(width)
    return np.concatenate((weights.ravel(), np.zeros(width), output, [0.0]))


def holding(theta, k, S, W, previous, model):
    """Return h_theta(t_k, S_k, W_k, h_{k-1}) for each path."""
    width, remainder = divmod(theta.size - 1, 6)
    if width < 1 or remainder:
        raise ValueError("This neural network needs 6 coefficients per hidden unit and one bias.")
    A, b, v, c = jnp.split(theta, [4 * width, 5 * width, 6 * width])
    scale = model.K * model.sigma * np.sqrt(model.T)
    x = jnp.stack((jnp.full_like(S, k / model.N), (S - model.K) / scale, W / scale, previous))
    hidden = jnp.tanh(A.reshape(width, 4) @ x + b[:, None])
    return model.h_min + (model.h_max - model.h_min) * jax.nn.sigmoid(v @ hidden + c[0])


def fit_model(holding, theta0, paths, kappa, alpha, steps=STEPS):
    """Return the fitted coefficients and pairs of f(theta) and elapsed CPU time."""
    theta = theta0.copy()
    history = []
    start = process_time()
    for _ in range(steps):
        (f, _), gradient = hedge_and_grad(holding, theta, paths, kappa, MODEL)
        history.append((float(f), process_time() - start))
        theta -= alpha * np.asarray(gradient)

    f, _ = hedge(holding, theta, paths, kappa, MODEL)
    history.append((float(f), process_time() - start))
    return theta, np.array(history)


def compare(fit_model, holding, theta0):
    """Select the step size on validation paths and compare both rules on test paths."""
    train = draw_paths(N_TRAIN, TRAIN_SEED)
    validation = draw_paths(N_VALIDATION, VALIDATION_SEED)
    test = draw_paths(N_TEST, TEST_SEED)

    # Compile both evaluations before timing the fits.
    hedge(holding, theta0, train, KAPPAS[0], MODEL)[0].block_until_ready()
    hedge_and_grad(holding, theta0, train, KAPPAS[0], MODEL)[1].block_until_ready()

    histories = {}
    for kappa in KAPPAS:
        print(f"Cost rate {kappa:g}")
        fits, errors = {}, {}
        for alpha in STEP_SIZES:
            theta, history = fit_model(holding, theta0.copy(), train, kappa, alpha)
            histories[kappa, alpha] = history
            fits[alpha] = theta
            error, _ = hedge(holding, theta, validation, kappa, MODEL)
            errors[alpha] = float(error)
            print(f"  alpha = {alpha:g}, f: {history[0, 0]:.4f} to {history[-1, 0]:.4f}, "
                  f"CPU time {history[-1, 1]:.3f} s, validation error {errors[alpha]:.4f}")

        best = min(errors, key=errors.get)
        print(f"  Selected alpha = {best:g} on {len(validation)} validation paths")
        print(f"  Evaluation on {len(test)} independent paths")
        strategies = {}
        for label, rule, theta in [("Neural network", holding, fits[best]),
                                   ("Clipped derivative", clipped_delta, None)]:
            error, trades = hedge(rule, theta, test, kappa, MODEL)
            strategies[label] = trades
            cost = np.asarray(trades.costs).mean()
            print(f"  {label}: mean squared payment error {float(error):.4f}, mean cost {cost:.4f}")
        if kappa == KAPPAS[-1]:
            plot_holdings(test, strategies, MODEL, kappa, PLOT_PATHS)

    plot_history(histories, KAPPAS, STEP_SIZES)


if __name__ == "__main__":
    compare(fit_model, holding, initial_theta())
```

The function `hedge_and_grad` uses reverse-mode differentiation in JAX through every update of $`h_k`$ and $`W_k`$. At the kink of $`|h_k-h_{k-1}|`$ we use zero for the slope.

From `ML2/`, run `python my_fit.py`. For each $`\kappa`$, we start both fits at the same $`\theta_0`$ and choose the step size that gives the smaller mean squared payment error on the 4,096 validation paths.

![Fitting objective against CPU time for two step sizes, with and without transaction costs](hedging.png)

We evaluate the selected neural network and the clipped $`u'_k`$ rule on the same 32,768 test paths. The mean cost includes the final sale.

| $`\kappa`$ | Rule | Mean squared payment error | Mean total cost |
|---:|:---|---:|---:|
| 0 | Neural network | 3.8055 | 0 |
| 0 | Clipped $`u'_k`$ | 2.3118 | 0 |
| 0.001 | Neural network | 3.7820 | 0.2490 |
| 0.001 | Clipped $`u'_k`$ | 2.4031 | 0.2445 |

After 80 steps, the validation error is smaller with $`\alpha=0.005`$ for $`\kappa=0`$ and with $`\alpha=0.02`$ for $`\kappa=0.001`$. On the test paths, the clipped $`u'_k`$ rule gives the smaller mean squared payment error in both cases.

The figure shows both rules on two test paths for $`\kappa=0.001`$. In the middle panels, each step up in the number of shares $`h_k`$ is a purchase and each step down is a sale. The bottom panels compare the portfolio value $`W_k`$ before each trade with the call value $`u_k(S_k)`$ (dotted).

![Stock prices, holdings and portfolio values for both trading rules on two test paths.](holdings.png)

At maturity, the circles mark the cash $`\widetilde W_N`$ after the final sale and the diamond marks the payment $`g(S_N)`$. On the left, the seller owes 35.85 and has 31.26 with the neural network or 33.33 with the clipped $`u'_k`$ rule. On the right, the call pays zero, but the two rules leave deficits of 1.38 and 2.47, respectively.

In `compare`, `trades.holdings[i, k]` and `trades.wealth[i, k]` give $`h_k`$ and $`W_k`$ on test path `i` for $`k < N`$. The final cash and total trading cost are `trades.cash[i]` and `trades.costs[i]`.

## What to improve

**Choose your own optimization method.** In [my_fit.py](my_fit.py), replace the following lines in `fit_model` with your own update.

```python
        (f, _), gradient = hedge_and_grad(holding, theta, paths, kappa, MODEL)
        history.append((float(f), process_time() - start))
        theta -= alpha * np.asarray(gradient)
```

You could adapt the step size or estimate the gradient from a random subset of the fitting paths. For the plot in [ML2, *Methodology*](project_ML2.pdf), return the fitted coefficients and a two-column NumPy array. Each row gives $`f(\theta)`$ on all fitting paths and the elapsed CPU time.

**Try a different trading rule.** In `holding`, the following lines turn the four inputs at date $`t_k`$ into one holding per path.

```python
    x = jnp.stack((jnp.full_like(S, k / model.N), (S - model.K) / scale, W / scale, previous))
    hidden = jnp.tanh(A.reshape(width, 4) @ x + b[:, None])
    return model.h_min + (model.h_max - model.h_min) * jax.nn.sigmoid(v @ hidden + c[0])
```

You could vary the number of units in the hidden layer by changing `WIDTH`, or add more hidden layers. For each new layer, initialize its weights and biases in `initial_theta` and extract them from `theta` in `holding`. Apply each layer to the output of the previous one using JAX operations and return one holding in $`H`$ per path.

For example, how does the fit change if the neural network learns a correction $`r_\theta`$ to $`u'_k(S_k)`$?

```math
h_k = \min(h_{\max}, \max(h_{\min}, u'_k(S_k) + r_\theta(t_k,S_k,W_k,h_{k-1}))).
```

The [function `call_value_delta(k, S, model)`](src/ml2/hedging.py) in `ml2` returns $`u_k(S_k)`$ and $`u'_k(S_k)`$. You could use `v @ hidden + c[0]` as the correction so that it can have either sign.

Pass your method, trading rule and starting coefficients to `compare` at the end of [my_fit.py](my_fit.py).

```python
    compare(fit_model, holding, initial_theta())
```

## Committing your work

From `ML2/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare fitting methods for ML2"
```

To share your commits on your fork, run `git push -u origin HEAD`.
