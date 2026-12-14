# ML3 · Pricing an American option by regression

[ML3 project description (PDF)](project_ML3.pdf)

## Set up your working copy

You need Git and Python 3.12 or newer. On macOS or Linux, run these commands to create a virtual environment and install ML3 and the [shared finance package](../finance/). Replace `yourname` with your GitHub username.

```bash
git clone https://github.com/hagerpa/applied-optimization-ws26-starters.git
cd applied-optimization-ws26-starters
git switch -c ml3-yourname
cd ML3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../finance -e .
```

We encourage you to share your work publicly on your own fork. Use your fork’s URL in the clone command above.

In Windows PowerShell, replace the two lines starting with `python3` and `source` with `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

When you open a new terminal, return to `ML3/` and activate `.venv` again.

## A basic solution with polynomial regression

In [my_fit.py](my_fit.py) we fit a quadratic and a cubic polynomial at each date $`t_k`$, $`k=1,\ldots,N-1`$. With $`x=s/K-1`$ and $`p`$ equal to 2 or 3, we use

```math
q_\beta(s)=\beta_1+\beta_2 x+\cdots+\beta_{p+1}x^p.
```

Each row of `X` contains the powers $`1,x,\ldots,x^p`$ for one observed price. Since $`q_\beta`$ is linear in $`\beta`$, `np.linalg.lstsq` fits the coefficients by minimizing $`\|X\beta-y\|_2^2`$. If there are several minimizers, it returns the one with the smallest Euclidean norm.

We draw three independent samples once. Both fits use the same training paths at all dates. We choose the degree with the larger mean discounted payment on the validation paths and then evaluate both rules on the test paths.

```python
from time import process_time
# Measure CPU time in seconds.

import numpy as np

from ao_finance.black_scholes import price_paths
# Simulate stock prices at the exercise dates.
from ml3 import evaluate
# Return exercise times and discounted payments.
from ml3 import reference_tree
# Compute the reference price and the value of waiting at each date.
from ml3.plotting import plot_values
# Compare exercising and waiting at two dates.
from ml3.plotting import plot_exercise
# Show when the selected rule exercises on two paths.


S0, K, T, N = 100.0, 100.0, 1.0, 20
r, sigma = 0.05, 0.2
N_TRAIN, N_VALIDATION, N_TEST = 32768, 32768, 131072
TRAIN_SEED, VALIDATION_SEED, TEST_SEED = 401, 402, 403
DEGREES = (2, 3)
SUBSTEPS = 200  # Tree steps between two exercise dates.
PLOT_DATES = (N // 2, N - 1)
PLOT_PATHS = (15, 4)  # Rows of the test sample.


def draw_paths(n, seed):
    return price_paths(S0, sigma, T, N, n, seed, r=r)


def g(s):
    return np.maximum(K - s, 0.0)


def basis(s, degree):
    x = s / K - 1
    return np.stack([x**j for j in range(degree + 1)], axis=-1)


def fit_regression(s, y, degree):
    """Fit q_beta on the pairs (s_i, y_i) and return the fitted function."""
    X = basis(s, degree)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return lambda x: basis(x, degree) @ beta


def fit_model(paths, degree, fit=fit_regression):
    """Return the backward price estimate and the fitted values of waiting."""
    discount = np.exp(-r * T / N)
    q = {}
    values = g(paths[:, N])
    for k in range(N - 1, 0, -1):
        s = paths[:, k]
        y = discount * values
        q[k] = fit(s, y, degree)
        values = np.maximum(g(s), q[k](s))

    wait0 = discount * values.mean()
    q[0] = lambda s: wait0
    return max(g(S0), wait0), q


def compare():
    train = draw_paths(N_TRAIN, TRAIN_SEED)
    validation = draw_paths(N_VALIDATION, VALIDATION_SEED)
    test = draw_paths(N_TEST, TEST_SEED)

    rules, scores = {}, {}
    for degree in DEGREES:
        start = process_time()
        value0, rules[degree] = fit_model(train, degree)
        seconds = process_time() - start
        _, payments = evaluate(rules[degree], validation, g, r, T)
        scores[degree] = payments.mean()
        print(f"Degree {degree}: backward estimate {value0:.4f}, "
              f"validation mean {scores[degree]:.4f}, fit took {seconds:.3f} CPU s")

    best = max(scores, key=scores.get)
    print(f"Selected degree: {best}")
    for degree, q in rules.items():
        times, payments = evaluate(q, test, g, r, T)
        se = payments.std(ddof=1) / np.sqrt(len(payments))
        print(f"Degree {degree}: test mean {payments.mean():.4f}, standard error {se:.4f}")
        if degree == best:
            plot_exercise(test, times, q, g, K, T, PLOT_PATHS)

    price, wait = reference_tree(S0, r, sigma, T, N, g, SUBSTEPS)
    print(f"Reference price: {price:.4f}")
    plot_values({f"Degree {p}": q for p, q in rules.items()}, wait, g, K, PLOT_DATES)


if __name__ == "__main__":
    compare()
```

From `ML3/`, run `python my_fit.py`. The [binomial tree](src/ml3/reference.py) gives a reference price of **6.0613**. It uses 200 steps between successive exercise dates and allows exercise only at $`t_0,\ldots,t_{20}`$.

| Degree | Backward estimate $`\widehat V_0(S_0)`$ | Validation mean | Test mean | Standard error of the test mean |
|---:|---:|---:|---:|---:|
| 2 | 7.5235 | 5.8446 | 5.9494 | 0.0228 |
| 3 | 6.7590 | 6.0071 | 6.0614 | 0.0211 |

The validation sample selects the cubic. Its backward estimate exceeds the reference price by about 0.70, yet the mean discounted payment is close to the reference. The decision at $`t_k`$ depends only on the sign of $`q_{\widehat\beta_k}(s)-g(s)`$.

![Estimated value of waiting minus the exercise payment at dates 10 and 19 for the tree and both regression fits](exercise.png)

The rule exercises where the curve is at or below zero. At $`k=19`$ and $`s=90`$, the quadratic suggests waiting, while the cubic and the tree suggest exercising. At $`s=120`$, both polynomials give a negative value for waiting. Both rules would exercise for zero even though the put could still pay a positive amount at maturity.

On these two test paths, the lower panels compare the immediate payment $`g(S_k)`$ with the value of waiting estimated by the cubic regression. The purple diamonds mark the stock price and the payment at exercise.

![Stock prices and exercise decisions on two test paths under the cubic rule.](exercise-paths.png)

On the left, the holder exercises at $`k=17`$ because $`g(S_{17})=100-82.34=17.66`$ exceeds the estimated value of waiting (16.84). On the right, the holder waits until maturity and receives 7.24.

## What to improve

**Choose your own family of functions.** In [my_fit.py](my_fit.py), `DEGREES` determines which polynomials we compare. The two lines in `basis` determine the columns of $`X`$.

```python
DEGREES = (2, 3)
```

```python
    x = s / K - 1
    return np.stack([x**j for j in range(degree + 1)], axis=-1)
```

For example, you could use continuous piecewise linear functions and vary the number of intervals near $`K`$. For a neural network you could vary the number of hidden units and write your own `fit_regression`.

**Choose a fitting method.** For a model linear in $`\beta`$, you could replace this line in `fit_regression` by gradient descent on $`\|X\beta-y\|_2^2/n`$.

```python
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
```

**Compare the methods on the same data.** The simplest date is $`k=N-1`$, when `y` is the discounted payment at maturity. At earlier dates, `y` depends on the next fit. To compare two methods at such a date, pass the same `s` and `y` to both here in `fit_model`.

```python
        y = discount * values
        q[k] = fit(s, y, degree)
```

To use your method at every date, add `fit=your_function` to this call in `compare`. Your function takes `s`, `y` and `degree` and returns the fitted function of the stock price.

```python
        value0, rules[degree] = fit_model(train, degree)
```

## Committing your work

From `ML3/`, save your changes on your branch.

```sh
git add my_fit.py
git commit -m "Compare regression fits for ML3"
```

To share your commits on your fork, run `git push -u origin HEAD`.
