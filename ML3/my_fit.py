"""Price a put by fitting the value of waiting at each exercise date."""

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
