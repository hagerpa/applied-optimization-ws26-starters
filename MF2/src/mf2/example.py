"""Compare call prices for the fitted L and for L = 1 with C_D(K, T)."""

import argparse
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from ao_finance.bergomi import simulate
from ao_finance.plotting import maturity_label, plot_smile, save_smiles
from ao_finance.pricing import call_estimates
from ao_finance.volatility import MIXTURES

from .targets import MARKETS, load_target


def simulation_grid(T, steps):
    """Return t_0, ..., t_N and the indices of the distinct maturities in increasing order."""
    dates = np.union1d(0.0, T)
    intervals = len(dates) - 1
    if steps < max(2, intervals):
        raise ValueError("Use at least two steps and at least one per maturity interval.")
    # Give each interval one step, then divide the remaining steps in proportion to time.
    indices = np.arange(len(dates)) + np.rint((steps - intervals) * dates / dates[-1]).astype(int)
    return np.interp(np.arange(steps + 1), indices, dates), indices[1:]


def compare(fit_model, case, n_fit, n_test, steps, fit_seed, test_seed):
    """Fit on n_fit paths, then estimate prediction and pricing errors on n_test new paths."""
    sigma_D, K, T, C_D = load_target(case)
    times, indices = simulation_grid(T, steps)
    start = perf_counter()
    leverage, mean = fit_model(sigma_D, times, n_fit, fit_seed)
    fit_seconds = perf_counter() - start

    S, v = simulate(leverage, times, n_test, test_seed)
    fitted_stock = S[indices]
    mse = np.mean([np.mean((mean(times[j], S[j]) - v[j]) ** 2) for j in range(1, steps)])
    del S, v
    S, _ = simulate(lambda t, s: 1.0, times, n_test, test_seed)

    print(f"{case}: {n_fit} fitting paths, {n_test} evaluation paths, {steps} time steps")
    print(f"Calibration: {fit_seconds:.2f} s, {(steps - 1) * n_fit:,} distinct regression observations")
    print(f"Mean squared prediction error for v_t on new paths with fitted L: {mse:.3g}")

    fig, axes = plt.subplots(1, len(indices), squeeze=False, sharey=True,
                             figsize=(5 * len(indices), 3.9), layout="constrained")
    for ax, j, stock in zip(axes[0], indices, fitted_stock, strict=True):
        maturity = times[j]
        at_date = T == maturity
        strikes, target = K[at_date], C_D[at_date]
        fitted, se_fit = call_estimates(stock, strikes)
        bergomi, se_bergomi = call_estimates(S[j], strikes)
        label = maturity_label(maturity)
        print(f"\n{label}")
        print("     K    target   Bergomi     s.e.    fitted     s.e.")
        for i, strike in enumerate(strikes):
            print(f"{strike:6.3f}  {target[i]:8.5f}  {bergomi[i]:8.5f} {se_bergomi[i]:8.5f}"
                  f"  {fitted[i]:8.5f} {se_fit[i]:8.5f}")
        for name, prices in [("Bergomi", bergomi), ("Fitted", fitted)]:
            rmse = np.sqrt(np.mean((prices - target) ** 2))
            print(f"{name} root mean squared price error: {rmse:.5f}")
        ax.set_title(f"{case} · {label}")
        plot_smile(ax, strikes, maturity, (target, bergomi, fitted))

    save_smiles(fig, axes[0, 0], case)
    plt.close(fig)


def main(fit_model, *, case, n_fit, n_test, steps, fit_seed, test_seed):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default=case, choices=(*MIXTURES, *MARKETS))
    parser.add_argument("--fit-paths", type=int, default=n_fit)
    parser.add_argument("--test-paths", type=int, default=n_test)
    parser.add_argument("--steps", type=int, default=steps)
    args = parser.parse_args()
    compare(fit_model, args.case, args.fit_paths, args.test_paths, args.steps, fit_seed, test_seed)
