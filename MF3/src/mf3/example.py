"""Fit L and compare simulated prices with the midpoints on independent paths."""

import argparse
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from ao_finance.plotting import maturity_label, plot_smile, save_smiles

from .pricing import price
from .quotes import load_quotes


def compare(fit_model, case, n_paths, max_dt, fit_seed, n_test, dt_test, test_seed):
    """Fit once, then estimate C_theta - m and its sampling error at both maturities."""
    quotes = load_quotes(case)
    K, T, bid, ask = quotes
    mid = (bid + ask) / 2
    start = perf_counter()
    fit, L = fit_model(quotes, n_paths, max_dt, seed=fit_seed)
    seconds = perf_counter() - start
    if not getattr(fit, "success", True):
        raise RuntimeError(fit.message)
    value = fit.fun @ fit.fun if np.ndim(fit.fun) else fit.fun
    print(f"{case}: theta = {fit.x}, f = {value:.6g}")
    print(f"Calibration: {seconds:.2f} s, {fit.pricing_calls} price evaluations, "
          f"{fit.pricing_calls * n_paths:,} paths")
    print(fit.message)

    fitted, se = price(L, K, T, n_test, dt_test, seed=test_seed)
    bergomi, _ = price(lambda t, s: 1.0, K, T, n_test, dt_test, seed=test_seed)
    print(f"Independent evaluation: {n_test:,} paths per model, maximum step {dt_test:g} years")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 3.9), layout="constrained")
    for ax, maturity in zip(axes, np.unique(T), strict=True):
        at_date = T == maturity
        strikes = K[at_date]
        label = maturity_label(maturity)
        print(f"\n{label}\n      K      mid    fitted     error      s.e.")
        for i in np.flatnonzero(at_date):
            print(f"{K[i]:7.4f}  {mid[i]:7.5f}   {fitted[i]:7.5f}  "
                  f"{fitted[i] - mid[i]:+8.5f}   {se[i]:7.5f}")
        for name, prices in [("Bergomi", bergomi), ("Fitted", fitted)]:
            rmse = np.sqrt(np.mean((prices[at_date] - mid[at_date]) ** 2))
            print(f"{name} root mean squared price error: {rmse:.5f}")

        ax.set_title(f"{case} · {label}")
        bid_ask = (bid[at_date], ask[at_date]) if case == "spx" else None
        plot_smile(ax, strikes, maturity, (mid[at_date], bergomi[at_date], fitted[at_date]),
                   bid_ask=bid_ask)

    save_smiles(fig, axes[0], case)
    plt.close(fig)


def main(fit_model, *, case, n_fit, max_dt, fit_seed, test_seed, test_path_factor, test_step_factor):
    """For evaluation, multiply the path count by test_path_factor and divide the maximum
    time step by test_step_factor.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("synthetic_moderate", "spx"), default=case)
    parser.add_argument("--paths", type=int, default=n_fit)
    parser.add_argument("--max-dt", type=float, default=max_dt)
    args = parser.parse_args()
    n_test = test_path_factor * args.paths
    dt_test = args.max_dt / test_step_factor
    compare(fit_model, args.case, args.paths, args.max_dt, fit_seed, n_test, dt_test, test_seed)
