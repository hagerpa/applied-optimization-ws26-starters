"""Fitting objectives, holdings and portfolio values along simulated paths."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator
# Place ticks on a logarithmic scale.

from ao_finance.path_plots import path_figure, save_paths
from .hedging import call_value_delta


def plot_holdings(paths, strategies, model, kappa, indices):
    """Compare W_k with u_k(S_k) for k < N and final cash with the call payment."""
    prices = paths[list(indices)]
    fig, axes = path_figure(prices, model.K, rows=3)
    dates = np.arange(model.N + 1)
    values, _ = call_value_delta(dates[:-1], prices[:, :-1], model)
    for (price, position, portfolio), i, u in zip(axes.T, indices, np.asarray(values), strict=True):
        payment = max(paths[i, -1] - model.K, 0)
        price.set_title(rf"$\kappa={kappa:g}$  ·  Call payment {payment:.2f}", fontsize=11)
        for label, trades in strategies.items():
            h = np.asarray(trades.holdings)[i]
            position.step(dates, np.append(h, 0), where="post", label=label, linewidth=1.9)
            W = np.append(np.asarray(trades.wealth)[i], np.asarray(trades.cash)[i])
            portfolio.plot(dates, W, linewidth=1.9, marker="o", markevery=[-1], markersize=4)
        portfolio.plot(dates, np.append(u, payment), color="#69489b", linestyle=":",
                       linewidth=2, marker="D", markevery=[-1], markersize=5, label="Call value")
    axes[1, 0].set_ylabel("Units held $h_k$")
    axes[2, 0].set_ylabel("Portfolio value")
    save_paths(fig, axes, "holdings.png")


def plot_history(histories, rates, step_sizes):
    """Plot f(theta) against CPU time for each pair (kappa, alpha)."""
    fig, axes = plt.subplots(1, len(rates), sharey=True, squeeze=False,
                             figsize=(5 * len(rates), 3.6), layout="constrained")
    for ax, kappa in zip(axes[0], rates, strict=True):
        ax.set_prop_cycle(color=["#006e75", "#bb6827", "#69489b", "#384f75"])
        for alpha in step_sizes:
            values, seconds = histories[kappa, alpha].T
            ax.plot(seconds, values, label=rf"$\alpha={alpha:g}$", linewidth=1.6)

        ax.set(title=rf"$\kappa={kappa:g}$", xlabel="CPU time (seconds)", yscale="log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 4, 6)))
        ax.yaxis.set_major_formatter("{x:g}")
        ax.minorticks_off()
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
    axes[0, 0].set_ylabel(r"Fitting objective $f(\theta)$")
    fig.savefig("hedging.png", dpi=170)
    plt.close(fig)
