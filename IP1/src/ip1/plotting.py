"""Signal values, cosine coefficients and objective error."""

import matplotlib.pyplot as plt
import numpy as np


BLUE = "#155476"
ORANGE = "#c35919"
TEAL = "#00796e"


def plot_signal(U, beta, y, J, *, x_star=None, show=None, ax=None):
    """Plot Uβ and the measurements y at J, numbering points from 1."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3), layout="constrained")
    stop = len(U) if show is None else min(show, len(U))
    j = np.arange(1, stop + 1)
    if x_star is not None:
        ax.plot(j, x_star[:stop], color=BLUE, lw=2, label=r"Signal $x^\star$")
        missing = np.setdiff1d(np.arange(stop), J)
        if missing.size:
            i = missing[np.argmax(x_star[missing])]
            ax.annotate(rf"$j={i+1}$", (i + 1, x_star[i]), xytext=(0, 21),
                        textcoords="offset points", ha="center", color=BLUE,
                        arrowprops=dict(arrowstyle="->", color=BLUE))
            ax.margins(y=0.20)
    ax.plot(j, U[:stop] @ beta, color=ORANGE, lw=1.8, ls="--", label=r"Estimate $U\widehat\beta$")
    ax.scatter(J[J < stop] + 1, y[J < stop], s=28, facecolors="white", edgecolors=TEAL,
               linewidths=1.6, zorder=3, label=r"Observations $y_i$")
    ax.set(xlim=(0.5, stop + 0.5), xlabel=r"Point $j$", ylabel="Signal value")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, ncol=3)
    return ax


def plot_results(U, beta, y, J, beta_star, x_star, seconds, difference, bound, show):
    """Save the fit and F_λ(βₖ) − L, where L is the reference lower bound."""
    fig, axes = plt.subplot_mosaic([["signal", "signal"], ["cosines", "objective"]],
                                  figsize=(11, 6), layout="constrained")
    for ax in axes.values():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    plot_signal(U, beta, y, J, x_star=x_star, show=show, ax=axes["signal"])
    ax = axes["cosines"]
    ax.axhline(0, color="0.5", lw=0.8)
    for b, color, marker, label in [(beta_star, BLUE, "o", r"$\beta^\star$"),
                                     (beta, ORANGE, "x", r"$\widehat\beta$")]:
        j = np.flatnonzero(b)
        ax.vlines(j + 1, 0, b[j], color=color, lw=1.3)
        ax.scatter(j + 1, b[j], color=color, marker=marker, s=30, label=label)
    ax.set(xlabel=r"Cosine index $\ell$", ylabel="Coefficient")
    ax.legend(loc="upper right", ncol=2, frameon=False)

    ax = axes["objective"]
    ax.plot(1000 * seconds, difference, color=BLUE, lw=2)
    if bound > 0:
        ax.axhline(bound, color=ORANGE, ls="--", label="Reference error bound")
        ax.legend(loc="upper right", frameon=False)
    if np.all(difference > 0):
        ax.set_yscale("log")
    ax.set(xlabel="CPU time (ms)", ylabel=r"$F_\lambda(\beta_k) - L$")
    fig.savefig("recovery.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
