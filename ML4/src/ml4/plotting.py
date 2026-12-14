"""Fitting observations and convergence of projected gradient ascent."""

import matplotlib.pyplot as plt

from .data import load_data


def plot_gap(history, tol):
    """Plot f(α,b) − D(μ) against elapsed time, including construction of K."""
    seconds, gap = history.T
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.semilogy(seconds, gap, color="#155476", linewidth=2)
    ax.axhline(tol, color="#c35919", linestyle="--", label="Tolerance")
    ax.plot(seconds[-1], gap[-1], "o", color="#155476")
    ax.set(xlabel="Elapsed time (s)", ylabel=r"Duality gap $f - D$", xlim=(0, None))
    ax.legend(frameon=False)
    fig.savefig("classification.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_data(X, y, rows=(360, 584)):
    """Show standardized variance and skewness for the ML4 fitting observations."""
    fig, ax = plt.subplots(figsize=(7.6, 4.9), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#e1e6e9", linewidth=0.65)
    for label, marker, color in [(-1, "o", "#155476"), (1, "^", "#c35919")]:
        x = X[y == label]
        ax.scatter(x[:, 0], x[:, 1], s=25, color=color, marker=marker, alpha=0.8,
                   edgecolors="white", linewidths=0.4, label=rf"$y_i={label:+d}$")
    center = X[list(rows), :2].mean(axis=0)
    ax.scatter(*center, s=94, facecolors="none", edgecolors="#172836", linewidths=1.35)
    ax.annotate(f"X[{rows[0]}] and X[{rows[1]}]", center, xytext=(-1.85, 1.04),
                color="#172836",
                arrowprops=dict(arrowstyle="-", shrinkB=6, color="#172836"))
    ax.set(xlabel="Variance (standardized)", ylabel="Skewness (standardized)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3)
    fig.savefig("observations.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    (X, y), _, _ = load_data()
    plot_data(X, y)
