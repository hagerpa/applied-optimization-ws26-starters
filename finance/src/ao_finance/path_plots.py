"""Stock prices and the decisions made along each path."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def path_figure(paths, K, rows=2):
    """Plot S_k and K above the other quantities at the same dates k = 0, ..., N."""
    n, dates = paths.shape
    fig, axes = plt.subplots(rows, n, figsize=(5 * n, 2.6 * rows), squeeze=False,
                             sharex=True, sharey="row", layout="constrained")
    for (price, *panels), path in zip(axes.T, paths, strict=True):
        price.plot(path, ".-", color="#263b54", linewidth=1.8, markersize=6,
                   label="Stock price")
        price.axhline(K, color="0.5", linestyle="--", label="Strike $K$")
        panels[-1].set_xlabel("Date $k$")
        for ax in panels:
            ax.set_prop_cycle(color=["#006e75", "#bb6827"], linestyle=["-", "--"])
        for ax in (price, *panels):
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Stock price $S_k$")
    axes[0, 0].set_xlim(-0.4, dates - 0.6)
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    return fig, axes


def save_paths(fig, axes, filename):
    """Use one legend for all paths."""
    handles = [line for ax in axes[:, 0] for line in ax.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1),
               ncol=len(handles), frameon=False)
    fig.savefig(filename, dpi=170, bbox_inches="tight")
    plt.close(fig)
