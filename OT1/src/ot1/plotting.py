"""Observed and estimated rainfall shares on a common scale."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .images import images


def plot_images(r, estimate):
    """Compare the estimate with the three observed images on the same r × r grid."""
    first, middle, last = images(r)
    frames = (first, estimate, middle, last)
    titles = ("17:00 · Input", "17:10 · Estimate", "17:10 · Observed", "17:20 · Input")
    limit = max(frame.max() for frame in frames)
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.2), layout="constrained")
    for ax, frame, title in zip(axes, frames, titles):
        im = ax.imshow(frame, cmap="Blues", interpolation="nearest", vmin=0, vmax=limit)
        ax.set_title(title, fontsize=11, color="#155476" if frame is estimate else "#243447")
        ax.set(xticks=[], yticks=[])
        for edge in ax.spines.values():
            edge.set_color("#9aadb8")
    bar = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.56, aspect=40,
                       pad=0.05, format=PercentFormatter(xmax=1, decimals=1))
    bar.set_label("Share of the total rainfall in each image")
    fig.savefig("rainfall.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
