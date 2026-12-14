"""Path and acceleration for one run of OC1."""

import matplotlib.pyplot as plt
import numpy as np


def plot_path(problem, z0, z):
    """Show both paths and the two acceleration components of the last iterate."""
    fig, (path, controls) = plt.subplots(1, 2, figsize=(10, 3.25),
                                         width_ratios=(1.35, 1), layout="constrained")
    blue, orange = "#155476", "#b65123"
    for ax in (path, controls):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e6e9", linewidth=0.65)
    for center, radius in zip(problem.centers, problem.radii):
        path.add_patch(plt.Circle(center, radius, facecolor="#ffebd4", edgecolor=orange))
    tau = np.linspace(0, problem.dt, 11)[None, :, None]
    for point, label, style, color in [(z0, "Starting path", "--", "#626d79"),
                                        (z, "Last iterate", "-", blue)]:
        p, v, a = problem.unpack(point)
        curve = p[:-1, None] + tau * v[:-1, None] + 0.5 * tau**2 * a[:, None]
        path.plot(*curve.reshape(-1, 2).T, style,
                  color=color, linewidth=1.9, label=label)
    path.scatter(*np.stack([problem.start, problem.target]).T, color=blue, zorder=3)
    path.set(xlabel=r"$p_1$", ylabel=r"$p_2$", aspect="equal")
    path.margins(y=0.2)
    path.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)

    times = problem.dt * np.arange(problem.n + 1)
    a = problem.unpack(z)[2]
    for i, color in enumerate((blue, orange)):
        controls.stairs(a[:, i], times, baseline=None, label=rf"$a_{{k,{i+1}}}$", color=color, linewidth=1.8)
    controls.set(xlim=(0, times[-1]), xlabel=r"Time $t$", ylabel="Acceleration")
    controls.legend(frameon=False, loc="upper right", ncol=2)
    fig.savefig("path.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
