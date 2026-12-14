"""Minimum costs and optimal flows on the grid."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot_flows(net, e, base, changed, capacity, tol):
    """Label the flows x before and after the change in u_e."""
    grid, selected, direct = "#006e75", "#874591", "#bf5a18"
    r = len(net.direct)
    d0 = net.u[net.direct[0]]
    vertices = net.positions[:-1]
    # Draw s on both sides so its direct edges do not cross the grid.
    sources = np.array([[-1.35, (r-1)/2], [r+0.35, (r-1)/2]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for ax, x, limit in zip(axes, (base, changed), (net.u[e], capacity), strict=True):
        ax.set(aspect="equal", xlim=(-1.7, r+0.7), ylim=(-0.42, r-0.58))
        ax.axis("off")
        ax.set_title(rf"$u_{{{e}}}={limit:g}$     $c^\top x={net.c @ x:g}$",
                     fontsize=13)
        for k in range(r):
            ax.plot([0, r-1], [k, k], color="#e2e7ec", lw=1, zorder=0)
            ax.plot([k, k], [0, r-1], color="#e2e7ec", lw=1, zorder=0)

        for j in np.union1d(np.flatnonzero(x > tol), [e]):
            tail, head = net.edges[j]
            a, b = net.positions[[tail, head]]
            color = selected if j == e else grid
            if tail == len(vertices):
                if j in net.direct:
                    a = sources[1]
                    color = direct
                else:
                    a = sources[0]
            width = (0.8 + 2.4 * x[j] / d0) * 4 / r
            ax.annotate("", b, a, arrowprops=dict(
                arrowstyle="-|>", color=color, lw=width, mutation_scale=48/r,
                shrinkA=36/r, shrinkB=40/r))
            if r <= 4:
                offset = (0.17, 0) if a[0] == b[0] else (0, 0.17)
                if tail == len(vertices):
                    offset = (0, 0.18 + 0.07 * abs(b[1] - a[1]))
                ax.text(*((a + b)/2 + offset), f"{x[j]:g}",
                        ha="center", va="center", color=color, fontsize=11)

        ax.scatter(*vertices.T, s=(84/r)**2, color="#263b54", zorder=3)
        ax.scatter(*sources.T, s=440, color="#263b54", zorder=3)
        for point in sources:
            ax.text(*point, "$s$", ha="center", va="center", color="white", fontsize=13)
        if r <= 4:
            for v, point in enumerate(vertices):
                ax.text(*point, str(v), ha="center", va="center", color="white", fontsize=9)

    tail, head = net.edges[e]
    labels = [(grid, "Via the grid"), (selected, rf"$e={e}$  $({tail}\to {head})$"),
              (direct, "Directly from $s$")]
    handles = [Line2D([], [], lw=3, color=color, label=label) for color, label in labels]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1),
               ncol=3, frameon=False, fontsize=11)
    fig.savefig("flow.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
