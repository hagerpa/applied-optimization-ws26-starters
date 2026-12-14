"""Compare fitted and reference values of waiting at selected exercise dates."""

import matplotlib.pyplot as plt
import numpy as np

from ao_finance.path_plots import path_figure, save_paths


def plot_exercise(paths, times, q, g, K, T, indices):
    """Compare g(S_k) with q_k(S_k) up to the exercise time on each path."""
    N = paths.shape[1] - 1
    prices = paths[list(indices)]
    stops = np.rint(times[list(indices)] * N / T).astype(int)
    observed = np.arange(N + 1) <= stops[:, None]
    fig, axes = path_figure(np.where(observed, prices, np.nan), K)
    for (price, decision), s, stop in zip(axes.T, prices, stops, strict=True):
        payment = g(s[:stop + 1])
        wait = [np.asarray(q[k](s[k:k+1])).item() for k in range(min(stop + 1, N))]
        title = "At maturity" if stop == N else "Early exercise"
        price.set_title(rf"{title}  ·  $S_{{{stop}}}={s[stop]:.2f}$  ·  Put payment {payment[-1]:.2f}",
                        fontsize=11)
        decision.plot(payment, marker=".", linewidth=1.8, label="Exercise now")
        decision.plot(wait, marker=".", linewidth=1.8, label="Wait")
        color = "#69489b"
        price.vlines(stop, s[stop], s[stop] + payment[-1], color=color, linewidth=2)
        for ax, value in ((price, s[stop]), (decision, payment[-1])):
            ax.axvline(stop, color=color, linestyle=":", linewidth=1.2)
            ax.scatter(stop, value, marker="D", s=48, color=color, edgecolor="white", zorder=3)
            ax.margins(y=0.1)
        action = "Expiry" if stop == N and payment[-1] == 0 else "Exercise"
        side = -1 if stop > N / 2 else 1
        lift = 34 if payment[-1] < 0.65 * decision.get_ylim()[1] else 0
        decision.annotate(rf"{action} at $k={stop}$", (stop, payment[-1]),
                          xytext=(24 * side, lift), textcoords="offset points",
                          ha="right" if side < 0 else "left", va="center", color=color,
                          bbox=dict(facecolor="white", edgecolor="none", pad=1),
                          arrowprops=dict(arrowstyle="->", color=color, shrinkB=6))
    axes[1, 0].set_ylabel("Value at $t_k$")
    save_paths(fig, axes, "exercise-paths.png")


def plot_values(rules, wait, g, K, dates):
    """Plot q_k(s) - g(s) and its tree reference. Exercise when the difference is nonpositive."""
    dates = sorted(set(dates) - {0})
    if not dates:
        return
    fig, axes = plt.subplots(1, len(dates), figsize=(5 * len(dates), 3.8),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, k in zip(axes[0], dates, strict=True):
        stock, continuation = wait[k]
        s = np.linspace(max(stock[0], 0.75 * K), min(stock[-1], 1.25 * K), 401)
        ax.axhline(0, color="0.5", linewidth=1)
        ax.plot(s, np.interp(s, stock, continuation) - g(s), color="black",
                linewidth=2, label="Tree reference")
        ax.set_prop_cycle(color=["#006e75", "#bb6827", "#69489b", "#384f75"])
        for label, q in rules.items():
            ax.plot(s, q[k](s) - g(s), label=label, linewidth=1.7)
        ax.set(title=rf"$k={k}$", xlabel="Stock price $s$")
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Value of waiting minus exercise payment")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1),
               ncol=len(labels), frameon=False)
    fig.savefig("exercise.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
