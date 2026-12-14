"""Compare the implied volatilities of the target and two simulated models."""

import numpy as np

from .pricing import implied_volatility


def maturity_label(maturity):
    """Express a maturity in years as whole months or days."""
    months = 12 * maturity
    return f"{months:g} months" if months.is_integer() else f"{365 * maturity:g} days"


def plot_smile(ax, strikes, maturity, estimates, *, bid_ask=None):
    """Plot implied volatilities for the target, L = 1 and the fitted L at maturity T."""
    target = "Target" if bid_ask is None else "Midpoint"
    styles = [(target, "black", "-", None), ("Bergomi (L = 1)", "#bb6827", "--", "^"),
              ("Fitted leverage", "#006e75", "-", "o")]
    for prices, (label, color, line, marker) in zip(estimates, styles, strict=True):
        iv = implied_volatility(prices, strikes, maturity)
        missing = ~np.isfinite(iv)
        if missing.any():
            print(f"{label}: no implied volatility for the price estimates at K = {strikes[missing]}")
        ax.plot(strikes, 100 * iv, color=color, linestyle=line, marker=marker,
                linewidth=0.8 if label == "Midpoint" else None,
                markersize=4, fillstyle="none", label=label)
    if bid_ask is not None:
        low, high = 100 * implied_volatility(bid_ask, strikes, maturity)
        ax.errorbar(strikes, (low + high) / 2, yerr=(high - low) / 2, fmt="none",
                    ecolor="#69489b", capsize=2, label="Bid–ask", zorder=3)
    ax.set_xlabel("Normalized strike")


def save_smiles(fig, ax, case):
    """Use one vertical scale and one legend for all maturities."""
    ax.set_ylabel("Implied volatility (%)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1),
               ncol=len(labels), frameon=False)
    fig.savefig(f"{case}-smile.png", dpi=170, bbox_inches="tight")
