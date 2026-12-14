"""Local volatility functions and their corresponding normalized call prices."""

from pathlib import Path

import numpy as np

from ao_finance.volatility import MIXTURES, mixture_target, reference_grid, tabulated_volatility

__all__ = ["MARKETS", "MIXTURES", "load_target", "reference_grid"]

MARKETS = ("market_1", "market_2")


def load_target(case="synthetic_moderate", data_dir="data"):
    """Return sigma_D, K, T (in years) and C_D(K, T) computed for this sigma_D."""
    if case in MIXTURES:
        return mixture_target(case)
    if case not in MARKETS:
        raise ValueError(f"Unknown target {case!r}. Choose from {', '.join((*MIXTURES, *MARKETS))}.")
    path = Path(data_dir) / f"{case}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Place the course-supplied {case}.npz in {path.parent}.")
    with np.load(path, allow_pickle=False) as table:
        if table["case"].item() != case:
            raise ValueError(f"{path.name} contains the wrong market case.")
        sigma_D = tabulated_volatility(table["times"], table["log_states"], table["volatility"],
                                       increasing=True)
        K, T, prices = (table[name] for name in ("K", "T", "C_D"))
    if K.ndim != 1 or K.size == 0 or T.shape != K.shape or prices.shape != K.shape:
        raise ValueError(f"{path.name} needs one maturity and one price per strike.")
    if not np.all(np.isfinite([K, T, prices])) or np.any(
        (K <= 0) | (T <= 0) | (prices < np.maximum(1 - K, 0)) | (prices > 1)
    ):
        raise ValueError(f"{path.name} contains an invalid strike, maturity or normalized call price.")
    return sigma_D, K, T, prices
