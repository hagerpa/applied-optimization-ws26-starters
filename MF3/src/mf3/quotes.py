"""Normalized call quotes for direct calibration."""

from pathlib import Path

from ao_finance.quotes import read_quotes
from ao_finance.volatility import mixture_target


def load_quotes(case="synthetic_moderate", data_dir="data"):
    """Return K, T (in years), bid and ask. For the synthetic case b_j = a_j = C_D(K_j,T_j)."""
    if case == "synthetic_moderate":
        _, K, T, target = mixture_target(case)
        return K, T, target, target.copy()
    if case != "spx":
        raise ValueError("Choose 'synthetic_moderate' or 'spx'.")
    path = Path(data_dir) / "spx.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Place the course-supplied spx.csv in {path.parent}.")
    return read_quotes(path, exact_columns=True)
