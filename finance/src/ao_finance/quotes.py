"""Normalized call quotes in observation order."""

from pathlib import Path

import numpy as np


def read_quotes(path, *, exact_columns=False):
    """Read K, T (in years), bid and ask, with one row per option."""
    path = Path(path)
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=float, ndmin=1)
    columns = ("K", "T", "bid", "ask")
    names = rows.dtype.names or ()
    if not rows.size or not set(columns).issubset(names) or (exact_columns and names != columns):
        raise ValueError(f"{path.name} must contain quotes with columns K,T,bid,ask.")
    K, T, bid, ask = (rows[name] for name in columns)
    if not np.all(np.isfinite([K, T, bid, ask])) or np.any(
        (K <= 0) | (T <= 0) | (bid < 0) | (ask < bid)
    ):
        raise ValueError(f"{path.name} contains an invalid quote.")
    return K, T, bid, ask
