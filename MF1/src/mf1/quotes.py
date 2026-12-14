"""Read normalized call quotes and the matching reference volatility."""

from pathlib import Path

import numpy as np

from ao_finance.quotes import read_quotes
from ao_finance.volatility import tabulated_volatility

from .synthetic import SYNTHETIC_CASES, synthetic_quotes


MARKET_CASES = ("market_1", "market_2")


def _market_reference(path, maturities):
    with np.load(path, allow_pickle=False) as table:
        times = table["times"]
        log_states = table["log_states"]
        volatility = table["volatility"]
        expiries = table["expiries"]
    if not np.all(np.isin(maturities, expiries)):
        raise ValueError(f"{path.name} does not contain the maturities of these quotes")
    sigma_ref = tabulated_volatility(times, log_states, volatility)
    sigma_ref.breakpoints = expiries
    return sigma_ref


def load_quotes(case, data_dir="data"):
    """Return (K, T, bid, ask, sigma_ref) for one market or synthetic case.

    K, bid and ask are normalized, and T is in years. sigma_ref(t,s) is the
    fitted market reference or the function that generated the synthetic prices.
    For a market case, data_dir holds its CSV and reference table.
    """
    if case in SYNTHETIC_CASES:
        return synthetic_quotes(case)
    if case not in MARKET_CASES:
        raise ValueError(f"Choose one of {', '.join((*MARKET_CASES, *SYNTHETIC_CASES))}.")

    directory = Path(data_dir)
    csv_path = directory / f"{case}.csv"
    ref_path = directory / f"{case}_ref.npz"
    for path in (csv_path, ref_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Put {csv_path.name} and {ref_path.name} in {directory}, "
                "or use a synthetic case."
            )
    K, T, bid, ask = read_quotes(csv_path)
    return K, T, bid, ask, _market_reference(ref_path, T)
