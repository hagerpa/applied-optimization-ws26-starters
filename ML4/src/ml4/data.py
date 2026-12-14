"""Banknote Authentication, Volker Lohweg (2012), https://doi.org/10.24432/C55P57.

Split and standardized under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.
"""

from importlib.resources import files

import numpy as np


def load_data():
    """Return (X, y) for fitting, choosing (σ, λ) and testing, in that order."""
    with files(__package__).joinpath("banknotes.npz").open("rb") as source:
        with np.load(source) as data:
            return tuple((data[f"X_{key}"], data[f"y_{key}"])
                         for key in ("train", "settings", "test"))
