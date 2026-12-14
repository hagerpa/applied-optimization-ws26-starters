"""Rainfall shares on the two grids used in OT1."""

from importlib.resources import files

import numpy as np


def images(r):
    """Return the normalized images at 17:00, 17:10 and 17:20 in that order."""
    if r not in (16, 32):
        raise ValueError("Choose r = 16 or r = 32.")
    with files(__package__).joinpath("rainfall.npz").open("rb") as source:
        with np.load(source) as data:
            return data[f"mass_{r}"]


def _cells(image):
    """Return positive shares and cell centers in (column, row) order."""
    rows, cols = np.nonzero(image)
    return image[rows, cols], (np.column_stack((cols, rows)) + 0.5) / len(image)


def load_data(r):
    """Return a, b, x, y from the endpoints and the observed middle image c."""
    first, c, last = images(r)
    a, x = _cells(first)
    b, y = _cells(last)
    return a, b, x, y, c


def midpoint(P, x, y, r):
    """Distribute Pᵢⱼ at (xᵢ + yⱼ)/2 over adjacent cell centers on the r × r grid."""
    position = (x[:, None] + y[None, :]) * (r / 2) - 0.5
    position = position.clip(0, r - 1)
    left, top = np.floor(position).astype(int).transpose(2, 0, 1)
    dx, dy = position[..., 0] - left, position[..., 1] - top
    estimate = np.zeros((r, r))
    for col, wx in ((left, 1 - dx), (np.minimum(left + 1, r - 1), dx)):
        for row, wy in ((top, 1 - dy), (np.minimum(top + 1, r - 1), dy)):
            np.add.at(estimate, (row, col), P * wx * wy)
    return estimate
