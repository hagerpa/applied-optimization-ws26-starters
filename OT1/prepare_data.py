"""Reproduce the two OT1 grids from the rainymotion files listed in DATA.md."""

import hashlib
from pathlib import Path
import sys

import h5py
import numpy as np


SHA256 = {
    "data.h5": "831eb96ccbd55ec7d76bd48ca6ce2f13c403a127cea47aa83251f0ff70e5c173",
    "RY_mask.npy": "c77041e04b23b7d605698130c185d52ca6e3a4afc28b21a3a7127fefe054cce0",
}
TIMES = ("201605291700", "201605291710", "201605291720")
CROP = np.s_[250:506, 300:556]


def prepare(folder, destination):
    """Sum rainfall in each block, then divide by the total in the crop at that time."""
    for name, digest in SHA256.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the file in DATA.md.")
    if np.load(folder / "RY_mask.npy", allow_pickle=False)[CROP].any():
        raise ValueError("The crop contains cells outside the radar coverage.")
    with h5py.File(folder / "data.h5") as source:
        frames = np.stack([source[t][CROP] for t in TIMES]).astype(float)
    if not np.isfinite(frames).all() or np.any(frames < 0) or np.any(frames.sum(axis=(1, 2)) <= 0):
        raise ValueError("Expected finite nonnegative images with positive rainfall totals.")
    grids = {}
    for r in (16, 32):
        totals = frames.reshape(3, r, 256 // r, r, 256 // r).sum(axis=(2, 4))
        grids[f"mass_{r}"] = totals / totals.sum(axis=(1, 2), keepdims=True)
    np.savez_compressed(destination, **grids)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python prepare_data.py path/to/rainymotion/data")
    prepare(Path(sys.argv[1]), Path(__file__).parent / "src/ot1/rainfall.npz")
