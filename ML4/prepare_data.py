"""Prepare the three ML4 samples from the UCI text file listed in DATA.md."""

import hashlib
import sys
from pathlib import Path

import numpy as np


SHA256 = "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9"
SEED = 2701


def split(X, y):
    """Divide each class into three sets, keeping equal rows of X together."""
    groups = {}
    for i, x in enumerate(X):
        groups.setdefault(tuple(x), []).append(i)

    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = [[], [], []]
    for label in (-1, 1):
        rows = [group for _, group in sorted(groups.items()) if y[group[0]] == label]
        n = len(rows)
        parts = np.split(rng.permutation(n), [int(0.6 * n), int(0.8 * n)])
        for sample, part in zip(samples, parts):
            for i in part:
                sample.extend(rows[i])
    return tuple(np.sort(sample) for sample in samples)


def prepare(source, destination):
    """Standardize all rows using the means and standard deviations of the fitting set."""
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the original UCI text file listed in DATA.md.")
    table = np.loadtxt(source, delimiter=",")
    X, y = table[:, :4], 2 * table[:, 4] - 1
    train, settings, test = split(X, y)
    mean, scale = X[train].mean(axis=0), X[train].std(axis=0)
    X = (X - mean) / scale
    np.savez_compressed(destination,
                        X_train=X[train], y_train=y[train],
                        X_settings=X[settings], y_settings=y[settings],
                        X_test=X[test], y_test=y[test],
                        train_indices=train, settings_indices=settings, test_indices=test,
                        feature_mean=mean, feature_scale=scale)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python prepare_data.py path/to/data_banknote_authentication.txt")
    prepare(Path(sys.argv[1]), Path(__file__).parent / "src/ml4/banknotes.npz")
