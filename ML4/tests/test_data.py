import unittest

import numpy as np

from ml4.data import load_data


class BanknoteTests(unittest.TestCase):
    def test_samples(self):
        samples = load_data()
        self.assertEqual(len(samples), 3)
        for (X, y), (negative, positive) in zip(samples, [(452, 366), (159, 122), (151, 122)]):
            self.assertEqual(X.shape, (negative + positive, 4))
            self.assertTrue(np.isfinite(X).all())
            self.assertEqual(y.shape, (len(X),))
            self.assertEqual(np.count_nonzero(y == -1), negative)
            self.assertEqual(np.count_nonzero(y == 1), positive)

    def test_equal_rows_stay_together(self):
        seen = set()
        for X, _ in load_data():
            rows = set(map(tuple, X))
            self.assertTrue(seen.isdisjoint(rows))
            seen.update(rows)
        self.assertEqual(len(seen), 1348)

    def test_standardization(self):
        (X, _), *_ = load_data()
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-13)
        np.testing.assert_allclose(X.std(axis=0), 1, atol=1e-13)
