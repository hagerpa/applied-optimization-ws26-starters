import unittest

import numpy as np

from ao_finance.black_scholes import price_paths


class PricePathTests(unittest.TestCase):
    def test_log_returns(self):
        for r in (0.0, 0.05):
            S = price_paths(100, 0.2, 1, 4, 3, seed=5, r=r)
            self.assertEqual(S.shape, (3, 5))
            np.testing.assert_array_equal(S[:, 0], 100)
            Z = np.random.default_rng(5).standard_normal((3, 4))
            np.testing.assert_allclose(np.diff(np.log(S), axis=1), (r - 0.02) / 4 + 0.1 * Z)

    def test_fixed_seed_and_zero_volatility(self):
        S = price_paths(100, 0.2, 1, 20, 2, seed=10)
        np.testing.assert_array_equal(S, price_paths(100, 0.2, 1, 20, 2, seed=10))
        self.assertFalse(np.array_equal(S, price_paths(100, 0.2, 1, 20, 2, seed=11)))
        np.testing.assert_array_equal(price_paths(100, 0, 1, 20, 2, seed=10), 100)
