import unittest

import numpy as np
from scipy.special import ndtr

from mf3 import price, simulate


def unit_leverage(t, s):
    return 1.0


class PricingTests(unittest.TestCase):
    def test_unordered_quotes_use_the_same_paths_at_exact_maturities(self):
        K = np.array([0.95, 1.05, 1.0, 0.95])
        T = np.array([0.5, 30 / 365, 0.5, 30 / 365])
        times, S, v = simulate(unit_leverage, T, 128, 0.03, 21)
        self.assertEqual(S.shape, (len(times), 128))
        self.assertEqual(v.shape, S.shape)
        self.assertTrue(np.all((v > 0) & (S > 0)))
        self.assertTrue(np.all((np.diff(times) > 0) & (np.diff(times) <= 0.03 + 1e-14)))
        prices, se = price(unit_leverage, K, T, 128, 0.03, 21)
        for k, t, value, error in zip(K, T, prices, se, strict=True):
            j, = np.flatnonzero(times == t)
            puts = np.maximum(k - S[j], 0)
            self.assertAlmostEqual(value, 1 - k + puts.mean())
            self.assertAlmostEqual(error, puts.std(ddof=1) / np.sqrt(128))

    def test_one_step_at_the_money(self):
        # On the first step, v_0 = 0.04 and L = 1 give the Black price.
        T = 0.1
        times, S, _ = simulate(unit_leverage, [T], 8192, T, 83)
        np.testing.assert_array_equal(times, [0, T])
        self.assertLess(abs(S[-1].mean() - 1), 4 * S[-1].std(ddof=1) / np.sqrt(8192))
        prices, se = price(unit_leverage, [1.0], [T], 8192, T, 83)
        exact = 2 * ndtr(0.1 * np.sqrt(T)) - 1
        self.assertLess(abs(prices[0] - exact), 4 * se[0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate(unit_leverage, [0.25], 16, 0, 31)
        with self.assertRaises(ValueError):
            price(unit_leverage, [1.0], [0.1, 0.5], 16, 0.05, 31)
        with self.assertRaises(ValueError):
            price(unit_leverage, [1.0], [0.1], 1, 0.05, 31)
