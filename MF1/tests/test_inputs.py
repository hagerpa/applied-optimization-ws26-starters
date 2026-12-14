import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mf1 import evaluation_grid, load_quotes, roughness


class InputTests(unittest.TestCase):
    def test_market_reference_is_interpolated_in_log_stock_price(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "market_1.csv").write_text("K,T,bid,ask\n1,0.5,0.05,0.06\n")
            np.savez(path / "market_1_ref.npz", times=[1, 0], log_states=[1, -1],
                     volatility=[[0.4, 0.2], [0.3, 0.1]], expiries=[0.5, 1])
            K, T, bid, ask, sigma = load_quotes("market_1", path)
            np.testing.assert_array_equal([K, T, bid, ask], [[1], [0.5], [0.05], [0.06]])
            np.testing.assert_allclose(sigma(0.5, np.exp([-2, 0, 2])), [0.15, 0.25, 0.35])
            (path / "market_1.csv").write_text("K,T,bid,ask\n1,0.25,0.03,0.04\n")
            with self.assertRaisesRegex(ValueError, "maturities"):
                load_quotes("market_1", path)

    def test_grid_penalty_counts_each_neighbor_once(self):
        times, states = evaluation_grid([1, 0.8, 1.2, 1], [1, 0.5, 0.5, 1])
        np.testing.assert_array_equal(times, [0, 0.5, 1])
        np.testing.assert_array_equal(states, [0.8, 1, 1.2])
        self.assertEqual(roughness(lambda t, s: 0.2, times, states), 0)
        # Six time increments of 0.5 and six state increments of 0.2.
        self.assertAlmostEqual(roughness(lambda t, s: np.exp(t + s), times, states),
                               6 * 0.5**2 + 6 * 0.2**2)

    def test_constant_volatility_on_invalid_grid(self):
        for times, states in [([0, np.nan], [1]), ([0], [-1, 1])]:
            with self.subTest(times=times, states=states), self.assertRaises(ValueError):
                roughness(lambda t, s: 0.2, times, states)
