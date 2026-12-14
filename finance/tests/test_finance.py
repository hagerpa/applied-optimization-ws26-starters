import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from scipy.special import ndtr

from ao_finance.grid import log_differences, roughness
from ao_finance.plotting import plot_smile
from ao_finance.quotes import read_quotes
from ao_finance.volatility import tabulated_volatility


class FinanceTests(unittest.TestCase):
    def test_log_differences_and_squared_penalty(self):
        def sigma(t, s):
            return np.exp(2 * t - s)

        grid = ([0, 0.25, 1], [0.8, 1.2])
        dt, ds = log_differences(sigma, *grid)
        np.testing.assert_allclose(dt, [[0.5, 0.5], [1.5, 1.5]])
        np.testing.assert_allclose(ds, [[-0.4], [-0.4], [-0.4]])
        self.assertAlmostEqual(roughness(sigma, *grid), (dt**2).sum() + (ds**2).sum())

    def test_table_order_and_boundary_values(self):
        table = np.array([[0.3, 0.2], [0.5, 0.4]])
        up = tabulated_volatility([0, 1], [-1, 1], table, increasing=True)
        down = tabulated_volatility([1, 0], [1, -1], table[::-1, ::-1])
        for sigma in (up, down):
            np.testing.assert_allclose(sigma([0, 0.5, 2], np.exp([-2, 0, 2])), [0.3, 0.35, 0.4])
        with self.assertRaises(ValueError):
            tabulated_volatility([1, 0], [-1, 1], table, increasing=True)

    def test_quote_columns(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "quotes.csv"
            path.write_text("T,K,bid,ask,id\n0.5,1,0.07,0.09,1\n")
            np.testing.assert_allclose(read_quotes(path), [[1], [0.5], [0.07], [0.09]])
            with self.assertRaises(ValueError):
                read_quotes(path, exact_columns=True)
            path.write_text("K,T,bid,ask\n1,0.5,0.09,0.07\n")
            with self.assertRaisesRegex(ValueError, "quotes.csv contains an invalid quote"):
                read_quotes(str(path))

    def test_smile_uses_call_prices_on_both_sides_of_one(self):
        K = np.array([0.85, 1, 1.15])
        T = 0.5

        def calls(sigma):
            std = sigma * np.sqrt(T)
            d1 = -np.log(K) / std + std / 2
            return ndtr(d1) - K * ndtr(d1 - std)

        ax = Mock()
        plot_smile(ax, K, T, (calls(0.2), calls(0.3), calls(0.25)),
                   bid_ask=(calls(0.19), calls(0.21)))
        for call, level in zip(ax.plot.call_args_list, [20, 30, 25], strict=True):
            np.testing.assert_allclose(call.args[1], level, atol=1e-8)
        np.testing.assert_allclose(ax.errorbar.call_args.args[1], 20, atol=1e-8)
        np.testing.assert_allclose(ax.errorbar.call_args.kwargs["yerr"], 1, atol=1e-8)
