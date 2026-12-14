import unittest
from math import erf, sqrt

import numpy as np

from ao_finance.black_scholes import price_paths
from ml2 import Model, call_value_delta, clipped_delta, hedge, hedge_and_grad
from my_fit import holding, initial_theta


class HedgingTests(unittest.TestCase):
    def test_call_and_derivative(self):
        value, delta = call_value_delta(0, 100)
        self.assertAlmostEqual(float(value), 100 * erf(0.1 / sqrt(2)), places=11)
        self.assertAlmostEqual(float(delta), (1 + erf(0.1 / sqrt(2))) / 2, places=11)
        s, eps = np.array([95.0, 100.0, 105.0]), 1e-4
        up, _ = call_value_delta(19, s + eps)
        down, _ = call_value_delta(19, s - eps)
        _, delta = call_value_delta(19, s)
        np.testing.assert_allclose((np.asarray(up) - np.asarray(down)) / (2 * eps), delta, atol=1e-9)

    def test_trades_and_final_sale(self):
        model = Model(N=3, h_min=0.25, h_max=0.75)
        paths = np.array([[100, 125, 75, 120]])
        h0 = (1 + erf(0.1 / sqrt(2))) / 2
        W0 = 100 * (2 * h0 - 1)
        for kappa in (0, 0.001):
            f, trades = hedge(clipped_delta, None, paths, kappa, model)
            np.testing.assert_allclose(trades.holdings, [[h0, 0.75, 0.25]])
            W1 = W0 + 25 * h0 - kappa * 100 * h0
            W2 = W1 - 50 * 0.75 - kappa * 125 * (0.75 - h0)
            np.testing.assert_allclose(trades.wealth, [[W0, W1, W2]])
            cost = kappa * (100 * h0 + 125 * (0.75 - h0) + 75 * 0.5 + 120 * 0.25)
            cash = W0 + 25 * h0 - 50 * 0.75 + 45 * 0.25 - cost
            np.testing.assert_allclose(trades.costs, [cost])
            np.testing.assert_allclose(trades.cash, [cash])
            self.assertAlmostEqual(float(f), (cash - 20)**2)

            # Zero coefficients give h_k = 1/2 at all dates.
            f, trades = hedge(holding, np.zeros(7), paths, kappa, model)
            cost = kappa * (100 + 120) / 2
            np.testing.assert_allclose(trades.costs, [cost])
            np.testing.assert_allclose(trades.cash, [W0 + 10 - cost])
            self.assertAlmostEqual(float(f), (W0 + 10 - cost - 20)**2)

    def test_gradient_through_holdings_and_wealth(self):
        paths = price_paths(100, 0.2, 1, 20, 6, seed=400)
        theta = initial_theta(seed=11, width=2)
        (f, trades), gradient = hedge_and_grad(holding, theta, paths, 0.001)
        h = np.asarray(trades.holdings)
        self.assertTrue(np.all((0 <= h) & (h <= 1)))
        changes = np.diff(h, axis=1, prepend=0, append=0)
        costs = 0.001 * (paths * np.abs(changes)).sum(axis=1)
        cash = 100 * erf(0.1 / sqrt(2)) + (h * np.diff(paths, axis=1)).sum(axis=1) - costs
        np.testing.assert_allclose(trades.cash, cash)
        np.testing.assert_allclose(trades.costs, costs)
        self.assertAlmostEqual(float(f), np.mean((cash - np.maximum(paths[:, -1] - 100, 0))**2))

        def loss(x):
            value, result = hedge(holding, x, paths, 0.001)
            perturbed = np.diff(result.holdings, axis=1, prepend=0, append=0)
            np.testing.assert_array_equal(np.sign(perturbed), np.sign(changes))
            return float(value)

        eps = 1e-6
        differences = [(loss(theta + d) - loss(theta - d)) / (2 * eps)
                       for d in eps * np.eye(len(theta))]
        np.testing.assert_allclose(gradient, differences, rtol=2e-6, atol=1e-6)

    def test_invalid_inputs(self):
        theta = initial_theta()
        paths = np.full((2, 21), 100.0)
        with self.assertRaises(ValueError):
            hedge(holding, theta, paths[:, 1:], 0)
        with self.assertRaises(ValueError):
            hedge(holding, theta, paths, -0.01)
        with self.assertRaises(ValueError):
            hedge(holding, theta[:-1], paths, 0)
        with self.assertRaises(ValueError):
            call_value_delta(20, 100)
