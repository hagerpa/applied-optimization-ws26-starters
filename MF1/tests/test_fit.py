import unittest
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import numpy as np


class FitTests(unittest.TestCase):
    def test_objective_uses_both_grid_directions_for_a_time_dependent_model(self):
        times = np.array([0.0, 0.5])
        states = np.array([0.8, 1.2])

        def model(theta):
            log_v, b = theta
            return lambda t, s: np.exp(log_v + t + b * (s - 1))

        def prices(sigma, strikes, maturities):
            return sigma(maturities, strikes)

        mid = prices(model((np.log(0.2), 0.8)), states, times)
        spread = 0.01
        weight = 0.25
        quotes = (states, times, mid - spread, mid + spread, None)
        script = Path(__file__).resolve().parents[1] / "my_fit.py"
        fit_model = run_path(str(script))["fit_model"]
        with patch.dict(fit_model.__globals__, local_volatility=model, price=prices):
            fit, sigma = fit_model(quotes, (times, states), penalty_weight=weight)

        self.assertTrue(fit.success, fit.message)
        stock_change = np.log(sigma(0, states[1]) / sigma(0, states[0]))
        self.assertGreater(stock_change, 0.1)
        # Two time edges and two stock-price edges on this grid.
        penalty = 2 * (times[1] - times[0]) ** 2 + 2 * stock_change ** 2
        data_error = np.mean(((prices(sigma, states, times) - mid) / spread) ** 2)
        self.assertAlmostEqual(fit.fun, data_error + weight * penalty)

    def test_power_fit_and_penalty(self):
        strikes = np.array([0.8, 1.2])
        maturities = np.array([0.75, 0.75])
        v, b = 0.24, -1.2
        mid = v * strikes ** b
        spread = np.array([0.02, 0.04])
        quotes = (strikes, maturities, mid - spread, mid + spread, None)
        grid = (np.array([0.0, 0.25, 0.5, 0.75]), np.array([0.8, 1.0, 1.2]))

        def prices(sigma, K, T):
            return np.array([sigma(t, k) for t, k in zip(T, K)])

        script = Path(__file__).resolve().parents[1] / "my_fit.py"
        with patch("mf1.price", side_effect=prices) as pricer:
            starter = run_path(str(script))
            fit_model = starter["fit_model"]
            flat = starter["local_volatility"]((np.log(v), 0.0))
            np.testing.assert_allclose(flat(0.25, strikes), [v, v])
            penalties = []
            for weight in (0.0, 10.0):
                pricer.reset_mock()
                fit, sigma = fit_model(quotes, grid, penalty_weight=weight)
                self.assertTrue(fit.success, fit.message)
                self.assertEqual(fit.pricing_calls, pricer.call_count)
                levels = prices(sigma, strikes, maturities)
                log_values = np.log([[sigma(t, s) for s in grid[1]] for t in grid[0]])
                time_changes = np.diff(log_values, axis=0)
                stock_changes = np.diff(log_values, axis=1)
                penalty = np.sum(time_changes ** 2) + np.sum(stock_changes ** 2)
                penalties.append(penalty)
                data_error = np.mean(((levels - mid) / spread) ** 2)
                self.assertAlmostEqual(fit.fun, data_error + weight * penalty)
                if weight == 0:
                    states = np.array([0.7, 0.9, 1.0, 1.3])
                    np.testing.assert_allclose(sigma(0.25, states), v * states ** b, atol=1e-4)

            # Prices that would require volatility outside the permitted range.
            outside = np.array([1.04, 0.04])
            quotes = (strikes, maturities, outside - spread, outside + spread, None)
            fit, sigma = fit_model(quotes, grid, penalty_weight=0.0)
            self.assertTrue(fit.success, fit.message)
            np.testing.assert_allclose(sigma(0, strikes), [1.0, 0.05], atol=1e-5)
        self.assertGreater(penalties[0], 0)
        self.assertLess(penalties[1], penalties[0])
