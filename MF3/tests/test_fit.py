import unittest
from unittest.mock import patch

import numpy as np

from ao_finance.grid import evaluation_grid, roughness
from mf3 import price
from mf3.example import main
from my_fit import fit_model, leverage, projected_gradient


class CalibrationTests(unittest.TestCase):
    def test_evaluation_uses_the_selected_fitting_settings(self):
        for args, case, n_fit, dt in [([], "synthetic_moderate", 64, 0.1),
                                      (["--case", "spx", "--paths", "32", "--max-dt", "0.05"],
                                       "spx", 32, 0.05)]:
            with self.subTest(case=case), patch("sys.argv", ["my_fit.py", *args]), \
                    patch("mf3.example.compare") as compare:
                main(fit_model, case="synthetic_moderate", n_fit=64, max_dt=0.1,
                     fit_seed=7, test_seed=8, test_path_factor=3, test_step_factor=2)
                compare.assert_called_once_with(fit_model, case, n_fit, dt, 7, 3 * n_fit, dt / 2, 8)

    def test_projection_and_one_sided_differences(self):
        def f(x):
            self.assertTrue(np.all((-1 <= x) & (x <= 1)))
            return (x[0] - 2)**2 + (x[1] + 3)**2

        fit = projected_gradient(f, x0=[0, 0], bounds=(-1, 1))
        np.testing.assert_array_equal(fit.x, [1, -1])
        self.assertEqual(fit.nit, 1)
        self.assertEqual(fit.fun, 5)

    def test_backtracking_halves_the_step(self):
        fit = projected_gradient(lambda x: 4 * x[0]**2, x0=[1], bounds=(-10, 10), steps=1)
        self.assertEqual(fit.nit, 1)
        self.assertAlmostEqual(fit.x[0], -0.5e-5, places=8)

    def test_bounds_and_constant_extension(self):
        L = leverage(np.log([4, 1, 0.25]), [0.8, 1.0, 1.2])
        np.testing.assert_allclose(L(0.1, [0.2, 0.9, 1.1, 2.0]), [4, 2, 0.5, 0.25])

    def test_objective_and_simulation_count(self):
        K = np.array([0.95, 1.0, 1.05, 0.9, 1.0, 1.1])
        T = np.repeat([0.1, 0.25], 3)
        paths, step, seed = 256, 0.05, 71
        mid, _ = price(lambda t, s: 0.85 * s**(-1.5), K, T, paths, step, seed)
        half = np.array([0, 0.0001, 0.0003, 0, 0.0005, 0.0001])
        quotes = K, T, mid - half, mid + half
        with patch("my_fit.price", wraps=price) as pricing:
            fit, L = fit_model(quotes, paths, step, seed, penalty_weight=0.2)
        self.assertGreater(fit.nit, 0)
        self.assertLessEqual(fit.nit, 20)
        self.assertEqual(fit.pricing_calls, pricing.call_count)
        self.assertGreaterEqual(fit.pricing_calls, 1 + 4 * fit.nit)
        for call in pricing.call_args_list:
            self.assertEqual(call.args[3:], (paths, step, seed))

        times, states = evaluation_grid(K, T)
        for t in times:
            self.assertTrue(np.all((0.25 <= L(t, states)) & (L(t, states) <= 4)))
        penalty = roughness(L, times, states)
        self.assertGreater(penalty, 0)
        prices, _ = price(L, K, T, paths, step, seed)
        errors = (prices - mid) / np.maximum(half, 0.0002)
        self.assertAlmostEqual(fit.fun, np.mean(errors**2) + 0.2 * penalty)
