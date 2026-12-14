import unittest
from unittest.mock import patch

import numpy as np

import my_fit


class RegressionTests(unittest.TestCase):
    def test_quadratic_least_squares(self):
        x = np.arange(-2.0, 3.0)
        s = 100 + 10 * x
        quadratic = 5 - 2 * x + 0.5 * x**2
        # This residual is orthogonal to 1, x and x².
        y = quadratic + 0.2 * np.array([1, -4, 6, -4, 1])
        q = my_fit.fit_regression(s, y, degree=2)
        np.testing.assert_allclose(q(s), quadratic)
        np.testing.assert_allclose(np.stack([np.ones_like(x), x, x**2]) @ (y - q(s)),
                                   0, atol=1e-10)

    def test_backward_regression_and_time_zero_decision(self):
        discount = np.exp(-0.05 / 3)
        for s0, value in [(100.0, discount * 8), (90.0, 10.0)]:
            with self.subTest(s0=s0), patch.multiple(my_fit, S0=s0, K=100.0, N=3, T=1.0, r=0.05):
                paths = np.array([[s0, 80, 84, 75], [s0, 92, 94, 105],
                                  [s0, 100, 100, 90], [s0, 108, 106, 101]])
                calls = []

                def fit(s, y, degree):
                    calls.append((s.copy(), y.copy()))
                    if len(calls) == 1:
                        return lambda x: (110 - x) / 2
                    return lambda x: (112 - x) / 4

                V0, q = my_fit.fit_model(paths, degree=1, fit=fit)
                self.assertEqual(len(calls), 2)
                np.testing.assert_array_equal(calls[0][0], paths[:, 2])
                np.testing.assert_allclose(calls[0][1], discount * np.array([25, 0, 10, 0]))
                np.testing.assert_array_equal(calls[1][0], paths[:, 1])
                np.testing.assert_allclose(calls[1][1], discount * np.array([16, 8, 5, 2]))
                self.assertEqual(set(q), {0, 1, 2})
                # The fitted values at t_1 are 20, 8, 3 and 1 after the exercise decision.
                self.assertAlmostEqual(q[0](s0), discount * 8)
                self.assertAlmostEqual(V0, value)
