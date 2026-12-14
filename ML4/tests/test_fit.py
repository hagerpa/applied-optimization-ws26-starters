import unittest
from unittest.mock import patch

import numpy as np

from ml4 import kernel, load_data, primal
from my_fit import TOL, fit, predict


class FitTests(unittest.TestCase):
    def test_fit_and_gap(self):
        sigma, lam = 1., 0.01
        (X, y), (X_val, y_val), _ = load_data()
        X, X_val = X[:, :2], X_val[:, :2]
        alpha, b, steps, history = fit(X, y, sigma, lam)
        K = kernel(X, sigma)
        self.assertGreater(steps, 0)
        self.assertTrue(np.all(np.diff(history[:, 0]) >= 0))
        self.assertTrue(np.all(history[:-1, 1] > TOL))
        mu = lam * y * alpha
        self.assertAlmostEqual(y @ mu, 0., places=10)
        self.assertGreaterEqual(mu.min(), 0.)
        self.assertLessEqual(mu.max(), 1 / len(y) + 1e-14)
        D = mu.sum() - lam / 2 * (alpha @ K @ alpha)
        gap = primal(K, y, lam, alpha, b) - D
        self.assertAlmostEqual(history[-1, 1], gap)
        self.assertTrue(0 <= gap <= TOL)
        labels = predict(X, sigma, alpha, b, X_val)
        self.assertEqual(np.count_nonzero(labels != y_val), 29)

    def test_prediction_at_zero(self):
        X = np.eye(2)
        np.testing.assert_array_equal(predict(X, 1., np.zeros(2), 0., X), [1, 1])

    def test_unreached_tolerance(self):
        with patch("my_fit.MAX_STEPS", 0), self.assertRaises(RuntimeError):
            fit(np.eye(2), np.array([-1., 1.]), 1., .01)
