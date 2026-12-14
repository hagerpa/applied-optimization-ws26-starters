import unittest

import numpy as np

from my_fit import sinkhorn
from ot1 import cost, errors, objective


class TransportTests(unittest.TestCase):
    def test_symmetric_problem(self):
        a = np.array([0.5, 0.5])
        x = np.array([[0.25, 0.25], [0.75, 0.25]])
        C = cost(x, x)
        np.testing.assert_allclose(C, [[0., 0.25], [0.25, 0.]])
        eps = 0.25 / np.log(3)
        P, steps = sinkhorn(a, a, C, eps, 1e-12, 10)
        np.testing.assert_allclose(P, np.array([[3., 1.], [1., 3.]]) / 8)
        self.assertEqual(steps, 1)
        self.assertAlmostEqual(objective(P, a, a, C, eps), eps * np.log(1.5))
        self.assertAlmostEqual(objective(np.diag(a), a, a, C, eps), eps * np.log(2.))

    def test_objective_for_zero_mass(self):
        a, b = np.array([1.]), np.array([0.3, 0.7])
        zeros = np.zeros((1, 2))
        self.assertAlmostEqual(objective(zeros, a, b, zeros, 0.3), 0.3)

    def test_check_both_sums(self):
        a, b = np.array([0.4, 0.6]), np.array([0.2, 0.3, 0.5])
        C = np.array([[0., 0.25, 1.], [1., 0.25, 0.]])
        first, _ = sinkhorn(a, b, C, 0.2, 1., 1)
        row, col = errors(first, a, b)
        self.assertLess(col, 1e-14)
        self.assertGreater(row, 1e-3)
        with self.assertRaises(RuntimeError):
            sinkhorn(a, b, C, 0.2, 1e-10, 1)
        P, _ = sinkhorn(a, b, C, 0.2, 1e-10, 500)
        np.testing.assert_allclose(P.sum(axis=1), a, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(P.sum(axis=0), b, atol=1e-10, rtol=0.)

    def test_epsilon(self):
        a, C = np.array([1.]), np.array([[1.]])
        with self.assertRaises(ValueError):
            sinkhorn(a, a, C, 0., 1e-6, 10)
        with self.assertRaises(FloatingPointError):
            sinkhorn(a, a, C, 1e-6, 1e-6, 10)
