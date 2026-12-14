import unittest
from unittest.mock import patch

import numpy as np

from lp1 import grid
from my_fit import TOL, solve


class SolverTests(unittest.TestCase):
    def checked_solve(self, B, b, c, u, x0, pi0):
        initial_x, initial_pi = x0.copy(), pi0.copy()
        x, pi, mu, steps = solve(B, b, c, u, x0, pi0)
        np.testing.assert_array_equal(x0, initial_x)
        np.testing.assert_array_equal(pi0, initial_pi)
        self.assertGreaterEqual(steps, 0)
        np.testing.assert_allclose(B @ x, b, atol=TOL, rtol=0)
        self.assertTrue(np.all((x >= -TOL) & (x <= u + TOL)))
        self.assertTrue(np.all(mu >= -TOL))
        self.assertTrue(np.all(B.T @ pi - mu <= c + TOL))
        self.assertLessEqual(abs(c @ x - (b @ pi - u @ mu)), TOL)
        return x, pi, mu

    def test_capacity_prediction_on_three_parallel_edges(self):
        B = np.array([[1., 1., 1.], [-1., -1., -1.]])
        b, c = np.array([10., -10.]), np.array([1., 4., 10.])
        u = np.array([8., 5., 10.])
        x, pi, mu = self.checked_solve(B, b, c, u, np.array([0., 0., 10.]), np.zeros(2))
        self.assertAlmostEqual(c @ x, 16., places=6)

        # The second edge can carry only three more units.
        for delta, prediction, actual in [(-0.1, 0.3, 0.3), (-6., 18., 36.)]:
            changed = u.copy()
            changed[0] += delta
            new_x, _, _ = self.checked_solve(B, b, c, changed, x, pi)
            self.assertAlmostEqual(-mu[0] * delta, prediction, places=6)
            self.assertAlmostEqual(c @ (new_x - x), actual, places=6)

    def test_warm_start_after_closing_edges(self):
        net = grid(4, 0, 10, 100, 704)
        closed = grid(4, 0.05, 10, 100, 704)
        B, b, c = net.B, net.b, net.c
        x, pi, _ = self.checked_solve(B, b, c, net.u, net.x0, np.zeros_like(b))
        self.assertTrue(np.any(x > closed.u + TOL))
        cold, _, _ = self.checked_solve(B, b, c, closed.u, net.x0, np.zeros_like(b))
        warm, _, _ = self.checked_solve(B, b, c, closed.u, x, pi)
        self.assertAlmostEqual(c @ cold, c @ warm, places=6)

    @patch("my_fit.BLOCK", 1)
    @patch("my_fit.MAX_BLOCKS", 1)
    def test_zero_gap_does_not_imply_balance(self):
        # The first update leaves x = 0 and both objective values equal to zero.
        B = np.array([[1.], [-1.]])
        b = np.array([1., -1.])
        with self.assertRaises(RuntimeError):
            solve(B, b, np.zeros(1), np.ones(1), np.zeros(1), np.zeros(2))
