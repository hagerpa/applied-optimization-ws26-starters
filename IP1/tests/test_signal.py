import unittest

import numpy as np

from ip1 import generate, objective, reference


class SignalTests(unittest.TestCase):
    def test_observations_and_unobserved_signal(self):
        U, A, y, J, beta, x = generate(16, 9, 3, 0., 3101)
        np.testing.assert_allclose(U.T @ U, np.eye(16), atol=1e-13)
        self.assertTrue(np.all(np.diff(J) > 0))
        np.testing.assert_array_equal(A, U[J])
        np.testing.assert_allclose(y, x[J], atol=1e-14)
        missing = np.setdiff1d(np.arange(16), J)
        self.assertEqual(len(missing), 7)
        np.testing.assert_allclose(x[missing], U[missing] @ beta, atol=1e-14)

        v = np.arange(9.)
        self.assertAlmostEqual(v @ (U @ beta)[J], (A.T @ v) @ beta)

    def test_project_signal(self):
        _, _, y, J, beta, x = generate(256, 128, 8, 0.02, 3101)
        np.testing.assert_array_equal(np.flatnonzero(beta) + 1, [3, 54, 67, 76, 84, 161, 184, 247])
        self.assertFalse(np.array_equal(y, x[J]))

    def test_invalid_inputs(self):
        for n, s, sigma in [(8, 1, 0.), (3, 4, 0.), (3, 0, 0.), (3, 1, -0.1)]:
            with self.assertRaises(ValueError):
                generate(8, n, s, sigma, 3101)
        for lam in (0., -1.):
            with self.assertRaises(ValueError):
                reference(np.eye(2), np.ones(2), lam)


class ReferenceTests(unittest.TestCase):
    def check_bound(self, A, y, lam, optimum):
        lower, bound = reference(A, y, lam)
        self.assertTrue(0 <= bound <= 1e-8)
        self.assertLessEqual(lower, optimum + 1e-13)
        self.assertLessEqual(optimum, lower + bound + 1e-13)

    def test_identity_design(self):
        A, y, lam = np.eye(4), np.array([2., -1., 0.5, -0.25]), 0.125
        # Soft thresholding at n * lam = 0.5 gives the exact minimizer.
        beta = np.array([1.5, -0.5, 0., 0.])
        self.assertAlmostEqual(objective(A, y, lam, beta), 45 / 128)
        self.check_bound(A, y, lam, 45 / 128)

    def test_zero_minimizer(self):
        _, A, y, _, _, _ = generate(16, 9, 3, 0.02, 3101)
        lam_max = np.linalg.norm(A.T @ y, np.inf) / len(y)
        self.check_bound(A, y, lam_max, y @ y / (2 * len(y)))
        self.check_bound(A, np.zeros_like(y), lam_max, 0.)
