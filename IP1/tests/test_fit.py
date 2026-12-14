import unittest

import numpy as np

from ip1 import generate, objective, reference
from my_fit import fit


class FitTests(unittest.TestCase):
    def test_one_step_with_identity(self):
        y = np.array([3., 1., -2., -0.5])
        betas, seconds = fit(np.eye(4), y, lam=0.25, step=4, steps=1)
        np.testing.assert_array_equal(betas[0], np.zeros(4))
        np.testing.assert_allclose(betas[1], [2., 0., -1., 0.])
        self.assertEqual(seconds[0], 0.)
        self.assertGreaterEqual(seconds[1], 0.)

    def test_cosine_fit(self):
        U, A, y, J, _, x = generate(256, 128, 8, 0.02, 3101)
        lam = 0.05 * np.linalg.norm(A.T @ y, np.inf) / len(y)
        lower, bound = reference(A, y, lam)
        for step in (64, 128):
            betas, seconds = fit(A, y, lam, step, steps=100)
            self.assertTrue(np.all(np.diff(seconds) >= 0))
            values = np.array([objective(A, y, lam, b) for b in betas])
            self.assertLessEqual(np.diff(values).max(), 1e-14)
            self.assertGreaterEqual(values[-1], lower - 1e-13)
            self.assertLessEqual(values[-1], lower + bound + 1e-12)

            beta = betas[-1]
            grad = A.T @ (A @ beta - y) / len(y)
            active = beta != 0
            np.testing.assert_allclose(grad[active], -lam * np.sign(beta[active]), atol=1e-9)
            self.assertLessEqual(np.abs(grad[~active]).max(), lam + 1e-9)
            missing = np.setdiff1d(np.arange(len(x)), J)
            error = (U @ beta - x)[missing]
            self.assertAlmostEqual(np.sqrt(np.mean(error**2)), 0.013779, places=5)
