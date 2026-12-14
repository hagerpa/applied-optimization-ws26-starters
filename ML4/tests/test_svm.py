import unittest

import numpy as np

from ml4 import dual, gradient, kernel, primal, project, recover


class SVMTests(unittest.TestCase):
    def test_gaussian_kernel(self):
        X = np.array([[0., 0.], [2., 0.]])
        Z = np.array([[2., 2.]])
        c = np.exp(-0.5)
        np.testing.assert_allclose(kernel(X, 2.), [[1., c], [c, 1.]])
        np.testing.assert_allclose(kernel(X, 2., Z), [[c**2], [c]])

    def test_dual_gradient(self):
        K = np.array([[1., .4, .2], [.4, 1., .3], [.2, .3, 1.]])
        y = np.array([1., -1., -1.])
        mu = np.array([.3, .1, .2])
        g = gradient(K, y, .2, mu)
        np.testing.assert_allclose(g, [-.1, .8, .15])
        for v in (np.array([1., 1., 0.]), np.array([1., 0., 1.])):
            h = 1e-5
            change = dual(K, y, .2, mu + h * v) - dual(K, y, .2, mu - h * v)
            self.assertAlmostEqual(g @ v, change / (2 * h), places=9)

    def test_projection_onto_triangle(self):
        y = np.array([1., -1., -1.])
        vertices = np.array([[0., 0., 0.], [1., 1., 0.], [1., 0., 1.]]) / 3
        for v in (np.array([1., .23, .22]), np.array([-.03, .22, -.1])):
            mu = project(v, y)
            self.assertTrue(np.all((0 <= mu) & (mu <= 1 / 3)))
            self.assertAlmostEqual(y @ mu, 0., places=11)
            # (v − μ)ᵀ(z − μ) ≤ 0 at each vertex, hence throughout M.
            self.assertLessEqual(np.max((vertices - mu) @ (v - mu)), 1e-11)

    def test_recovery_with_all_coordinates_at_bounds(self):
        K = np.eye(4)
        K[1, 2] = K[2, 1] = 1.
        y = np.array([-1., -1., -1., 1.])
        mu = np.array([.25, 0., 0., .25])
        alpha, b = recover(K, y, .5, mu)
        np.testing.assert_allclose(alpha, [-.5, 0., 0., .5])
        self.assertAlmostEqual(b, -1.)
        self.assertAlmostEqual(primal(K, y, .5, alpha, b), .5)
        self.assertAlmostEqual(dual(K, y, .5, mu), .375)

    def test_zero_duality_gap(self):
        K = np.array([[1., .5], [.5, 1.]])
        y = np.array([-1., 1.])
        mu = np.array([.25, .25])
        alpha, b = recover(K, y, .125, mu)
        self.assertAlmostEqual(primal(K, y, .125, alpha, b), .25)
        self.assertAlmostEqual(dual(K, y, .125, mu), .25)
