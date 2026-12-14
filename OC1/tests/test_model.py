import unittest

import numpy as np

from oc1 import Problem


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem(8, 4., (-2., 0.), (2., 0.), 2., 2., [(0., 0.)], [0.5])

    def test_start(self):
        q = self.problem
        z = q.starting_point("upper")
        p, v, _ = q.unpack(z)
        np.testing.assert_allclose(q.A @ z, q.b, atol=1e-14)
        np.testing.assert_allclose(p[4], [0., 0.6], atol=1e-14)
        np.testing.assert_allclose(v[4], [2., 0.], atol=1e-14)
        self.assertAlmostEqual(q.objective(z)[0], 2.72)
        self.assertLessEqual(q.inequalities(z)[0].max(), 1e-14)
        self.assertAlmostEqual(q.clearance(z), 0.1)

    def test_motion_and_bounds(self):
        q = Problem(4, 3., (-1., 1.), (1., 3.), 2., 1., [(0., 0.), (1., 1.)], [0.4, 0.2])
        z = np.random.default_rng(42).normal(size=q.A.shape[1])
        p, v, a = q.unpack(z)
        h = q.dt
        expected = np.concatenate(((p[1:] - p[:-1] - h * v[:-1] - h**2 * a / 2).ravel(),
                                   (v[1:] - v[:-1] - h * a).ravel(),
                                   p[0] - q.start, p[-1] - q.target, v[0], v[-1]))
        np.testing.assert_allclose(q.A @ z - q.b, expected, atol=1e-14)
        g, _ = q.inequalities(z)
        bounds = [u @ u - 4. for u in v] + [u @ u - 1. for u in a]
        disks = [r**2 - (x - c) @ (x - c) for c, r in zip(q.centers, q.radii) for x in p]
        np.testing.assert_allclose(g, bounds + disks)

    def test_derivatives(self):
        q = self.problem
        z = q.starting_point("perturbed", seed=3)
        u = np.random.default_rng(8).normal(size=z.shape)
        h = 1e-5
        for f in (q.objective, q.inequalities):
            difference = (f(z + h * u)[0] - f(z - h * u)[0]) / (2 * h)
            np.testing.assert_allclose(f(z)[1] @ u, difference, atol=1e-9)

    def test_grid_size(self):
        q = Problem(10, 4., (-2., 0.), (2., 0.), 2., 2., [(0., 0.)], [0.5])
        with self.assertRaisesRegex(ValueError, "divisible by four"):
            q.starting_point("upper")
