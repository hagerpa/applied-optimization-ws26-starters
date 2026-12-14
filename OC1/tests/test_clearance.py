import unittest

import numpy as np

from oc1.clearance import clearance


class ClearanceTests(unittest.TestCase):
    def test_curved_path_enters_second_disk_between_grid_points(self):
        p = np.array([[0.75, 1.1875], [1.25, 1.1875]])
        v = np.array([[1., -0.5], [1., 0.5]])
        a = np.array([[0., 2.]])
        centers = np.array([[0.75, 1.25], [1., 1.]])
        radii = np.array([0.03125, 0.25])
        self.assertTrue(np.all(np.linalg.norm(p[:, None] - centers, axis=2) > radii))
        # At τ = 1/4 the path passes through (1, 1 + 1/8).
        self.assertAlmostEqual(clearance(p, v, a, 0.5, centers, radii), -0.125)

    def test_line_tangent_to_disk(self):
        p = np.array([[-1., 1.], [1., 1.]])
        v = np.array([[1., 0.], [1., 0.]])
        self.assertAlmostEqual(clearance(p, v, np.zeros((1, 2)), 2., np.zeros((1, 2)), [1.]), 0.)

    def test_stationary_path_and_supplied_endpoint(self):
        p = np.array([[2., 0.], [2., 0.]])
        v, a, centers = np.zeros_like(p), np.zeros((1, 2)), np.zeros((1, 2))
        self.assertAlmostEqual(clearance(p, v, a, 1., centers, [0.5]), 1.5)
        p[-1] = 0.
        self.assertAlmostEqual(clearance(p, v, a, 1., centers, [0.5]), -0.5)
