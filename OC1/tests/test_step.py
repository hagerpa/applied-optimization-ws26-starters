import unittest

import numpy as np

from my_fit import solve
from oc1 import Problem


class StepTests(unittest.TestCase):
    def test_projected_step_with_violated_disk_constraint(self):
        q = Problem(8, 4., (-2., 0.), (2., 0.), 2., 2., [(0., 0.)], [0.7])
        z = q.starting_point("upper")
        rho, h = 5., 0.1
        g, G = q.inequalities(z)
        self.assertGreater(g.max(), 0.)
        trial = z - h * (q.objective(z)[1] + rho * G[g > 0].sum(axis=0))
        correction = np.linalg.lstsq(q.A, q.b - q.A @ trial, rcond=None)[0]
        updated = solve(q, z, rho, h, 1)
        np.testing.assert_allclose(updated, trial + correction, atol=1e-12)
        np.testing.assert_allclose(q.A @ updated, q.b, atol=1e-12)
