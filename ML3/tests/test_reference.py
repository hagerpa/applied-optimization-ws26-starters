import unittest
from math import exp
from statistics import NormalDist

import numpy as np

from ml3 import reference_tree


def put(s):
    return np.maximum(100 - s, 0.0)


class ReferenceTests(unittest.TestCase):
    def test_only_time_zero_and_expiry(self):
        # With one interval and S0 = K, waiting gives the European put price.
        cdf = NormalDist().cdf
        european = 100 * (exp(-0.05) * cdf(-0.15) - cdf(-0.35))
        price, wait = reference_tree(100, 0.05, 0.2, 1, 1, put, 2000)
        self.assertEqual(set(wait), {0})
        self.assertAlmostEqual(price, european, delta=0.002)

    def test_exercise_dates_and_refinement(self):
        coarse, _ = reference_tree(100, 0.05, 0.2, 1, 20, put, 100)
        price, wait = reference_tree(100, 0.05, 0.2, 1, 20, put, 200)
        self.assertEqual(set(wait), set(range(20)))
        self.assertAlmostEqual(coarse, price, delta=0.001)
        self.assertAlmostEqual(price, 6.061, delta=0.001)
        self.assertEqual(price, wait[0][1][0])

    def test_waiting_value_before_the_maximum(self):
        price, wait = reference_tree(60, 0.05, 0.2, 1, 2, put, 40)
        self.assertEqual(price, 40)
        self.assertLess(wait[0][1][0], price)
