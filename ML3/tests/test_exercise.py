import unittest

import numpy as np

from ml3 import evaluate


def put(s):
    return np.maximum(100 - s, 0.0)


class ExerciseTests(unittest.TestCase):
    def test_first_exercise_tie_and_maturity(self):
        paths = np.array([[100, 94, 70, 60], [100, 96, 95, 80], [100, 105, 101, 98]])
        q = {0: lambda s: 7, 1: lambda s: 6, 2: lambda s: 3}
        times, payments = evaluate(q, paths, put, r=0.1, T=1.5)
        np.testing.assert_array_equal(times, [0.5, 1.0, 1.5])
        np.testing.assert_allclose(payments, [6, 5, 2] * np.exp(-0.1 * times))

    def test_exercise_at_zero(self):
        paths = np.array([[90, 110, 125], [90, 90, 65]])
        q = {0: lambda s: 9, 1: lambda s: self.fail("Contract already exercised")}
        times, payments = evaluate(q, paths, put, r=0.05, T=1)
        np.testing.assert_array_equal(times, [0, 0])
        np.testing.assert_array_equal(payments, [10, 10])

    def test_incomplete_or_nonfinite_fit(self):
        for q in ({}, {0: lambda s: np.nan}):
            with self.assertRaises(ValueError):
                evaluate(q, [[100, 105]], put, r=0.05, T=1)
