import unittest

import numpy as np

from ao_finance.bergomi import XI0, simulate
from my_fit import fit_bins, fit_model


class BergomiRegressionTests(unittest.TestCase):
    def test_least_squares_in_bins_with_ties(self):
        s = np.array([4, 1, 1, 2, 1, 4], dtype=float)
        v = np.array([3, 5, 2, 10, 2, 1], dtype=float)
        predict = fit_bins(s, v, n_bins=3)
        np.testing.assert_allclose(predict([0.1, 1, 3, 4, 20]), [4.75, 4.75, 4.75, 2, 2])
        for value in np.unique(predict(s)):
            self.assertAlmostEqual(np.sum((v - value)[predict(s) == value]), 0)

    def test_first_step_against_model(self):
        seed, n, dt = 4031, 37, 0.02
        S, v = simulate(lambda t, s: 1.0, [0, dt], n, seed)
        z = np.random.default_rng(seed).standard_normal((n, 3))
        rho = np.array([[1., .3, -.7], [.3, 1., -.4], [-.7, -.4, 1.]])
        dw = np.sqrt(dt) * z @ np.linalg.cholesky(rho).T
        y = 0.35 * dw[:, 0] + 0.65 * dw[:, 1]
        var_y = (0.35**2 + 0.65**2 + 2 * 0.35 * 0.65 * 0.3) * dt
        np.testing.assert_allclose(S[1], np.exp(.2 * dw[:, 2] - .5 * .04 * dt))
        np.testing.assert_allclose(v[1], .04 * np.exp(1.5 * y - .5 * 1.5**2 * var_y))

    def test_frozen_leverage_reproduces_calibration_paths(self):
        times = np.array([0, .04, .08, .125])
        seed, n = 207, 48
        observations = []

        def fit(s, v):
            observations.append((s, v))
            return fit_bins(s, v, n_bins=4)

        def sigma_D(t, s):
            return .25 + .02 * np.tanh(np.log(s))

        leverage, mean = fit_model(sigma_D, times, n, seed, fit_mean=fit)
        self.assertEqual(len(observations), len(times) - 2)
        S, v = simulate(leverage, times, n, seed)
        for j, (stock, variance) in enumerate(observations, start=1):
            np.testing.assert_allclose(S[j], stock)
            np.testing.assert_allclose(v[j], variance)
            np.testing.assert_allclose(leverage(times[j], stock)**2 * mean(times[j], stock),
                                       sigma_D(times[j], stock)**2)
        np.testing.assert_allclose(mean(0, S[0]), np.full(n, XI0))
        np.testing.assert_equal(mean(.06, S[1]), mean(.04, S[1]))
        independent, _ = simulate(leverage, times, n, seed + 1)
        self.assertFalse(np.array_equal(independent[-1], S[-1]))
