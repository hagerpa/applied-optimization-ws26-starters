import unittest

import numpy as np
from scipy.special import ndtr

from mf1 import implied_volatility, price


def black_call(K, T, sigma):
    std = sigma * np.sqrt(T)
    d1 = -np.log(K) / std + std / 2
    return ndtr(d1) - K * ndtr(d1 - std)


class PricingTests(unittest.TestCase):
    def test_constant_volatility_and_expiry(self):
        strikes = np.array([1.13, 1, 0.94])
        times = np.array([0, 0.1, 0.67])[:, None]
        calls = price(lambda t, s: 0.2, strikes, times)
        np.testing.assert_array_equal(calls[0], np.maximum(1 - strikes, 0))
        exact = black_call(strikes, times[1:], 0.2)
        np.testing.assert_allclose(calls[1:], exact, atol=1e-5, rtol=0)
        np.testing.assert_allclose(implied_volatility(exact, strikes, times[1:]), 0.2, atol=1e-10)
        self.assertEqual(implied_volatility(1 - 0.82, 0.82, 0.1), 0)
        self.assertTrue(np.isnan(implied_volatility(0.1, 0.8, 0.1)))
        self.assertTrue(np.isnan(implied_volatility(0.0, 1.0, 0)))

    def test_implied_volatility_at_upper_endpoint(self):
        strikes = np.linspace(0.75, 1.2, 31)
        times = np.array([0.1, 0.5, 1.0])[:, None]
        at_limit = black_call(strikes, times, 5.0)
        np.testing.assert_allclose(implied_volatility(at_limit, strikes, times), 5, rtol=0, atol=1e-12)
        above_limit = black_call(strikes, times, 5.00001)
        self.assertTrue(np.isnan(implied_volatility(above_limit, strikes, times)).all())

    def test_local_volatility_of_a_lognormal_mixture(self):
        # A mixture of two Black price surfaces has an explicit local variance:
        # weight the two variances by their contributions to the density at s.
        vols = np.array([0.14, 0.32])
        weights = np.array([0.7, 0.3])

        def sigma(t, s):
            z = (np.log(s)[:, None] + vols**2 * t / 2) / (vols * np.sqrt(t))
            log_densities = np.log(weights / vols) - z**2 / 2
            densities = np.exp(log_densities - log_densities.max(axis=1, keepdims=True))
            return np.sqrt((densities @ vols**2) / densities.sum(axis=1))

        K = np.array([0.89, 0.953, 1, 1.093, 1.19])
        T = np.array([0.04, 0.35, 1.2])[:, None]
        exact = sum(w * black_call(K, T, v) for w, v in zip(weights, vols))
        default = price(sigma, K, T)
        refined = price(sigma, K, T, space_steps=1024, steps_per_year=256)
        np.testing.assert_allclose(default, exact, atol=2.5e-5, rtol=0)
        np.testing.assert_allclose(refined, exact, atol=7e-6, rtol=0)
        self.assertLess(np.linalg.norm(refined - exact), np.linalg.norm(default - exact))
