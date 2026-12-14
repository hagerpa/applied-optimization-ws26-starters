import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import ndtr

from mf2.targets import load_target


class TargetTests(unittest.TestCase):
    def test_synthetic_calls_and_dupire_variance(self):
        examples = {
            "synthetic_moderate": (0.7, 0.16, 0.32),
            "synthetic_pronounced": (0.5, 0.12, 0.32),
        }
        for case, (weight, first, second) in examples.items():
            with self.subTest(case=case):
                def call(k, t):
                    total = 0.0
                    for mass, vol in ((weight, first), (1 - weight, second)):
                        std = vol * np.sqrt(t)
                        d1 = -np.log(k) / std + std / 2
                        total += mass * (ndtr(d1) - k * ndtr(d1 - std))
                    return total

                sigma, K, T, C = load_target(case)
                np.testing.assert_array_equal(np.unique(T), [30 / 365, 0.5])
                np.testing.assert_allclose(C, call(K, T), atol=1e-12, rtol=0)
                dk, dt = 1e-4, 1e-5
                ct = (call(K, T + dt) - call(K, T - dt)) / (2 * dt)
                ckk = (call(K + dk, T) - 2 * call(K, T) + call(K - dk, T)) / dk**2
                np.testing.assert_allclose(sigma(T, K)**2, 2 * ct / (K**2 * ckk), rtol=2e-6)
                initial = (weight * first + (1 - weight) * second) / (
                    weight / first + (1 - weight) / second)
                np.testing.assert_allclose(sigma(0, [0.5, 1, 2])**2,
                                           [second**2, initial, second**2])

    def test_market_pack_interpolation_and_pairing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "market_1.npz"
            with self.assertRaisesRegex(FileNotFoundError, "market_1.npz"):
                load_target("market_1", tmp)
            arrays = dict(times=[0, 0.5], log_states=[-1, 1],
                          volatility=[[0.4, 0.2], [0.3, 0.1]], K=[1], T=[0.5], C_D=[0.06])
            np.savez(path, case="market_1", **arrays)
            sigma, K, T, C = load_target("market_1", tmp)
            self.assertEqual((K[0], T[0], C[0]), (1, 0.5, 0.06))
            np.testing.assert_allclose(sigma([0.25, 0.5], [1, 100]), [0.25, 0.1])
            np.savez(path, case="market_2", **arrays)
            with self.assertRaisesRegex(ValueError, "wrong market case"):
                load_target("market_1", tmp)
