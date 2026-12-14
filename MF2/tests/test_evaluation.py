import unittest
from unittest.mock import patch

import numpy as np

from ao_finance.pricing import call_estimates
from mf2.example import main, simulation_grid
from my_fit import fit_model


class CallEstimateTests(unittest.TestCase):
    def test_settings_and_command_line_overrides(self):
        for args, case, sizes in [
            ([], "synthetic_moderate", (64, 128, 10)),
            (["--case", "synthetic_pronounced", "--fit-paths", "32", "--test-paths", "96", "--steps", "12"],
             "synthetic_pronounced", (32, 96, 12)),
        ]:
            with patch("sys.argv", ["my_fit.py", *args]), patch("mf2.example.compare") as compare:
                main(fit_model, case="synthetic_moderate", n_fit=64, n_test=128, steps=10, fit_seed=7, test_seed=8)
                compare.assert_called_once_with(fit_model, case, *sizes, 7, 8)

    def test_simulation_grid_includes_each_maturity(self):
        T = [0.5, 30 / 365, 0.5, 30 / 365]
        for steps in (2, 40, 80):
            times, indices = simulation_grid(T, steps)
            self.assertEqual(len(times), steps + 1)
            self.assertEqual(times[0], 0)
            self.assertTrue(np.all(np.diff(times) > 0))
            np.testing.assert_array_equal(times[indices], [30 / 365, 0.5])

    def test_calls_and_standard_errors_on_four_paths(self):
        terminal = [0.50, 1.00, 1.25, 1.75]
        prices, errors = call_estimates(terminal, [0.75, 1.00, 1.25])

        # At K = 1.25 the samples of min(S_T, K) are 0.5, 1, 1.25 and 1.25.
        np.testing.assert_allclose(prices, [5 / 16, 1 / 8, 0])
        np.testing.assert_allclose(errors, [1 / 16, 1 / 8, np.sqrt(2) / 8])

    def test_standard_error_requires_two_paths(self):
        for terminal in ([], [1.0]):
            with self.subTest(terminal=terminal):
                with self.assertRaisesRegex(ValueError, "at least two"):
                    call_estimates(terminal, [1.0])

        prices, errors = call_estimates([0.5, 1.5], [1.0])
        np.testing.assert_allclose(prices, [0.25])
        np.testing.assert_allclose(errors, [0.25])
