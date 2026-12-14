import unittest
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np

import my_fit
from ao_finance.black_scholes import price_paths
from ml2 import hedge, hedge_and_grad
from my_fit import draw_paths, fit_model, holding, initial_theta


class FitTests(unittest.TestCase):
    def test_select_on_validation_then_compare_on_test_paths(self):
        model = my_fit.Model(S0=80, K=85, sigma=0.3, T=0.5, N=3)
        samples, evaluated = [], []

        def draw(n, seed):
            paths = draw_paths(n, seed)
            samples.append(paths)
            return paths

        def fit(rule, theta0, paths, kappa, alpha):
            self.assertIs(paths, samples[0])
            return np.array([alpha]), np.zeros((2, 2))

        def score(rule, theta, paths, kappa, parameters):
            self.assertEqual(parameters, model)
            if paths is samples[0]:
                return Mock(), None
            if paths is samples[1]:
                return (theta[0] - kappa)**2, None
            self.assertIs(paths, samples[2])
            evaluated.append((rule, None if theta is None else theta[0]))
            return 0.0, Mock(costs=np.zeros(len(paths)))

        with (
            patch.object(my_fit, "MODEL", model),
            patch.object(my_fit, "KAPPAS", (0.01, 0.02)),
            patch.object(my_fit, "STEP_SIZES", (0.01, 0.02)),
            patch.object(my_fit, "draw_paths", draw),
            patch.object(my_fit, "hedge", score),
            patch.object(my_fit, "hedge_and_grad", return_value=(None, Mock())),
            patch.object(my_fit, "plot_history"),
            patch.object(my_fit, "plot_holdings") as plot,
            patch("builtins.print"),
        ):
            my_fit.compare(fit, holding, initial_theta())
        self.assertEqual(len(samples), 3)
        plot.assert_called_once()
        paths, strategies, parameters, kappa, indices = plot.call_args.args
        self.assertIs(paths, samples[2])
        self.assertEqual(list(strategies), ["Neural network", "Clipped derivative"])
        self.assertEqual((parameters, kappa, indices), (model, 0.02, my_fit.PLOT_PATHS))
        self.assertFalse(np.array_equal(samples[0], samples[1]))
        for paths in samples:
            self.assertEqual(paths.shape[1], model.N + 1)
            np.testing.assert_array_equal(paths[:, 0], model.S0)
        self.assertEqual(evaluated, [(holding, 0.01), (my_fit.clipped_delta, None),
                                     (holding, 0.02), (my_fit.clipped_delta, None)])

    def test_fit_with_a_different_holding_rule(self):
        def linear(theta, k, S, W, previous, model):
            return jnp.full_like(S, theta[0] + theta[1] * k / model.N)

        paths = price_paths(100, 0.2, 1, 20, 64, seed=302)
        start = np.array([0.3, 0.2])
        theta, history = fit_model(linear, start, paths, 0.001, alpha=0.0001, steps=1)
        value, trades = hedge(linear, theta, paths, 0.001)
        np.testing.assert_allclose(trades.holdings[0], theta[0] + theta[1] * np.arange(20) / 20)
        self.assertAlmostEqual(history[-1, 0], float(value))
        self.assertLess(history[-1, 0], history[0, 0])

    def test_updates_and_recorded_objective(self):
        paths = price_paths(100, 0.2, 1, 20, 64, seed=302)
        start = initial_theta()
        for kappa in (0.0, 0.001):
            (f, _), grad = hedge_and_grad(holding, start, paths, kappa)
            theta, history = fit_model(holding, start, paths, kappa, alpha=0.005, steps=1)
            np.testing.assert_allclose(theta, start - 0.005 * np.asarray(grad))
            np.testing.assert_array_equal(start, initial_theta())
            self.assertEqual(history.shape, (2, 2))
            self.assertGreaterEqual(history[1, 1], history[0, 1])
            self.assertAlmostEqual(history[0, 0], float(f))
            self.assertAlmostEqual(history[-1, 0], float(hedge(holding, theta, paths, kappa)[0]))
            self.assertLess(history[-1, 0], history[0, 0])
