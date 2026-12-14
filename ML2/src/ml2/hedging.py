"""Hedge a call option by trading the stock with proportional transaction costs."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr


@dataclass(frozen=True)
class Model:
    """Parameters of the call and stock price model, with the bounds on h_k."""

    S0: float = 100.0
    K: float = 100.0
    sigma: float = 0.2
    T: float = 1.0
    N: int = 20
    h_min: float = 0.0
    h_max: float = 1.0

    def __post_init__(self):
        if not isinstance(self.N, int) or self.N < 1:
            raise ValueError("N must be a positive integer.")
        if not all(np.isfinite(x) and x > 0 for x in (self.S0, self.K, self.T, self.sigma)):
            raise ValueError("S0, K, T and sigma must be finite and positive.")
        if not -np.inf < self.h_min < self.h_max < np.inf:
            raise ValueError("Use finite bounds h_min < h_max.")


class Trades(NamedTuple):
    """wealth[i, k] is W_k before trading on path i. cash[i] is the value after the final sale."""

    holdings: jax.Array
    cash: jax.Array
    costs: jax.Array
    wealth: jax.Array


def call_value_delta(k, s, model=Model()):
    """Return u_k(s) and its derivative for k < N at zero interest."""
    if isinstance(k, (int, np.integer)) and not 0 <= k < model.N:
        raise ValueError("Use a trading date 0 <= k < N.")
    with jax.enable_x64(True):
        s = jnp.asarray(s, dtype=float)
        std = model.sigma * jnp.sqrt((model.N - k) * model.T / model.N)
        d1 = jnp.log(s / model.K) / std + std / 2
        delta = ndtr(d1)
        return s * delta - model.K * ndtr(d1 - std), delta


def clipped_delta(theta, k, S, W, previous, model):
    """Return u'_k(S_k) clipped to the holding interval."""
    _, delta = call_value_delta(k, S, model)
    return jnp.clip(delta, model.h_min, model.h_max)


def _absolute(x):
    # At zero the two slopes of the maximum have equal weight.
    return jnp.maximum(x, -x)


def _hedge(holding, theta, paths, kappa, model):
    W0, _ = call_value_delta(0, paths[:, 0], model)

    def trade(state, k):
        W, previous = state
        S = paths[:, k]
        h = holding(theta, k, S, W, previous, model)
        cost = kappa * S * _absolute(h - previous)
        W_next = W + h * (paths[:, k + 1] - S) - cost
        return (W_next, h), (h, cost, W)

    (W, last), (holdings, costs, wealth) = jax.lax.scan(
        trade, (W0, jnp.zeros_like(W0)), jnp.arange(model.N)
    )
    sale = kappa * paths[:, -1] * _absolute(last)
    cash = W - sale
    payment = jnp.maximum(paths[:, -1] - model.K, 0)
    return jnp.mean((cash - payment)**2), Trades(holdings.T, cash, costs.sum(axis=0) + sale, wealth.T)


_value = jax.jit(_hedge, static_argnames=("holding", "model"))
_value_grad = jax.jit(jax.value_and_grad(_hedge, argnums=1, has_aux=True),
                      static_argnames=("holding", "model"))


def _evaluate(function, holding, theta, paths, kappa, model):
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or not len(paths) or paths.shape[1] != model.N + 1:
        raise ValueError("Supply one row with N + 1 prices per path.")
    if not np.all(np.isfinite(paths) & (paths > 0)) or not np.all(paths[:, 0] == model.S0):
        raise ValueError("Each price path must start at S0 and remain finite and positive.")
    if not np.isfinite(kappa) or kappa < 0:
        raise ValueError("The cost rate kappa must be finite and nonnegative.")
    if theta is not None:
        theta = np.asarray(theta, dtype=float)
        if theta.ndim != 1 or not theta.size or not np.isfinite(theta).all():
            raise ValueError("Use a nonempty vector of finite coefficients.")
    with jax.enable_x64(True):
        return function(holding, theta, paths, float(kappa), model)


def hedge(holding, theta, paths, kappa, model=Model()):
    """Return f(theta) and the trades for the given holding rule."""
    return _evaluate(_value, holding, theta, paths, kappa, model)


def hedge_and_grad(holding, theta, paths, kappa, model=Model()):
    """Return (f(theta), trades) and the gradient through every h_k and W_k update."""
    if theta is None:
        raise ValueError("The gradient requires a coefficient vector.")
    return _evaluate(_value_grad, holding, theta, paths, kappa, model)
