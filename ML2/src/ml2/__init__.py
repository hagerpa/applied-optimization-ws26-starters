"""Trading rules for a call option with proportional transaction costs."""

from .hedging import Model, call_value_delta, clipped_delta, hedge, hedge_and_grad

__all__ = ["Model", "call_value_delta", "clipped_delta", "hedge", "hedge_and_grad"]
