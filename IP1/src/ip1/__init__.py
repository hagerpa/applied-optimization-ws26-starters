"""Signal recovery in an orthogonal cosine basis."""

from .reference import objective, reference
from .signal import generate

__all__ = ["generate", "objective", "reference"]
