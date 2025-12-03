"""TTS module for code-switched speech synthesis."""

from .prosody import (
    BoundaryAttention,
    BoundaryAwareProsodyPredictor,
    ProsodyVariantGenerator,
    LearnedVariantCritic,
)

__all__ = [
    "BoundaryAttention",
    "BoundaryAwareProsodyPredictor",
    "ProsodyVariantGenerator",
    "LearnedVariantCritic",
]
