"""Model wrappers for evaluation inference.

Provides unified interfaces for running inference across different
model backends (HuggingFace, vLLM) with optional tensor parallelism.
"""

from src.models.base import BaseModel
from src.models.huggingface import HuggingFaceModel

__all__ = [
    "BaseModel",
    "HuggingFaceModel",
]
