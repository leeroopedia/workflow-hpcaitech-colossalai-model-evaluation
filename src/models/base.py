"""Abstract base model class for evaluation inference."""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for model wrappers used in evaluation.

    All model backends (HuggingFace, vLLM, etc.) should inherit from this
    class and implement the ``inference`` method.

    Args:
        path: Path to the pretrained model or model identifier.
        model_max_length: Maximum sequence length the model can process.
        batch_size: Batch size for inference.
    """

    def __init__(
        self,
        path: str,
        model_max_length: int = 2048,
        batch_size: int = 1,
        **kwargs: Any,
    ) -> None:
        self.path = path
        self.model_max_length = model_max_length
        self.batch_size = batch_size

    @abstractmethod
    def inference(
        self,
        data_loader: DataLoader,
        inference_kwargs: Dict[str, Any],
        debug: bool = False,
    ) -> List[Dict[str, Any]]:
        """Run inference on a batch of data.

        Args:
            data_loader: DataLoader yielding batches of input samples.
            inference_kwargs: Additional keyword arguments controlling
                inference behavior (e.g., max_new_tokens, temperature).
            debug: If True, limit inference to a small number of samples.

        Returns:
            List of result dictionaries, each containing at minimum
            ``"input"``, ``"output"``, and ``"target"`` fields.
        """

    def _get_truncated_prompts(
        self,
        inputs: List[str],
        max_length: int,
    ) -> List[str]:
        """Truncate input strings to fit within max_length tokens.

        This is a fallback for models that don't handle truncation internally.
        Subclasses may override with tokenizer-aware truncation.

        Args:
            inputs: List of input strings.
            max_length: Maximum token count.

        Returns:
            Truncated input strings.
        """
        return inputs
