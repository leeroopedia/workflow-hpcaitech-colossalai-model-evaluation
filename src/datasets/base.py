"""Base classes for evaluation datasets.

Provides the abstract BaseDataset that all benchmark loaders must extend,
and a DistributedDataset wrapper for use with PyTorch DataLoader.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from torch.utils.data import Dataset

from src.utils.io import jdump

logger = logging.getLogger(__name__)


class BaseDataset(ABC):
    """Abstract base class for evaluation dataset wrappers.

    Subclasses must implement the ``load`` static method to read raw
    benchmark data from disk and convert it into the standardized
    inference format expected by model wrappers.

    Args:
        path: Path to the raw benchmark data directory.
        few_shot: Whether to prepend few-shot examples to prompts.
    """

    def __init__(self, path: str, few_shot: bool = False, **kwargs: Any) -> None:
        self.dataset = self.load(path, few_shot, **kwargs)

    def save(self, save_path: str) -> None:
        """Persist the converted dataset as JSON for reuse.

        Args:
            save_path: Output file path.
        """
        jdump(self.dataset, save_path)
        logger.info("Saved converted dataset to %s", save_path)

    @staticmethod
    @abstractmethod
    def load(path: str, few_shot: bool = False, **kwargs: Any) -> Dict[str, Any]:
        """Load raw benchmark data and convert to inference format.

        Args:
            path: Path to the raw benchmark data directory.
            few_shot: Whether to include few-shot examples.

        Returns:
            A dictionary with at least a ``"test"`` key mapping to
            category-organized data in the format::

                {
                    "test": {
                        "category_name": {
                            "data": [{"input": ..., "output": "", "target": ...}, ...],
                            "inference_kwargs": {...}
                        }
                    }
                }
        """


class DistributedDataset(Dataset):
    """Thin wrapper for distributed data loading.

    Wraps a list of data samples for use with PyTorch's DataLoader
    and DistributedSampler, enabling data-parallel inference.

    Args:
        data: List of data samples (dictionaries).
    """

    def __init__(self, data: List[Dict[str, Any]]) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]
