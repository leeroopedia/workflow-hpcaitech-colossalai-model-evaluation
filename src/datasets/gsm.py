"""GSM8K (Grade School Math 8K) dataset loader.

Loads the GSM8K benchmark for evaluating math reasoning capabilities.
Supports few-shot chain-of-thought prompting with step-by-step solutions.

Data source: https://github.com/openai/grade-school-math
"""

import copy
import json
import logging
import os
from typing import Any, Dict, List

from src.datasets.base import BaseDataset

logger = logging.getLogger(__name__)

DEFAULT_INFERENCE_KWARGS: Dict[str, Any] = {
    "calculate_loss": True,
    "all_classes": None,
    "language": "English",
    "calculate_overall_loss": False,
    "max_new_tokens": 256,
}

# Standard 8-shot prompt for GSM8K evaluation
FEW_SHOT_EXAMPLES = [
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6. The answer is 6.",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
        "After eating 35, they had 74 - 35 = 39. The answer is 39.",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
        "How many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
        "So he gave Denny 20 - 12 = 8. The answer is 8.",
    ),
    (
        "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. "
        "How many toys does he have now?",
        "Shawn started with 5 toys. If he got 2 toys each from mom and dad, then that is 4 more toys. "
        "5 + 4 = 9. The answer is 9.",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each day, "
        "from monday to thursday. How many computers are now in the server room?",
        "There were originally 9 computers. For each of 4 days, 5 more computers were added. "
        "So 5 * 4 = 20 computers were added. 9 + 20 = 29. The answer is 29.",
    ),
    (
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. "
        "How many golf balls did he have at the end of wednesday?",
        "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. "
        "After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33.",
    ),
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. "
        "So she has 23 - 15 = 8 dollars left. The answer is 8.",
    ),
]


def _build_few_shot_prefix() -> List[str]:
    """Build few-shot chain-of-thought prompt prefix.

    Returns:
        List of strings forming the few-shot examples.
    """
    lines = []
    for question, answer in FEW_SHOT_EXAMPLES:
        lines.append(f"Question: {question}\nLet's think step by step\n{answer}")
    return lines


class GSMDataset(BaseDataset):
    """Dataset loader for the GSM8K math benchmark.

    Reads JSONL files with math word problems and their step-by-step
    solutions. Supports few-shot chain-of-thought prompting.

    Expected directory layout::

        path/
        ├── test.jsonl
        └── train.jsonl    (optional)

    Each JSONL line has ``"question"`` and ``"answer"`` fields.
    """

    @staticmethod
    def load(
        path: str,
        few_shot: bool = False,
        forward_only: bool = False,
        load_train: bool = False,
        load_reference: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Load GSM8K data from JSONL files.

        Args:
            path: Directory containing ``test.jsonl`` (and optionally ``train.jsonl``).
            few_shot: If True, prepend 8-shot examples to each prompt.
            forward_only: If True, use forward-only (language modeling) mode.
            load_train: If True, also load the training split.
            load_reference: If True, also load a reference split.

        Returns:
            Dataset dictionary organized by split and category.
        """
        dataset: Dict[str, Dict[str, Any]] = {}

        splits_to_load = [("test", "test.jsonl")]
        if load_train:
            splits_to_load.append(("train", "train.jsonl"))
        if load_reference:
            splits_to_load.append(("reference", "test.jsonl"))

        for split_name, filename in splits_to_load:
            file_path = os.path.join(path, filename)
            if not os.path.exists(file_path):
                logger.warning("GSM8K file not found: %s", file_path)
                continue

            category = "gsm"
            inference_kwargs = copy.deepcopy(DEFAULT_INFERENCE_KWARGS)

            if few_shot:
                inference_kwargs["few_shot_data"] = _build_few_shot_prefix()

            data_samples: List[Dict[str, Any]] = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    question = item["question"]
                    answer = item["answer"]

                    sample = {
                        "dataset": "gsm",
                        "split": split_name,
                        "category": category,
                        "instruction": "",
                        "input": f"Question: {question}\nLet's think step by step\n",
                        "output": "",
                        "target": answer,
                    }
                    data_samples.append(sample)

            dataset[split_name] = {
                category: {
                    "data": data_samples,
                    "inference_kwargs": inference_kwargs,
                }
            }
            logger.info(
                "Loaded %d samples for GSM8K/%s", len(data_samples), split_name
            )

        return dataset
