"""C-Eval dataset loader.

Loads the C-Eval Chinese benchmark for evaluating model knowledge
across multiple academic disciplines in Chinese.

Data source: https://cevalbenchmark.com/
"""

import copy
import csv
import logging
import os
from typing import Any, Dict, List

from src.datasets.base import BaseDataset

logger = logging.getLogger(__name__)

DEFAULT_INFERENCE_KWARGS: Dict[str, Any] = {
    "calculate_loss": True,
    "all_classes": ["A", "B", "C", "D"],
    "language": "Chinese",
    "calculate_overall_loss": False,
    "max_new_tokens": 32,
}


def _build_few_shot_data(examples: List[Dict[str, str]], subject: str) -> List[str]:
    """Build few-shot prompt prefix from validation examples.

    Args:
        examples: Validation-set samples with 'input' and 'target' fields.
        subject: Subject name for the introductory line.

    Returns:
        List of strings forming the few-shot prefix.
    """
    lines = [f"以下是关于{subject}的单项选择题，请直接给出正确答案的选项。"]
    for sample in examples:
        lines.append(sample["input"] + sample["target"])
    return lines


class CEvalDataset(BaseDataset):
    """Dataset loader for the C-Eval Chinese benchmark.

    Reads CSV files organized into ``val/`` and ``test/`` subdirectories.
    Each file corresponds to an academic subject. Supports few-shot
    prompting using validation examples.

    Expected directory layout::

        path/
        ├── val/
        │   ├── computer_network_val.csv
        │   └── ...
        └── test/
            ├── computer_network_test.csv
            └── ...

    Each CSV row has columns: question, A, B, C, D, answer.
    """

    @staticmethod
    def load(path: str, few_shot: bool = False, **kwargs: Any) -> Dict[str, Any]:
        """Load C-Eval data from CSV files.

        Args:
            path: Root directory containing ``val/`` and ``test/`` subdirs.
            few_shot: If True, prepend validation examples to test prompts.

        Returns:
            Dataset dictionary with ``"val"`` and ``"test"`` splits,
            organized by subject category.
        """
        dataset: Dict[str, Dict[str, Any]] = {"val": {}, "test": {}}

        for split in ["val", "test"]:
            split_dir = os.path.join(path, split)
            if not os.path.isdir(split_dir):
                logger.warning("C-Eval split directory not found: %s", split_dir)
                continue

            files = sorted(os.listdir(split_dir))
            for filename in files:
                if not filename.endswith(".csv"):
                    continue

                subject = filename[: -len(f"_{split}.csv")]
                subject_display = subject.replace("_", " ").title()

                file_path = os.path.join(split_dir, filename)
                dataset[split][subject_display] = {
                    "data": [],
                    "inference_kwargs": copy.deepcopy(DEFAULT_INFERENCE_KWARGS),
                }

                if split == "test" and few_shot and subject_display in dataset["val"]:
                    dataset[split][subject_display]["inference_kwargs"]["few_shot_data"] = (
                        _build_few_shot_data(dataset["val"][subject_display]["data"], subject_display)
                    )

                with open(file_path, encoding="utf-8") as f:
                    reader = csv.reader(f)
                    header = next(reader, None)  # Skip header row
                    for row in reader:
                        if len(row) < 6:
                            continue

                        choices = (
                            f"A. {row[1]}\nB. {row[2]}\nC. {row[3]}\nD. {row[4]}"
                        )
                        sample = {
                            "dataset": "ceval",
                            "split": split,
                            "category": subject_display,
                            "instruction": (
                                f"以下是关于{subject_display}的单项选择题，"
                                "请直接给出正确答案的选项。"
                            ),
                            "input": f"题目：{row[0]}\n{choices}\n答案：",
                            "output": "",
                            "target": row[5],
                        }
                        dataset[split][subject_display]["data"].append(sample)

                logger.info(
                    "Loaded %d samples for C-Eval/%s/%s",
                    len(dataset[split][subject_display]["data"]),
                    split, subject_display,
                )

        return dataset
