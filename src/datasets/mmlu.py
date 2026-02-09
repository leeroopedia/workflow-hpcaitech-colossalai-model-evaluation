"""MMLU (Massive Multitask Language Understanding) dataset loader.

Loads the MMLU benchmark (Hendrycks et al., 2021) from CSV files,
organizing questions by academic subject with optional few-shot prompting.

Data source: https://github.com/hendrycks/test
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
    "language": "English",
    "calculate_overall_loss": False,
    "max_new_tokens": 32,
}


def _build_few_shot_data(examples: List[Dict[str, str]], subject: str) -> List[str]:
    """Build few-shot prompt prefix from dev-set examples.

    Args:
        examples: Dev-set data samples with 'input' and 'target' fields.
        subject: Subject name for the introductory line.

    Returns:
        List of strings forming the few-shot prefix.
    """
    lines = [
        f"The following are multiple choice questions (with answers) about {subject}."
    ]
    for sample in examples:
        lines.append(sample["input"] + sample["target"])
    return lines


class MMLUDataset(BaseDataset):
    """Dataset loader for the MMLU benchmark.

    Reads CSV files organized into ``dev/`` and ``test/`` subdirectories,
    where each file corresponds to an academic subject. Supports few-shot
    prompting by prepending dev-set examples.

    Expected directory layout::

        path/
        ├── dev/
        │   ├── abstract_algebra_dev.csv
        │   └── ...
        └── test/
            ├── abstract_algebra_test.csv
            └── ...

    Each CSV row has 6 columns: question, choice_A, choice_B, choice_C, choice_D, answer.
    """

    @staticmethod
    def load(path: str, few_shot: bool = False, **kwargs: Any) -> Dict[str, Any]:
        """Load MMLU data from CSV files.

        Args:
            path: Root directory containing ``dev/`` and ``test/`` subdirs.
            few_shot: If True, prepend dev-set examples to test prompts.

        Returns:
            Dataset dictionary with ``"dev"`` and ``"test"`` splits,
            organized by subject category.
        """
        dataset: Dict[str, Dict[str, Any]] = {"dev": {}, "test": {}}

        for split in ["dev", "test"]:
            split_dir = os.path.join(path, split)
            if not os.path.isdir(split_dir):
                logger.warning("MMLU split directory not found: %s", split_dir)
                continue

            files = sorted(os.listdir(split_dir))
            for filename in files:
                if not filename.endswith(".csv"):
                    continue

                # Extract subject name: "abstract_algebra_test.csv" -> "Abstract Algebra"
                subject_parts = filename[: -len(f"_{split}.csv")].split("_")
                subject = " ".join(
                    word.title() if word != "us" else "US"
                    for word in subject_parts
                )

                file_path = os.path.join(split_dir, filename)
                dataset[split][subject] = {
                    "data": [],
                    "inference_kwargs": copy.deepcopy(DEFAULT_INFERENCE_KWARGS),
                }

                # Attach few-shot data for test split
                if split == "test" and few_shot and subject in dataset["dev"]:
                    dataset[split][subject]["inference_kwargs"]["few_shot_data"] = (
                        _build_few_shot_data(dataset["dev"][subject]["data"], subject)
                    )

                with open(file_path, encoding="utf-8") as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if len(row) != 6:
                            logger.warning(
                                "Skipping malformed row in %s: expected 6 columns, got %d",
                                file_path, len(row),
                            )
                            continue

                        choices = (
                            f"A. {row[1]}\nB. {row[2]}\nC. {row[3]}\nD. {row[4]}"
                        )
                        sample = {
                            "dataset": "mmlu",
                            "split": split,
                            "category": subject,
                            "instruction": (
                                f"The following is a single-choice question on {subject}. "
                                "Answer the question by replying A, B, C or D."
                            ),
                            "input": f"Question: {row[0]}\n{choices}\nAnswer: ",
                            "output": "",
                            "target": row[5],
                        }
                        dataset[split][subject]["data"].append(sample)

                logger.info(
                    "Loaded %d samples for MMLU/%s/%s",
                    len(dataset[split][subject]["data"]), split, subject,
                )

        return dataset
