"""Dataset evaluator for computing metrics on inference results.

Orchestrates metric computation across different metric types
(label-based, loss-based, generation-based) and aggregates results
per category and overall.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from src.evaluation import metrics as metric_helper
from src.evaluation.metrics import (
    COMBINED_METRICS,
    GPT_METRICS,
    LABEL_BASED_METRICS,
    LOSS_BASED_METRICS,
    OTHER_METRICS,
)
from src.utils.io import jdump, jload

logger = logging.getLogger(__name__)


class DatasetEvaluator:
    """Evaluates model inference results against reference answers.

    Loads inference results and applies the appropriate metric functions
    based on the evaluation configuration. Produces per-category and
    overall aggregated scores.

    Args:
        config_path: Path to the evaluation config JSON file.
        save_path: Directory to save evaluation results.
    """

    def __init__(self, config_path: str, save_path: str) -> None:
        self.config_path = config_path
        self.save_path = save_path

    def get_evaluation_results(
        self,
        data: Dict[str, Any],
        dataset_name: str,
        model_name: str,
        metrics: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute evaluation metrics for a model-dataset pair.

        Args:
            data: Inference results dict with ``"inference_results"`` key
                mapping category names to data and inference kwargs.
            dataset_name: Name of the evaluation dataset.
            model_name: Name of the evaluated model.
            metrics: List of metric names to compute.

        Returns:
            Dictionary mapping metric names to per-category scores and
            an ``"ALL"`` key with the weighted average across categories.
        """
        self.data = data.get("inference_results", data)
        self.dataset_name = dataset_name
        self.model_name = model_name

        # Initialize results structure
        self.evaluation_results: Dict[str, Dict[str, Any]] = {}
        for metric in metrics:
            self.evaluation_results[metric] = {"ALL": 0.0}

        # Calculate total sample count per metric for weighted averaging
        self.metric_total_length: Dict[str, int] = {}
        for metric in metrics:
            total = 0
            for category, category_data in self.data.items():
                if self._should_evaluate_category(metric, category):
                    total += len(category_data["data"])
            self.metric_total_length[metric] = max(total, 1)

        # Compute each metric across all categories
        for metric in metrics:
            for category in self.data:
                if not self._should_evaluate_category(metric, category):
                    continue
                self._compute_metric(metric, category)

        return self.evaluation_results

    def _should_evaluate_category(self, metric: str, category: str) -> bool:
        """Check if a category should be evaluated for a given metric.

        Some metrics only apply to specific categories (e.g., defined
        in metrics4subcategory). By default, all categories are evaluated.

        Args:
            metric: Metric name.
            category: Category name.

        Returns:
            True if the category should be evaluated.
        """
        return True

    def _compute_metric(self, metric: str, category: str) -> None:
        """Dispatch metric computation to the appropriate handler.

        Args:
            metric: Metric name.
            category: Category name within the dataset.
        """
        if metric in LABEL_BASED_METRICS:
            self._calculate_label_metrics(metric, category)
        elif metric in LOSS_BASED_METRICS:
            self._calculate_loss_metrics(metric, category)
        elif metric in COMBINED_METRICS:
            self._calculate_combined_metrics(metric, category)
        elif metric in OTHER_METRICS:
            self._calculate_other_metrics(metric, category)
        elif metric in GPT_METRICS:
            logger.info(
                "GPT-based metric '%s' requires API access; skipping", metric
            )
        else:
            logger.warning("Unknown metric '%s'; skipping", metric)

    def _calculate_label_metrics(self, metric: str, category: str) -> None:
        """Calculate label-based metrics using logits over answer choices.

        For each sample, selects the answer with the highest logit probability.
        Falls back to exact matching if logits contain NaN values.

        Args:
            metric: Metric name (e.g., "first_token_accuracy").
            category: Dataset category.
        """
        category_data = self.data[category]
        samples = category_data["data"]
        all_classes = category_data["inference_kwargs"].get("all_classes", [])

        if not samples:
            return

        weight = len(samples) / self.metric_total_length[metric]
        str_label_map = {choice: idx for idx, choice in enumerate(all_classes)}

        correct = 0
        for sample in samples:
            target = sample["target"]
            target_idx = str_label_map.get(target, -1)

            logits = sample.get("logits_over_choices", {})
            if logits and not any(np.isnan(v) for v in logits.values()):
                predicted_idx = np.argmax(list(logits.values()))
                if predicted_idx == target_idx:
                    correct += 1
            else:
                # Fallback to exact match
                score = metric_helper.single_choice_accuracy(
                    sample.get("output", ""), target, all_classes
                )
                correct += score

        accuracy = (correct / len(samples)) * 100
        self.evaluation_results[metric][category] = (accuracy, len(samples))
        self.evaluation_results[metric]["ALL"] += accuracy * weight

    def _calculate_loss_metrics(self, metric: str, category: str) -> None:
        """Calculate loss-based metrics (perplexity, PPL score).

        Args:
            metric: Metric name.
            category: Dataset category.
        """
        category_data = self.data[category]
        samples = category_data["data"]

        if not samples:
            return

        weight = len(samples) / self.metric_total_length[metric]
        losses = [s.get("loss", 0.0) for s in samples if "loss" in s]

        if not losses:
            return

        avg_loss = sum(losses) / len(losses)

        if metric == "perplexity":
            score = metric_helper.perplexity(avg_loss)
        elif metric == "ppl_score":
            score = metric_helper.ppl_score(avg_loss)
        else:
            score = avg_loss

        self.evaluation_results[metric][category] = (score, len(samples))
        self.evaluation_results[metric]["ALL"] += score * weight

    def _calculate_combined_metrics(self, metric: str, category: str) -> None:
        """Calculate combined metrics (softmax logits + exact match).

        Uses logits when available and falls back to text matching.

        Args:
            metric: Metric name.
            category: Dataset category.
        """
        category_data = self.data[category]
        samples = category_data["data"]
        all_classes = category_data["inference_kwargs"].get("all_classes", [])

        if not samples:
            return

        weight = len(samples) / self.metric_total_length[metric]
        correct = 0

        for sample in samples:
            target = sample["target"]
            if isinstance(target, list):
                target = target[0]

            logits = sample.get("logits_over_choices", {})

            if logits and not any(np.isnan(v) for v in logits.values()):
                str_label_map = {
                    choice: idx for idx, choice in enumerate(all_classes)
                }
                target_idx = str_label_map.get(target, -1)
                predicted_idx = np.argmax(list(logits.values()))
                if predicted_idx == target_idx:
                    correct += 1
                    continue

            # Fallback to text matching
            score = metric_helper.single_choice_accuracy(
                sample.get("output", ""), target, all_classes
            )
            correct += score

        accuracy = (correct / len(samples)) * 100
        self.evaluation_results[metric][category] = (accuracy, len(samples))
        self.evaluation_results[metric]["ALL"] += accuracy * weight

    def _calculate_other_metrics(self, metric: str, category: str) -> None:
        """Calculate text-based metrics (F1, ROUGE, GSM accuracy, etc.).

        Args:
            metric: Metric name.
            category: Dataset category.
        """
        category_data = self.data[category]
        samples = category_data["data"]

        if not samples:
            return

        weight = len(samples) / self.metric_total_length[metric]
        scores: List[float] = []

        for sample in samples:
            output = sample.get("output", "")
            target = sample.get("target", "")

            if metric == "f1_score":
                scores.append(metric_helper.f1_score(output, target))
            elif metric == "gsm_accuracy":
                scores.append(metric_helper.gsm_accuracy(output, target))
            elif metric == "single_choice_accuracy":
                all_classes = category_data["inference_kwargs"].get("all_classes")
                scores.append(
                    metric_helper.single_choice_accuracy(output, target, all_classes)
                )
            elif metric == "multi_choice_accuracy":
                scores.append(metric_helper.multi_choice_accuracy(output, target))
            elif metric == "math_equivalence":
                scores.append(metric_helper.math_equivalence(output, target))
            elif metric in ("rouge_score", "rouge_zh_score"):
                rouge = metric_helper.rouge_score(output, target)
                scores.append(rouge.get("rouge-l", 0.0))
            else:
                logger.debug("Metric '%s' not yet implemented; scoring 0", metric)
                scores.append(0.0)

        avg_score = (sum(scores) / len(scores)) * 100 if scores else 0.0
        self.evaluation_results[metric][category] = (avg_score, len(samples))
        self.evaluation_results[metric]["ALL"] += avg_score * weight
