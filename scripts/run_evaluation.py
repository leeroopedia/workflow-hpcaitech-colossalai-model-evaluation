#!/usr/bin/env python3
"""
Evaluate inference results and generate benchmark reports.

Reads inference results from the inference step and computes
evaluation metrics (accuracy, perplexity, F1, ROUGE, etc.) for
each model-dataset combination. Outputs formatted comparison
tables and detailed JSON results.

Usage:
    python scripts/run_evaluation.py \\
        --config config/evaluation/config.json \\
        --inference_results_path results/inference/ \\
        --evaluation_results_save_path results/evaluation/
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tabulate as tabulate_lib

from src.evaluation.evaluator import DatasetEvaluator
from src.utils.io import jdump, jload

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main(args: argparse.Namespace) -> None:
    """Run evaluation pipeline on inference results.

    Args:
        args: Parsed command-line arguments.
    """
    config = jload(args.config)

    evaluation_results = {ds["name"]: {} for ds in config["dataset"]}
    evaluation_results_table = {ds["name"]: {} for ds in config["dataset"]}

    evaluator = DatasetEvaluator(args.config, args.evaluation_results_save_path)

    logger.info("Starting evaluation...")

    for ds_param in config["dataset"]:
        ds_name = ds_param["name"]
        metrics = ds_param["metrics"]

        results_by_metric_model = {
            metric: {model["name"]: None for model in config["model"]}
            for metric in metrics
        }

        for model in config["model"]:
            model_name = model["name"]

            results_file = os.path.join(
                args.inference_results_path, model_name,
                f"{ds_name}_inference_results.json",
            )

            if not os.path.exists(results_file):
                logger.warning(
                    "Inference results not found for %s/%s at %s",
                    model_name, ds_name, results_file,
                )
                continue

            data = jload(results_file)
            results = evaluator.get_evaluation_results(
                data, ds_name, model_name, metrics
            )

            for metric, score in results.items():
                if metric not in results_by_metric_model:
                    results_by_metric_model[metric] = {
                        m["name"]: None for m in config["model"]
                    }
                results_by_metric_model[metric][model_name] = score.get("ALL", 0.0)

            evaluation_results[ds_name][model_name] = results

        evaluation_results_table[ds_name] = results_by_metric_model

    # Build formatted table
    header = ["dataset", "metric"] + [m["name"] for m in config["model"]]
    table_rows = [header]

    for ds_param in config["dataset"]:
        ds_name = ds_param["name"]

        for metric, model_scores in evaluation_results_table[ds_name].items():
            row = [ds_name, metric]
            for model_name, score in model_scores.items():
                if score is not None:
                    row.append(f"{score:.2f}")
                else:
                    row.append("N/A")
            table_rows.append(row)

    formatted_table = tabulate_lib.tabulate(table_rows, headers="firstrow")

    # Display results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(formatted_table)
    print("=" * 60 + "\n")

    # Save results
    os.makedirs(args.evaluation_results_save_path, exist_ok=True)

    table_path = os.path.join(
        args.evaluation_results_save_path, "evaluation_results_table.txt"
    )
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(formatted_table)
    logger.info("Saved results table to %s", table_path)

    results_path = os.path.join(
        args.evaluation_results_save_path, "evaluation_results.json"
    )
    jdump(evaluation_results, results_path)
    logger.info("Saved detailed results to %s", results_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to evaluation config JSON file",
    )
    parser.add_argument(
        "--inference_results_path", type=str, required=True,
        help="Directory containing inference result JSON files",
    )
    parser.add_argument(
        "--evaluation_results_save_path", type=str, default="results/evaluation/",
        help="Directory to save evaluation results",
    )

    main(parser.parse_args())
