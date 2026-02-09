#!/usr/bin/env python3
"""
Distributed model inference for evaluation benchmarks.

Runs inference on configured datasets using ColossalAI's distributed
infrastructure with tensor and data parallelism. Results are saved
per-rank and then merged into consolidated JSON files.

Usage:
    # Single GPU:
    python scripts/run_inference.py \\
        --config config/inference/config.json \\
        --load_dataset \\
        --inference_save_path results/inference/

    # Multi-GPU with tensor parallelism:
    torchrun --nproc_per_node=4 scripts/run_inference.py \\
        --config config/inference/config.json \\
        --load_dataset \\
        --inference_save_path results/inference/ \\
        --tp_size 2
"""

import argparse
import copy
import logging
import os
import sys
from typing import Any, Dict, List

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from src.datasets import BaseDataset, DistributedDataset
from src.datasets import MMLUDataset, GSMDataset, CEvalDataset
from src.models import HuggingFaceModel
from src.utils.io import jdump, jload
from src.utils.prompts import get_prompt_template

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Registry of available dataset classes
DATASET_CLASSES: Dict[str, type] = {
    "MMLUDataset": MMLUDataset,
    "GSMDataset": GSMDataset,
    "CEvalDataset": CEvalDataset,
}

# Registry of available model classes
MODEL_CLASSES: Dict[str, type] = {
    "HuggingFaceModel": HuggingFaceModel,
    "HuggingFaceCausalLM": HuggingFaceModel,
}


def rm_and_merge(
    dp_size: int,
    save_path: str,
    model_names: List[str],
    dataset_names: Dict[str, List[str]],
    dataset_classes: Dict[str, str],
) -> None:
    """Merge per-rank inference results into single files per dataset.

    After distributed inference, each data-parallel rank produces a
    separate results file. This function deduplicates and merges them.

    Args:
        dp_size: Number of data-parallel groups.
        save_path: Root directory for inference results.
        model_names: List of model names.
        dataset_names: Mapping from dataset name to list of categories.
        dataset_classes: Mapping from dataset name to class name.
    """
    for model_name in model_names:
        for dataset_name, categories in dataset_names.items():
            all_answers_with_class: Dict[str, Any] = {
                "dataset_class": dataset_classes.get(dataset_name, "unknown"),
            }

            all_answers: Dict[str, Any] = {}
            for category in categories:
                merged = {"data": []}

                for rank in range(dp_size):
                    rank_file = os.path.join(
                        save_path, model_name,
                        f"{dataset_name}_{category}_inference_results_dp_rank{rank}.json",
                    )
                    if not os.path.exists(rank_file):
                        logger.warning("Missing rank file: %s", rank_file)
                        continue

                    rank_data = jload(rank_file)
                    # Deduplicate
                    new_samples = [
                        x for x in rank_data["data"]
                        if x not in merged["data"]
                    ]
                    merged["data"].extend(new_samples)
                    merged["inference_kwargs"] = rank_data.get("inference_kwargs", {})

                # Clean up per-rank files
                for rank in range(dp_size):
                    rank_file = os.path.join(
                        save_path, model_name,
                        f"{dataset_name}_{category}_inference_results_dp_rank{rank}.json",
                    )
                    try:
                        os.remove(rank_file)
                    except OSError:
                        pass

                all_answers[category] = merged

            all_answers_with_class["inference_results"] = all_answers
            output_path = os.path.join(
                save_path, model_name, f"{dataset_name}_inference_results.json"
            )
            jdump(all_answers_with_class, output_path)
            logger.info("Merged results for %s/%s -> %s", model_name, dataset_name, output_path)


def main(args: argparse.Namespace) -> None:
    """Run distributed inference pipeline.

    Args:
        args: Parsed command-line arguments.
    """
    # Initialize distributed environment
    distributed = False
    try:
        import colossalai
        from colossalai.cluster import ProcessGroupMesh
        from colossalai.shardformer import ShardConfig

        colossalai.launch_from_torch(seed=42)
        distributed = True
        world_size = dist.get_world_size()
        rank = dist.get_rank()
    except (ImportError, RuntimeError):
        logger.info("Running in single-GPU mode (ColossalAI not available or not launched with torchrun)")
        world_size = 1
        rank = 0

    DP_AXIS, TP_AXIS = 0, 1
    dp_size = world_size // args.tp_size

    if world_size % args.tp_size != 0:
        raise ValueError(
            f"World size ({world_size}) must be divisible by TP size ({args.tp_size})"
        )

    if rank == 0:
        logger.info("TP size: %d, DP size: %d, World size: %d", args.tp_size, dp_size, world_size)

    # Configure tensor parallelism
    shard_config = None
    dp_rank = 0
    tp_rank = 0

    if distributed and args.tp_size > 1:
        pg_mesh = ProcessGroupMesh(dp_size, args.tp_size)
        tp_group = pg_mesh.get_group_along_axis(TP_AXIS)
        dp_rank = pg_mesh.coordinate(DP_AXIS)
        tp_rank = pg_mesh.coordinate(TP_AXIS)

        shard_config = ShardConfig(
            tensor_parallel_process_group=tp_group,
            enable_tensor_parallelism=True,
            parallel_output=False,
            enable_all_optimization=True,
        )

    # Load configuration
    config = jload(args.config)
    model_parameters = config["model"]
    dataset_parameters = config["dataset"]

    # Load and preprocess datasets
    inference_data: Dict[str, Dict[str, Any]] = {}
    dataset_classes: Dict[str, str] = {}
    debug_args: Dict[str, bool] = {}
    few_shot_args: Dict[str, bool] = {}

    for ds_param in dataset_parameters:
        ds_name = ds_param["name"]
        ds_path = ds_param["path"]
        save_path = ds_param["save_path"]
        debug_args[ds_name] = ds_param.get("debug", False)
        few_shot_args[ds_name] = ds_param.get("few_shot", False)

        if not args.load_dataset:
            if os.path.exists(save_path):
                cached = jload(save_path)
                inference_data[ds_name] = cached.get("test", cached)
            else:
                raise FileNotFoundError(
                    f"Converted dataset not found at {save_path}. "
                    "Run with --load_dataset to convert from raw data first."
                )
            continue

        dataset_classes[ds_name] = ds_param["dataset_class"]

        ds_cls_name = ds_param["dataset_class"]
        if ds_cls_name not in DATASET_CLASSES:
            raise ValueError(
                f"Unknown dataset class '{ds_cls_name}'. "
                f"Available: {list(DATASET_CLASSES.keys())}"
            )

        ds_cls = DATASET_CLASSES[ds_cls_name]
        dataset_obj = ds_cls(ds_path, few_shot=ds_param.get("few_shot", False))
        dataset_obj.save(save_path)

        inference_data[ds_name] = dataset_obj.dataset.get("test", {})

    if rank == 0:
        logger.info("Datasets for inference: %s", list(inference_data.keys()))

    # Run inference for each model
    for model_param in model_parameters:
        model_name = model_param["name"]
        model_cls_name = model_param["model_class"]

        if model_cls_name not in MODEL_CLASSES:
            raise ValueError(
                f"Unknown model class '{model_cls_name}'. "
                f"Available: {list(MODEL_CLASSES.keys())}"
            )

        model_cls = MODEL_CLASSES[model_cls_name]
        params = dict(model_param.get("parameters", {}))
        params["shard_config"] = shard_config

        # Resolve prompt template
        template_name = params.pop("prompt_template", "plain")
        params["prompt_template"] = get_prompt_template(template_name)

        model = model_cls(**params)

        for ds_name, split_data in inference_data.items():
            for category, category_data in split_data.items():
                dist_dataset = DistributedDataset(category_data["data"])

                if distributed:
                    sampler = DistributedSampler(
                        dist_dataset,
                        num_replicas=dp_size,
                        rank=dp_rank,
                        shuffle=False,
                    )
                else:
                    sampler = None

                data_loader = DataLoader(
                    dist_dataset,
                    batch_size=params.get("batch_size", 1),
                    sampler=sampler,
                    shuffle=False if sampler else False,
                    num_workers=4,
                    pin_memory=True,
                    collate_fn=lambda x: x,
                )

                inference_kwargs = dict(category_data.get("inference_kwargs", {}))
                inference_kwargs["dataset"] = ds_name
                inference_kwargs["category"] = category

                results = model.inference(
                    data_loader=data_loader,
                    inference_kwargs=inference_kwargs,
                    debug=debug_args.get(ds_name, False),
                )

                # Save per-rank results
                answers_to_dump = copy.deepcopy(category_data)
                answers_to_dump["data"] = results

                if tp_rank == 0:
                    output_file = os.path.join(
                        args.inference_save_path, model_name,
                        f"{ds_name}_{category}_inference_results_dp_rank{dp_rank}.json",
                    )
                    jdump(answers_to_dump, output_file)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        del model

    # Merge results on rank 0
    if distributed:
        dist.barrier()

    if rank == 0:
        model_names = [mp["name"] for mp in model_parameters]
        dataset_names_map = {
            key: list(split_data.keys())
            for key, split_data in inference_data.items()
        }
        rm_and_merge(dp_size, args.inference_save_path, model_names, dataset_names_map, dataset_classes)

    logger.info("Inference complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to inference config JSON file",
    )
    parser.add_argument(
        "--load_dataset", action="store_true", default=False,
        help="Load and convert raw datasets (required on first run)",
    )
    parser.add_argument(
        "--inference_save_path", type=str, default="results/inference/",
        help="Directory to save inference results",
    )
    parser.add_argument(
        "--tp_size", type=int, default=1,
        help="Tensor parallel size (requires ColossalAI and torchrun)",
    )

    main(parser.parse_args())
