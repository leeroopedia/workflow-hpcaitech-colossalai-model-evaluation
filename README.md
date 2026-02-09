# ColossalAI Model Evaluation

> Evaluate language models across multiple benchmarks (MMLU, GSM8K, C-Eval, and more) using distributed inference and standardized metric computation, built on ColossalAI's evaluation framework.

## Overview

### What is this?

A pipeline for systematically evaluating language models on academic and reasoning benchmarks. It separates inference from evaluation: first run your model on benchmark datasets using distributed GPU inference, then compute metrics like accuracy, perplexity, F1, and ROUGE to measure model quality.

### Why use this?

Evaluating a model across multiple benchmarks typically requires writing custom data loading, prompt formatting, and metric computation for each benchmark. This workflow provides a unified pipeline that handles all of it through configuration files, with built-in support for distributed inference using ColossalAI's tensor and data parallelism.

### When to use this?

Use this after training or fine-tuning a language model when you need to measure its quality before deployment. It's the standard evaluation step in the ColossalAI training pipeline.

**Example use cases:**
- Benchmarking a fine-tuned LLM on MMLU to measure knowledge retention
- Evaluating math reasoning with GSM8K after instruction tuning
- Comparing multiple model checkpoints across Chinese benchmarks (C-Eval)
- Running distributed inference on large models that require tensor parallelism

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU(s)
- ColossalAI 0.3.6+ (for distributed inference; optional for single-GPU)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-hpcaitech-colossalai-model-evaluation.git
cd workflow-hpcaitech-colossalai-model-evaluation
pip install -r requirements.txt
```

### Basic Usage

**1. Configure your evaluation** by editing the config files:

```bash
# Edit config/inference/config.json to set:
#   - Model path and type
#   - Dataset paths and benchmarks to evaluate
#   - Inference parameters (batch size, max tokens)
```

**2. Run inference:**

```bash
# Single GPU
python scripts/run_inference.py \
    --config config/inference/config.json \
    --load_dataset \
    --inference_save_path results/inference/

# Multi-GPU with tensor parallelism
torchrun --nproc_per_node=4 scripts/run_inference.py \
    --config config/inference/config.json \
    --load_dataset \
    --inference_save_path results/inference/ \
    --tp_size 2
```

**3. Compute evaluation metrics:**

```bash
python scripts/run_evaluation.py \
    --config config/evaluation/config.json \
    --inference_results_path results/inference/ \
    --evaluation_results_save_path results/evaluation/
```

---

## Project Structure

```
workflow-hpcaitech-colossalai-model-evaluation/
├── README.md
├── requirements.txt
├── config/
│   ├── inference/
│   │   └── config.json          # Model + dataset configuration for inference
│   └── evaluation/
│       └── config.json          # Metrics configuration per benchmark
├── src/
│   ├── __init__.py
│   ├── datasets/                # Benchmark dataset loaders
│   │   ├── __init__.py
│   │   ├── base.py              # BaseDataset and DistributedDataset
│   │   ├── mmlu.py              # MMLU loader (multiple-choice knowledge)
│   │   ├── gsm.py               # GSM8K loader (math reasoning)
│   │   └── ceval.py             # C-Eval loader (Chinese benchmarks)
│   ├── models/                  # Model inference wrappers
│   │   ├── __init__.py
│   │   ├── base.py              # BaseModel abstract class
│   │   └── huggingface.py       # HuggingFace model with TP support
│   ├── evaluation/              # Metric computation
│   │   ├── __init__.py
│   │   ├── evaluator.py         # DatasetEvaluator orchestrator
│   │   └── metrics.py           # Individual metric functions
│   └── utils/                   # Shared utilities
│       ├── __init__.py
│       ├── io.py                # JSON load/save helpers
│       └── prompts.py           # Prompt templates for different models
├── scripts/                     # Entry-point scripts
│   ├── run_inference.py         # Distributed inference pipeline
│   └── run_evaluation.py        # Metric computation and reporting
└── tests/
    ├── test_metrics.py          # Metric function tests
    └── test_io.py               # I/O utility tests
```

**Why this structure?** Evaluation workflows have three distinct phases: data preparation, inference, and metric computation. The structure separates these concerns into `datasets/`, `models/`, and `evaluation/` modules, with `config/` driving both inference and evaluation behavior. This follows the same separation used in ColossalAI's ColossalEval framework.

---

## Configuration

The workflow is driven by two JSON configuration files.

### Inference Config (`config/inference/config.json`)

Defines which models to run and which benchmarks to evaluate on:

```json
{
  "model": [
    {
      "name": "my-model",
      "model_class": "HuggingFaceCausalLM",
      "parameters": {
        "path": "/path/to/model",
        "model_max_length": 4096,
        "model_kwargs": {"torch_dtype": "bfloat16"},
        "prompt_template": "plain",
        "batch_size": 8
      }
    }
  ],
  "dataset": [
    {
      "name": "mmlu",
      "dataset_class": "MMLUDataset",
      "few_shot": true,
      "path": "/path/to/mmlu/data",
      "save_path": "results/datasets/mmlu.json"
    }
  ]
}
```

### Evaluation Config (`config/evaluation/config.json`)

Specifies which metrics to compute for each benchmark:

```json
{
  "model": [{"name": "my-model"}],
  "dataset": [
    {
      "name": "mmlu",
      "metrics": ["first_token_accuracy", "single_choice_accuracy", "perplexity"]
    }
  ]
}
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_class` | Model wrapper class (`HuggingFaceCausalLM`) | Required |
| `model_max_length` | Max input sequence length | `4096` |
| `batch_size` | Inference batch size | `8` |
| `prompt_template` | Prompt format (`plain`, `llama2`, `llama3`, `alpaca`) | `plain` |
| `few_shot` | Prepend few-shot examples | `false` |
| `tp_size` | Tensor parallel size (CLI arg) | `1` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Prepare Benchmark Data

Download the benchmark datasets you want to evaluate on:

- **MMLU**: https://github.com/hendrycks/test — CSV files organized by subject
- **GSM8K**: https://github.com/openai/grade-school-math — JSONL files
- **C-Eval**: https://cevalbenchmark.com/ — CSV files organized by subject

Place them in a local directory and update the `path` fields in `config/inference/config.json`.

#### Step 2: Run Distributed Inference

```bash
# First run requires --load_dataset to convert raw data
torchrun --nproc_per_node=<NUM_GPUS> scripts/run_inference.py \
    --config config/inference/config.json \
    --load_dataset \
    --inference_save_path results/inference/ \
    --tp_size <TP_SIZE>

# Subsequent runs can skip dataset loading (uses cached conversion)
torchrun --nproc_per_node=<NUM_GPUS> scripts/run_inference.py \
    --config config/inference/config.json \
    --inference_save_path results/inference/ \
    --tp_size <TP_SIZE>
```

The inference step produces per-model JSON files in `results/inference/<model_name>/`.

#### Step 3: Compute Metrics

```bash
python scripts/run_evaluation.py \
    --config config/evaluation/config.json \
    --inference_results_path results/inference/ \
    --evaluation_results_save_path results/evaluation/
```

This prints a comparison table and saves detailed results as JSON.

### Available Metrics

| Metric | Type | Used For |
|--------|------|----------|
| `first_token_accuracy` | Label-based | Multiple-choice (MMLU, C-Eval) |
| `single_choice_accuracy` | Text matching | Multiple-choice fallback |
| `combined_single_choice_accuracy` | Combined | Logits + text matching |
| `gsm_accuracy` | Answer extraction | Math (GSM8K) |
| `math_equivalence` | Numeric comparison | Math problems |
| `f1_score` | Token overlap | Extractive QA |
| `rouge_score` | ROUGE-L | Text generation |
| `perplexity` | Loss-based | Language modeling quality |
| `ppl_score` | Loss-based | Normalized perplexity score |

### Adding New Benchmarks

1. Create a new dataset class in `src/datasets/` inheriting from `BaseDataset`
2. Implement the `load()` static method to convert raw data to the standard format
3. Register the class in `src/datasets/__init__.py`
4. Add dataset entry to `config/inference/config.json`

---

## Development

### Running Tests

```bash
python tests/test_metrics.py
python tests/test_io.py
```

### Code Style

The project follows standard Python conventions with type hints on all function signatures.

---

## References

- [ColossalAI](https://github.com/hpcaitech/ColossalAI) — Distributed training framework
- [ColossalEval](https://github.com/hpcaitech/ColossalAI/tree/main/applications/ColossalEval) — Original evaluation framework
- [MMLU Benchmark](https://github.com/hendrycks/test) — Hendrycks et al., 2021
- [GSM8K Benchmark](https://github.com/openai/grade-school-math) — Cobbe et al., 2021
- [C-Eval Benchmark](https://cevalbenchmark.com/) — Chinese evaluation suite

---

## License

This project is licensed under the Apache License 2.0, consistent with the ColossalAI project.
