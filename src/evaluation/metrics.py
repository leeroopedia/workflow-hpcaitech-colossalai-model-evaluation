"""Metric functions for evaluating model outputs.

Implements accuracy, F1, ROUGE, perplexity, and other metrics used
across different evaluation benchmarks. Metrics are grouped by type
to determine how they are computed in the DatasetEvaluator.
"""

import difflib
import logging
import math
import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# --- Metric categories ---

LABEL_BASED_METRICS = ["first_token_accuracy", "matthews_correlation"]

LOSS_BASED_METRICS = [
    "perplexity",
    "ppl_score",
    "ppl_score_over_choices",
    "per_byte_perplexity",
    "per_byte_ppl_score",
    "loss_over_all_tokens",
]

COMBINED_METRICS = ["combined_single_choice_accuracy"]

GPT_METRICS = ["mtbench_single_judge"]

OTHER_METRICS = [
    "f1_score",
    "f1_zh_score",
    "rouge_score",
    "rouge_zh_score",
    "retrieval_score",
    "retrieval_zh_score",
    "classification_score",
    "code_sim_score",
    "count_score",
    "multi_choice_accuracy",
    "math_equivalence",
    "single_choice_accuracy",
    "gsm_accuracy",
]

# --- Answer extraction ---

ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
NUMERIC_RE = re.compile(r"(\-?[0-9][0-9\.\,]*)")
INVALID_ANS = "[invalid]"


def extract_gsm_answer(completion: str) -> str:
    """Extract the final numeric answer from a GSM8K model response.

    Looks for the ``#### <number>`` pattern first, then falls back
    to extracting the last number in the text.

    Args:
        completion: Model-generated text.

    Returns:
        Extracted numeric string or INVALID_ANS.
    """
    match = ANS_RE.search(completion)
    if match:
        return match.group(1).replace(",", "")

    # Fallback: last number in text
    numbers = NUMERIC_RE.findall(completion)
    if numbers:
        return numbers[-1].replace(",", "")

    return INVALID_ANS


def extract_gsm_target(target: str) -> str:
    """Extract the numeric answer from a GSM8K reference.

    Args:
        target: Reference answer string.

    Returns:
        Extracted numeric string.
    """
    match = ANS_RE.search(target)
    if match:
        return match.group(1).replace(",", "")
    numbers = NUMERIC_RE.findall(target)
    if numbers:
        return numbers[-1].replace(",", "")
    return INVALID_ANS


# --- Accuracy metrics ---


def single_choice_accuracy(
    output: str,
    target: str,
    all_classes: Optional[List[str]] = None,
) -> float:
    """Check if model output matches the target choice letter.

    Extracts the first valid choice letter from the output and
    compares to the target.

    Args:
        output: Model-generated text.
        target: Correct answer letter (e.g., "A").
        all_classes: Valid answer choices.

    Returns:
        1.0 if correct, 0.0 otherwise.
    """
    if all_classes is None:
        all_classes = ["A", "B", "C", "D"]

    output = output.strip()

    # Direct match on first character
    if output and output[0].upper() in all_classes:
        return 1.0 if output[0].upper() == target.upper() else 0.0

    # Search for standalone choice letter (e.g., "B" not inside "ANSWER")
    import re as _re
    output_upper = output.upper()
    for cls in all_classes:
        # Match the letter as a standalone token: start/end of string or
        # surrounded by non-letter characters
        if _re.search(rf"(?<![A-Z]){cls}(?![A-Z])", output_upper):
            return 1.0 if cls == target.upper() else 0.0

    return 0.0


def accuracy_by_options(
    input_text: str, output: str, target: str
) -> float:
    """Match output to target by checking option content.

    Falls back to checking if the output contains the text of the
    correct option.

    Args:
        input_text: The question input containing options.
        output: Model-generated text.
        target: Correct answer letter.

    Returns:
        1.0 if the output matches target option content, 0.0 otherwise.
    """
    # Extract the target option text from input
    pattern = rf"{target}\.\s*(.+?)(?:\n|$)"
    match = re.search(pattern, input_text)
    if match:
        option_text = match.group(1).strip()
        if option_text.lower() in output.lower():
            return 1.0
    return 0.0


def gsm_accuracy(output: str, target: str) -> float:
    """Compute accuracy for GSM8K math problems.

    Args:
        output: Model-generated text with reasoning and answer.
        target: Reference answer string.

    Returns:
        1.0 if extracted answers match, 0.0 otherwise.
    """
    pred = extract_gsm_answer(output)
    ref = extract_gsm_target(target)

    if pred == INVALID_ANS or ref == INVALID_ANS:
        return 0.0

    return 1.0 if pred == ref else 0.0


def multi_choice_accuracy(output: str, target: str) -> float:
    """Compute accuracy for multi-choice questions where target may be multiple letters.

    Args:
        output: Model-generated text.
        target: Correct answer (may be multiple letters like "AB").

    Returns:
        1.0 if all target letters found in output, 0.0 otherwise.
    """
    output_upper = output.strip().upper()
    target_upper = target.strip().upper()

    return 1.0 if all(c in output_upper for c in target_upper) else 0.0


# --- Token/loss-based metrics ---


def perplexity(loss: float) -> float:
    """Compute perplexity from cross-entropy loss.

    Args:
        loss: Cross-entropy loss value.

    Returns:
        Perplexity score (exp(loss)).
    """
    return math.exp(min(loss, 100))  # Cap to avoid overflow


def ppl_score(loss: float, max_ppl: float = 1000.0) -> float:
    """Convert perplexity to a 0-100 score (lower perplexity = higher score).

    Args:
        loss: Cross-entropy loss value.
        max_ppl: Maximum perplexity for normalization.

    Returns:
        Score in [0, 100] range.
    """
    ppl = perplexity(loss)
    score = max(0.0, (1.0 - ppl / max_ppl)) * 100
    return score


# --- Text generation metrics ---


def f1_score(prediction: str, reference: str) -> float:
    """Compute token-level F1 score between prediction and reference.

    Args:
        prediction: Model-generated text.
        reference: Reference text.

    Returns:
        F1 score in [0, 1].
    """
    pred_tokens = _normalize_text(prediction).split()
    ref_tokens = _normalize_text(reference).split()

    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)

    return 2 * precision * recall / (precision + recall)


def rouge_score(prediction: str, reference: str) -> Dict[str, float]:
    """Compute ROUGE scores between prediction and reference.

    Args:
        prediction: Model-generated text.
        reference: Reference text.

    Returns:
        Dictionary with ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
    """
    try:
        from rouge import Rouge

        rouge = Rouge()
        if not prediction.strip() or not reference.strip():
            return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}

        scores = rouge.get_scores(prediction, reference)[0]
        return {
            "rouge-1": scores["rouge-1"]["f"],
            "rouge-2": scores["rouge-2"]["f"],
            "rouge-l": scores["rouge-l"]["f"],
        }
    except Exception:
        return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}


def math_equivalence(prediction: str, reference: str) -> float:
    """Check mathematical equivalence between prediction and reference.

    Handles common formatting differences in math expressions.

    Args:
        prediction: Model answer string.
        reference: Reference answer string.

    Returns:
        1.0 if mathematically equivalent, 0.0 otherwise.
    """
    pred = _normalize_math(prediction)
    ref = _normalize_math(reference)
    return 1.0 if pred == ref else 0.0


# --- Helper functions ---


def _normalize_text(text: str) -> str:
    """Normalize text for token-level comparison.

    Lowercases, removes punctuation, and collapses whitespace.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def _normalize_math(text: str) -> str:
    """Normalize a math expression for equivalence checking.

    Strips whitespace, dollar signs, commas, and common formatting.
    """
    text = text.strip()
    # Remove dollar signs and formatting
    text = text.replace("$", "").replace(",", "").replace("%", "")
    text = text.replace("\\text{", "").replace("}", "")
    text = text.strip()
    # Try to extract a number
    match = re.search(r"(-?\d+\.?\d*)", text)
    if match:
        return match.group(1)
    return text
