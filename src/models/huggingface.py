"""HuggingFace model wrapper for evaluation inference.

Supports standard HuggingFace causal language models with optional
tensor parallelism via ColossalAI's ShardFormer, and PEFT adapters.
"""

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.base import BaseModel

logger = logging.getLogger(__name__)


class HuggingFaceModel(BaseModel):
    """HuggingFace causal LM wrapper for evaluation.

    Loads a HuggingFace model and tokenizer, optionally applying tensor
    parallelism via ColossalAI's ShardFormer. Supports both generation-based
    and loss-based evaluation modes.

    Args:
        path: Model path or HuggingFace Hub identifier.
        model_max_length: Maximum input sequence length.
        tokenizer_path: Override tokenizer path (defaults to model path).
        tokenizer_kwargs: Additional kwargs for tokenizer initialization.
        peft_path: Path to PEFT/LoRA adapter weights.
        model_kwargs: Additional kwargs for model loading (e.g., torch_dtype).
        prompt_template: Prompt template dict for wrapping inputs.
        batch_size: Batch size for inference.
        shard_config: ColossalAI ShardConfig for tensor parallelism.
    """

    def __init__(
        self,
        path: str,
        model_max_length: int = 2048,
        tokenizer_path: Optional[str] = None,
        tokenizer_kwargs: Optional[Dict[str, Any]] = None,
        peft_path: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        prompt_template: Optional[Dict[str, str]] = None,
        batch_size: int = 1,
        shard_config: Any = None,
        logger: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(path, model_max_length, batch_size)
        self.tokenizer_path = tokenizer_path or path
        self.tokenizer_kwargs = tokenizer_kwargs or {}
        self.peft_path = peft_path
        self.model_kwargs = model_kwargs or {}
        self.prompt_template = prompt_template
        self.shard_config = shard_config

        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()

    def _load_tokenizer(self) -> AutoTokenizer:
        """Initialize the HuggingFace tokenizer.

        Returns:
            Configured tokenizer instance.
        """
        tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path,
            **self.tokenizer_kwargs,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer

    def _load_model(self) -> AutoModelForCausalLM:
        """Load the HuggingFace causal language model.

        Applies tensor parallelism via ShardFormer if shard_config is
        provided, and loads PEFT adapters if peft_path is set.

        Returns:
            Loaded model ready for inference.
        """
        torch_dtype = self.model_kwargs.pop("torch_dtype", "auto")
        if isinstance(torch_dtype, str) and torch_dtype != "auto":
            torch_dtype = getattr(torch, torch_dtype, "auto")

        model = AutoModelForCausalLM.from_pretrained(
            self.path,
            torch_dtype=torch_dtype,
            **self.model_kwargs,
        )

        # Apply tensor parallelism via ColossalAI ShardFormer if configured
        if self.shard_config is not None:
            try:
                from colossalai.shardformer import ShardFormer

                shard_former = ShardFormer(shard_config=self.shard_config)
                model, _ = shard_former.optimize(model)
                logger.info("Applied tensor parallelism via ShardFormer")
            except ImportError:
                logger.warning(
                    "colossalai not available; skipping tensor parallelism"
                )

        # Load PEFT adapter if provided
        if self.peft_path:
            try:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, self.peft_path)
                logger.info("Loaded PEFT adapter from %s", self.peft_path)
            except ImportError:
                logger.warning("peft not installed; skipping adapter loading")

        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()

        return model

    def _calculate_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token cross-entropy loss.

        Args:
            input_ids: Input token IDs of shape (batch, seq_len).
            labels: Label token IDs of shape (batch, seq_len), with
                -100 for positions to ignore.

        Returns:
            Scalar loss tensor.
        """
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits

        # Shift logits and labels for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        )

        # Average over non-ignored positions
        valid_count = (shift_labels != -100).sum()
        return loss.sum() / max(valid_count, 1)

    def _get_logits_over_choices(
        self,
        input_ids: torch.Tensor,
        all_classes: List[str],
    ) -> Dict[str, float]:
        """Get log probabilities for each answer choice at the last position.

        Args:
            input_ids: Input token IDs of shape (1, seq_len).
            all_classes: List of choice labels (e.g., ["A", "B", "C", "D"]).

        Returns:
            Dictionary mapping each choice to its log probability.
        """
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits[:, -1, :]  # Last token logits
            log_probs = F.log_softmax(logits, dim=-1)

        result = {}
        for choice in all_classes:
            choice_ids = self.tokenizer.encode(choice, add_special_tokens=False)
            if choice_ids:
                result[choice] = log_probs[0, choice_ids[0]].item()
            else:
                result[choice] = float("-inf")

        return result

    @torch.no_grad()
    def inference(
        self,
        data_loader: DataLoader,
        inference_kwargs: Dict[str, Any],
        debug: bool = False,
    ) -> List[Dict[str, Any]]:
        """Run inference on evaluation data.

        Supports two modes:
        - **Generation mode**: Generate text and record outputs.
        - **Loss mode**: Compute loss and logits over answer choices.

        Args:
            data_loader: DataLoader yielding batches of data samples.
            inference_kwargs: Controls inference behavior. Key fields:
                - ``calculate_loss``: Whether to compute loss.
                - ``all_classes``: Answer choices for logit computation.
                - ``max_new_tokens``: Max tokens to generate.
                - ``few_shot_data``: Optional few-shot prompt prefix.
            debug: If True, process only the first batch.

        Returns:
            List of result dictionaries with inference outputs.
        """
        all_results: List[Dict[str, Any]] = []
        calculate_loss = inference_kwargs.get("calculate_loss", False)
        all_classes = inference_kwargs.get("all_classes", None)
        max_new_tokens = inference_kwargs.get("max_new_tokens", 32)
        few_shot_data = inference_kwargs.get("few_shot_data", None)

        dataset_name = inference_kwargs.get("dataset", "unknown")
        category = inference_kwargs.get("category", "unknown")

        for batch_idx, batch in enumerate(tqdm(
            data_loader,
            desc=f"Inference {dataset_name}/{category}",
        )):
            if debug and batch_idx >= 1:
                break

            for sample in batch:
                # Build prompt
                prompt_parts = []
                if sample.get("instruction"):
                    prompt_parts.append(sample["instruction"])
                if few_shot_data:
                    prompt_parts.extend(few_shot_data)
                prompt_parts.append(sample["input"])
                full_prompt = "\n".join(prompt_parts)

                # Tokenize
                inputs = self.tokenizer(
                    full_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.model_max_length,
                )
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}

                result = dict(sample)

                # Compute logits over choices if applicable
                if all_classes and calculate_loss:
                    logits_over_choices = self._get_logits_over_choices(
                        inputs["input_ids"], all_classes
                    )
                    result["logits_over_choices"] = logits_over_choices

                # Generate output text
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
                # Decode only the newly generated tokens
                new_tokens = generated[0, inputs["input_ids"].shape[1]:]
                output_text = self.tokenizer.decode(
                    new_tokens, skip_special_tokens=True
                )
                result["output"] = output_text.strip()

                all_results.append(result)

        return all_results
