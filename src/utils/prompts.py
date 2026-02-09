"""Prompt templates for different model conversation formats."""

from typing import Dict, Optional


# Prompt templates map template names to formatting functions.
# Each template defines how to wrap user input for a specific model type.
PROMPT_TEMPLATES: Dict[str, Optional[Dict[str, str]]] = {
    "plain": None,  # No wrapping, pass input as-is
    "llama2": {
        "system_prefix": "[INST] <<SYS>>\n",
        "system_suffix": "\n<</SYS>>\n\n",
        "user_prefix": "",
        "user_suffix": " [/INST] ",
    },
    "llama3": {
        "system_prefix": "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
        "system_suffix": "<|eot_id|>",
        "user_prefix": "<|start_header_id|>user<|end_header_id|>\n\n",
        "user_suffix": "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    "chatglm2": {
        "system_prefix": "",
        "system_suffix": "",
        "user_prefix": "[Round 1]\n\n问:",
        "user_suffix": "\n\n答:",
    },
    "alpaca": {
        "system_prefix": "",
        "system_suffix": "",
        "user_prefix": "### Instruction:\n",
        "user_suffix": "\n\n### Response:\n",
    },
}


def get_prompt_template(name: str) -> Optional[Dict[str, str]]:
    """Retrieve a prompt template by name.

    Args:
        name: Template name (e.g., "plain", "llama2", "alpaca").

    Returns:
        Template dictionary or None for plain/passthrough mode.

    Raises:
        ValueError: If template name is not recognized.
    """
    if name not in PROMPT_TEMPLATES:
        raise ValueError(
            f"Unknown prompt template '{name}'. "
            f"Available templates: {list(PROMPT_TEMPLATES.keys())}"
        )
    return PROMPT_TEMPLATES[name]
