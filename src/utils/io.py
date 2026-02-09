"""JSON I/O utilities for loading and saving evaluation data."""

import json
import os
from typing import Any, Dict


def jload(path: str) -> Dict[str, Any]:
    """Load a JSON file from disk.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON content as a dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def jdump(data: Any, path: str) -> None:
    """Save data to a JSON file on disk.

    Creates parent directories if they do not exist.

    Args:
        data: Data to serialize to JSON.
        path: Target file path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
