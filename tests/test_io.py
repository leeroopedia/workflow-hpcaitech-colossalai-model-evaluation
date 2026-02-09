"""Tests for I/O utility functions."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.io import jdump, jload


def test_jdump_and_jload():
    data = {"key": "value", "nested": {"a": 1, "b": [1, 2, 3]}}

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "subdir", "test.json")
        jdump(data, path)

        assert os.path.exists(path)

        loaded = jload(path)
        assert loaded == data


def test_jload_not_found():
    try:
        jload("/nonexistent/path.json")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    test_jdump_and_jload()
    test_jload_not_found()
    print("All I/O tests passed!")
