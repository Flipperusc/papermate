"""Shared, disposable runtimes for source-tree tests. Never use a live .env."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.isolated_runtime import RUNTIME_KEYS, isolated_env
from src.example_paper import sample_pdf as sample_pdf


def use_test_runtime() -> tempfile.TemporaryDirectory:
    """Call before config is imported. Keep the returned handle for the test lifetime."""
    temp = tempfile.TemporaryDirectory(prefix="papermate-test-")
    for key in RUNTIME_KEYS:
        os.environ.pop(key, None)
    os.environ.update(isolated_env(Path(temp.name)))
    return temp
