"""Shared, disposable runtimes for source-tree tests. Never use a live .env."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.isolated_runtime import isolated_env
from src.example_paper import sample_pdf as sample_pdf


def temporary_parent() -> Path:
    """Resolve 8.3 aliases and leave space for nested restore and figure paths on Windows."""
    parent = Path(tempfile.gettempdir()).resolve()
    if os.name == "nt" and len(str(parent)) > 90:
        project = Path(__file__).resolve().parents[1]
        scratch = project / ".verify"
        if len(str(scratch)) < len(str(parent)) and scratch.resolve().parent == project:
            try:
                scratch.mkdir(exist_ok=True)
                if scratch.is_dir() and os.access(scratch, os.W_OK):
                    return scratch.resolve()
            except OSError:
                pass
    return parent


def use_test_runtime() -> tempfile.TemporaryDirectory:
    """Call before config is imported. Keep the returned handle for the test lifetime."""
    # GitHub's Windows runners may supply an 8.3 TEMP alias. Keep the
    # temporary handle and its resolved data and log paths in the same form.
    temp = tempfile.TemporaryDirectory(prefix="pm-test-", dir=temporary_parent())
    clean = isolated_env(Path(temp.name))
    for key in set(os.environ) - clean.keys():
        del os.environ[key]
    os.environ.update(clean)
    return temp
