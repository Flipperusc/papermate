"""Bounded, atomic writes for files shared by the Streamlit app and workers."""

from __future__ import annotations

import os
import re
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO, Any

# PyMuPDF must not be entered concurrently by Streamlit sessions or download callbacks.
PDF_LOCK = threading.Lock()


class StagedFile:
    """Hold one fsynced snapshot until the worker commits the active attempt."""

    def __init__(self) -> None:
        self._pending: tuple[Path, Path] | None = None

    def defer(self, temporary: Path, target: Path) -> None:
        if self._pending is not None:
            raise RuntimeError("Only one file may be published per job")
        self._pending = (temporary, target)

    def publish(self) -> None:
        if self._pending is not None:
            os.replace(*self._pending)
            self._pending = None

    def __enter__(self) -> StagedFile:
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._pending is not None:
            with suppress(OSError):
                self._pending[0].unlink(missing_ok=True)
            self._pending = None


@contextmanager
def atomic_writer(path: Path, *, binary: bool = False, stage: StagedFile | None = None) -> Iterator[IO[Any]]:
    """Publish a complete snapshot or leave the previous one intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w",
        encoding=None if binary else "utf-8",
        # Keep temporary paths shorter than typical translation-cache targets on Windows.
        dir=path.parent,
        prefix=".pm-",
        suffix=".tmp",
        delete=False,
    )
    deferred = False
    try:
        with temporary as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        if stage is None:
            os.replace(temporary.name, path)
        else:
            stage.defer(Path(temporary.name), path)
            deferred = True
    finally:
        if not deferred:
            Path(temporary.name).unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str, *, stage: StagedFile | None = None) -> None:
    with atomic_writer(path, stage=stage) as output:
        output.write(text)


def contained_path(path: str | Path, *roots: Path) -> Path:
    """Resolve a file strictly below an approved root, following symlinks."""
    candidate = Path(path).resolve()
    if not any(root.resolve() in candidate.parents for root in roots):
        raise ValueError("文件不在配置的数据目录中。")
    return candidate


def is_paper_id(value: str) -> bool:
    """Only accept a single, non-special directory component."""
    return bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", value))


def paper_upload_path(path: str | Path, paper_id: str) -> Path:
    """Support both UUID.pdf and the earlier UUID_original-name.pdf format."""
    from config import settings

    source = contained_path(path, settings.upload_dir)
    if (
        not is_paper_id(paper_id)
        or source.parent != settings.upload_dir.resolve()
        or source.suffix.lower() != ".pdf"
        or not (source.stem == paper_id or source.stem.startswith(paper_id + "_"))
    ):
        raise ValueError("PDF 文件与论文编号不匹配。")
    return source


def paper_output_path(path: str | Path, paper_id: str) -> Path:
    """Restrict access to this paper's own directory, after resolving links."""
    from config import settings

    roots = {settings.markdown_dir.resolve(), settings.mineru_output_dir.resolve()}
    source = contained_path(path, *roots)
    if not is_paper_id(paper_id) or not any(root / paper_id in source.parents for root in roots):
        raise ValueError("解析结果与论文编号不匹配。")
    return source
