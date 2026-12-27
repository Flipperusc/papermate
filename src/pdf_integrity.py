"""Validate an uploaded original against its registration before use."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import settings
from src.files import paper_upload_path

CHANGED = "PDF 原件与上传记录不一致。请先在阅读页核对并补回原件。"
MISSING = "找不到 PDF 原件或暂时无法读取。请在阅读页核对文件。"


def original_path(paper: dict[str, Any]) -> Path:
    if not paper.get("save_path"):
        raise FileNotFoundError(MISSING)
    return paper_upload_path(paper["save_path"], str(paper["paper_id"]))


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _digest(path: Path, identity: tuple[int, ...]) -> str:
    with path.open("rb") as source:
        value = hashlib.file_digest(source, "sha256").hexdigest()
        # On Windows path.stat() and os.fstat() can report different
        # st_ctime values for an unchanged file. Compare like with like.
        if _identity(path.stat()) != identity:
            raise ValueError(CHANGED)
    return value


_cached_digest = lru_cache(maxsize=128)(_digest)


def pdf_issue(paper: dict[str, Any], *, cached: bool = False) -> str | None:
    """Only interactive page turns reuse a digest. Audits and exports verify again."""
    try:
        path = original_path(paper)
        info = path.stat()
        if not path.is_file():
            return "pdf_missing_or_inaccessible"
        if int(paper.get("file_size_bytes") or 0) and info.st_size != paper["file_size_bytes"]:
            return "pdf_size"
        if expected := paper.get("file_sha256"):
            actual = (_cached_digest if cached else _digest)(path, _identity(info))
            if actual != expected.lower():
                return "pdf_digest"
    except (OSError, ValueError, TypeError, RuntimeError):
        return "pdf_missing_or_inaccessible"
    return None


def require_original(paper: dict[str, Any], *, cached: bool = False) -> None:
    issue = pdf_issue(paper, cached=cached)
    if issue == "pdf_missing_or_inaccessible":
        raise FileNotFoundError(MISSING)
    if issue:
        raise ValueError(CHANGED)


def _check_bytes(paper: dict[str, Any], size: int, digest: str) -> None:
    expected = str(paper.get("file_sha256") or "")
    if (paper.get("file_size_bytes") and paper["file_size_bytes"] != size) or (
        expected and expected.lower() != digest
    ):
        raise ValueError(CHANGED)


def read_original(paper: dict[str, Any], *, limit: int | None = None) -> bytes:
    """Verify the exact bytes to be returned. Never reuse a previous file check here."""
    path = original_path(paper)
    bounds = [int(paper.get("file_size_bytes") or 200 * 1024**2)]
    if limit is not None:
        bounds.append(limit)
    maximum = min(bounds)
    if maximum <= 0:
        raise ValueError(CHANGED)
    with path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        if limit is not None and size > limit:
            raise ValueError("原件过大，请改用 Markdown 导出。")
        if size > maximum:
            raise ValueError(CHANGED)
        data = source.read(size + 1)
    _check_bytes(paper, len(data), hashlib.sha256(data).hexdigest())
    return data


@contextmanager
def parse_source(paper: dict[str, Any]) -> Iterator[Path]:
    """Keep remote processing bound to the verified bytes, even during a long API call.

    Local-only parsing uses the original path and does not require an extra
    PDF's worth of free disk. Check that the file did not change during parsing.
    """
    path = original_path(paper)
    if settings.pdf_parse_provider == "pymupdf" and not settings.embedding_api_key:
        before = _identity(path.stat())
        require_original(paper)
        yield path
        if before != _identity(path.stat()):
            raise ValueError(CHANGED)
        return
    # Use the configured local storage, a private one-use directory, and
    # the internal id rather than an older upload's original filename.
    maximum = int(paper.get("file_size_bytes") or 200 * 1024**2)
    with tempfile.TemporaryDirectory(prefix=".source-", dir=settings.upload_dir) as tmp:
        copy = Path(tmp) / (paper["paper_id"] + ".pdf")
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as source, copy.open("xb") as dest:
            while block := source.read(1024**2):
                size += len(block)
                if size > maximum:
                    raise ValueError(CHANGED)
                dest.write(block)
                digest.update(block)
        _check_bytes(paper, size, digest.hexdigest())
        yield copy
