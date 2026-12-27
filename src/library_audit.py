"""Slow offline consistency checks for published files. No repairs or model calls."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from config import settings
from src.document_assets import paper_file
from src.files import contained_path, is_paper_id, paper_output_path
from src.library_search import references_consistent
from src.retrieval.constants import RETRIEVAL_INDEX_VERSION
from src.retrieval.index_text import build_bm25_search_text
from src.retrieval.tokenizer import TF_FIELD, term_counts


def _present(pid: str, source: Any) -> bool:
    try:
        path = paper_output_path(source, pid)
        return path.is_file() and path.stat().st_size > 0
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def _check_index(conn: sqlite3.Connection, pid: str) -> bool:
    """Validate the published BM25 JSON against ordered, authoritative chunks."""
    if not is_paper_id(pid):
        return False
    try:
        path = contained_path(settings.bm25_dir / f"{pid}_payloads.json", settings.bm25_dir)
        with path.open(encoding="utf-8") as source:
            payloads = json.load(source)
        if not isinstance(payloads, list) or not payloads:
            return False
        rows = conn.execute(
            "SELECT chunk_id,chunk_index,page_num,text,section_title FROM chunks WHERE paper_id=? ORDER BY chunk_index",
            (pid,),
        )
        for payload, row in zip(payloads, rows, strict=True):
            if (
                not isinstance(payload, dict)
                or payload.get("paper_id") != pid
                or payload.get("index_version") != RETRIEVAL_INDEX_VERSION
                or any(
                    payload.get(key) != row[key] for key in ("chunk_id", "chunk_index", "page_num", "text")
                )
                or payload.get("section_title", "") != (row["section_title"] or "")
                or not isinstance(payload.get("search_text"), str)
            ):
                return False
            if TF_FIELD in payload:
                # Legacy snapshots used older entity rules. Only recompute
                # the current format, never change a published file here.
                search_text = build_bm25_search_text(dict(row))
                if payload["search_text"] != search_text or payload[TF_FIELD] != term_counts(search_text):
                    return False
    except (ValueError, OSError, TypeError, RuntimeError):
        return False
    return True


def _pdf_issue(paper: dict[str, Any]) -> str | None:
    try:
        path: Path = paper_file(paper, "save_path")
        if path.stat().st_size != paper["file_size_bytes"]:
            return "pdf_size"
        if paper["file_sha256"]:
            with path.open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
            if actual != paper["file_sha256"].lower():
                return "pdf_digest"
    except (OSError, ValueError, TypeError, RuntimeError):
        return "pdf_missing_or_inaccessible"
    return None


def audit_library(conn: sqlite3.Connection) -> dict[str, Any]:
    """Report counts and up to 20 internal IDs. Never include user text or paths."""
    issues: Counter[str] = Counter()
    examples = []
    papers = hashed = 0
    if conn.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
        issues["database"] += 1
    if conn.execute("PRAGMA foreign_key_check").fetchone():
        issues["foreign_keys"] += 1
    if not references_consistent(conn):
        issues["library_search"] += 1
    rows = conn.execute(
        """SELECT p.paper_id, p.save_path,p.file_size_bytes,p.file_sha256,p.markdown_path,
                  p.translated_markdown_path,p.content_list_path,p.images_json,p.parse_status,
                  p.index_status,p.index_channels,p.translation_status,
                  EXISTS(SELECT 1 FROM chunks c WHERE c.paper_id=p.paper_id) AS has_chunks
           FROM papers p ORDER BY p.paper_id"""
    )
    for row in rows:
        papers += 1
        paper = dict(row)
        pid = paper["paper_id"]
        failures = []
        issue = _pdf_issue(paper)
        if issue:
            failures.append(issue)
        elif paper["file_sha256"]:
            hashed += 1
        if paper["parse_status"] == "succeeded" and not paper["has_chunks"]:
            failures.append("missing_chunks")
        for field in ("markdown_path", "translated_markdown_path", "content_list_path"):
            if paper[field] and not _present(pid, paper[field]):
                failures.append(field)
        if paper["translation_status"] == "succeeded" and not paper["translated_markdown_path"]:
            failures.append("translated_markdown_path")
        try:
            images = json.loads(paper["images_json"] or "[]")
        except (TypeError, ValueError, RecursionError):
            images = None
        if not isinstance(images, list) or any(
            not isinstance(item, dict) or item.get("path") and not _present(pid, item["path"])
            for item in images
        ):
            failures.append("images")
        channels = (paper["index_channels"] or "").split(",")
        if (
            paper["index_status"] in {"partial", "succeeded"}
            and "bm25" in channels
            and not _check_index(conn, pid)
        ):
            failures.append("bm25")
        if failures:
            issues.update(failures)
            if len(examples) < 20:
                examples.append({"paper_id": pid if is_paper_id(pid) else "invalid", "issues": failures})
    return {"papers": papers, "pdf_digests_verified": hashed, "issues": dict(issues), "examples": examples}
