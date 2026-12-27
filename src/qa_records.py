"""Compact, version-tolerant evidence for saved answers and submitted feedback."""

from __future__ import annotations

import json
import math
from typing import Any

# The live pipeline also carries complete text, local image paths, provider
# diagnostics and HTML tables. None of these belong in a historical snapshot.
_REFERENCE_FIELDS = (
    "citation_id",
    "chunk_id",
    "chunk_index",
    "chunk_type",
    "page_num",
    "section_title",
    "text_preview",
    "rrf_score",
    "rerank_score",
    "final_score",
    "expanded_neighbor",
    "excerpted",
    "parent_chunk_id",
    "bm25_score",
    "vector_distance",
)
_DETAIL_FIELDS = (
    "strategy",
    "question_type",
    "question_type_label",
    "vector_hits",
    "bm25_hits",
    "fused_hits",
    "candidate_count",
    "core_hits",
    "expanded_neighbors",
    "context_chunks",
    "context_chars",
    "rerank_enabled",
    "rerank_source",
    "index_version",
    "latency_ms",
)


def _fields(data: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    selected = {}
    for name in names:
        value = data.get(name)
        if isinstance(value, str):
            selected[name] = value[:300]
        elif isinstance(value, int) or isinstance(value, float) and math.isfinite(value):
            selected[name] = value
    return selected


def _compact(ref: dict[str, Any]) -> dict[str, Any]:
    result = _fields(ref, _REFERENCE_FIELDS)
    sources = ref.get("retrieval_sources")
    ranks = ref.get("source_ranks")
    if isinstance(sources, list):
        result["retrieval_sources"] = [source for source in ("vector", "bm25") if source in sources]
    if isinstance(ranks, dict):
        result["source_ranks"] = _fields(ranks, ("vector", "bm25"))
    return result


def encode_evidence(
    citations: list[dict[str, Any]] | None, details: dict[str, Any] | None
) -> tuple[str, str]:
    """Apply the same policy to the main RAG path and any fallback save."""
    references = [_compact(ref) for ref in citations or [] if isinstance(ref, dict)]
    metrics = _fields(details or {}, _DETAIL_FIELDS)
    return json.dumps(references, ensure_ascii=False), json.dumps(metrics, ensure_ascii=False)


def decode_evidence(citations: str | None, details: str | None) -> dict[str, Any]:
    """Read pre-migration and incomplete records without discarding the answer."""
    try:
        refs = json.loads(citations or "[]")
    except (ValueError, TypeError):
        refs = []
    try:
        metrics = json.loads(details or "{}")
    except (ValueError, TypeError):
        metrics = {}
    return {
        "citations": [_compact(ref) for ref in refs if isinstance(ref, dict)]
        if isinstance(refs, list)
        else [],
        "retrieval_details": _fields(metrics, _DETAIL_FIELDS) if isinstance(metrics, dict) else {},
    }
