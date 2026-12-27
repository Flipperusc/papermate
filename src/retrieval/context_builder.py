"""Build LLM context and system-owned citations from retrieved chunks."""

from __future__ import annotations

from typing import Any

from src.retrieval.passages import PassageFocus

UNKNOWN_PAGE = "未知页"
UNKNOWN_SECTION = "未知章节"


def build_context(
    chunks: list[dict],
    max_chars: int = 9000,
    *,
    question: str = "",
) -> tuple[str, list[dict]]:
    """Convert final retrieval chunks into prompt context and citations.

    Core chunks precede optional neighbors. An oversized core passage may
    contribute a clearly labelled, query-matched excerpt. Source previews
    are always verbatim and refer to material actually given to the model.
    """
    if not chunks or max_chars <= 0:
        return "", []

    context_parts: list[str] = []
    citations: list[dict[str, Any]] = []
    current_len = 0
    focus = PassageFocus(question)

    included: set[str] = set()
    # A very large table should not consume the budget or prevent later,
    # complete passages from being considered.
    for chunk in _dedupe_chunks(sorted(chunks, key=lambda item: bool(item.get("expanded_neighbor")))):
        citation_id = len(citations) + 1
        chunk_id = _clean_value(chunk.get("chunk_id"), "")
        page_label = _format_page(chunk.get("page_num"))
        section_title = _clean_value(chunk.get("section_title"), UNKNOWN_SECTION)
        text = _clean_value(chunk.get("text"), "")
        expanded_neighbor = bool(chunk.get("expanded_neighbor", False))

        neighbor_note = ""
        if expanded_neighbor:
            parent = _clean_value(chunk.get("parent_chunk_id"), "")
            if not citations or (parent and parent not in included):
                continue
            neighbor_note = f" | 邻近扩展={parent}" if parent else " | 邻近扩展=true"

        label = f"[片段{citation_id} | chunk_id={chunk_id} | 页码={page_label} | 章节={section_title}{neighbor_note}"
        prefix = "\n\n---\n\n" if context_parts else ""
        room = max_chars - current_len - len(label) - len(prefix) - 2
        limit = room
        excerpt_label = " | 原文节选"
        if len(text) > room and (not question or expanded_neighbor):
            continue
        if question and not expanded_neighbor and (len(text) > room or len(text) > max(2400, max_chars // 3)):
            limit = min(2000, room - len(excerpt_label))
        passage = focus.select(text, str(chunk.get("chunk_type") or "text"), limit)
        if not passage and len(text) <= room:
            passage = focus.select(text, "", room)
        if not passage:
            continue
        if passage.abridged:
            label += excerpt_label
        snippet = f"{label}]\n{passage.text}"
        candidate = prefix + snippet
        if current_len + len(candidate) > max_chars:
            continue

        included.add(chunk_id)
        context_parts.append(snippet)
        current_len += len(candidate)
        # The UI trusts this citation list, not model-written source text.
        citations.append(
            {
                "citation_id": citation_id,
                "chunk_id": chunk_id,
                "paper_id": chunk.get("paper_id", ""),
                "chunk_index": chunk.get("chunk_index", ""),
                "page_num": page_label,
                "section_title": section_title,
                "chunk_type": chunk.get("chunk_type", "text"),
                "images_json": chunk.get("images_json", "[]"),
                "tables_json": chunk.get("tables_json", "[]"),
                "text_preview": passage.quote,
                "excerpted": passage.abridged,
                "rrf_score": chunk.get("rrf_score"),
                "rerank_score": chunk.get("rerank_score"),
                "final_score": chunk.get("final_score"),
                "section_boost": chunk.get("section_boost"),
                "expanded_neighbor": expanded_neighbor,
                "parent_chunk_id": chunk.get("parent_chunk_id", ""),
                "index_version": chunk.get("index_version", ""),
                "retrieval_sources": _as_list(chunk.get("retrieval_sources")),
                "source_ranks": _as_dict(chunk.get("source_ranks")),
                "vector_distance": chunk.get("vector_distance"),
                "bm25_score": chunk.get("bm25_score"),
            }
        )

    return "\n\n---\n\n".join(context_parts), citations


def _dedupe_chunks(chunks: list[dict]) -> list[dict]:
    """Remove literal duplicates while retaining near-identical but different claims.

    Bag-of-words similarity can erase negation, sign changes or swapped values.
    Normalize whitespace once per chunk, retaining case, numbers and word order.
    """
    deduped: list[dict] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for chunk in chunks:
        chunk_id = _clean_value(chunk.get("chunk_id"), "")
        text = " ".join(_clean_value(chunk.get("text"), "").split())
        if not text or text in seen_texts or (chunk_id and chunk_id in seen_ids):
            continue
        if chunk_id:
            seen_ids.add(chunk_id)
        seen_texts.add(text)
        deduped.append(chunk)
    return deduped


def _format_page(page_num: Any) -> str:
    page = _clean_value(page_num, "")
    if not page:
        return UNKNOWN_PAGE
    if "页" in page:
        return page
    return f"第{page}页"


def _clean_value(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def _as_list(value: Any) -> list:
    if isinstance(value, list):
        return list(value)
    if value is None:
        return []
    return [value]


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return dict(value)
    return {}
