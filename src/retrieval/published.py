"""Use only published search channels and evidence matching the current SQLite text."""

from __future__ import annotations

from typing import Any

from src.db import db_session, get_paper_chunks, init_db
from src.errors import AppError, ErrorCode

CHANNELS = frozenset({"bm25", "vector"})


def published_channels(paper: dict[str, Any]) -> frozenset[str]:
    if paper["parse_status"] != "succeeded" or paper["index_status"] not in {"partial", "succeeded"}:
        return frozenset()
    # Older installations did not store the successful channel(s). Probe both
    # and validate individual hits against SQLite until the next rebuild.
    value = paper.get("index_channels") or ""
    return CHANNELS.intersection(value.split(",")) if value else CHANNELS


def index_channels(paper_id: str) -> frozenset[str]:
    init_db()
    with db_session() as conn:
        row = conn.execute(
            "SELECT parse_status, index_status, index_channels FROM live_papers WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()
    return published_channels(dict(row)) if row else frozenset()


def checked_hits(paper_id: str, *groups: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """An old/canceled build must not inject superseded passages into a new answer."""
    indices = {
        int(item["chunk_index"]) for group in groups for item in group if item.get("paper_id") == paper_id
    }
    chunks = {row["chunk_id"]: row for row in get_paper_chunks(paper_id, indices)}
    results = []
    for group in groups:
        current = []
        for hit in group:
            chunk = chunks.get(hit["chunk_id"])
            if not chunk or any(
                chunk.get(field) != hit.get(field)
                for field in ("paper_id", "chunk_index", "page_num", "text")
            ):
                continue
            current.append({**hit, **chunk})
        results.append(current)
    if any(groups) and not any(results):
        raise AppError(ErrorCode.BM25_INDEX_MISSING, user_message="索引与当前正文不一致，请重新构建索引。")
    return results
