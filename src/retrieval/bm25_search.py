"""BM25 keyword search over chunks stored in SQLite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.db import get_db_connection, get_paper_chunks
from src.errors import AppError, ErrorCode
from src.logger import get_logger
from src.retrieval.bm25_store import SimpleBM25Okapi
from src.retrieval.query_processor import QueryPlan
from src.retrieval.tokenization import tokenize

logger = get_logger(__name__)


class BM25Searcher:
    """Build an in-memory BM25 index from SQLite chunks for one paper."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = db_path

    def search(self, paper_id: str, query: QueryPlan | str, top_k: int = 20) -> list[dict[str, Any]]:
        """Return top BM25 chunk matches for one paper."""
        try:
            chunks = self._get_chunks(paper_id)
            if not chunks:
                return []

            corpus_tokens = [self._chunk_tokens(chunk) for chunk in chunks]
            if not any(corpus_tokens):
                return []

            query_tokens = self._query_tokens(query)
            if not query_tokens:
                return []

            bm25 = SimpleBM25Okapi(corpus_tokens)
            scores = bm25.get_scores(query_tokens)
            ranked_indices = sorted(
                range(len(chunks)),
                key=lambda index: float(scores[index]),
                reverse=True,
            )

            matches: list[dict[str, Any]] = []
            for rank, index in enumerate(ranked_indices, start=1):
                score = float(scores[index])
                if score <= 0:
                    continue

                chunk = dict(chunks[index])
                chunk["bm25_score"] = score
                chunk["bm25_rank"] = rank
                chunk["retrieval_sources"] = ["bm25"]
                matches.append(chunk)
                if len(matches) >= max(1, top_k):
                    break

            return matches
        except AppError:
            raise
        except Exception as exc:
            logger.exception("BM25 search failed. paper_id=%s", paper_id)
            raise AppError(
                ErrorCode.BM25_SEARCH_FAILED,
                user_message="关键词检索失败，请稍后重试。",
                detail=str(exc),
            ) from exc

    @staticmethod
    def _query_tokens(query: QueryPlan | str) -> list[str]:
        if isinstance(query, QueryPlan):
            return query.expanded_terms or tokenize(query.normalized_query)
        return tokenize(str(query))

    def _get_chunks(self, paper_id: str) -> list[dict[str, Any]]:
        if self.db_path is None:
            return get_paper_chunks(paper_id)

        connection = get_db_connection(self.db_path)
        try:
            rows = connection.execute(
                """
                SELECT
                    chunk_id,
                    paper_id,
                    chunk_index,
                    page_num,
                    section_title,
                    text,
                    chunk_type,
                    images_json,
                    tables_json
                FROM chunks
                WHERE paper_id = ?
                ORDER BY chunk_index ASC
                """,
                (paper_id,),
            ).fetchall()
        finally:
            connection.close()
        return [dict(row) for row in rows]

    @staticmethod
    def _chunk_tokens(chunk: dict[str, Any]) -> list[str]:
        section_title = str(chunk.get("section_title") or "")
        text = str(chunk.get("text") or "")
        section_tokens = tokenize(section_title)
        return [*section_tokens, *section_tokens, *tokenize(text)]
