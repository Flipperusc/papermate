"""Persistent BM25 keyword index for paper chunks."""

from __future__ import annotations

import heapq
import json
import math
import re
import stat as file_stat
from collections import Counter
from functools import lru_cache
from pathlib import Path

from config import settings
from src.chunk_metadata import metadata_json
from src.errors import AppError, ErrorCode
from src.files import StagedFile, atomic_writer
from src.logger import get_logger
from src.retrieval.constants import RETRIEVAL_INDEX_VERSION
from src.retrieval.index_text import build_bm25_search_text, extract_index_entities
from src.retrieval.tokenizer import TF_FIELD, term_counts, tokenize_text

logger = get_logger(__name__)


# Narrow aliases for Chinese keyword lookups in English-language articles.
# Do not append the broader query planner's section hints to literal searches.
_KEYWORD_ALIASES = {
    "数据集": ("dataset", "datasets"),
    "消融": ("ablation",),
    "局限": ("limitation", "limitations"),
    "学习率": ("learning", "rate"),
    "准确率": ("accuracy",),
    "召回率": ("recall",),
    "精确率": ("precision",),
    "训练集": ("training", "set"),
    "测试集": ("test", "set"),
}


class BM25Store:
    """Build and search persistent BM25 indexes for paper chunks."""

    def __init__(self, index_dir: str | Path | None = None) -> None:
        self.index_dir = Path(index_dir) if index_dir is not None else settings.bm25_dir

    def build_index(self, paper_id: str, chunks: list[dict], *, stage: StagedFile | None = None) -> dict:
        """Build and persist a BM25 index for one paper."""
        try:
            clean_paper_id = str(paper_id).strip()
            if not clean_paper_id:
                raise ValueError("paper_id is required")
            if not chunks:
                raise ValueError("chunks is empty")

            self.index_dir.mkdir(parents=True, exist_ok=True)
            payload_path = self._payload_path(clean_paper_id)
            # Stream one atomic JSON snapshot. Do not retain a second, fully
            # materialized copy of the paper or deserialize legacy pickle files.
            with atomic_writer(payload_path, stage=stage) as file:
                file.write("[")
                for index, chunk in enumerate(chunks):
                    if str(chunk["paper_id"]) != clean_paper_id:
                        raise ValueError("chunk does not belong to this paper")
                    if index:
                        file.write(",")
                    payload = self._build_payload(chunk)
                    file.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
                file.write("]")

            return {
                "paper_id": clean_paper_id,
                "chunk_count": len(chunks),
                "index_version": RETRIEVAL_INDEX_VERSION,
                "index_path": str(payload_path),
                "payload_path": str(payload_path),
            }
        except AppError:
            raise
        except Exception as exc:
            logger.exception("BM25 index build failed. paper_id=%s", paper_id)
            raise AppError(
                code=ErrorCode.BM25_INDEX_FAILED,
                user_message="关键词索引构建失败，请重新构建索引或查看日志。",
                detail=str(exc),
            ) from exc

    def search(self, paper_id: str, query: str, top_k: int = 20) -> list[dict]:
        """Search a persisted BM25 index for one paper."""
        payload_path = self._payload_path(paper_id)
        try:
            stat = payload_path.stat(follow_symlinks=False)
            if not file_stat.S_ISREG(stat.st_mode):
                raise FileNotFoundError
        except FileNotFoundError:
            raise AppError(
                code=ErrorCode.BM25_INDEX_MISSING,
                user_message="当前论文关键词索引不存在，请重新构建论文索引。",
            ) from None
        except OSError as exc:
            raise AppError(
                code=ErrorCode.BM25_SEARCH_FAILED,
                user_message="无法读取关键词索引，请检查目录权限。",
            ) from exc

        try:
            query_tokens = tokenize_text(query)
            if not query_tokens:
                return []

            extra = [word for key, words in _KEYWORD_ALIASES.items() if key in query for word in words]
            if extra:
                query_tokens = list(dict.fromkeys([*query_tokens, *extra]))
            payloads, bm25 = _load_index(
                payload_path.absolute(), paper_id, stat.st_mtime_ns, stat.st_size, stat.st_ino
            )
            scores = bm25.score_matches(query_tokens)
            ranked_indices = heapq.nsmallest(max(1, top_k), scores, key=lambda i: (-scores[i], i))

            results: list[dict] = []
            for index in ranked_indices:
                score = float(scores[index])
                if score <= 0:
                    continue

                payload = dict(payloads[index])
                results.append(
                    {
                        "chunk_id": payload["chunk_id"],
                        "paper_id": payload["paper_id"],
                        "chunk_index": payload["chunk_index"],
                        "section_title": payload.get("section_title", ""),
                        "page_num": payload.get("page_num", ""),
                        "chunk_type": payload.get("chunk_type", "text"),
                        "text": payload.get("text", ""),
                        "search_text": payload.get("search_text", ""),
                        "images_json": payload.get("images_json", "[]"),
                        "tables_json": payload.get("tables_json", "[]"),
                        "index_version": payload.get("index_version", ""),
                        "rank": len(results) + 1,
                        "bm25_score": score,
                        "retrieval_source": "bm25",
                    }
                )
                if len(results) >= max(1, top_k):
                    break

            return results
        except AppError:
            raise
        except Exception as exc:
            logger.exception("BM25 search failed. paper_id=%s", paper_id)
            raise AppError(
                code=ErrorCode.BM25_SEARCH_FAILED,
                user_message="关键词检索失败，请重新构建索引或查看日志。",
                detail=str(exc),
            ) from exc

    def _payload_path(self, paper_id: str) -> Path:
        if not re.fullmatch(r"[\w.-]{1,180}", paper_id):
            raise AppError(ErrorCode.BM25_INDEX_FAILED)
        return self.index_dir / f"{paper_id}_payloads.json"

    @staticmethod
    def _build_payload(chunk: dict) -> dict:
        entities = extract_index_entities(chunk)
        search_text = build_bm25_search_text(chunk, entities=entities)
        return {
            "chunk_id": str(chunk["chunk_id"]),
            "paper_id": str(chunk["paper_id"]),
            "chunk_index": int(chunk["chunk_index"]),
            "section_title": str(chunk.get("section_title") or ""),
            "page_num": chunk.get("page_num", ""),
            "chunk_type": str(chunk.get("chunk_type") or "text"),
            "text": str(chunk["text"]),
            "search_text": search_text,
            TF_FIELD: term_counts(search_text),
            "images_json": metadata_json(chunk, "images"),
            "tables_json": metadata_json(chunk, "tables"),
            "entities": entities,
            "index_version": RETRIEVAL_INDEX_VERSION,
        }

    @staticmethod
    def _ensure_current_payloads(payloads: list[dict]) -> None:
        if all(payload.get("index_version") == RETRIEVAL_INDEX_VERSION for payload in payloads):
            return
        raise AppError(
            code=ErrorCode.BM25_INDEX_MISSING,
            user_message="当前论文关键词索引版本过旧，请重新构建论文索引。",
            detail=f"Expected BM25 index_version={RETRIEVAL_INDEX_VERSION}",
        )


def _frequencies(payload: dict) -> dict[str, int]:
    # Release the on-disk representation as we compile the postings. Older
    # v3 snapshots only have search_text and remain searchable as-is.
    counts = payload.pop(TF_FIELD, None)
    if counts is None:
        return term_counts(payload["search_text"])
    if not isinstance(counts, dict) or any(
        type(v) is not int or v <= 0 or v > 2**31 for v in counts.values()
    ):
        raise AppError(ErrorCode.BM25_INDEX_MISSING)
    return counts


class SimpleBM25Okapi:
    """BM25 with positive IDF, including for one- and two-chunk papers."""

    def __init__(
        self, corpus: list[list[str]] | list[dict[str, int]], k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.size = len(corpus)
        self.postings: dict[str, list[tuple[int, float]]] = {}
        documents = [doc if isinstance(doc, dict) else Counter(doc) for doc in corpus]
        lengths = [sum(doc.values()) for doc in documents]
        avgdl = sum(lengths) / max(1, self.size) or 1.0
        for index, document in enumerate(documents):
            norm = k1 * (1 - b + b * lengths[index] / avgdl)
            for term, count in document.items():
                weight = count * (k1 + 1) / (count + norm)
                self.postings.setdefault(term, []).append((index, weight))

    def score_matches(self, query: list[str]) -> dict[int, float]:
        """Only visit documents containing at least one query term."""
        scores: dict[int, float] = {}
        for term in query:
            matches = self.postings.get(term, ())
            df = len(matches)
            idf = math.log1p((self.size - df + 0.5) / (df + 0.5))
            for index, weight in matches:
                scores[index] = scores.get(index, 0.0) + idf * weight
        return scores

    def get_scores(self, query: list[str]) -> list[float]:
        scores = self.score_matches(query)
        return [scores.get(i, 0.0) for i in range(self.size)]


@lru_cache(maxsize=6)
def _load_index(
    path: Path, paper_id: str, mtime_ns: int, size: int, inode: int
) -> tuple[list[dict], SimpleBM25Okapi]:
    """Key compiled postings by snapshot identity, also across worker processes."""
    with path.open(encoding="utf-8") as file:
        payloads = json.load(file)
    BM25Store._ensure_current_payloads(payloads)
    if not payloads or any(item.get("paper_id") != paper_id for item in payloads):
        raise AppError(ErrorCode.BM25_INDEX_MISSING)
    corpus = [_frequencies(item) for item in payloads]
    return payloads, SimpleBM25Okapi(corpus)
