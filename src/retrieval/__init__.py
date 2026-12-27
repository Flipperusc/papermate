"""Retrieval components for PaperMate RAG, loaded on first use.

VectorStore itself imports retrieval.index_text. Importing every adapter at
package initialization would import it back through the hybrid retriever.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.retrieval.bm25_store import BM25Store as BM25Store
    from src.retrieval.constants import RETRIEVAL_INDEX_VERSION as RETRIEVAL_INDEX_VERSION
    from src.retrieval.context_builder import build_context as build_context
    from src.retrieval.evidence_expander import EvidenceExpander as EvidenceExpander
    from src.retrieval.hybrid_retriever import HybridRetriever as HybridRetriever
    from src.retrieval.query_planner import QueryPlan as QueryPlan
    from src.retrieval.query_planner import plan_query as plan_query
    from src.retrieval.query_processor import process_query as process_query
    from src.retrieval.reranker import LLMReranker as LLMReranker
    from src.retrieval.reranker import LocalReranker as LocalReranker
    from src.retrieval.tokenizer import tokenize_text as tokenize_text
    from src.retrieval.vector_retriever import VectorRetriever as VectorRetriever

_EXPORTS = {
    "BM25Store": "bm25_store",
    "EvidenceExpander": "evidence_expander",
    "HybridRetriever": "hybrid_retriever",
    "LLMReranker": "reranker",
    "LocalReranker": "reranker",
    "QueryPlan": "query_planner",
    "RETRIEVAL_INDEX_VERSION": "constants",
    "VectorRetriever": "vector_retriever",
    "build_context": "context_builder",
    "plan_query": "query_planner",
    "process_query": "query_processor",
    "tokenize_text": "tokenizer",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
