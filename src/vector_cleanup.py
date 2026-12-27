"""Retryable cleanup of embeddings after the paper deletion transaction commits."""

from __future__ import annotations

from src.db import db_session, transaction
from src.logger import get_logger
from src.vector_store import COLLECTION_NAME, local_chroma

logger = get_logger(__name__)


def clean_deleted_vectors() -> int:
    """Process a small batch without blocking SQLite writes during Chroma I/O."""
    with db_session() as conn:
        ids = [
            row[0]
            for row in conn.execute(
                """SELECT d.paper_id FROM pending_vector_deletes d
               WHERE next_try_at <= CURRENT_TIMESTAMP AND NOT EXISTS (
                   SELECT 1 FROM papers p WHERE p.paper_id = d.paper_id
               )
               ORDER BY created_at LIMIT 32"""
            )
        ]
    if not ids:
        return 0
    try:
        with local_chroma() as client:
            for collection in client.list_collections():
                if collection.name == COLLECTION_NAME or collection.name.startswith(COLLECTION_NAME + "_"):
                    collection.delete(where={"paper_id": {"$in": ids}})
    except Exception:
        logger.exception("Deferred cleanup of %s deleted papers' vectors", len(ids))
        with transaction() as conn:
            conn.executemany(
                """UPDATE pending_vector_deletes SET attempts=attempts+1, next_try_at=datetime('now','+5 minutes')
                   WHERE paper_id = ?""",
                [(pid,) for pid in ids],
            )
        return 0
    with transaction() as conn:
        conn.executemany("DELETE FROM pending_vector_deletes WHERE paper_id = ?", [(pid,) for pid in ids])
    return len(ids)
