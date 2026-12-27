"""Retryable cleanup for deleted papers and abandoned or replaced vector snapshots."""

from __future__ import annotations

from src.db import db_session, transaction
from src.logger import get_logger
from src.vector_store import COLLECTION_NAME, local_chroma

logger = get_logger(__name__)


def clean_deleted_vectors() -> int:
    """Never hold the SQLite writer slot during Chroma I/O.

    Active snapshots cannot enter the batch. An expired attempt cannot renew
    its lease, and a retry gets a new snapshot even if it reuses a worker ID.
    """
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
        snapshots = [
            row[0]
            for row in conn.execute(
                """SELECT s.snapshot_id FROM vector_snapshots s
                   WHERE s.published=0 AND s.next_try_at<=CURRENT_TIMESTAMP
                   AND NOT EXISTS (
                       SELECT 1 FROM jobs j WHERE j.job_id=s.job_id AND j.status='running'
                           AND j.worker_id IS s.worker_id AND j.attempt_count=s.attempt
                           AND j.lease_expires_at>CURRENT_TIMESTAMP
                   ) ORDER BY s.next_try_at LIMIT 32"""
            )
        ]
    if not ids and not snapshots:
        return 0
    try:
        with local_chroma() as client:
            for collection in client.list_collections():
                if collection.name == COLLECTION_NAME or collection.name.startswith(COLLECTION_NAME + "_"):
                    # Legacy and snapshot keys share paper_id. A permanent
                    # removal also discards every private build for that paper.
                    collection.delete(where={"paper_id": {"$in": [*ids, *snapshots]}})
                    if ids:
                        collection.delete(where={"source_paper_id": {"$in": ids}})
    except Exception:
        logger.exception("Deferred cleanup of %s vector sets", len(ids) + len(snapshots))
        with transaction() as conn:
            conn.executemany(
                """UPDATE pending_vector_deletes SET attempts=attempts+1, next_try_at=datetime('now','+5 minutes')
                   WHERE paper_id = ?""",
                [(pid,) for pid in ids],
            )
            conn.executemany(
                """UPDATE vector_snapshots SET next_try_at=datetime('now','+5 minutes')
                   WHERE snapshot_id=? AND published=0""",
                [(key,) for key in snapshots],
            )
        return 0
    with transaction() as conn:
        conn.executemany("DELETE FROM pending_vector_deletes WHERE paper_id = ?", [(pid,) for pid in ids])
        conn.executemany(
            "DELETE FROM vector_snapshots WHERE snapshot_id=? AND published=0", [(key,) for key in snapshots]
        )
    return len(ids) + len(snapshots)
