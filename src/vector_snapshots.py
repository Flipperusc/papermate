"""SQLite pointer to the complete set of vectors published by the winning index attempt."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from src.db import db_session, transaction
from src.errors import ErrorCode, LeaseLostError, VectorStoreError
from src.job_service import require_active_job


def start_snapshot(job: dict[str, Any], collection_name: str) -> str:
    # Legacy keys are paper IDs. The colon here cannot occur in a paper ID.
    snapshot = "pm:" + uuid4().hex
    with transaction() as conn:
        require_active_job(job)
        conn.execute(
            """INSERT INTO vector_snapshots(snapshot_id,paper_id,job_id,worker_id,attempt,collection_name)
               VALUES(?,?,?,?,?,?)""",
            (
                snapshot,
                job["paper_id"],
                job["job_id"],
                job["worker_id"],
                job["attempt_count"],
                collection_name,
            ),
        )
    return snapshot


def publish_snapshot(job: dict[str, Any], snapshot: str) -> None:
    """Switch under the very same transaction that marks the index job successful."""
    pid = job["paper_id"]
    with transaction() as conn:
        require_active_job(job)
        old = conn.execute(
            "UPDATE vector_snapshots SET published=0,job_id=NULL WHERE paper_id=? AND published=1",
            (pid,),
        )
        if not old.rowcount:
            # Old installations keyed Chroma directly by paper ID. Only retire
            # those keys after a replacement is about to be committed.
            conn.execute(
                """INSERT OR IGNORE INTO vector_snapshots(snapshot_id,paper_id)
                   SELECT paper_id,paper_id FROM papers WHERE paper_id=?
                   AND (index_channels='' OR instr(index_channels,'vector')>0)""",
                (pid,),
            )
        cursor = conn.execute(
            """UPDATE vector_snapshots SET published=1,job_id=NULL
               WHERE snapshot_id=? AND paper_id=? AND job_id=? AND worker_id IS ? AND attempt=?
                 AND published=0""",
            (snapshot, pid, job["job_id"], job["worker_id"], job["attempt_count"]),
        )
        if not cursor.rowcount:
            raise LeaseLostError("向量构建已失效。")


def query_target(paper_id: str, collection_name: str | None = None) -> tuple[str, str]:
    """Read again under the Chroma file lock before touching a published set."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT snapshot_id,collection_name FROM vector_snapshots WHERE paper_id=? AND published=1",
            (paper_id,),
        ).fetchone()
    if row and collection_name and row[1] and row[1] != collection_name:
        raise VectorStoreError(
            ErrorCode.VECTOR_STORE_SEARCH_FAILED,
            detail="Embedding profile changed; rebuild index before vector search.",
        )
    return (row[0], row[1]) if row else (paper_id, "")


def published_snapshot(paper_id: str) -> str:
    return query_target(paper_id)[0]
