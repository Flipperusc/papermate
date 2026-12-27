"""Job and paper state transitions performed under an existing SQLite write transaction."""

from __future__ import annotations

import sqlite3
from typing import Any

STATUS_COLUMNS = {"parse": "parse_status", "index": "index_status", "translate": "translation_status"}


def mirror_status(connection: Any, job: Any, status: str) -> None:
    column = STATUS_COLUMNS.get(job["job_type"])
    if column and job["paper_id"]:
        connection.execute(
            f"UPDATE papers SET {column} = ?, updated_at = CURRENT_TIMESTAMP WHERE paper_id = ?",
            (status, job["paper_id"]),
        )


def restore_published_state(connection: Any, job: Any) -> None:
    """Keep the last successful document, index or translation usable after a failed replacement."""
    kind = job["job_type"]
    if kind not in STATUS_COLUMNS or not job["paper_id"]:
        return
    connection.execute(
        """UPDATE papers SET
           parse_status = CASE WHEN :kind = 'parse' THEN 'succeeded' ELSE parse_status END,
           index_status = CASE
              WHEN :kind NOT IN ('parse','index') THEN index_status
              WHEN index_channels IN ('bm25,vector','vector,bm25') THEN 'succeeded'
              WHEN index_channels IN ('bm25','vector') THEN 'partial'
              ELSE index_status END,
           translation_status = CASE
              WHEN :kind IN ('parse','translate') AND COALESCE(translated_markdown_path, '') != '' THEN 'succeeded'
              ELSE translation_status END,
           updated_at = CURRENT_TIMESTAMP
           WHERE paper_id = :pid AND EXISTS (SELECT 1 FROM chunks c WHERE c.paper_id = papers.paper_id)""",
        {"pid": job["paper_id"], "kind": kind},
    )


def close_dependents(connection: Any, job: Any, status: str) -> None:
    """A canceled or failed parse must not strand jobs waiting for it."""
    if job["job_type"] != "parse" or not job["paper_id"]:
        return
    dependents = connection.execute(
        """SELECT job_id, job_type, paper_id FROM jobs WHERE paper_id = ?
           AND status = 'queued' AND job_type IN ('index', 'translate', 'card')""",
        (job["paper_id"],),
    ).fetchall()
    for dependent in dependents:
        connection.execute(
            """UPDATE jobs SET status = ?, finished_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP,
               error_message = ?, last_error_code = 'PARSE_INCOMPLETE', next_run_at = NULL WHERE job_id = ?""",
            (
                status,
                "解析已取消，请重新解析论文。" if status == "canceled" else "解析失败，请先重试解析。",
                dependent["job_id"],
            ),
        )
        mirror_status(
            connection,
            dependent,
            status
            if status == "failed"
            else ("unknown" if dependent["job_type"] == "index" else "not_started"),
        )


def revoke_member_jobs(db: sqlite3.Connection, team_id: int, user_id: int) -> list[tuple[int, str]]:
    """Revoke all attempts before a membership change is visible.

    A later promotion or re-invitation must never revive an earlier upload.
    A job may be waiting for an offline or differently configured worker,
    so it isn't enough to wait for the next heartbeat.
    """
    rows = db.execute(
        """SELECT job_id,job_type,paper_id FROM jobs
           WHERE team_id=? AND user_id=? AND status IN ('queued','running')
           ORDER BY job_type='parse' DESC,job_id""",
        (team_id, user_id),
    ).fetchall()
    for job in rows:
        # Failing a parse may already have closed its dependents.
        changed = db.execute(
            """UPDATE jobs SET status='failed',last_error_code='ACCESS_DENIED',
                   error_message='提交者的团队权限已变化。请核对论文后由有权限的成员重新提交。',
                   worker_id=NULL,locked_at=NULL,heartbeat_at=NULL,lease_expires_at=NULL,next_run_at=NULL,
                   finished_at=CURRENT_TIMESTAMP,updated_at=CURRENT_TIMESTAMP
               WHERE job_id=? AND status IN ('queued','running')""",
            (job["job_id"],),
        ).rowcount
        if changed:
            mirror_status(db, job, "failed")
            close_dependents(db, job, "failed")
            restore_published_state(db, job)
    return [(row["job_id"], row["job_type"]) for row in rows]
