"""SQLite-backed background job helpers."""

from __future__ import annotations

import json
from typing import Any

from src.db import db_session, get_db_connection, init_db, read_snapshot, transaction
from src.errors import LeaseLostError
from src.job_profiles import matches_profile, processing_profile, profile_predicate
from src.job_status import STATUS_COLUMNS, close_dependents, mirror_status, restore_published_state
from src.job_types import JOB_TYPES
from src.logger import redact_secrets
from src.queue_control import QueuePlan, preview_queue
from src.team_service import require_team_role

JOB_STATUSES = {"queued", "running", "succeeded", "failed", "canceled"}
DEFAULT_JOB_LEASE_SECONDS = 300
DEFAULT_RETRY_BASE_DELAY_SECONDS = 30
DEFAULT_RETRY_MAX_DELAY_SECONDS = 900


@transaction()
def enqueue_job(
    job_type: str,
    user_id: int,
    team_id: int,
    project_id: int | None = None,
    paper_id: str | None = None,
    payload: dict[str, Any] | None = None,
    max_attempts: int = 3,
) -> int:
    """Create a queued job."""
    clean_type = normalize_job_type(job_type)
    require_team_role(user_id, team_id, "editor")
    init_db()
    with db_session() as connection:
        if (
            project_id is not None
            and not connection.execute(
                "SELECT 1 FROM projects WHERE project_id = ? AND team_id = ?", (project_id, team_id)
            ).fetchone()
        ):
            raise PermissionError("任务项目与团队不一致。")
        if (payload or {}).get("paper_id") not in (None, paper_id):
            raise ValueError("任务参数与论文记录不一致。")
        if paper_id:
            paper = connection.execute(
                "SELECT project_id, parse_status FROM live_papers WHERE paper_id = ? AND team_id = ?",
                (paper_id, team_id),
            ).fetchone()
            if not paper or (project_id is not None and paper["project_id"] != project_id):
                raise PermissionError("无法访问任务关联的论文。")
            project_id = paper["project_id"]
            if clean_type in {"index", "translate", "card"} and paper["parse_status"] not in {
                "queued",
                "running",
                "succeeded",
            }:
                raise ValueError("请先完成论文解析。")
            active = connection.execute(
                """SELECT job_id, payload_json, user_id FROM jobs WHERE paper_id = ? AND job_type = ?
                   AND status IN ('queued','running') ORDER BY job_id DESC""",
                (paper_id, clean_type),
            ).fetchall()
            for row in active:
                if clean_type in STATUS_COLUMNS or (
                    clean_type == "card"
                    and row["user_id"] == user_id
                    and parse_json_field(row["payload_json"]).get("library_id")
                    == (payload or {}).get("library_id")
                ):
                    return int(row["job_id"])
            if (
                clean_type == "parse"
                and connection.execute(
                    """SELECT 1 FROM jobs WHERE paper_id = ? AND status = 'running' LIMIT 1""", (paper_id,)
                ).fetchone()
            ):
                raise ValueError("这篇论文正在处理其他任务，请等待完成后再解析。")
        cursor = connection.execute(
            """
            INSERT INTO jobs (
                job_type,
                status,
                paper_id,
                team_id,
                project_id,
                user_id,
                payload_json,
                processing_profile,
                max_attempts
            )
            VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_type,
                paper_id,
                int(team_id),
                project_id,
                int(user_id),
                json.dumps(payload or {}, ensure_ascii=False),
                processing_profile(clean_type),
                max(1, int(max_attempts)),
            ),
        )
        mirror_status(connection, {"paper_id": paper_id, "job_type": clean_type}, "queued")
        return int(cursor.lastrowid)


def mark_worker_online(job_types: tuple[str, ...] | None, *, instance_id: str = "") -> None:
    """Track each live process separately and prune abandoned records."""
    init_db()
    with db_session() as conn:
        conn.executemany(
            """INSERT INTO worker_presence(lane,instance_id,processing_profile) VALUES (?,?,?)
               ON CONFLICT DO UPDATE SET last_seen = CURRENT_TIMESTAMP, instance_id=excluded.instance_id,
                   processing_profile=excluded.processing_profile""",
            [
                (kind, instance_id, processing_profile(kind))
                for kind in map(normalize_job_type, job_types or JOB_TYPES)
            ],
        )
        conn.execute("DELETE FROM worker_presence WHERE last_seen < datetime('now','-1 day')")


def mark_worker_offline(job_types: tuple[str, ...] | None, *, instance_id: str) -> None:
    """Retire only this process's own lanes. Another worker may still be online."""
    with db_session() as conn:
        conn.executemany(
            "DELETE FROM worker_presence WHERE lane=? AND instance_id=?",
            [(normalize_job_type(lane), instance_id) for lane in (job_types or JOB_TYPES)],
        )


def online_job_types(max_age: int = 90) -> set[str]:
    init_db()
    with db_session() as conn:
        return {
            row[0]
            for row in conn.execute(
                "SELECT lane, processing_profile FROM worker_presence WHERE last_seen > datetime(CURRENT_TIMESTAMP, ?)",
                (f"-{max(1, int(max_age))} seconds",),
            )
            if row[1] == processing_profile(row[0])
        }


def _visible_job(row: Any, user_id: int) -> dict[str, Any]:
    # Team members can see task status. A private card's destination,
    # result and provider diagnostics belong to the submitting account.
    item = dict(row)
    if item["job_type"] == "card" and item["user_id"] != user_id:
        item.update(payload_json="{}", result_json="{}", error_message="仅提交者可查看卡片任务详情。")
    return normalize_job_row(item)


@read_snapshot()
def list_jobs(
    user_id: int,
    team_id: int,
    paper_id: str | None = None,
    limit: int = 50,
    *,
    status: str | None = None,
    job_type: str | None = None,
    project_id: int | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Return recent jobs visible to a team member."""
    require_team_role(user_id, team_id, "viewer")
    where_clauses = ["j.team_id = ?", "NOT EXISTS(SELECT 1 FROM paper_trash t WHERE t.paper_id=j.paper_id)"]
    parameters: list[Any] = [int(team_id)]
    if paper_id:
        where_clauses.append("j.paper_id = ?")
        parameters.append(paper_id)
    for field, value in (("status", status), ("job_type", job_type), ("project_id", project_id)):
        if value is not None:
            where_clauses.append(f"j.{field} = ?")
            parameters.append(value)
    parameters.extend([max(1, int(limit)), max(0, int(offset))])
    init_db()
    with db_session() as connection:
        rows = connection.execute(
            f"""
            SELECT
                j.*,
                p.file_name,
                p.parse_status AS paper_parse_status,
                p.index_status AS paper_index_status,
                u.username
            FROM jobs j
            LEFT JOIN papers p ON p.paper_id = j.paper_id
            LEFT JOIN users u ON u.user_id = j.user_id
            WHERE {" AND ".join(where_clauses)}
            ORDER BY j.job_id DESC
            LIMIT ? OFFSET ?
            """,
            parameters,
        ).fetchall()
    return [_visible_job(row, user_id) for row in rows]


@read_snapshot()
def queue_progress_summary(
    user_id: int,
    team_id: int,
    job_types: tuple[str, ...] = ("parse", "index"),
    queued_limit: int = 10,
) -> dict[str, Any]:
    """Return lightweight queue activity for the global UI progress bar."""
    require_team_role(user_id, team_id, "viewer")
    clean_types = tuple(normalize_job_type(job_type) for job_type in job_types)
    placeholders = ", ".join("?" for _ in clean_types)
    init_db()
    with db_session() as connection:
        running_rows = connection.execute(
            f"""
            SELECT
                j.*,
                p.file_name,
                p.parse_status AS paper_parse_status,
                p.index_status AS paper_index_status,
                u.username
            FROM jobs j
            LEFT JOIN papers p ON p.paper_id = j.paper_id
            LEFT JOIN users u ON u.user_id = j.user_id
            WHERE j.team_id = ?
                AND j.job_type IN ({placeholders})
                AND j.status = 'running'
            ORDER BY COALESCE(j.started_at, j.locked_at, j.updated_at, j.created_at) ASC, j.job_id ASC
            """,
            [int(team_id), *clean_types],
        ).fetchall()
        queued_candidate_rows = connection.execute(
            f"""
            SELECT
                j.*,
                p.file_name,
                p.parse_status AS paper_parse_status,
                p.index_status AS paper_index_status,
                u.username
            FROM jobs j
            LEFT JOIN papers p ON p.paper_id = j.paper_id
            LEFT JOIN users u ON u.user_id = j.user_id
            WHERE j.team_id = ?
                AND j.job_type IN ({placeholders})
                AND j.status = 'queued'
            ORDER BY j.job_id ASC
            LIMIT ?
            """,
            [int(team_id), *clean_types, max(100, int(queued_limit))],
        ).fetchall()
        active_rows = connection.execute(
            f"""
            SELECT
                j.*,
                p.file_name,
                p.parse_status AS paper_parse_status,
                p.index_status AS paper_index_status,
                u.username
            FROM jobs j
            LEFT JOIN papers p ON p.paper_id = j.paper_id
            LEFT JOIN users u ON u.user_id = j.user_id
            WHERE j.team_id = ?
                AND j.job_type IN ({placeholders})
                AND j.status IN ('queued', 'running')
            ORDER BY j.job_id ASC
            LIMIT ?
            """,
            [int(team_id), *clean_types, max(1, int(queued_limit))],
        ).fetchall()
        count_rows = connection.execute(
            f"""
            SELECT status, COUNT(*) AS count
            FROM jobs
            WHERE team_id = ?
                AND job_type IN ({placeholders})
                AND status IN ('queued', 'running')
            GROUP BY status
            """,
            [int(team_id), *clean_types],
        ).fetchall()

    running = [_visible_job(row, user_id) for row in running_rows]
    queued_candidates = [_visible_job(row, user_id) for row in queued_candidate_rows]
    queued = queued_candidates[: max(1, int(queued_limit))]
    active_jobs = [_visible_job(row, user_id) for row in active_rows]
    counts = {str(row["status"]): int(row["count"]) for row in count_rows}
    running_by_type: dict[str, dict[str, Any]] = {}
    for job in running:
        running_by_type.setdefault(str(job["job_type"]), job)
    running_parse_index_papers = {
        str(job.get("paper_id"))
        for job in running
        if job.get("paper_id") and str(job.get("job_type") or "") in {"parse", "index"}
    }

    def mark_queue_block_reason(job: dict[str, Any]) -> dict[str, Any]:
        job_type = str(job.get("job_type") or "")
        is_index_waiting_for_parse = (
            job_type == "index"
            and bool(job.get("paper_id"))
            and (
                str(job.get("paper_parse_status") or "") != "succeeded"
                or str(job.get("paper_id")) in running_parse_index_papers
            )
        )
        if is_index_waiting_for_parse:
            job["queue_block_reason"] = "waiting_for_parse"
        return job

    queued = [mark_queue_block_reason(job) for job in queued]
    queued_candidates = [mark_queue_block_reason(job) for job in queued_candidates]
    active_jobs = [mark_queue_block_reason(job) for job in active_jobs]
    queued_by_type: dict[str, dict[str, Any]] = {}
    blocked_by_type: dict[str, dict[str, Any]] = {}
    for job in queued_candidates:
        job_type = str(job.get("job_type") or "")
        if job.get("queue_block_reason"):
            blocked_by_type.setdefault(job_type, job)
        else:
            queued_by_type.setdefault(job_type, job)
    return {
        "running": running,
        "queued": queued,
        "running_by_type": running_by_type,
        "queued_by_type": queued_by_type,
        "blocked_by_type": blocked_by_type,
        "active_jobs": active_jobs,
        "running_count": counts.get("running", 0),
        "queued_count": counts.get("queued", 0),
    }


@transaction()
def clear_team_queued_jobs(
    user_id: int,
    team_id: int,
    job_types: tuple[str, ...] | list[str] | None = None,
    reason: str = "用户清空等待队列",
    *,
    project_id: int | None = None,
    expected: QueuePlan | None = None,
) -> dict[str, Any]:
    """Only cancel the exact jobs the administrator reviewed, including dependencies."""
    plan = preview_queue(
        user_id,
        team_id,
        project_id=project_id,
        job_types=tuple(normalize_job_type(kind) for kind in job_types) if job_types else None,
    )
    if expected is not None and plan != expected:
        raise ValueError("等待队列有变化，本次未取消任何任务。请关闭后重新核对。")
    jobs = [dict(task._asdict()) for task in plan.tasks]
    with db_session() as connection:
        for start in range(0, len(jobs), 400):
            batch = jobs[start : start + 400]
            ids = [job["job_id"] for job in batch]
            marks = ",".join("?" for _ in ids)
            connection.execute(
                f"""UPDATE jobs SET status='canceled',error_message=?,next_run_at=NULL,
                finished_at=CURRENT_TIMESTAMP,updated_at=CURRENT_TIMESTAMP
                WHERE job_id IN ({marks}) AND status='queued'""",
                [str(reason or "")[:4000], *ids],
            )
            restore_paper_statuses_after_queue_clear(connection, batch)
        for job in jobs:
            restore_published_state(connection, job)
    return {"cleared_count": len(jobs), "jobs": [normalize_job_row(job) for job in jobs]}


def restore_paper_statuses_after_queue_clear(connection: Any, jobs: list[dict[str, Any]]) -> None:
    """Reset paper status fields after queued jobs are canceled."""
    paper_ids_by_type: dict[str, list[str]] = {}
    for job in jobs:
        paper_id = str(job.get("paper_id") or "")
        job_type = str(job.get("job_type") or "")
        if not paper_id:
            continue
        paper_ids_by_type.setdefault(job_type, []).append(paper_id)

    parse_paper_ids = paper_ids_by_type.get("parse") or []
    if parse_paper_ids:
        placeholders = ", ".join("?" for _ in parse_paper_ids)
        connection.execute(
            f"""
            UPDATE papers
            SET
                parse_status = CASE
                    WHEN COALESCE(markdown_path, '') != ''
                        OR EXISTS (
                            SELECT 1 FROM chunks c WHERE c.paper_id = papers.paper_id LIMIT 1
                        )
                    THEN 'succeeded'
                    ELSE 'not_started'
                END,
                index_status = CASE
                    WHEN index_status = 'queued' THEN 'unknown'
                    ELSE index_status
                END,
                updated_at = CURRENT_TIMESTAMP
            WHERE paper_id IN ({placeholders})
                AND parse_status = 'queued'
            """,
            parse_paper_ids,
        )

    index_paper_ids = paper_ids_by_type.get("index") or []
    if index_paper_ids:
        placeholders = ", ".join("?" for _ in index_paper_ids)
        connection.execute(
            f"""
            UPDATE papers
            SET
                index_status = 'unknown',
                updated_at = CURRENT_TIMESTAMP
            WHERE paper_id IN ({placeholders})
                AND index_status = 'queued'
            """,
            index_paper_ids,
        )

    translate_paper_ids = paper_ids_by_type.get("translate") or []
    if translate_paper_ids:
        placeholders = ", ".join("?" for _ in translate_paper_ids)
        connection.execute(
            f"""
            UPDATE papers
            SET
                translation_status = 'not_started',
                updated_at = CURRENT_TIMESTAMP
            WHERE paper_id IN ({placeholders})
                AND translation_status = 'queued'
            """,
            translate_paper_ids,
        )


def card_task_status(user_id: int, team_id: int, paper_id: str, library_id: int) -> str | None:
    """Look up one user's operation in the selected library, regardless of other team traffic."""
    require_team_role(user_id, team_id, "editor")
    with db_session() as conn:
        row = conn.execute(
            """SELECT status FROM jobs
               WHERE job_type='card' AND user_id=? AND team_id=? AND paper_id=?
                 AND CASE WHEN json_valid(payload_json) THEN json_extract(payload_json, '$.library_id') END = ?
               ORDER BY (status IN ('running','queued')) DESC, updated_at DESC, job_id DESC
               LIMIT 1""",
            (user_id, team_id, paper_id, library_id),
        ).fetchone()
    return row["status"] if row else None


def paper_task_states(user_id: int, team_id: int, paper_id: str) -> dict[str, dict[str, Any]]:
    """One narrow read for the active or most recent attempt of each reader operation."""
    require_team_role(user_id, team_id, "viewer")
    with db_session() as connection:
        rows = connection.execute(
            """SELECT job_id, job_type, status, error_message FROM (
                   SELECT job_id, job_type, status, error_message,
                          row_number() OVER (
                            PARTITION BY job_type
                            ORDER BY (status IN ('running','queued')) DESC, updated_at DESC, job_id DESC
                          ) AS ranking
                   FROM jobs WHERE paper_id = ? AND team_id = ?
                     AND (job_type IN ('parse','index','translate') OR (job_type='card' AND user_id=?))
               ) WHERE ranking=1""",
            (paper_id, team_id, user_id),
        ).fetchall()
    return {row["job_type"]: dict(row) for row in rows}


def latest_job_for_paper(team_id: int, paper_id: str, job_type: str | None = None) -> dict[str, Any] | None:
    """Return latest job for one paper."""
    where_clauses = ["team_id = ?", "paper_id = ?"]
    parameters: list[Any] = [int(team_id), paper_id]
    if job_type:
        where_clauses.append("job_type = ?")
        parameters.append(normalize_job_type(job_type))
    init_db()
    with db_session() as connection:
        row = connection.execute(
            f"""
            SELECT *
            FROM jobs
            WHERE {" AND ".join(where_clauses)}
            ORDER BY (status IN ('running','queued')) DESC, updated_at DESC, job_id DESC
            LIMIT 1
            """,
            parameters,
        ).fetchone()
    return normalize_job_row(dict(row)) if row else None


def claim_next_job(job_types: tuple[str, ...] | list[str] | None = None) -> dict[str, Any] | None:
    """Atomically claim the oldest queued job, optionally constrained by type."""
    return claim_next_job_for_worker(job_types=job_types)


def claim_next_job_for_worker(
    job_types: tuple[str, ...] | list[str] | None = None,
    worker_id: str | None = None,
    lease_seconds: int = DEFAULT_JOB_LEASE_SECONDS,
) -> dict[str, Any] | None:
    """Atomically claim the oldest runnable queued job for a worker."""
    clean_types = tuple(dict.fromkeys(normalize_job_type(job_type) for job_type in (job_types or ())))
    where_clauses = [
        "j.status = 'queued'",
        "j.attempt_count < j.max_attempts",
        "NOT EXISTS(SELECT 1 FROM paper_trash t WHERE t.paper_id=j.paper_id)",
        "(j.next_run_at IS NULL OR j.next_run_at <= CURRENT_TIMESTAMP)",
        """
        NOT (
            j.paper_id IS NOT NULL
            AND EXISTS (
                SELECT 1
                FROM jobs running
                WHERE running.status = 'running'
                    AND running.paper_id = j.paper_id
            )
        )
        """,
        """
        (
            j.job_type NOT IN ('index', 'card', 'translate')
            OR j.paper_id IS NULL
            OR EXISTS (
                SELECT 1
                FROM papers p
                WHERE p.paper_id = j.paper_id
                    AND p.parse_status = 'succeeded'
            )
        )
        """,
    ]
    guard, parameters = profile_predicate(clean_types or tuple(sorted(JOB_TYPES)))
    where_clauses.append(guard)

    init_db()
    connection = get_db_connection()
    candidate = f"FROM jobs j WHERE {' AND '.join(where_clauses)} ORDER BY j.job_id ASC LIMIT 1"
    try:
        # Idle pollers do not need SQLite's single writer slot. Recheck under the
        # write lock before claiming, in case another worker won the same race.
        if not connection.execute("SELECT 1 " + candidate, parameters).fetchone():
            return None
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT j.* " + candidate, parameters).fetchone()
        if not row:
            connection.commit()
            return None
        job_id = int(row["job_id"])
        connection.execute(
            """
            UPDATE jobs
            SET
                status = 'running',
                attempt_count = attempt_count + 1,
                locked_at = CURRENT_TIMESTAMP,
                heartbeat_at = CURRENT_TIMESTAMP,
                worker_id = ?,
                lease_expires_at = datetime(CURRENT_TIMESTAMP, ?),
                next_run_at = NULL,
                started_at = COALESCE(started_at, CURRENT_TIMESTAMP),
                updated_at = CURRENT_TIMESTAMP
            WHERE job_id = ?
            """,
            (
                worker_id,
                sqlite_seconds_modifier(lease_seconds),
                job_id,
            ),
        )
        mirror_status(connection, row, "running")
        updated = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        connection.commit()
        return normalize_job_row(dict(updated)) if updated else None
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def heartbeat_job(
    job_id: int,
    worker_id: str | None = None,
    lease_seconds: int = DEFAULT_JOB_LEASE_SECONDS,
) -> bool:
    """Extend the lease for a running job owned by worker_id."""
    init_db()
    with db_session() as connection:
        if worker_id:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET
                    heartbeat_at = CURRENT_TIMESTAMP,
                    lease_expires_at = datetime(CURRENT_TIMESTAMP, ?),
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ?
                    AND status = 'running'
                    AND worker_id = ? AND lease_expires_at > CURRENT_TIMESTAMP
                """,
                (sqlite_seconds_modifier(lease_seconds), int(job_id), worker_id),
            )
        else:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET
                    heartbeat_at = CURRENT_TIMESTAMP,
                    lease_expires_at = datetime(CURRENT_TIMESTAMP, ?),
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ?
                    AND status = 'running'
                """,
                (sqlite_seconds_modifier(lease_seconds), int(job_id)),
            )
        return bool(cursor.rowcount)


def requeue_expired_jobs(job_types: tuple[str, ...] | list[str] | None = None) -> list[dict[str, Any]]:
    """Recover expired leases and close attempts that exhausted their budget."""
    return _recover(job_types, expired_only=True)


def requeue_running_jobs(job_types: tuple[str, ...] | list[str] | None = None) -> list[dict[str, Any]]:
    """Explicit maintenance operation, for use after shutting down old workers."""
    return _recover(job_types, expired_only=False)


def _recover(job_types: tuple[str, ...] | list[str] | None, *, expired_only: bool) -> list[dict[str, Any]]:
    types = [normalize_job_type(value) for value in (job_types or JOB_TYPES)]
    slots = ",".join("?" for _ in types)
    where = f"status = 'running' AND job_type IN ({slots})"
    if expired_only:
        where += " AND lease_expires_at IS NOT NULL AND lease_expires_at <= CURRENT_TIMESTAMP"
    init_db()
    with db_session() as conn:
        if not conn.execute(f"SELECT 1 FROM jobs WHERE {where} LIMIT 1", types).fetchone():
            return []
    recovered = []
    with transaction() as conn:
        for row in conn.execute(f"SELECT * FROM jobs WHERE {where} ORDER BY job_id", types).fetchall():
            if row["attempt_count"] >= row["max_attempts"]:
                fail_job(row["job_id"], "任务执行中断，已达重试上限。", error_code="LEASE_EXPIRED")
                continue
            conn.execute(
                """UPDATE jobs SET status = 'queued', worker_id = NULL, locked_at = NULL,
                   heartbeat_at = NULL, lease_expires_at = NULL, next_run_at = NULL, started_at = NULL,
                   error_message = '任务中断，已重新排队。', updated_at = CURRENT_TIMESTAMP WHERE job_id = ?""",
                (row["job_id"],),
            )
            mirror_status(conn, row, "queued")
            recovered.append(
                {"job_id": row["job_id"], "job_type": row["job_type"], "paper_id": row["paper_id"]}
            )
    return recovered


def require_active_job(job: dict[str, Any]) -> None:
    with db_session() as conn:
        if not conn.execute(
            """SELECT 1 FROM jobs WHERE job_id = ? AND status = 'running' AND worker_id IS ?
               AND attempt_count = ? AND lease_expires_at > CURRENT_TIMESTAMP""",
            (job["job_id"], job["worker_id"], job["attempt_count"]),
        ).fetchone():
            raise LeaseLostError("任务已取消、转移或过期。")


def complete_job(job_id: int, result: dict[str, Any] | None = None, *, worker_id: str | None = None) -> bool:
    """Only the current running attempt can finish its job."""
    with transaction() as conn:
        row = conn.execute(
            """SELECT * FROM jobs WHERE job_id = ? AND status = 'running'
               AND (? IS NULL OR (worker_id = ? AND lease_expires_at > CURRENT_TIMESTAMP))""",
            (job_id, worker_id, worker_id),
        ).fetchone()
        if not row:
            return False
        conn.execute(
            """UPDATE jobs SET status = 'succeeded', result_json = ?, error_message = '', last_error_code = '',
               worker_id = NULL, locked_at = NULL, heartbeat_at = NULL, lease_expires_at = NULL, next_run_at = NULL,
               finished_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP WHERE job_id = ?""",
            (json.dumps(result or {}, ensure_ascii=False), job_id),
        )
        status = (
            "partial"
            if row["job_type"] == "index" and (result or {}).get("index_status") == "partial"
            else "succeeded"
        )
        mirror_status(conn, row, status)
        if row["job_type"] == "index" and row["paper_id"] and result:
            channels = [name for name in ("bm25", "vector") if result.get(f"{name}_count")]
            if channels:
                conn.execute(
                    "UPDATE papers SET index_channels = ? WHERE paper_id = ?",
                    (",".join(channels), row["paper_id"]),
                )
        return True


def fail_job(
    job_id: int,
    error_message: str,
    result: dict[str, Any] | None = None,
    *,
    auto_retry: bool = False,
    retry_delay_seconds: int | None = None,
    error_code: str = "",
    worker_id: str | None = None,
) -> str | None:
    """Apply the job transition and paper status in the same transaction."""
    with transaction() as conn:
        row = conn.execute(
            """SELECT * FROM jobs WHERE job_id = ? AND status = 'running'
               AND (? IS NULL OR (worker_id = ? AND lease_expires_at > CURRENT_TIMESTAMP))""",
            (job_id, worker_id, worker_id),
        ).fetchone()
        if not row:
            return None
        retry = auto_retry and row["attempt_count"] < row["max_attempts"]
        delay = retry_delay_seconds or retry_delay_for_attempt(row["attempt_count"])
        status = "queued" if retry else "failed"
        conn.execute(
            """UPDATE jobs SET status = ?, result_json = ?, error_message = ?, last_error_code = ?,
               worker_id = NULL, locked_at = NULL, heartbeat_at = NULL, lease_expires_at = NULL,
               next_run_at = CASE WHEN ? THEN datetime(CURRENT_TIMESTAMP, ?) END,
               started_at = CASE WHEN ? THEN NULL ELSE started_at END,
               finished_at = CASE WHEN ? THEN NULL ELSE CURRENT_TIMESTAMP END, updated_at = CURRENT_TIMESTAMP
               WHERE job_id = ?""",
            (
                status,
                json.dumps(result or {}, ensure_ascii=False),
                redact_secrets(str(error_message))[:2000],
                str(error_code)[:120],
                retry,
                sqlite_seconds_modifier(delay),
                retry,
                retry,
                job_id,
            ),
        )
        mirror_status(conn, row, status)
        if not retry:
            close_dependents(conn, row, "failed")
            restore_published_state(conn, row)
        return status


def _editable_job(user_id: int, job_id: int) -> dict[str, Any]:
    job = get_job(job_id)
    if not job or job["team_id"] is None:
        raise ValueError("没有找到这个任务。")
    require_team_role(user_id, int(job["team_id"]), "editor")
    return job


def retry_job(
    user_id: int, job_id: int, *, confirmed_profile: str | None = None, expected_revision: int | None = None
) -> None:
    """An explicit retry starts a fresh attempt budget, even after exhaustion."""
    with transaction() as conn:
        job = _editable_job(user_id, job_id)
        if job["job_type"] == "card" and job["user_id"] != user_id:
            raise PermissionError("只有提交者本人可以重试卡片生成任务。")
        if expected_revision is not None and job["status_revision"] != expected_revision:
            raise ValueError("任务已变化，请刷新后重新核对。")
        if job["status"] not in {"failed", "canceled"}:
            raise ValueError("仅可重试失败或已取消的任务。")
        kind = job["job_type"]
        current_profile = processing_profile(kind)
        if not matches_profile(kind, job["processing_profile"]) and confirmed_profile != current_profile:
            raise ValueError("处理配置已变化。请核对服务后确认是否使用新配置。")
        if job["paper_id"]:
            if not conn.execute(
                "SELECT 1 FROM live_papers WHERE paper_id=? AND team_id=?",
                (job["paper_id"], job["team_id"]),
            ).fetchone():
                raise ValueError("请先从回收站恢复论文。")
            active = conn.execute(
                """SELECT job_type,user_id,payload_json,status FROM jobs
                   WHERE paper_id=? AND status IN ('queued','running')""",
                (job["paper_id"],),
            ).fetchall()
            for row in active:
                if row["job_type"] == kind and (
                    kind != "card"
                    or (
                        row["user_id"] == user_id
                        and parse_json_field(row["payload_json"]).get("library_id")
                        == job["payload"].get("library_id")
                    )
                ):
                    raise ValueError("相同任务已在队列中。")
                if kind == "parse" and row["status"] == "running":
                    raise ValueError("这篇论文正在处理其他任务，请等待完成后再解析。")
            if (
                job["job_type"] in {"index", "card", "translate"}
                and not conn.execute(
                    "SELECT 1 FROM live_papers WHERE paper_id = ? AND parse_status = 'succeeded'",
                    (job["paper_id"],),
                ).fetchone()
            ):
                raise ValueError("请先完成论文解析。")
        conn.execute(
            """UPDATE jobs SET status = 'queued', processing_profile = ?, user_id = ?, error_message = '', result_json = '{}', last_error_code = '',
               attempt_count = 0, worker_id = NULL, locked_at = NULL, heartbeat_at = NULL, lease_expires_at = NULL,
               next_run_at = NULL, started_at = NULL, finished_at = NULL, updated_at = CURRENT_TIMESTAMP
               WHERE job_id = ?""",
            (current_profile, user_id, job_id),
        )
        mirror_status(conn, job, "queued")
        if job["job_type"] == "parse" and job["paper_id"]:
            if job["payload"].get("auto_created_from_upload"):
                enqueue_job(
                    "index",
                    user_id,
                    job["team_id"],
                    job["project_id"],
                    job["paper_id"],
                    {"paper_id": job["paper_id"], "waiting_for_parse": True},
                )


def cancel_job(
    user_id: int, job_id: int, *, queued_only: bool = False, expected_revision: int | None = None
) -> bool:
    """Revoke the lease before restoring state or canceling dependent jobs."""
    with transaction() as conn:
        job = _editable_job(user_id, job_id)
        if job["job_type"] == "card" and job["user_id"] != user_id:
            require_team_role(user_id, job["team_id"], "admin")
        if expected_revision is not None and job["status_revision"] != expected_revision:
            return False
        if job["status"] == "queued" or (not queued_only and job["status"] == "running"):
            conn.execute(
                """UPDATE jobs SET status = 'canceled', worker_id = NULL, locked_at = NULL, heartbeat_at = NULL,
                   lease_expires_at = NULL, next_run_at = NULL, finished_at = CURRENT_TIMESTAMP,
                   updated_at = CURRENT_TIMESTAMP, error_message = '用户已取消任务。' WHERE job_id = ?""",
                (job_id,),
            )
            mirror_status(conn, job, "queued")
            restore_paper_statuses_after_queue_clear(conn, [job])
            close_dependents(conn, job, "canceled")
            restore_published_state(conn, job)
            return True
        return False


def cancel_queued_job(user_id: int, job_id: int) -> bool:
    return cancel_job(user_id, job_id, queued_only=True)


def get_job(job_id: int) -> dict[str, Any] | None:
    """Return a job by id."""
    init_db()
    with db_session() as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?",
            (int(job_id),),
        ).fetchone()
    return normalize_job_row(dict(row)) if row else None


def normalize_job_type(job_type: str) -> str:
    """Validate a job type."""
    clean_type = str(job_type or "").strip().lower()
    if clean_type not in JOB_TYPES:
        raise ValueError("不支持的任务类型。")
    return clean_type


def normalize_job_row(row: dict[str, Any]) -> dict[str, Any]:
    """Parse JSON fields on a job row."""
    item = dict(row)
    item["payload"] = parse_json_field(item.get("payload_json"))
    item["result"] = parse_json_field(item.get("result_json"))
    return item


def parse_json_field(value: Any) -> dict[str, Any]:
    """Parse a JSON object field."""
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value or "{}"))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def retry_delay_for_attempt(attempt_count: int) -> int:
    """Return exponential retry delay after the current failed attempt."""
    exponent = max(0, int(attempt_count) - 1)
    delay = DEFAULT_RETRY_BASE_DELAY_SECONDS * (2**exponent)
    return min(DEFAULT_RETRY_MAX_DELAY_SECONDS, delay)


def sqlite_seconds_modifier(seconds: int | float) -> str:
    """Return a SQLite datetime modifier for a positive second interval."""
    clean_seconds = max(1, int(seconds or 1))
    return f"+{clean_seconds} seconds"
