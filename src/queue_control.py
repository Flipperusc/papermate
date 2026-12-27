"""Narrow task counts and an exact preview for a queue cancellation."""

from __future__ import annotations

from collections import Counter
from typing import NamedTuple

from src.db import read_snapshot
from src.job_types import JOB_TYPES
from src.team_service import require_team_role


class PendingTask(NamedTuple):
    job_id: int
    status_revision: int
    job_type: str
    paper_id: str | None
    project_id: int | None


class QueuePlan(NamedTuple):
    team_id: int
    project_id: int | None
    types: tuple[str, ...]
    tasks: tuple[PendingTask, ...]

    def counts(self) -> Counter[str]:
        return Counter(job.job_type for job in self.tasks)


def preview_queue(
    user_id: int,
    team_id: int,
    *,
    project_id: int | None = None,
    job_types: tuple[str, ...] | None = None,
) -> QueuePlan:
    """Include the downstream tasks that would be closed by cancelling a parse.

    The same query runs under the write lock at confirmation. The status
    revision prevents a cancelled and requeued job from matching the preview.
    """
    kinds = tuple(sorted(set(job_types or JOB_TYPES)))
    if not set(kinds) <= JOB_TYPES:
        raise ValueError("无法识别所选任务类型。")
    kinds_sql = ",".join("?" for _ in kinds)
    dependent_sql = ""
    if "parse" in kinds and not {"index", "translate", "card"} <= set(kinds):
        dependent_sql = """OR (j.job_type IN ('index','translate','card') AND EXISTS (
            SELECT 1 FROM jobs a WHERE a.paper_id=j.paper_id AND a.team_id=j.team_id
            AND a.project_id IS j.project_id AND a.job_type='parse' AND a.status='queued'))"""
    with read_snapshot() as db:
        require_team_role(user_id, team_id, "admin")
        rows = db.execute(
            f"""SELECT j.job_id,j.status_revision,j.job_type,j.paper_id,j.project_id
            FROM jobs j WHERE j.team_id=? AND j.status='queued' AND (? IS NULL OR j.project_id=?)
            AND (j.job_type IN ({kinds_sql}) {dependent_sql}) ORDER BY j.job_id""",
            (team_id, project_id, project_id, *kinds),
        )
        return QueuePlan(team_id, project_id, kinds, tuple(PendingTask(*row) for row in rows))


def active_counts(
    user_id: int, team_id: int, *, project_id: int | None = None, job_type: str | None = None
) -> dict[str, int]:
    """Do not fetch task payloads, reports or usernames on periodic counter refresh."""
    with read_snapshot() as db:
        require_team_role(user_id, team_id, "viewer")
        rows = db.execute(
            """SELECT status,count(*) FROM jobs j WHERE j.team_id=?
            AND j.status IN ('running','queued') AND (? IS NULL OR j.project_id=?)
            AND (? IS NULL OR j.job_type=?)
            AND NOT EXISTS(SELECT 1 FROM paper_trash t WHERE t.paper_id=j.paper_id)
            GROUP BY status""",
            (team_id, project_id, project_id, job_type, job_type),
        )
        return {"queued": 0, "running": 0, **dict(rows)}
