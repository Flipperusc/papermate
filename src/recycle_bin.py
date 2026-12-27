"""Recoverable removal of a paper and the work attached to it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.db import db_session, transaction
from src.team_service import require_team_role


def move_to_trash(
    user_id: int, team_id: int, paper_ids: Sequence[str], *, revisions: dict[str, int] | None = None
) -> int:
    """Either move the entire selection or leave every paper untouched."""
    ids = list(dict.fromkeys(paper_ids))
    if not 1 <= len(ids) <= 100:
        raise ValueError("请一次选择 1 到 100 篇论文。")
    marks = ",".join("?" for _ in ids)
    with transaction() as db:
        require_team_role(user_id, team_id, "editor")
        found = db.execute(
            f"SELECT paper_id,library_revision FROM live_papers WHERE team_id=? AND paper_id IN ({marks})",
            (team_id, *ids),
        ).fetchall()
        if len(found) != len(ids):
            raise ValueError("部分论文已被移除或不属于当前团队。请刷新后重新选择。")
        if revisions is not None and {p["paper_id"]: p["library_revision"] for p in found} != revisions:
            raise ValueError("部分论文刚刚移动或恢复。请刷新后重新选择。")
        if db.execute(
            f"""SELECT 1 FROM jobs WHERE paper_id IN ({marks})
                AND status IN ('queued','running') LIMIT 1""",
            ids,
        ).fetchone():
            raise ValueError("选中的论文仍有排队或运行中的任务。请先在任务中心取消或等待完成。")
        db.executemany(
            "INSERT INTO paper_trash(paper_id,removed_by) VALUES(?,?)", ((pid, user_id) for pid in ids)
        )
    return len(ids)


def trashed_papers(
    user_id: int, team_id: int, project_id: int | None, *, query: str = "", limit: int = 12, offset: int = 0
) -> list[dict[str, Any]]:
    """Only metadata is exposed, never the file path or other readers' work."""
    require_team_role(user_id, team_id, "editor")
    with db_session() as db:
        rows = db.execute(
            """
            SELECT p.paper_id, p.file_name, p.file_size_bytes, t.trash_id, t.removed_at,
                   u.username AS removed_by, pr.name AS project_name
            FROM paper_trash t JOIN papers p USING(paper_id)
            JOIN team_members m ON m.team_id=p.team_id AND m.user_id=? AND m.role IN ('owner','admin','editor')
            LEFT JOIN users u ON u.user_id=t.removed_by
            LEFT JOIN projects pr ON pr.project_id=p.project_id AND pr.team_id=p.team_id
            WHERE p.team_id=? AND (? IS NULL OR p.project_id=?)
                AND instr(lower(p.file_name),lower(?))
            ORDER BY t.trash_id DESC LIMIT ? OFFSET ?
        """,
            (
                user_id,
                team_id,
                project_id,
                project_id,
                query.strip()[:200],
                max(1, min(limit, 100)),
                max(0, offset),
            ),
        )
        return [dict(row) for row in rows]


def restore_paper(user_id: int, team_id: int, paper_id: str, trash_id: int) -> None:
    """The receipt identifies the exact removal, even across remove/restore cycles."""
    with transaction() as db:
        require_team_role(user_id, team_id, "editor")
        changed = db.execute(
            """
            DELETE FROM paper_trash WHERE paper_id=? AND trash_id=?
            AND EXISTS (SELECT 1 FROM papers WHERE paper_id=? AND team_id=?)
        """,
            (paper_id, trash_id, paper_id, team_id),
        )
        if not changed.rowcount:
            raise ValueError("回收站内容已变化，请刷新后重新选择。")
        # Invalidate dialogs opened before removal, even after returning
        # the exact same paper to the exact same project.
        db.execute("UPDATE papers SET library_revision=library_revision+1 WHERE paper_id=?", (paper_id,))
