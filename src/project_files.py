"""Move an existing library entry without copying private records or rebuilding its index."""

from __future__ import annotations

from typing import Any

from src.db import read_snapshot, transaction
from src.team_service import require_team_role

# A change of project does not change team membership, paper IDs or file paths.
RELATED = ("jobs", "qa_logs", "feedback", "bad_cases", "literature_cards")


def move_papers(
    user_id: int,
    team_id: int,
    target: int,
    selection: dict[str, tuple[int | None, int]],
) -> int:
    """Match each paper's source project and library revision, then transfer the whole selection."""
    if not 1 <= len(selection) <= 100:
        raise ValueError("请一次选择 1 至 100 篇论文。")
    ids = list(selection)
    marks = ",".join("?" for _ in ids)
    with transaction() as db:
        require_team_role(user_id, team_id, "admin")
        if not db.execute(
            "SELECT 1 FROM projects WHERE team_id=? AND project_id=?", (team_id, target)
        ).fetchone():
            raise ValueError("请选择当前团队的目标项目。")
        papers = db.execute(
            f"""SELECT p.paper_id, p.project_id, p.file_sha256,p.library_revision
                FROM live_papers p
                WHERE p.team_id=? AND p.paper_id IN ({marks})
                AND (p.project_id IS NULL OR EXISTS (
                    SELECT 1 FROM projects pr WHERE pr.team_id=p.team_id AND pr.project_id=p.project_id))
            """,
            [team_id, *ids],
        ).fetchall()
        if {p["paper_id"]: (p["project_id"], p["library_revision"]) for p in papers} != selection:
            raise ValueError("所选论文已移动或不再可用。请刷新后重新选择。")
        if any(row["project_id"] == target for row in papers):
            raise ValueError("所选论文中有已在目标项目的记录。")
        if db.execute(
            f"""SELECT 1 FROM jobs WHERE paper_id IN ({marks})
            AND status IN ('queued','running') LIMIT 1""",
            ids,
        ).fetchone():
            raise ValueError("选中的论文仍有排队或运行中的任务。请先在任务中心取消或等待完成。")
        digests = [p["file_sha256"] for p in papers if p["file_sha256"]]
        if len(set(digests)) != len(digests):
            raise ValueError("选择中含有相同文件，请保留其中一份。")
        if digests:
            placeholders = ",".join("?" for _ in digests)
            if db.execute(
                f"""SELECT 1 FROM papers WHERE team_id=? AND project_id=?
                AND file_sha256 IN ({placeholders}) LIMIT 1""",
                [team_id, target, *digests],
            ).fetchone():
                raise ValueError("目标项目或其回收站已有相同文件。本次选择的论文都留在原处。")

        db.executemany(
            """INSERT INTO paper_moves(paper_id,team_id,source_id,target_id,moved_by)
               VALUES(?,?,?,?,?)""",
            [(p["paper_id"], team_id, p["project_id"], target, user_id) for p in papers],
        )
        for table in RELATED:
            db.execute(
                f"UPDATE {table} SET project_id=? WHERE team_id=? AND paper_id IN ({marks})",
                [target, team_id, *ids],
            )
        db.execute(
            f"""UPDATE papers SET project_id=?,library_revision=library_revision+1,updated_at=CURRENT_TIMESTAMP
                   WHERE team_id=? AND paper_id IN ({marks})""",
            [target, team_id, *ids],
        )
    return len(ids)


def recent_moves(user_id: int, team_id: int, *, limit: int = 20) -> list[dict[str, Any]]:
    """Only expose team filing activity to managers. Never include private reading content."""
    with read_snapshot() as db:
        require_team_role(user_id, team_id, "admin")
        rows = db.execute(
            """SELECT m.move_id, m.paper_id, p.file_name,p.library_revision,m.moved_at,u.username,
                      m.source_id,m.target_id,src.name AS source,dst.name AS target,
                      (m.move_id=(SELECT MAX(m2.move_id) FROM paper_moves m2 WHERE m2.paper_id=p.paper_id)
                       AND m.target_id=p.project_id AND src.project_id IS NOT NULL) AS reversible
               FROM paper_moves m JOIN live_papers p ON p.paper_id=m.paper_id AND p.team_id=m.team_id
               LEFT JOIN projects src ON src.project_id=m.source_id AND src.team_id=m.team_id
               LEFT JOIN projects dst ON dst.project_id=m.target_id AND dst.team_id=m.team_id
               LEFT JOIN users u ON u.user_id=m.moved_by
               WHERE m.team_id=? ORDER BY m.move_id DESC LIMIT ?""",
            (team_id, max(1, min(100, limit))),
        )
        return [dict(r) for r in rows]
