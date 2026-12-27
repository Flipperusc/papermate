"""Recoverable, per-reader drafts and revision history for paper notebooks."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from src.db import read_snapshot, transaction
from src.paper_service import paper_access_snapshot
from src.reading_tags import TAG_LIST_SQL, normalize_tags, with_tags

READING_STAGES = {"unread": "待读", "reading": "在读", "finished": "已读"}
MAX_NOTES = 30000
HISTORY_LIMIT = 20
DRAFT_LIMIT = 8


@dataclass(frozen=True)
class DraftTicket:
    """Compare both fields. A deleted row's identifier must never be reused."""

    draft_id: int
    version: int


class DraftChanged(ValueError):
    def __init__(self):
        super().__init__("这份草稿已在另一窗口更改或移除，请重新查看。")


def check_access(user_id: int, paper_id: str) -> dict[str, Any]:
    paper = paper_access_snapshot(paper_id, user_id)
    if not paper:
        raise PermissionError("论文已移除或不再对你开放。")
    return paper


def validate_notes(stage: str, notes: str, revision: int) -> None:
    if (
        stage not in READING_STAGES
        or not isinstance(notes, str)
        or len(notes) > MAX_NOTES
        or type(revision) is not int
        or revision < 0
    ):
        raise ValueError("请检查阅读状态、笔记长度和版本号。")


def read_state(conn: sqlite3.Connection, user_id: int, paper_id: str) -> dict[str, Any]:
    row = conn.execute(
        f"SELECT r.*, {TAG_LIST_SQL} FROM reading_state r WHERE r.user_id = ? AND r.paper_id = ?",
        (user_id, paper_id),
    ).fetchone()
    if row:
        return with_tags(row)
    return {"tags": [], "favorite": 0, "pdf_bookmark": None, "stage": "unread", "notes": "", "revision": 0}


def save_draft(
    user_id: int,
    paper_id: str,
    stage: str,
    notes: str,
    *,
    revision: int,
    tags: list[str],
    ticket: DraftTicket | None = None,
) -> DraftTicket:
    """Persist a private edit without changing saved notes, progress or suggestions."""
    validate_notes(stage, notes, revision)
    payload = json.dumps(list(normalize_tags(tags).values()), ensure_ascii=False)
    with transaction() as conn:
        check_access(user_id, paper_id)
        row = conn.execute(
            "SELECT revision FROM reading_state WHERE user_id=? AND paper_id=?", (user_id, paper_id)
        ).fetchone()
        if revision > (row["revision"] if row else 0):
            raise ValueError("笔记版本与当前论文不符。")
        if ticket:
            cursor = conn.execute(
                """UPDATE reading_drafts SET revision=?,stage=?,notes=?,tags_json=?,version=version+1,
                   updated_at=strftime('%Y-%m-%d %H:%M:%f','now')
                   WHERE user_id=? AND paper_id=? AND draft_id=? AND version=?""",
                (revision, stage, notes, payload, user_id, paper_id, ticket.draft_id, ticket.version),
            )
            if not cursor.rowcount:
                raise DraftChanged()
            return DraftTicket(ticket.draft_id, ticket.version + 1)

        count = conn.execute(
            "SELECT count(*) FROM reading_drafts WHERE user_id=? AND paper_id=?", (user_id, paper_id)
        ).fetchone()[0]
        if count >= DRAFT_LIMIT:
            raise ValueError(f"每篇论文可保留 {DRAFT_LIMIT} 份草稿。请保存本次修改或清理旧草稿。")
        cursor = conn.execute(
            """INSERT INTO reading_drafts(user_id,paper_id,revision,stage,notes,tags_json,updated_at)
               VALUES(?,?,?,?,?,?,strftime('%Y-%m-%d %H:%M:%f','now'))""",
            (user_id, paper_id, revision, stage, notes, payload),
        )
        return DraftTicket(int(cursor.lastrowid), 1)


def discard_draft(user_id: int, paper_id: str, ticket: DraftTicket) -> None:
    with transaction() as conn:
        check_access(user_id, paper_id)
        cursor = conn.execute(
            "DELETE FROM reading_drafts WHERE user_id=? AND paper_id=? AND draft_id=? AND version=?",
            (user_id, paper_id, ticket.draft_id, ticket.version),
        )
        if not cursor.rowcount:
            raise DraftChanged()


def list_versions(user_id: int, paper_id: str) -> list[dict[str, Any]]:
    """Return compact previews. Only load full text for the requested version."""
    with read_snapshot() as conn:
        check_access(user_id, paper_id)
        rows = conn.execute(
            """SELECT draft_id, version, revision, updated_at, stage, substr(notes,1,64) AS preview
               FROM reading_drafts WHERE user_id=?1 AND paper_id=?2
               UNION ALL SELECT NULL, NULL, revision, updated_at, stage, substr(notes,1,64)
               FROM reading_history WHERE user_id=?1 AND paper_id=?2
               ORDER BY updated_at DESC, draft_id DESC, revision DESC""",
            (user_id, paper_id),
        )
        return [
            {**dict(row), "ticket": DraftTicket(row["draft_id"], row["version"]) if row["draft_id"] else None}
            for row in rows
        ]


def get_version(
    user_id: int, paper_id: str, *, ticket: DraftTicket | None = None, revision: int | None = None
) -> dict[str, Any]:
    """Require an exact revision or draft generation before recovering anything."""
    if (ticket is None) == (revision is None):
        raise ValueError("请选择一个版本。")
    with read_snapshot() as conn:
        check_access(user_id, paper_id)
        if ticket is not None:
            row = conn.execute(
                """SELECT revision,stage,notes,tags_json,updated_at FROM reading_drafts
                   WHERE user_id=? AND paper_id=? AND draft_id=? AND version=?""",
                (user_id, paper_id, ticket.draft_id, ticket.version),
            ).fetchone()
            if not row:
                raise DraftChanged()
        else:
            row = conn.execute(
                """SELECT revision,stage,notes,tags_json,updated_at FROM reading_history
                   WHERE user_id=? AND paper_id=? AND revision=?""",
                (user_id, paper_id, revision),
            ).fetchone()
            if not row:
                raise ValueError("找不到这个笔记版本，请重新选择。")
        return with_tags(row)


def archive_previous(conn: sqlite3.Connection, user_id: int, paper_id: str, current: dict[str, Any]) -> None:
    """Retain only prior, explicitly saved versions. Initial empty state has no revision."""
    if current["revision"] == 0:
        return
    conn.execute(
        """INSERT INTO reading_history(user_id,paper_id,revision,stage,notes,tags_json,updated_at)
           VALUES(?,?,?,?,?,?,?)""",
        (
            user_id,
            paper_id,
            current["revision"],
            current["stage"],
            current["notes"],
            json.dumps(current["tags"], ensure_ascii=False),
            current.get("notes_saved_at"),
        ),
    )
    conn.execute(
        "DELETE FROM reading_history WHERE user_id=? AND paper_id=? AND revision<=?",
        (user_id, paper_id, current["revision"] - HISTORY_LIMIT),
    )
