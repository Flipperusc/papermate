"""Private filing labels saved with the revision of a user's notebook."""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from collections.abc import Iterable
from typing import Any

from src.db import db_session
from src.team_service import require_team_role

MAX_TAGS = 12
MAX_TAG_LENGTH = 24

# Both queries alias the current user's reading_state as r. Reading tags in
# the same statement keeps the list consistent with notes and their revision.
TAG_LIST_SQL = """(SELECT json_group_array(label) FROM (
    SELECT tag.label FROM reading_tags tag
    WHERE tag.user_id=r.user_id AND tag.paper_id=r.paper_id ORDER BY tag.position
)) AS tags_json"""


def tag_key(label: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", label).split()).casefold()


def normalize_tags(tags: Iterable[str]) -> dict[str, str]:
    """Deduplicate without losing the first display spelling or input order."""
    unique: dict[str, str] = {}
    if isinstance(tags, str):
        raise ValueError("请逐个添加标签。")
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError("标签需使用文字。")
        label = " ".join(tag.split())
        key = tag_key(label)
        if (
            not key
            or len(label) > MAX_TAG_LENGTH
            or any(unicodedata.category(c) in {"Cc", "Cs"} for c in label)
        ):
            raise ValueError(f"每个标签需包含 1 至 {MAX_TAG_LENGTH} 个可显示字符。")
        unique.setdefault(key, label)
        if len(unique) > MAX_TAGS:
            raise ValueError(f"每篇论文最多添加 {MAX_TAGS} 个标签。")
    return unique


def replace_tags(conn: sqlite3.Connection, user_id: int, paper_id: str, tags: dict[str, str]) -> None:
    """Write within save_reading_notes after its access and revision checks."""
    conn.execute("DELETE FROM reading_tags WHERE user_id=? AND paper_id=?", (user_id, paper_id))
    conn.executemany(
        "INSERT INTO reading_tags(user_id, paper_id, tag_key, label, position) VALUES (?, ?, ?, ?, ?)",
        ((user_id, paper_id, key, label, pos) for pos, (key, label) in enumerate(tags.items())),
    )


def with_tags(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["tags"] = json.loads(item.pop("tags_json") or "[]")
    return item


def list_reading_tags(user_id: int, team_id: int, project_id: int | None = None) -> list[str]:
    """Suggest only this person's saved labels in the selected scope."""
    require_team_role(user_id, team_id, "viewer")
    with db_session() as conn:
        rows = conn.execute(
            """SELECT MIN(tag.label) AS label FROM reading_tags tag
               JOIN live_papers p ON p.paper_id=tag.paper_id
               JOIN team_members m ON m.team_id=p.team_id AND m.user_id=tag.user_id
               WHERE tag.user_id=? AND p.team_id=? AND (? IS NULL OR p.project_id=?)
               GROUP BY tag.tag_key ORDER BY COUNT(*) DESC,tag.tag_key""",
            (user_id, team_id, project_id, project_id),
        )
        return [row["label"] for row in rows]
