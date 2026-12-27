"""Persistence helpers for saved literature cards."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from src.card_catalog import CardCatalog
from src.card_formats import CARD_FIELD_LABELS, UNKNOWN_VALUE
from src.db import db_session, init_db, transaction
from src.team_service import require_team_role

DEFAULT_LIBRARY_NAME = "默认卡片库"


def normalize_library_name(name: str) -> str:
    """Normalize a user-provided literature-card library name."""
    clean_name = re.sub(r"\s+", " ", name or "").strip()
    if not clean_name:
        raise ValueError("卡片库名字不能为空。")
    if len(clean_name) > 40:
        raise ValueError("卡片库名字最多 40 个字符。")
    return clean_name


def ensure_default_card_library(user_id: int, team_id: int | None = None) -> dict[str, Any]:
    """Ensure a user always has at least one literature-card library."""
    if team_id is not None:
        require_team_role(user_id, team_id)
    init_db()
    with db_session() as connection:
        team_filter = "AND team_id = ?" if team_id is not None else "AND team_id IS NULL"
        parameters: list[Any] = [int(user_id)]
        if team_id is not None:
            parameters.append(int(team_id))
        row = connection.execute(
            f"""
            SELECT library_id, user_id, name, created_at, updated_at
            FROM card_libraries
            WHERE user_id = ?
                {team_filter}
            ORDER BY updated_at DESC, library_id DESC
            LIMIT 1
            """,
            parameters,
        ).fetchone()
        if row:
            return dict(row)

        try:
            cursor = connection.execute(
                """
                INSERT INTO card_libraries (user_id, team_id, name)
                VALUES (?, ?, ?)
                """,
                (int(user_id), team_id, DEFAULT_LIBRARY_NAME),
            )
        except sqlite3.IntegrityError:
            legacy_row = connection.execute(
                """
                SELECT library_id, user_id, team_id, name, created_at, updated_at
                FROM card_libraries
                WHERE user_id = ?
                    AND name = ? AND (team_id IS NULL OR team_id = ?)
                ORDER BY
                    CASE
                        WHEN team_id = ? THEN 1
                        WHEN team_id IS NULL THEN 2
                        ELSE 3
                    END,
                    updated_at DESC,
                    library_id DESC
                LIMIT 1
                """,
                (int(user_id), DEFAULT_LIBRARY_NAME, team_id, team_id),
            ).fetchone()
            if legacy_row:
                if team_id is not None and legacy_row["team_id"] is None:
                    connection.execute(
                        """
                        UPDATE card_libraries
                        SET team_id = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE library_id = ?
                        """,
                        (int(team_id), int(legacy_row["library_id"])),
                    )
                    return get_card_library(int(legacy_row["library_id"]), user_id, team_id=team_id) or dict(
                        legacy_row
                    )
                return dict(legacy_row)
            raise
        library_id = int(cursor.lastrowid)

    return get_card_library(library_id, user_id, team_id=team_id) or {
        "library_id": library_id,
        "user_id": int(user_id),
        "team_id": team_id,
        "name": DEFAULT_LIBRARY_NAME,
    }


def list_card_libraries(user_id: int, team_id: int | None = None) -> list[dict[str, Any]]:
    """Return all literature-card libraries owned by one user."""
    init_db()
    ensure_default_card_library(user_id, team_id=team_id)

    where_sql = "WHERE l.user_id = ?"
    parameters: list[Any] = [int(user_id)]
    if team_id is not None:
        where_sql += " AND l.team_id = ?"
        parameters.append(int(team_id))
    with db_session() as connection:
        rows = connection.execute(
            f"""
            SELECT
                l.library_id,
                l.user_id,
                l.team_id,
                l.visibility,
                l.name,
                l.created_at,
                l.updated_at,
                COUNT(c.card_id) AS card_count
            FROM card_libraries l
            LEFT JOIN literature_cards c
                ON c.library_id = l.library_id AND c.user_id = l.user_id
            {where_sql}
            GROUP BY l.library_id
            ORDER BY l.updated_at DESC, l.library_id DESC
            """,
            parameters,
        ).fetchall()

    return [dict(row) for row in rows]


def get_card_library(
    library_id: int,
    user_id: int,
    team_id: int | None = None,
) -> dict[str, Any] | None:
    """Return one card library owned by a user."""
    if team_id is not None:
        require_team_role(user_id, team_id)
    init_db()
    where_sql = "WHERE library_id = ? AND user_id = ?"
    parameters: list[Any] = [int(library_id), int(user_id)]
    if team_id is not None:
        where_sql += " AND team_id = ?"
        parameters.append(int(team_id))
    with db_session() as connection:
        row = connection.execute(
            f"""
            SELECT library_id, user_id, team_id, visibility, name, created_at, updated_at
            FROM card_libraries
            {where_sql}
            """,
            parameters,
        ).fetchone()

    return dict(row) if row else None


@transaction()
def create_card_library(user_id: int, name: str, team_id: int | None = None) -> dict[str, Any]:
    """Create a literature-card library for one user."""
    clean_name = normalize_library_name(name)
    if team_id is not None:
        require_team_role(user_id, team_id, "editor")
    init_db()

    with db_session() as connection:
        cursor = connection.execute(
            """
            INSERT INTO card_libraries (user_id, team_id, name)
            VALUES (?, ?, ?)
            """,
            (int(user_id), team_id, clean_name),
        )
        library_id = int(cursor.lastrowid)

    return get_card_library(library_id, user_id, team_id=team_id) or {
        "library_id": library_id,
        "user_id": int(user_id),
        "team_id": team_id,
        "name": clean_name,
    }


@transaction()
def update_card_library(
    library_id: int,
    user_id: int,
    name: str,
    team_id: int | None = None,
) -> None:
    """Rename a literature-card library owned by one user."""
    clean_name = normalize_library_name(name)
    if team_id is not None:
        require_team_role(user_id, team_id, "editor")
    init_db()
    team_sql = "AND team_id = ?" if team_id is not None else ""
    parameters: list[Any] = [clean_name, int(library_id), int(user_id)]
    if team_id is not None:
        parameters.append(int(team_id))
    with db_session() as connection:
        connection.execute(
            f"""
            UPDATE card_libraries
            SET name = ?, updated_at = CURRENT_TIMESTAMP
            WHERE library_id = ? AND user_id = ?
                {team_sql}
            """,
            parameters,
        )


@transaction()
def claim_unassigned_literature_cards(user_id: int, team_id: int | None = None) -> int:
    """Assign legacy cards without an owner to the current user's default library."""
    if team_id is None:
        return 0
    require_team_role(user_id, team_id, "owner")
    library_id = int(ensure_default_card_library(user_id, team_id=team_id)["library_id"])
    init_db()
    with db_session() as connection:
        cursor = connection.execute(
            """
            UPDATE literature_cards
            SET
                user_id = ?,
                library_id = COALESCE(library_id, ?),
                team_id = COALESCE(team_id, ?),
                updated_at = CURRENT_TIMESTAMP
            WHERE user_id IS NULL AND team_id = ?
            """,
            (int(user_id), library_id, team_id, team_id),
        )
        return int(cursor.rowcount)


def extract_card_fields(markdown: str) -> dict[str, str]:
    """Extract structured card fields from a markdown literature card."""
    fields: dict[str, str] = {}
    for key, label in CARD_FIELD_LABELS.items():
        pattern = rf"^##\s+{re.escape(label)}\s*\n(?P<value>.*?)(?=^##\s+|\Z)"
        match = re.search(pattern, markdown, flags=re.MULTILINE | re.DOTALL)
        value = match.group("value").strip() if match else ""
        fields[key] = value or UNKNOWN_VALUE
    return fields


def build_card_markdown(fields: dict[str, str]) -> str:
    """Build normalized markdown from structured literature-card fields."""
    lines = ["# 文献卡片", ""]
    for key, label in CARD_FIELD_LABELS.items():
        value = str(fields.get(key) or "").strip() or UNKNOWN_VALUE
        lines.extend([f"## {label}", value, ""])
    return "\n".join(lines).strip()


@transaction()
def save_literature_card(
    paper_id: str,
    markdown: str,
    user_id: int | None = None,
    library_id: int | None = None,
    team_id: int | None = None,
    project_id: int | None = None,
) -> int:
    """Create one saved literature card for a paper."""
    if user_id is None:
        raise PermissionError("写入卡片需要指定账户。")
    init_db()
    if user_id is not None:
        with db_session() as conn:
            paper = conn.execute(
                "SELECT team_id, project_id FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
        if (
            not paper
            or team_id not in {None, paper["team_id"]}
            or project_id not in {None, paper["project_id"]}
        ):
            raise PermissionError("无法将其他项目的论文写入当前卡片库。")
        team_id, project_id = paper["team_id"], paper["project_id"]
        require_team_role(user_id, team_id, "editor")
        if library_id is None:
            library_id = int(ensure_default_card_library(user_id, team_id=team_id)["library_id"])
        elif not get_card_library(library_id, user_id, team_id=team_id):
            raise ValueError("没有找到这个卡片库，或它不属于当前用户。")

    fields = extract_card_fields(markdown)
    normalized_markdown = build_card_markdown(fields)

    with db_session() as connection:
        if team_id is None or project_id is None:
            paper_row = connection.execute(
                """
                SELECT team_id, project_id
                FROM papers
                WHERE paper_id = ?
                """,
                (paper_id,),
            ).fetchone()
            if paper_row:
                team_id = team_id if team_id is not None else paper_row["team_id"]
                project_id = project_id if project_id is not None else paper_row["project_id"]
        cursor = connection.execute(
            """
            INSERT INTO literature_cards (
                user_id,
                library_id,
                team_id,
                project_id,
                paper_id,
                title,
                authors,
                year,
                research_field,
                research_question,
                method_summary,
                datasets,
                markdown
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                library_id,
                team_id,
                project_id,
                paper_id,
                fields["title"],
                fields["authors"],
                fields["year"],
                fields["research_field"],
                fields["research_question"],
                fields["method_summary"],
                fields["datasets"],
                normalized_markdown,
            ),
        )

    return int(cursor.lastrowid)


def list_literature_cards(
    user_id: int | None = None,
    library_id: int | None = None,
    team_id: int | None = None,
    project_id: int | None = None,
    *,
    viewer_id: int | None = None,
) -> list[dict[str, Any]]:
    """Preserve the service API while sharing scope checks with paged reads."""
    viewer = viewer_id if viewer_id is not None else user_id
    if viewer is None or team_id is None:
        raise PermissionError("读取卡片需要指定账户和团队。")
    return CardCatalog(viewer, team_id, project_id, owner_id=user_id, library_id=library_id).details()


def get_literature_card(
    card_id: int,
    user_id: int | None = None,
    team_id: int | None = None,
) -> dict[str, Any] | None:
    """This editing API only exposes the caller's own card."""
    if user_id is None or team_id is None:
        raise PermissionError("读取卡片需要指定账户和团队。")
    rows = CardCatalog(user_id, team_id, owner_id=user_id).details(card_id)
    return rows[0] if rows else None


def get_literature_card_by_paper(
    paper_id: str,
    user_id: int | None = None,
    library_id: int | None = None,
    team_id: int | None = None,
) -> dict[str, Any] | None:
    """Return the latest saved literature card for a paper if it exists."""
    if user_id is None or team_id is None:
        raise PermissionError("读取卡片需要指定账户和团队。")
    require_team_role(user_id, team_id)
    init_db()
    where_clauses = ["paper_id = ?"]
    parameters: list[Any] = [paper_id]
    if user_id is not None:
        where_clauses.append("user_id = ?")
        parameters.append(int(user_id))
    if library_id is not None:
        where_clauses.append("library_id = ?")
        parameters.append(int(library_id))
    if team_id is not None:
        where_clauses.append("team_id = ?")
        parameters.append(int(team_id))

    with db_session() as connection:
        row = connection.execute(
            f"""
            SELECT *
            FROM literature_cards
            WHERE {" AND ".join(where_clauses)}
            ORDER BY updated_at DESC, card_id DESC
            LIMIT 1
            """,
            parameters,
        ).fetchone()

    return dict(row) if row else None


@transaction()
def update_literature_card(
    card_id: int,
    fields: dict[str, str],
    user_id: int | None = None,
    team_id: int | None = None,
) -> None:
    """Update structured fields and regenerate markdown."""
    _require_card_write(user_id, team_id)
    init_db()
    normalized_fields = {
        key: str(fields.get(key) or "").strip() or UNKNOWN_VALUE for key in CARD_FIELD_LABELS
    }
    markdown = build_card_markdown(normalized_fields)

    with db_session() as connection:
        connection.execute(
            """
            UPDATE literature_cards
            SET
                title = ?,
                authors = ?,
                year = ?,
                research_field = ?,
                research_question = ?,
                method_summary = ?,
                datasets = ?,
                markdown = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE card_id = ?
                AND (? IS NULL OR user_id = ?)
                AND (? IS NULL OR team_id = ?)
            """,
            (
                normalized_fields["title"],
                normalized_fields["authors"],
                normalized_fields["year"],
                normalized_fields["research_field"],
                normalized_fields["research_question"],
                normalized_fields["method_summary"],
                normalized_fields["datasets"],
                markdown,
                card_id,
                user_id,
                user_id,
                team_id,
                team_id,
            ),
        )


@transaction()
def delete_literature_card(
    card_id: int,
    user_id: int | None = None,
    team_id: int | None = None,
) -> None:
    """Delete one saved literature card."""
    _require_card_write(user_id, team_id)
    init_db()

    with db_session() as connection:
        connection.execute(
            """
            DELETE FROM literature_cards
            WHERE card_id = ?
                AND (? IS NULL OR user_id = ?)
                AND (? IS NULL OR team_id = ?)
            """,
            (int(card_id), user_id, user_id, team_id, team_id),
        )


@transaction()
def delete_literature_cards(
    card_ids: list[int],
    user_id: int | None = None,
    team_id: int | None = None,
) -> int:
    """Delete multiple saved literature cards and return the affected count."""
    _require_card_write(user_id, team_id)
    init_db()
    clean_ids = [int(card_id) for card_id in card_ids]
    if not clean_ids:
        return 0

    placeholders = ",".join("?" for _ in clean_ids)
    user_filter = " AND user_id = ?" if user_id is not None else ""
    team_filter = " AND team_id = ?" if team_id is not None else ""
    parameters: list[Any] = [*clean_ids]
    if user_id is not None:
        parameters.append(int(user_id))
    if team_id is not None:
        parameters.append(int(team_id))

    with db_session() as connection:
        cursor = connection.execute(
            f"DELETE FROM literature_cards WHERE card_id IN ({placeholders}){user_filter}{team_filter}",
            parameters,
        )
        return int(cursor.rowcount)


def _require_card_write(user_id: int | None, team_id: int | None) -> None:
    if user_id is None or team_id is None:
        raise PermissionError("修改卡片需要指定账户和团队。")
    require_team_role(user_id, team_id, "editor")


def set_library_visibility(user_id: int, team_id: int, library_id: int, visible: bool) -> None:
    with transaction() as conn:
        _require_card_write(user_id, team_id)
        cursor = conn.execute(
            """UPDATE card_libraries SET visibility = ?, updated_at = CURRENT_TIMESTAMP
               WHERE library_id = ? AND user_id = ? AND team_id = ?""",
            ("team" if visible else "private", library_id, user_id, team_id),
        )
        if not cursor.rowcount:
            raise PermissionError("只能修改自己的卡片库。")
