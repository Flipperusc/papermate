"""Scoped, paged card reads shared by the library, exports and legacy service API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src import publication
from src.card_formats import CARD_FIELD_LABELS, format_cards
from src.db import db_session, read_snapshot
from src.team_service import require_team_role

_ORDERS = {
    "recent": "c.updated_at DESC, c.card_id DESC",
    "title": "pm_fold(c.title), c.card_id DESC",
    "year": "c.year DESC, c.card_id DESC",
}

_DETAILS = """c.*, l.name AS library_name, l.visibility AS library_visibility, p.file_name,
              p.save_path, p.page_count, p.file_size_bytes, pr.name AS project_name"""


@dataclass(frozen=True)
class CardCatalog:
    viewer_id: int
    team_id: int
    project_id: int | None = None
    owner_id: int | None = None
    library_id: int | None = None
    search: str = ""
    field: str = ""
    year: str = ""
    order: str = "recent"

    def _base(self, card_id: int | None = None) -> tuple[str, list[Any]]:
        """Guard membership again inside the query, including at download time."""
        require_team_role(self.viewer_id, self.team_id)
        sql = """FROM literature_cards c
            JOIN team_members m ON m.team_id = c.team_id AND m.user_id = ?
            JOIN live_papers p ON p.paper_id = c.paper_id AND p.team_id = c.team_id
            LEFT JOIN projects pr ON pr.project_id = c.project_id AND pr.team_id = c.team_id
            LEFT JOIN card_libraries l ON l.library_id = c.library_id
                AND l.team_id = c.team_id AND l.user_id = c.user_id
            WHERE c.team_id = ? AND (c.user_id = m.user_id OR l.visibility = 'team')"""
        params: list[Any] = [self.viewer_id, self.team_id]
        for column, value in (
            ("project_id", self.project_id),
            ("user_id", self.owner_id),
            ("library_id", self.library_id),
            ("card_id", card_id),
            ("year", self.year or None),
            ("research_field", self.field or None),
        ):
            if value is not None:
                sql += f" AND c.{column} = ?"
                params.append(value)
        if self.search.strip():
            sql += (
                " AND (instr(pm_fold(c.markdown),?) OR instr(pm_fold(c.venue),?) OR instr(pm_fold(c.doi),?))"
            )
            params.extend([self.search.strip().casefold()] * 3)
        return sql, params

    @property
    def _order(self) -> str:
        return _ORDERS[self.order]

    @staticmethod
    def _prepare(conn) -> None:
        conn.create_function("pm_fold", 1, str.casefold, deterministic=True)

    @read_snapshot()
    def options(self) -> dict[str, Any]:
        """Project-specific filters. Never materialize the card bodies to render controls."""
        base, params = self._base()
        with db_session() as conn:
            self._prepare(conn)
            libraries = conn.execute(
                f"SELECT DISTINCT l.library_id, l.name, l.user_id {base} ORDER BY l.name, l.library_id",
                params,
            ).fetchall()
            if not libraries:
                return {}
            fields = conn.execute(
                f"SELECT DISTINCT c.research_field {base} ORDER BY c.research_field", params
            ).fetchall()
            years = conn.execute(f"SELECT DISTINCT c.year {base} ORDER BY c.year DESC", params).fetchall()
        return {
            "libraries": [dict(row) for row in libraries if row["library_id"]],
            "fields": [row[0] for row in fields if row[0]],
            "years": [row[0] for row in years if row[0]],
        }

    @read_snapshot()
    def page(
        self, number: int = 0, size: int = 20, *, focus: int | None = None
    ) -> tuple[list[dict[str, Any]], int, int]:
        """Return a page of labels, total count and the clamped zero-based page."""
        size = min(100, max(1, size))
        base, params = self._base()
        with db_session() as conn:
            self._prepare(conn)
            total = conn.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
            if focus is not None:
                position = conn.execute(
                    f"""SELECT pos FROM (SELECT c.card_id, row_number() OVER (ORDER BY {self._order}) AS pos
                    {base}) WHERE card_id = ?""",
                    [*params, focus],
                ).fetchone()
                if position:
                    number = (position[0] - 1) // size
            number = max(0, min(number, (total - 1) // size))
            rows = conn.execute(
                f"""SELECT c.card_id, c.title, c.user_id, c.revision {base}
                    ORDER BY {self._order} LIMIT ? OFFSET ?""",
                [*params, size, number * size],
            ).fetchall()
        return [dict(row) for row in rows], total, number

    def details(self, card_id: int | None = None) -> list[dict[str, Any]]:
        base, params = self._base(card_id)
        with db_session() as conn:
            self._prepare(conn)
            return [
                dict(row) for row in conn.execute(f"SELECT {_DETAILS} {base} ORDER BY {self._order}", params)
            ]

    def export(self, card_id: int | None = None, kind: str = "Markdown") -> str:
        base, params = self._base(card_id)
        columns = (
            "c.markdown"
            if kind == "Markdown"
            else "c.card_id," + ",".join(f"c.{key}" for key in CARD_FIELD_LABELS)
        )
        if kind != "CSV":
            columns += "," + ",".join(f"c.{key}" for key in publication.LABELS)
        with db_session() as conn:
            self._prepare(conn)
            rows = conn.execute(f"SELECT {columns} {base} ORDER BY {self._order}", params)
            return format_cards((dict(row) for row in rows), kind)
