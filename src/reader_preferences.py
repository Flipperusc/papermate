"""Per-account, allow-listed reading options. Never store CSS or markup."""

from __future__ import annotations

from dataclasses import dataclass

from src.db import db_session, init_db, transaction


@dataclass(frozen=True)
class ReaderPreferences:
    size: str = "medium"
    family: str = "serif"
    tone: str = "white"
    alignment: str = "section"

    def __post_init__(self) -> None:
        if (
            self.size not in ("small", "medium", "large")
            or self.family not in ("serif", "sans")
            or self.tone not in ("white", "warm")
            or self.alignment not in ("section", "paragraph")
        ):
            raise ValueError("阅读排版选项无效。")


def reader_preferences(user_id: int) -> ReaderPreferences:
    init_db()
    with db_session() as connection:
        row = connection.execute(
            "SELECT size, family, tone, alignment FROM reader_preferences WHERE user_id=?", (user_id,)
        ).fetchone()
    try:
        return ReaderPreferences(*row) if row else ReaderPreferences()
    except ValueError:
        return ReaderPreferences()


def save_preferences(user_id: int, preferences: ReaderPreferences) -> None:
    with transaction() as connection:
        connection.execute(
            """INSERT INTO reader_preferences (user_id, size, family, tone, alignment)
               VALUES (?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET
               size=excluded.size, family=excluded.family, tone=excluded.tone, alignment=excluded.alignment""",
            (user_id, preferences.size, preferences.family, preferences.tone, preferences.alignment),
        )
