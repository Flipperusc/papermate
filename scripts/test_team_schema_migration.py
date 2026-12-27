"""Smoke checks for PaperMate team schema migration."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test_support import use_test_runtime

runtime = use_test_runtime()
from src.db import get_db_connection, init_db

REQUIRED_COLUMNS = {
    "papers": {
        "owner_user_id",
        "team_id",
        "project_id",
        "visibility",
        "file_sha256",
        "parse_status",
        "index_status",
        "index_channels",
        "library_revision",
        "translation_status",
    },
    "qa_logs": {"user_id", "team_id", "project_id", "citations_json", "retrieval_json"},
    "users": {"session_version", "login_failures", "locked_until", "review_failures", "review_locked_until"},
    "reading_state": {"paper_id", "user_id", "stage", "revision", "pdf_bookmark", "notes_saved_at"},
    "reading_history": {"user_id", "paper_id", "revision", "stage", "notes", "tags_json"},
    "reading_drafts": {
        "draft_id",
        "user_id",
        "paper_id",
        "revision",
        "version",
        "stage",
        "notes",
        "tags_json",
    },
    "reading_excerpts": {"excerpt_id", "paper_id", "user_id", "page_num", "quote", "annotation", "revision"},
    "paper_moves": {"move_id", "paper_id", "team_id", "source_id", "target_id", "moved_by", "moved_at"},
    "vector_snapshots": {
        "snapshot_id",
        "collection_name",
        "paper_id",
        "job_id",
        "worker_id",
        "attempt",
        "published",
        "next_try_at",
    },
    "paper_trash": {"paper_id", "trash_id", "removed_by", "removed_at"},
    "reader_preferences": {"user_id", "size", "family", "tone", "alignment"},
    "pdf_annotations": {"user_id", "paper_id", "annotation_id", "page_num", "note", "phrase", "revision"},
    "research_topics": {
        "user_id",
        "project_id",
        "topic_id",
        "title",
        "question",
        "notes",
        "synthesis",
        "synthesis_key",
        "revision",
        "next_number",
    },
    "topic_sources": {"topic_id", "number", "excerpt_id"},
    "saved_searches": {"user_id", "project_id", "search_id", "name", "name_key", "criteria_json"},
    "reading_tags": {"user_id", "paper_id", "tag_key", "label", "position"},
    "feedback": {"user_id", "team_id", "project_id"},
    "bad_cases": {"user_id", "team_id", "project_id"},
    "literature_cards": {
        "team_id",
        "project_id",
        "publication_type",
        "venue",
        "volume",
        "issue",
        "pages",
        "doi",
        "revision",
    },
    "card_libraries": {"team_id", "visibility"},
    "jobs": {
        "job_type",
        "status",
        "processing_profile",
        "payload_json",
        "result_json",
        "attempt_count",
        "worker_id",
        "heartbeat_at",
        "lease_expires_at",
        "next_run_at",
        "last_error_code",
    },
}


def table_columns(table_name: str) -> set[str]:
    """Return column names for a SQLite table."""
    with get_db_connection() as connection:
        rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row["name"]) for row in rows}


def unique_index_columns(table_name: str) -> list[list[str]]:
    """Return unique index column lists for a SQLite table."""
    with get_db_connection() as connection:
        indexes = [
            dict(row)
            for row in connection.execute(f"PRAGMA index_list({table_name})").fetchall()
            if int(row["unique"]) == 1
        ]
        return [
            [
                str(info["name"])
                for info in connection.execute(f"PRAGMA index_info({index['name']})").fetchall()
            ]
            for index in indexes
        ]


def legacy_fixture(path: Path, extra: bool) -> None:
    with get_db_connection(path) as conn:
        conn.executescript("""
            CREATE TABLE users (
                user_id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP, last_login_at TEXT
            );
            INSERT INTO users(user_id,username,password_hash) VALUES(3, 'Owner', 'untouched');
            CREATE TABLE papers (
                paper_id TEXT PRIMARY KEY, file_name TEXT NOT NULL, file_size_bytes INTEGER NOT NULL,
                save_path TEXT NOT NULL, page_count INTEGER, total_chars INTEGER, created_at TEXT
            );
            INSERT INTO papers VALUES('old', 'old.pdf', 1024, 'old.pdf', 2, 100, '2024-01-01');
            CREATE TABLE card_libraries (
                library_id INTEGER PRIMARY KEY, user_id INTEGER, name TEXT NOT NULL, created_at TEXT, updated_at TEXT,
                UNIQUE(user_id, name)
            );
            INSERT INTO card_libraries VALUES(42,3,'Old library',NULL,NULL);
            CREATE TABLE literature_cards (
                card_id INTEGER PRIMARY KEY, paper_id TEXT NOT NULL, user_id INTEGER, library_id INTEGER,
                title TEXT NOT NULL, markdown TEXT NOT NULL, created_at TEXT, updated_at TEXT,
                FOREIGN KEY(library_id) REFERENCES card_libraries(library_id), UNIQUE (paper_id)
            );
            INSERT INTO literature_cards VALUES(91,'old',3,42,'Original','Original markdown',NULL,NULL);
        """)
        if extra:
            conn.execute("ALTER TABLE literature_cards ADD COLUMN custom TEXT DEFAULT 'keep'")


def test_legacy_data() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        legacy = Path(tmp) / "legacy.db"
        legacy_fixture(legacy, extra=False)
        init_db(legacy)
        init_db(legacy, force=True)
        with get_db_connection(legacy) as conn:
            assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            assert tuple(conn.execute("SELECT password_hash,session_version FROM users").fetchone()) == (
                "untouched",
                1,
            )
            assert conn.execute("SELECT count(*) FROM teams").fetchone()[0] == 1
            assert conn.execute("SELECT count(*) FROM projects").fetchone()[0] == 1
            lib = conn.execute("SELECT * FROM card_libraries").fetchone()
            card = conn.execute("SELECT * FROM literature_cards").fetchone()
            assert lib["library_id"] == 42 and lib["visibility"] == "private"
            assert card["card_id"] == 91 and card["markdown"] == "Original markdown"
            assert card["user_id"] == 3 and card["library_id"] == 42 and card["team_id"] == lib["team_id"]
            assert card["project_id"] and card["created_at"]
            conn.execute(
                "INSERT INTO literature_cards(paper_id, markdown, library_id) VALUES ('old','second',42)"
            )
            assert conn.execute("SELECT count(*) FROM literature_cards").fetchone()[0] == 2
        different = Path(tmp) / "custom.db"
        legacy_fixture(different, extra=True)
        try:
            init_db(different)
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("Unknown user columns must never be dropped silently")
        with get_db_connection(different) as conn:
            assert conn.execute("SELECT custom FROM literature_cards").fetchone()[0] == "keep"
            assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name LIKE '%_migration'").fetchone()
            assert "team_id" not in {row["name"] for row in conn.execute("PRAGMA table_info(card_libraries)")}
            assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_multiple_owners() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "multiple.db"
        legacy_fixture(path, extra=False)
        with get_db_connection(path) as conn:
            conn.executescript("""
                INSERT INTO users(user_id,username,password_hash) VALUES(4,'Second','untouched');
                ALTER TABLE papers ADD COLUMN user_id INTEGER;
                UPDATE papers SET user_id = 3;
                INSERT INTO papers (paper_id,file_name,file_size_bytes,save_path,user_id)
                    VALUES ('other','other.pdf',128,'other.pdf',4),('no-owner','private.pdf',128,'private.pdf',NULL);
                CREATE UNIQUE INDEX previous_card_key ON literature_cards(paper_id);
                CREATE UNIQUE INDEX previous_library_key ON card_libraries(user_id,name);
                CREATE INDEX keep_custom_title ON literature_cards(title);
            """)
        init_db(path)
        with get_db_connection(path) as conn:
            rows = conn.execute("""SELECT p.paper_id, t.owner_user_id, p.team_id FROM papers p
                                    LEFT JOIN teams t ON t.team_id=p.team_id""").fetchall()
            info = {r[0]: tuple(r[1:]) for r in rows}
            assert info["old"][0] == 3 and info["other"][0] == 4
            assert info["old"][1] != info["other"][1] and info["no-owner"] == (None, None)
            assert conn.execute("SELECT team_id FROM literature_cards").fetchone()[0] == info["old"][1]
            assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name LIKE 'previous_%'").fetchone()
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='keep_custom_title'").fetchone()
            conn.execute("INSERT INTO literature_cards(paper_id,markdown) VALUES('old','new')")
            conn.execute("INSERT INTO users(username,password_hash) VALUES('Later','untouched')")
        init_db(path, force=True)
        with get_db_connection(path) as conn:
            assert conn.execute("SELECT team_id FROM papers WHERE paper_id='no-owner'").fetchone()[0] is None
            assert (
                conn.execute("SELECT team_id FROM literature_cards WHERE markdown='new'").fetchone()[0]
                is None
            )
            assert conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0] == 2
            assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def main() -> None:
    test_legacy_data()
    test_multiple_owners()
    init_db()
    for table_name, expected_columns in REQUIRED_COLUMNS.items():
        missing = expected_columns - table_columns(table_name)
        assert not missing, f"{table_name} missing columns: {sorted(missing)}"

    card_library_unique_indexes = unique_index_columns("card_libraries")
    assert ["user_id", "team_id", "name"] in card_library_unique_indexes, (
        "card_libraries should be unique per user/team/name, not globally per user/name"
    )
    assert ["user_id", "name"] not in card_library_unique_indexes, (
        "legacy card_libraries UNIQUE(user_id, name) should be migrated away"
    )

    with get_db_connection() as connection:
        user_count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if int(user_count) > 0:
            team_count = connection.execute("SELECT COUNT(*) FROM teams").fetchone()[0]
            project_count = connection.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
            assert int(team_count) > 0, "existing users should have a migrated default team"
            assert int(project_count) > 0, "existing users should have a migrated default project"
    print("team schema migration tests passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        runtime.cleanup()
