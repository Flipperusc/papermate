"""SQLite database utilities for PaperMate."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from config import settings
from src.chunk_metadata import hydrate_chunk_metadata, metadata_json
from src.qa_records import encode_evidence

DB_BUSY_TIMEOUT_MS = 5000
_INIT_LOCK = threading.RLock()
_TRANSACTION: ContextVar[sqlite3.Connection | None] = ContextVar("papermate_transaction", default=None)
_INITIALIZED_DB_PATHS: set[Path] = set()


class ClosingConnection(sqlite3.Connection):
    """SQLite connection that closes when used as a context manager."""

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            return bool(super().__exit__(exc_type, exc_value, traceback))
        finally:
            self.close()


def ensure_data_directories() -> tuple[Path, Path]:
    """Ensure local data directories exist."""
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    settings.mineru_output_dir.mkdir(parents=True, exist_ok=True)
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings.upload_dir, settings.chroma_dir


def get_db_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Create a SQLite connection with PaperMate defaults."""
    path = Path(db_path) if db_path is not None else settings.db_path
    if not path.parent.is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path, factory=ClosingConnection, timeout=DB_BUSY_TIMEOUT_MS / 1000)
    connection.row_factory = sqlite3.Row
    configure_connection(connection)
    return connection


@contextmanager
def read_only_db() -> Iterator[sqlite3.Connection]:
    """Inspect an existing database without initialization, migration or writes."""
    path = settings.db_path.resolve()
    if not path.is_file():
        raise FileNotFoundError("未找到已有数据库。未创建新的数据库。")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=DB_BUSY_TIMEOUT_MS / 1000)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA foreign_keys=ON")
        yield conn
    finally:
        conn.close()


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    """Join an application transaction or open a short independent connection."""
    connection = _TRANSACTION.get()
    if connection is not None:
        yield connection
    else:
        with get_db_connection() as own:
            yield own


@contextmanager
def read_snapshot() -> Iterator[sqlite3.Connection]:
    """Keep related checks and reads consistent, without blocking WAL writers."""
    init_db()
    active = _TRANSACTION.get()
    if active is not None:
        yield active
        return
    with get_db_connection() as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        token = _TRANSACTION.set(connection)
        try:
            yield connection
        finally:
            _TRANSACTION.reset(token)


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """Serialize a short read-modify-write operation across UI and worker processes.

    Nested calls join the outer transaction. Never hold this lock for network
    requests, file uploads, or model inference.
    """
    init_db()
    active = _TRANSACTION.get()
    if active is not None:
        yield active
        return
    with get_db_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        token = _TRANSACTION.set(connection)
        try:
            yield connection
        finally:
            _TRANSACTION.reset(token)


def configure_connection(connection: sqlite3.Connection, enable_wal: bool = False) -> None:
    """Apply low-contention SQLite settings for UI and worker connections."""
    connection.execute(f"PRAGMA busy_timeout = {DB_BUSY_TIMEOUT_MS}")
    if enable_wal:
        connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute("PRAGMA foreign_keys = ON")


def db_init_key(db_path: str | Path | None = None) -> Path:
    """Return the normalized key used to track per-process DB initialization."""
    path = Path(db_path) if db_path is not None else settings.db_path
    return path.absolute()


def init_db(db_path: str | Path | None = None, force: bool = False) -> None:
    """Create PaperMate database tables if they do not already exist."""
    key = db_init_key(db_path)
    if not force and key in _INITIALIZED_DB_PATHS and key.exists():
        return
    with _INIT_LOCK:
        if not force and key in _INITIALIZED_DB_PATHS and key.exists():
            return
        if db_path is None:
            ensure_data_directories()
        _initialize_schema(key)
        _INITIALIZED_DB_PATHS.add(key)


CARD_LIBRARIES_DDL = """
CREATE TABLE IF NOT EXISTS card_libraries (
    library_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    team_id INTEGER,
    visibility TEXT NOT NULL DEFAULT 'private',
    name TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE,
    UNIQUE (user_id, team_id, name)
);
"""

LITERATURE_CARDS_DDL = """
CREATE TABLE IF NOT EXISTS literature_cards (
    card_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    library_id INTEGER,
    team_id INTEGER,
    project_id INTEGER,
    paper_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    authors TEXT NOT NULL DEFAULT '',
    year TEXT NOT NULL DEFAULT '',
    research_field TEXT NOT NULL DEFAULT '',
    research_question TEXT NOT NULL DEFAULT '',
    method_summary TEXT NOT NULL DEFAULT '',
    datasets TEXT NOT NULL DEFAULT '',
    publication_type TEXT NOT NULL DEFAULT '',
    venue TEXT NOT NULL DEFAULT '',
    volume TEXT NOT NULL DEFAULT '',
    issue TEXT NOT NULL DEFAULT '',
    pages TEXT NOT NULL DEFAULT '',
    doi TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL DEFAULT 1,
    markdown TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE,
    FOREIGN KEY (library_id) REFERENCES card_libraries (library_id) ON DELETE SET NULL,
    FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE SET NULL,
    FOREIGN KEY (project_id) REFERENCES projects (project_id) ON DELETE SET NULL,
    FOREIGN KEY (paper_id) REFERENCES papers (paper_id) ON DELETE CASCADE
);
"""


def _initialize_schema(key: Path) -> None:
    with get_db_connection(key) as connection:
        configure_connection(connection, enable_wal=True)
        # Use a dedicated connection for migrations only. A table rebuild must not
        # trigger SQLite's implicit DELETE cascades. All DDL and data changes below
        # are made under one transaction, and application connections enforce FKs.
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS teams (
                team_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                owner_user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (owner_user_id) REFERENCES users (user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS team_members (
                team_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL DEFAULT 'viewer',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (team_id, user_id),
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS membership_changes (
                change_id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id INTEGER NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
                actor_id INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
                member_id INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
                old_role TEXT,
                new_role TEXT,
                stopped_jobs INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_membership_recent ON membership_changes(team_id,change_id DESC);
            CREATE INDEX IF NOT EXISTS idx_membership_version ON membership_changes(team_id,member_id,change_id DESC);
            CREATE TABLE IF NOT EXISTS projects (
                project_id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                created_by_user_id INTEGER,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE CASCADE,
                FOREIGN KEY (created_by_user_id) REFERENCES users (user_id) ON DELETE SET NULL,
                UNIQUE (team_id, name)
            );

            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                save_path TEXT NOT NULL,
                owner_user_id INTEGER,
                team_id INTEGER,
                project_id INTEGER,
                visibility TEXT NOT NULL DEFAULT 'team',
                file_sha256 TEXT NOT NULL DEFAULT '',
                parse_status TEXT NOT NULL DEFAULT 'succeeded',
                index_status TEXT NOT NULL DEFAULT 'unknown',
                index_channels TEXT NOT NULL DEFAULT '',
                library_revision INTEGER NOT NULL DEFAULT 0,
                translation_status TEXT NOT NULL DEFAULT 'not_started',
                parser TEXT NOT NULL DEFAULT '',
                markdown_path TEXT,
                translated_markdown_path TEXT,
                content_list_path TEXT,
                images_json TEXT NOT NULL DEFAULT '[]',
                page_count INTEGER NOT NULL DEFAULT 0,
                total_chars INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (owner_user_id) REFERENCES users (user_id) ON DELETE SET NULL,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE SET NULL,
                FOREIGN KEY (project_id) REFERENCES projects (project_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS paper_moves (
                move_id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                team_id INTEGER NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
                source_id INTEGER REFERENCES projects(project_id) ON DELETE SET NULL,
                target_id INTEGER REFERENCES projects(project_id) ON DELETE SET NULL,
                moved_by INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
                moved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_paper_moves ON paper_moves(paper_id, move_id DESC);
            CREATE INDEX IF NOT EXISTS idx_team_moves ON paper_moves(team_id,move_id DESC);

            CREATE TABLE IF NOT EXISTS paper_trash (
                trash_id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id TEXT NOT NULL UNIQUE REFERENCES papers(paper_id) ON DELETE CASCADE,
                removed_by INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
                removed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_num INTEGER NOT NULL,
                section_title TEXT,
                text TEXT NOT NULL,
                chunk_type TEXT NOT NULL DEFAULT 'text',
                images_json TEXT NOT NULL DEFAULT '[]',
                tables_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (paper_id) REFERENCES papers (paper_id) ON DELETE CASCADE
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_paper_index
                ON chunks (paper_id, chunk_index);

            CREATE TABLE IF NOT EXISTS qa_logs (
                qa_log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id TEXT,
                user_id INTEGER,
                team_id INTEGER,
                project_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE SET NULL,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE SET NULL,
                FOREIGN KEY (project_id) REFERENCES projects (project_id) ON DELETE SET NULL,
                FOREIGN KEY (paper_id) REFERENCES papers (paper_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id TEXT,
                chunk_id TEXT,
                qa_log_id INTEGER,
                user_id INTEGER,
                team_id INTEGER,
                project_id INTEGER,
                rating INTEGER,
                feedback_type TEXT,
                is_negative INTEGER NOT NULL DEFAULT 0,
                comment TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE SET NULL,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE SET NULL,
                FOREIGN KEY (project_id) REFERENCES projects (project_id) ON DELETE SET NULL,
                FOREIGN KEY (paper_id) REFERENCES papers (paper_id) ON DELETE SET NULL,
                FOREIGN KEY (chunk_id) REFERENCES chunks (chunk_id) ON DELETE SET NULL,
                FOREIGN KEY (qa_log_id) REFERENCES qa_logs (qa_log_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS bad_cases (
                bad_case_id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id TEXT,
                user_id INTEGER,
                team_id INTEGER,
                project_id INTEGER,
                question TEXT,
                answer TEXT,
                error_type TEXT,
                reason TEXT NOT NULL DEFAULT '',
                solution TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'open',
                expected_answer TEXT,
                actual_answer TEXT,
                notes TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE SET NULL,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE SET NULL,
                FOREIGN KEY (project_id) REFERENCES projects (project_id) ON DELETE SET NULL,
                FOREIGN KEY (paper_id) REFERENCES papers (paper_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                paper_id TEXT,
                team_id INTEGER,
                project_id INTEGER,
                user_id INTEGER,
                payload_json TEXT NOT NULL DEFAULT '{}',
                processing_profile TEXT NOT NULL DEFAULT '',
                status_revision INTEGER NOT NULL DEFAULT 0,
                result_json TEXT NOT NULL DEFAULT '{}',
                error_message TEXT NOT NULL DEFAULT '',
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                worker_id TEXT,
                locked_at TEXT,
                heartbeat_at TEXT,
                lease_expires_at TEXT,
                next_run_at TEXT,
                last_error_code TEXT NOT NULL DEFAULT '',
                started_at TEXT,
                finished_at TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (paper_id) REFERENCES papers (paper_id) ON DELETE SET NULL,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE SET NULL,
                FOREIGN KEY (project_id) REFERENCES projects (project_id) ON DELETE SET NULL,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS reader_preferences (
                user_id INTEGER PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
                size TEXT NOT NULL CHECK(size IN ('small','medium','large')),
                family TEXT NOT NULL CHECK(family IN ('serif','sans')),
                tone TEXT NOT NULL CHECK(tone IN ('white','warm')),
                alignment TEXT NOT NULL CHECK(alignment IN ('section','paragraph'))
            );

            CREATE TABLE IF NOT EXISTS reading_state (
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                favorite INTEGER NOT NULL DEFAULT 0,
                pdf_bookmark INTEGER,
                stage TEXT NOT NULL DEFAULT 'unread',
                notes TEXT NOT NULL DEFAULT '',
                revision INTEGER NOT NULL DEFAULT 0,
                notes_saved_at TEXT,
                opened_at TEXT,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, paper_id)
            );
            CREATE INDEX IF NOT EXISTS idx_reading_recent ON reading_state(user_id, opened_at DESC);
            CREATE INDEX IF NOT EXISTS idx_reading_paper ON reading_state(paper_id);
            CREATE TABLE IF NOT EXISTS reading_tags (
                user_id INTEGER NOT NULL,
                paper_id TEXT NOT NULL,
                tag_key TEXT NOT NULL,
                label TEXT NOT NULL,
                position INTEGER NOT NULL,
                PRIMARY KEY (user_id, paper_id, tag_key),
                FOREIGN KEY (user_id, paper_id) REFERENCES reading_state(user_id, paper_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_reading_tags ON reading_tags(user_id, tag_key, paper_id);
            CREATE TABLE IF NOT EXISTS reading_excerpts (
                excerpt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                chunk_id TEXT NOT NULL,
                page_num INTEGER NOT NULL,
                section_title TEXT NOT NULL,
                quote TEXT NOT NULL,
                annotation TEXT NOT NULL DEFAULT '',
                revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_excerpts_paper ON reading_excerpts(paper_id, user_id, chunk_id);
            CREATE INDEX IF NOT EXISTS idx_excerpts_reader ON reading_excerpts(user_id, excerpt_id DESC);

            CREATE TABLE IF NOT EXISTS pdf_annotations (
                annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                page_num INTEGER NOT NULL CHECK (page_num > 0),
                phrase TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CHECK (phrase<>'' OR note<>'')
            );
            CREATE INDEX IF NOT EXISTS idx_pdf_annotations_page
                ON pdf_annotations(paper_id,user_id,page_num,annotation_id);
            CREATE INDEX IF NOT EXISTS idx_pdf_annotations_recent
                ON pdf_annotations(user_id,updated_at DESC,annotation_id DESC);

            CREATE TABLE IF NOT EXISTS research_topics (
                topic_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                project_id INTEGER NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                question TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                synthesis TEXT NOT NULL DEFAULT '',
                synthesis_key TEXT NOT NULL DEFAULT '',
                next_number INTEGER NOT NULL DEFAULT 1,
                revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_topics_owner
                ON research_topics(user_id,project_id,updated_at DESC,topic_id DESC);
            CREATE INDEX IF NOT EXISTS idx_topics_project ON research_topics(project_id);
            CREATE TABLE IF NOT EXISTS topic_sources (
                topic_id INTEGER NOT NULL REFERENCES research_topics(topic_id) ON DELETE CASCADE,
                number INTEGER NOT NULL CHECK (number > 0),
                excerpt_id INTEGER REFERENCES reading_excerpts(excerpt_id) ON DELETE SET NULL,
                PRIMARY KEY(topic_id,number),
                UNIQUE(topic_id,excerpt_id)
            );
            CREATE INDEX IF NOT EXISTS idx_sources_excerpt ON topic_sources(excerpt_id);
            -- ON DELETE SET NULL retains the citation number, but a model
            -- answer may repeat the deleted excerpt. Remove that copy too.
            CREATE TRIGGER IF NOT EXISTS clear_deleted_excerpt_comparison
            AFTER UPDATE OF excerpt_id ON topic_sources
            WHEN OLD.excerpt_id IS NOT NULL AND NEW.excerpt_id IS NULL
            BEGIN
                UPDATE research_topics SET synthesis='',synthesis_key='',revision=revision+1,
                    updated_at=strftime('%Y-%m-%d %H:%M:%f','now')
                    WHERE topic_id=NEW.topic_id;
            END;
            CREATE TABLE IF NOT EXISTS saved_searches (
                search_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                project_id INTEGER NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                name_key TEXT NOT NULL,
                criteria_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (user_id, project_id, name_key)
            );
            CREATE INDEX IF NOT EXISTS idx_searches_project ON saved_searches(project_id);

            CREATE TABLE IF NOT EXISTS reading_drafts (
                draft_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                revision INTEGER NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                stage TEXT NOT NULL,
                notes TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reading_drafts ON reading_drafts(paper_id, user_id, updated_at DESC);
            CREATE TABLE IF NOT EXISTS reading_history (
                user_id INTEGER NOT NULL,
                paper_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                stage TEXT NOT NULL,
                notes TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                updated_at TEXT,
                PRIMARY KEY (user_id, paper_id, revision),
                FOREIGN KEY (user_id, paper_id) REFERENCES reading_state(user_id, paper_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS vector_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                collection_name TEXT NOT NULL DEFAULT '',
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                job_id INTEGER REFERENCES jobs(job_id) ON DELETE SET NULL,
                worker_id TEXT,
                attempt INTEGER,
                published INTEGER NOT NULL DEFAULT 0 CHECK(published IN (0,1)),
                next_try_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_published_vectors
                ON vector_snapshots(paper_id) WHERE published=1;
            CREATE INDEX IF NOT EXISTS idx_vector_pending
                ON vector_snapshots(next_try_at) WHERE published=0;
            CREATE INDEX IF NOT EXISTS idx_vector_job ON vector_snapshots(job_id);

            CREATE TABLE IF NOT EXISTS pending_vector_deletes (
                paper_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                attempts INTEGER NOT NULL DEFAULT 0,
                next_try_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS worker_presence (
                lane TEXT NOT NULL,
                processing_profile TEXT NOT NULL DEFAULT '',
                instance_id TEXT NOT NULL DEFAULT '',
                last_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (lane, instance_id)
            );

            """
        )
        connection.execute(CARD_LIBRARIES_DDL)
        connection.execute(LITERATURE_CARDS_DDL)
        ensure_schema_migrations(connection)


def ensure_schema_migrations(connection: sqlite3.Connection) -> None:
    """Add new columns for existing local databases."""
    # The absence of a team column identifies a pre-workspace database. Never
    # let a later startup reassign an orphan from an already scoped database.
    pre_team = "team_id" not in {row["name"] for row in connection.execute("PRAGMA table_info(papers)")}
    # This app keeps user data in local SQLite files, so startup migrations must
    # be repeatable and additive instead of assuming a freshly created schema.
    ensure_columns(connection, "membership_changes", {"stopped_ids_json": "TEXT NOT NULL DEFAULT '[]'"})
    ensure_columns(connection, "vector_snapshots", {"collection_name": "TEXT NOT NULL DEFAULT ''"})
    ensure_columns(
        connection,
        "card_libraries",
        {
            "team_id": "INTEGER",
            "visibility": "TEXT NOT NULL DEFAULT 'private'",
            "created_at": "TEXT",
            "updated_at": "TEXT",
        },
    )
    ensure_columns(
        connection,
        "papers",
        {
            "owner_user_id": "INTEGER",
            "team_id": "INTEGER",
            "project_id": "INTEGER",
            "visibility": "TEXT NOT NULL DEFAULT 'team'",
            "file_sha256": "TEXT NOT NULL DEFAULT ''",
            "parse_status": "TEXT NOT NULL DEFAULT 'succeeded'",
            "index_status": "TEXT NOT NULL DEFAULT 'unknown'",
            "index_channels": "TEXT NOT NULL DEFAULT ''",
            "library_revision": "INTEGER NOT NULL DEFAULT 0",
            "translation_status": "TEXT NOT NULL DEFAULT 'not_started'",
            "parser": "TEXT NOT NULL DEFAULT ''",
            "markdown_path": "TEXT",
            "translated_markdown_path": "TEXT",
            "content_list_path": "TEXT",
            "images_json": "TEXT NOT NULL DEFAULT '[]'",
            "updated_at": "TEXT",
        },
    )
    ensure_columns(
        connection,
        "chunks",
        {
            "chunk_type": "TEXT NOT NULL DEFAULT 'text'",
            "images_json": "TEXT NOT NULL DEFAULT '[]'",
            "tables_json": "TEXT NOT NULL DEFAULT '[]'",
        },
    )
    ensure_columns(
        connection,
        "qa_logs",
        {
            "user_id": "INTEGER",
            "team_id": "INTEGER",
            "project_id": "INTEGER",
        },
    )
    ensure_columns(
        connection,
        "feedback",
        {
            "user_id": "INTEGER",
            "team_id": "INTEGER",
            "project_id": "INTEGER",
            "feedback_type": "TEXT",
            "is_negative": "INTEGER NOT NULL DEFAULT 0",
        },
    )
    ensure_columns(
        connection,
        "bad_cases",
        {
            "user_id": "INTEGER",
            "team_id": "INTEGER",
            "project_id": "INTEGER",
            "answer": "TEXT",
            "error_type": "TEXT",
            "reason": "TEXT NOT NULL DEFAULT ''",
            "solution": "TEXT NOT NULL DEFAULT ''",
            "status": "TEXT NOT NULL DEFAULT 'open'",
        },
    )
    ensure_columns(
        connection,
        "literature_cards",
        {
            "user_id": "INTEGER",
            "library_id": "INTEGER",
            "team_id": "INTEGER",
            "project_id": "INTEGER",
            "title": "TEXT NOT NULL DEFAULT ''",
            "authors": "TEXT NOT NULL DEFAULT ''",
            "year": "TEXT NOT NULL DEFAULT ''",
            "research_field": "TEXT NOT NULL DEFAULT ''",
            "research_question": "TEXT NOT NULL DEFAULT ''",
            "method_summary": "TEXT NOT NULL DEFAULT ''",
            "datasets": "TEXT NOT NULL DEFAULT ''",
            "publication_type": "TEXT NOT NULL DEFAULT ''",
            "venue": "TEXT NOT NULL DEFAULT ''",
            "volume": "TEXT NOT NULL DEFAULT ''",
            "issue": "TEXT NOT NULL DEFAULT ''",
            "pages": "TEXT NOT NULL DEFAULT ''",
            "doi": "TEXT NOT NULL DEFAULT ''",
            "revision": "INTEGER NOT NULL DEFAULT 1",
            "markdown": "TEXT NOT NULL DEFAULT ''",
            "created_at": "TEXT",
            "updated_at": "TEXT",
        },
    )
    ensure_columns(
        connection,
        "jobs",
        {
            "processing_profile": "TEXT NOT NULL DEFAULT ''",
            "status_revision": "INTEGER NOT NULL DEFAULT 0",
            "worker_id": "TEXT",
            "heartbeat_at": "TEXT",
            "lease_expires_at": "TEXT",
            "next_run_at": "TEXT",
            "last_error_code": "TEXT NOT NULL DEFAULT ''",
        },
    )
    # Timestamps have second resolution. A queue entry can leave and
    # re-enter the same state before an open dialog is confirmed.
    connection.execute("""CREATE TRIGGER IF NOT EXISTS pm_job_status_revision
        AFTER UPDATE OF status ON jobs WHEN OLD.status IS NOT NEW.status
        BEGIN
            UPDATE jobs SET status_revision=OLD.status_revision+1 WHERE job_id=NEW.job_id;
        END""")
    migrate_card_tables(connection)
    # All normal document reads go through this view. Backups, maintenance,
    # migration and duplicate checks deliberately include the recycle bin.
    connection.execute("""CREATE VIEW IF NOT EXISTS live_papers AS
        SELECT p.* FROM papers p WHERE NOT EXISTS (
            SELECT 1 FROM paper_trash t WHERE t.paper_id=p.paper_id
        )""")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_literature_cards_updated_at ON literature_cards(updated_at DESC)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_literature_cards_paper_id ON literature_cards(paper_id)"
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_card_libraries_user_id
            ON card_libraries (user_id)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_card_libraries_team_id
            ON card_libraries (team_id)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_literature_cards_user_library
            ON literature_cards (user_id, library_id, updated_at DESC)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_literature_cards_team_project
            ON literature_cards (team_id, project_id, updated_at DESC)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_papers_team_project
            ON papers (team_id, project_id, updated_at DESC)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_papers_file_sha256
            ON papers (team_id, file_sha256)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_jobs_status_created
            ON jobs (status, created_at)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_jobs_type_status_next_run
            ON jobs (job_type, status, next_run_at, created_at)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_jobs_running_lease
            ON jobs (status, lease_expires_at)
        """
    )
    if pre_team:
        migrate_legacy_team_scope(connection)

    ensure_columns(
        connection,
        "users",
        {
            "session_version": "INTEGER NOT NULL DEFAULT 1",
            "login_failures": "INTEGER NOT NULL DEFAULT 0",
            "review_failures": "INTEGER NOT NULL DEFAULT 0",
            "review_locked_until": "TEXT",
            "locked_until": "TEXT",
        },
    )
    ensure_columns(
        connection,
        "worker_presence",
        {"instance_id": "TEXT NOT NULL DEFAULT ''", "processing_profile": "TEXT NOT NULL DEFAULT ''"},
    )
    ensure_columns(connection, "reading_state", {"pdf_bookmark": "INTEGER", "notes_saved_at": "TEXT"})
    ensure_columns(
        connection,
        "bad_cases",
        {"feedback_id": "INTEGER REFERENCES feedback(feedback_id) ON DELETE SET NULL"},
    )
    ensure_columns(
        connection,
        "qa_logs",
        {
            "citations_json": "TEXT NOT NULL DEFAULT '[]'",
            "retrieval_json": "TEXT NOT NULL DEFAULT '{}'",
            "starred": "INTEGER NOT NULL DEFAULT 0 CHECK(starred IN (0,1))",
            "history_hidden_at": "TEXT",
        },
    )
    for statement in (
        "CREATE INDEX IF NOT EXISTS idx_feedback_qa ON feedback(qa_log_id, user_id, team_id, feedback_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_feedback_team ON feedback(team_id, created_at DESC, feedback_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_cases_feedback ON bad_cases(feedback_id)",
        "CREATE INDEX IF NOT EXISTS idx_cases_team ON bad_cases(team_id, status, created_at DESC, bad_case_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_qa_project ON qa_logs(user_id,team_id,project_id,qa_log_id DESC) WHERE history_hidden_at IS NULL",
        "CREATE INDEX IF NOT EXISTS idx_qa_history ON qa_logs(user_id, paper_id, qa_log_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_jobs_paper_type ON jobs(paper_id, job_type, status, job_id DESC)",
        "CREATE INDEX IF NOT EXISTS idx_jobs_team_status ON jobs(team_id, status, job_id)",
        "CREATE INDEX IF NOT EXISTS idx_team_members_user ON team_members(user_id, team_id)",
        "CREATE INDEX IF NOT EXISTS idx_papers_team_digest ON papers(team_id, file_sha256, project_id)",
        "CREATE INDEX IF NOT EXISTS idx_papers_recent ON papers(team_id, project_id, updated_at DESC, created_at DESC, paper_id)",
    ):
        connection.execute(statement)


def _unique_keys(conn: sqlite3.Connection, table: str) -> dict[str, tuple[str, ...]]:
    return {
        index[0]: tuple(
            row[0]
            for row in conn.execute("SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index[0],))
        )
        for index in conn.execute(
            "SELECT name FROM pragma_index_list(?) WHERE [unique]=1 AND partial=0", (table,)
        )
    }


def _replace_card_table(conn: sqlite3.Connection, table: str, ddl: str) -> None:
    """Copy all known columns and preserve row IDs without renaming the old parent."""
    temporary = table + "_migration"
    # Only the two constant table definitions in this module are accepted.
    if (table, ddl) not in {
        ("card_libraries", CARD_LIBRARIES_DDL),
        ("literature_cards", LITERATURE_CARDS_DDL),
    }:
        raise ValueError("Unsupported migration")
    conn.execute(ddl.replace(f"IF NOT EXISTS {table}", temporary, 1))
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    target = [row["name"] for row in conn.execute(f"PRAGMA table_info({temporary})")]
    if existing != set(target):
        raise sqlite3.IntegrityError(f"{table} has an unrecognized schema. Original table retained.")
    # Keep custom indexes and triggers, except for named versions of the
    # obsolete uniqueness rules which this migration specifically retires.
    obsolete = ("user_id", "name") if table == "card_libraries" else ("paper_id",)
    unique = _unique_keys(conn, table)
    extra = [
        row["sql"]
        for row in conn.execute(
            "SELECT name, type, sql FROM sqlite_master WHERE tbl_name = ? AND type IN ('trigger','index') AND sql IS NOT NULL",
            (table,),
        )
        if row["type"] != "index" or unique.get(row["name"]) != obsolete
    ]
    columns = ", ".join(target)
    expressions = {
        "created_at": "COALESCE(created_at, CURRENT_TIMESTAMP)",
        "updated_at": "COALESCE(updated_at, created_at, CURRENT_TIMESTAMP)",
        "visibility": "COALESCE(NULLIF(visibility, ''), 'private')",
    }
    values = ", ".join(expressions.get(name, name) for name in target)
    conn.execute(f"INSERT INTO {temporary} ({columns}) SELECT {values} FROM {table}")
    conn.execute(f"DROP TABLE {table}")
    conn.execute(f"ALTER TABLE {temporary} RENAME TO {table}")
    for definition in extra:
        conn.execute(definition)


def migrate_card_tables(connection: sqlite3.Connection) -> None:
    """Repair pre-team unique keys and references left by the old rename-first migration."""
    old_libraries = ("user_id", "name") in _unique_keys(connection, "card_libraries").values()
    old_cards = ("paper_id",) in _unique_keys(connection, "literature_cards").values()
    references = {
        row["from"]: row["table"] for row in connection.execute("PRAGMA foreign_key_list(literature_cards)")
    }
    if old_libraries:
        _replace_card_table(connection, "card_libraries", CARD_LIBRARIES_DDL)
    if old_cards or references.get("library_id") != "card_libraries":
        _replace_card_table(connection, "literature_cards", LITERATURE_CARDS_DDL)
    for name in ("card_libraries", "literature_cards"):
        if (
            old_libraries or old_cards or references.get("library_id") != "card_libraries"
        ) and connection.execute(f"PRAGMA foreign_key_check({name})").fetchone():
            raise sqlite3.IntegrityError(f"Unresolved references in {name}. Migration rolled back.")


def migrate_legacy_team_scope(connection: sqlite3.Connection) -> None:
    """Only assign legacy records to their known owner, or the sole original account."""
    users = connection.execute("SELECT user_id, username FROM users ORDER BY user_id").fetchall()
    if not users:
        return
    if "user_id" in {row["name"] for row in connection.execute("PRAGMA table_info(papers)")}:
        connection.execute(
            "UPDATE papers SET owner_user_id = COALESCE(owner_user_id, user_id) WHERE team_id IS NULL"
        )
    sole_user = len(users) == 1
    for user in users:
        uid = int(user["user_id"])
        # A new personal team avoids silently sharing pre-team records with
        # collaborators from a partially upgraded deployment.
        team_id = connection.execute(
            "INSERT INTO teams (name, owner_user_id) VALUES (?, ?)", (f"{user['username']} 的团队", uid)
        ).lastrowid
        connection.execute(
            "INSERT INTO team_members (team_id, user_id, role) VALUES (?, ?, 'owner')", (team_id, uid)
        )
        project_id = connection.execute(
            "INSERT INTO projects (team_id, name, created_by_user_id) VALUES (?, '默认项目', ?)",
            (team_id, uid),
        ).lastrowid
        connection.execute(
            """UPDATE papers SET owner_user_id = ?, team_id = ?, project_id = ?,
               visibility = COALESCE(NULLIF(visibility, ''), 'team'),
               parse_status = COALESCE(NULLIF(parse_status, ''), 'succeeded'),
               index_status = COALESCE(NULLIF(index_status, ''), 'unknown'),
               translation_status = COALESCE(NULLIF(translation_status, ''), 'not_started'),
               updated_at = COALESCE(updated_at, created_at, CURRENT_TIMESTAMP)
               WHERE team_id IS NULL AND (owner_user_id = ? OR (owner_user_id IS NULL AND ?))""",
            (uid, team_id, project_id, uid, sole_user),
        )
        connection.execute(
            "UPDATE card_libraries SET team_id = ? WHERE team_id IS NULL AND user_id = ?",
            (team_id, uid),
        )
        for table in ("literature_cards", "qa_logs", "feedback", "bad_cases"):
            connection.execute(
                f"""UPDATE {table} SET user_id = ?, team_id = ?, project_id = ?
                    WHERE team_id IS NULL AND (user_id = ? OR (user_id IS NULL AND ?))
                    AND (paper_id IS NULL OR EXISTS (
                        SELECT 1 FROM papers p WHERE p.paper_id = {table}.paper_id AND p.team_id = ?
                    ))""",
                (uid, team_id, project_id, uid, sole_user, team_id),
            )


def ensure_columns(
    connection: sqlite3.Connection,
    table_name: str,
    columns: dict[str, str],
) -> None:
    """Ensure columns exist on a SQLite table."""
    existing_columns = {
        row["name"] for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    for column_name, column_sql in columns.items():
        if column_name not in existing_columns:
            connection.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_sql}")


def save_paper_and_chunks(paper: dict[str, Any], chunks: list[dict[str, Any]]) -> None:
    """Persist one paper and its generated chunks in a single transaction."""
    init_db()

    with transaction() as connection:
        if connection.execute("SELECT 1 FROM paper_trash WHERE paper_id=?", (paper["paper_id"],)).fetchone():
            raise ValueError("论文在回收站中，不能更新正文。")
        connection.execute(
            """
            INSERT INTO papers (
                paper_id,
                file_name,
                file_size_bytes,
                save_path,
                owner_user_id,
                team_id,
                project_id,
                visibility,
                file_sha256,
                parse_status,
                index_status,
                translation_status,
                parser,
                markdown_path,
                translated_markdown_path,
                content_list_path,
                images_json,
                page_count,
                total_chars,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(paper_id) DO UPDATE SET
                file_name = excluded.file_name,
                file_size_bytes = excluded.file_size_bytes,
                save_path = excluded.save_path,
                owner_user_id = COALESCE(excluded.owner_user_id, papers.owner_user_id),
                team_id = COALESCE(excluded.team_id, papers.team_id),
                project_id = COALESCE(excluded.project_id, papers.project_id),
                visibility = excluded.visibility,
                file_sha256 = excluded.file_sha256,
                parse_status = excluded.parse_status,
                index_status = excluded.index_status,
                index_channels = excluded.index_channels,
                translation_status = excluded.translation_status,
                parser = excluded.parser,
                markdown_path = excluded.markdown_path,
                translated_markdown_path = excluded.translated_markdown_path,
                content_list_path = excluded.content_list_path,
                images_json = excluded.images_json,
                page_count = excluded.page_count,
                total_chars = excluded.total_chars,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                paper["paper_id"],
                paper["file_name"],
                paper["file_size_bytes"],
                paper["save_path"],
                paper.get("owner_user_id"),
                paper.get("team_id"),
                paper.get("project_id"),
                paper.get("visibility", "team"),
                paper.get("file_sha256", ""),
                paper.get("parse_status", "succeeded"),
                paper.get("index_status", "unknown"),
                paper.get("translation_status", "not_started"),
                paper.get("parser", ""),
                paper.get("markdown_path"),
                paper.get("translated_markdown_path"),
                paper.get("content_list_path"),
                paper.get("images_json")
                if isinstance(paper.get("images_json"), str)
                else json.dumps(paper.get("images", []), ensure_ascii=False),
                paper["page_count"],
                paper["total_chars"],
            ),
        )

        connection.execute("DELETE FROM chunks WHERE paper_id = ?", (paper["paper_id"],))
        connection.executemany(
            """
            INSERT INTO chunks (
                chunk_id,
                paper_id,
                chunk_index,
                page_num,
                section_title,
                text,
                chunk_type,
                images_json,
                tables_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk["chunk_id"],
                    chunk["paper_id"],
                    chunk["chunk_index"],
                    chunk["page_num"],
                    chunk["section_title"],
                    chunk["text"],
                    chunk.get("chunk_type", "text"),
                    metadata_json(chunk, "images"),
                    metadata_json(chunk, "tables"),
                )
                for chunk in chunks
            ],
        )


def save_qa_log(
    paper_id: str,
    question: str,
    answer: str,
    user_id: int | None = None,
    team_id: int | None = None,
    project_id: int | None = None,
    citations: list[dict[str, Any]] | None = None,
    retrieval_details: dict[str, Any] | None = None,
) -> int:
    """Persist one question-answer record and return its id."""
    references, metrics = encode_evidence(citations, retrieval_details)
    with transaction() as connection:
        row = connection.execute(
            """SELECT p.team_id, p.project_id, m.role FROM live_papers p
               LEFT JOIN team_members m ON m.team_id = p.team_id AND m.user_id = ?
               WHERE p.paper_id = ?""",
            (user_id, paper_id),
        ).fetchone()
        if not row or (user_id is not None and row["role"] not in {"owner", "admin", "editor"}):
            raise PermissionError("论文已删除或当前用户不再有提问权限。")
        if team_id not in {None, row["team_id"]} or project_id not in {None, row["project_id"]}:
            raise PermissionError("论文与问答所属的团队或项目不一致。")
        team_id, project_id = row["team_id"], row["project_id"]
        cursor = connection.execute(
            """
            INSERT INTO qa_logs (paper_id, user_id, team_id, project_id, question, answer, citations_json, retrieval_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper_id,
                user_id,
                team_id,
                project_id,
                question,
                answer,
                references,
                metrics,
            ),
        )
        return int(cursor.lastrowid)


def get_paper_chunks(paper_id: str, indices: set[int] | None = None) -> list[dict[str, Any]]:
    """Return chunks for a paper ordered by chunk index."""
    init_db()

    if indices is not None and not indices:
        return []
    params = [paper_id, *(sorted(indices) if indices else [])]
    clause = "AND chunk_index IN (" + ",".join("?" for _ in indices) + ")" if indices else ""
    with db_session() as connection:
        rows = connection.execute(
            f"""
            SELECT
                chunk_id,
                paper_id,
                chunk_index,
                page_num,
                section_title,
                text,
                chunk_type,
                images_json,
                tables_json
            FROM chunks
            WHERE paper_id = ?
            {clause}
            ORDER BY chunk_index ASC
            """,
            params,
        ).fetchall()

    return [hydrate_chunk_metadata(dict(row)) for row in rows]
