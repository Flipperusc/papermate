"""Optional, transactionally maintained substring accelerator for large libraries."""

from __future__ import annotations

import sqlite3

# A global trigram hit list is useful for rare phrases. For common ones, SQLite
# can stop as soon as it finds one matching chunk per in-scope paper instead.
CANDIDATE_LIMIT = 512

# Explicit integer identifiers remain valid when VACUUM renumbers chunks.rowid.
_ADD = """
    INSERT INTO pm_text_refs(chunk_id, paper_id) VALUES(new.chunk_id, new.paper_id);
    INSERT INTO pm_text_v1(rowid, text) VALUES(last_insert_rowid(), new.text);
"""
_DELETE = """
    INSERT INTO pm_text_v1(pm_text_v1, rowid, text)
    SELECT 'delete', ref, old.text FROM pm_text_refs WHERE chunk_id=old.chunk_id;
    DELETE FROM pm_text_refs WHERE chunk_id=old.chunk_id;
"""


_TRIGGERS = {
    "pm_text_insert": f"CREATE TRIGGER pm_text_insert AFTER INSERT ON chunks BEGIN {_ADD} END",
    "pm_text_delete": f"CREATE TRIGGER pm_text_delete AFTER DELETE ON chunks BEGIN {_DELETE} END",
    "pm_text_update": f"""CREATE TRIGGER pm_text_update AFTER UPDATE OF text, paper_id, chunk_id
        ON chunks BEGIN {_DELETE} {_ADD} END""",
}
_TABLES = {
    "pm_text_refs": """CREATE TABLE pm_text_refs(
        ref INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, paper_id TEXT NOT NULL
    )""",
    "pm_text_v1": """CREATE VIRTUAL TABLE pm_text_v1 USING fts5(
        text, content='', tokenize='trigram', detail='none', columnsize=0
    )""",
}
_DEFINITIONS = _TABLES | _TRIGGERS


def _identity(sql: str) -> str:
    return " ".join(sql.split())


def _schema_state(db: sqlite3.Connection) -> str:
    found = 0
    for name, sql in db.execute("SELECT name,sql FROM sqlite_master WHERE name GLOB 'pm_text_*'"):
        if name in _DEFINITIONS:
            if _identity(sql or "") != _identity(_DEFINITIONS[name]):
                return "conflict"
            found += 1
    if not found:
        return "disabled"
    return "enabled" if found == len(_DEFINITIONS) else "incomplete"


def index_status(db: sqlite3.Connection) -> str:
    state = _schema_state(db)
    if state != "enabled":
        return state
    try:
        db.execute("SELECT rowid FROM pm_text_v1 WHERE pm_text_v1 MATCH ? LIMIT 0", ('"abc"',))
    except sqlite3.OperationalError:
        return "unavailable"
    return "enabled"


def references_consistent(db: sqlite3.Connection) -> bool:
    """Check both directions of the optional reference map without touching the FTS store."""
    state = index_status(db)
    if state != "enabled":
        return state == "disabled"
    mismatch = db.execute("""
        SELECT 1 FROM chunks c LEFT JOIN pm_text_refs r ON r.chunk_id=c.chunk_id
        WHERE r.ref IS NULL OR r.paper_id != c.paper_id
        UNION ALL
        SELECT 1 FROM pm_text_refs r LEFT JOIN chunks c ON c.chunk_id=r.chunk_id
        WHERE c.chunk_id IS NULL LIMIT 1
    """).fetchone()
    return mismatch is None


def configure_index(db: sqlite3.Connection, *, enabled: bool) -> None:
    """Explicit operator action. Use an exclusive writer transaction for the entire rebuild."""
    if not db.in_transaction:
        raise RuntimeError("A write transaction is required")
    state = _schema_state(db)
    if state == "conflict":
        raise ValueError("检测到同名的其他表或触发器，未修改数据库。")
    if state != "disabled":
        for name in _TRIGGERS:
            db.execute(f"DROP TRIGGER IF EXISTS {name}")
        for name in _TABLES:
            db.execute(f"DROP TABLE IF EXISTS {name}")
    if not enabled:
        return

    for statement in _TABLES.values():
        db.execute(statement)
    db.execute("INSERT INTO pm_text_refs(chunk_id,paper_id) SELECT chunk_id,paper_id FROM chunks")
    db.execute("""INSERT INTO pm_text_v1(rowid,text)
        SELECT r.ref,c.text FROM pm_text_refs r JOIN chunks c ON c.chunk_id=r.chunk_id
        ORDER BY r.ref""")
    for statement in _TRIGGERS.values():
        db.execute(statement)
    # Preparing a write catches builds where virtual tables are unavailable
    # inside triggers. A failed setup rolls back, keeping paper writes usable.
    db.execute("UPDATE chunks SET text=text WHERE 0")
    db.execute("INSERT INTO pm_text_v1(pm_text_v1) VALUES ('integrity-check')")


def body_prefilter(db: sqlite3.Connection, needle: str) -> tuple[str, str, list[str]]:
    """Return a CTE and candidate predicate. The caller always checks the exact text in scope."""
    if len(needle) < 3 or "\x00" in needle or index_status(db) != "enabled":
        return "", "", []
    match = trigram_clause(needle)
    cte = f"""WITH candidates AS (
        SELECT rowid AS ref FROM pm_text_v1 WHERE pm_text_v1 MATCH ? LIMIT {CANDIDATE_LIMIT + 1}
    )"""
    condition = f"""(
        (SELECT count(*) FROM candidates) > {CANDIDATE_LIMIT}
        OR p.paper_id IN (SELECT r.paper_id FROM candidates JOIN pm_text_refs r USING(ref))
    ) AND """
    return cte, condition, [match]


def trigram_clause(needle: str) -> str:
    """Build a candidate filter for a literal of at least three characters."""
    # One quoted three-character token per sample works with detail=none.
    # Never interpret user quotes, wildcard characters or FTS operators.
    last = len(needle) - 3
    grams = dict.fromkeys(needle[i : i + 3] for i in (0, last // 2, last))
    return " AND ".join('"' + gram.replace('"', '""') + '"' for gram in grams)
