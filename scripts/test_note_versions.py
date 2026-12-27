"""Private draft recovery, conflict handling and bounded history in a disposable database."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import get_db_connection, init_db, read_snapshot, transaction
from src.job_service import cancel_job, list_jobs
from src.note_versions import (
    DRAFT_LIMIT,
    HISTORY_LIMIT,
    DraftChanged,
    discard_draft,
    get_version,
    list_versions,
    save_draft,
)
from src.paper_service import delete_team_papers
from src.reading_service import export_notebook, reading_state, save_reading_notes, set_favorite
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.team_service import add_team_member_by_username, ensure_user_workspace


def rejects(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f"Unexpected success: {fn.__name__}")


def main():
    owner, reader, outsider = [
        create_user(name, "offline-test")["user_id"] for name in ("owner", "reader", "other")
    ]
    scope = ensure_user_workspace(owner)
    team, project = scope["team_id"], scope["project_id"]
    add_team_member_by_username(owner, team, "reader", "viewer")
    pid = save_uploaded_pdf_to_library(
        file_name="Test.pdf", file_bytes=sample_pdf(), user_id=owner, team_id=team, project_id=project
    )["paper"]["paper_id"]
    for job in list_jobs(owner, team, paper_id=pid):
        cancel_job(owner, job["job_id"])

    def draft(notes, ticket=None, revision=0):
        return save_draft(
            reader, pid, "reading", notes, revision=revision, tags=["tag", "TAG"], ticket=ticket
        )

    rejects(PermissionError, save_draft, outsider, pid, "reading", "private", revision=0, tags=[])
    rejects(ValueError, draft, "x" * 30001)
    rejects(ValueError, draft, "too new", revision=1)
    rejects(ValueError, draft, "impossible", revision=-1)
    a = draft("unsaved content")
    b = draft("other tab content")
    assert a != b
    init_db(force=True)
    assert not list_versions(owner, pid)
    assert "unsaved content" not in export_notebook(reader, pid)
    assert reading_state(reader, pid)["revision"] == 0
    assert get_version(reader, pid, ticket=a)["tags"] == ["tag"]
    rejects(ValueError, get_version, owner, pid, ticket=a)
    rejects(DraftChanged, discard_draft, owner, pid, a)
    rejects(PermissionError, list_versions, outsider, pid)
    rejects(ValueError, save_reading_notes, reader, pid, "reading", "mismatch", revision=0, tags=[], ticket=a)

    def race(value):
        try:
            return draft(value, a)
        except DraftChanged:
            return None

    with ThreadPoolExecutor(4) as pool:
        winners = [t for t in pool.map(race, ["1", "2", "3", "4"]) if t]
    (new,) = winners
    rejects(DraftChanged, discard_draft, reader, pid, a)
    rejects(ValueError, get_version, reader, pid, ticket=a)
    value = get_version(reader, pid, ticket=new)["notes"]
    assert save_reading_notes(reader, pid, "reading", value, revision=0, tags=["tag"], ticket=new) == 1
    assert get_version(reader, pid, ticket=b)["notes"] == "other tab content"
    rejects(
        ValueError,
        save_reading_notes,
        reader,
        pid,
        "reading",
        "other tab content",
        revision=0,
        tags=["tag"],
        ticket=b,
    )
    assert len(list_versions(reader, pid)) == 1
    assert draft("still recoverable", b).version == b.version + 1
    b = list_versions(reader, pid)[0]["ticket"]
    assert save_reading_notes(reader, pid, "reading", value, revision=1, tags=["tag"]) == 1
    assert save_reading_notes(reader, pid, "finished", "second", revision=1, tags=[]) == 2
    assert get_version(reader, pid, revision=1)["notes"] == value
    assert get_version(reader, pid, revision=1)["tags"] == ["tag"]
    assert get_version(reader, pid, revision=1)["stage"] == "reading"
    rejects(ValueError, get_version, owner, pid, revision=1)
    with transaction() as conn:
        set_favorite(reader, pid, True)
        assert reading_state(reader, pid)["favorite"] == 1
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()

    with read_snapshot():
        assert reading_state(reader, pid)["revision"] == 2
        with ThreadPoolExecutor(1) as pool:
            pool.submit(save_reading_notes, reader, pid, "reading", "new write", revision=2).result(timeout=8)
        assert reading_state(reader, pid)["revision"] == 2
    assert reading_state(reader, pid)["revision"] == 3
    for rev in range(3, HISTORY_LIMIT + 5):
        assert save_reading_notes(reader, pid, "reading", f"v{rev + 1}", revision=rev) == rev + 1
    history = [v for v in list_versions(reader, pid) if not v["ticket"]]
    assert len(history) == HISTORY_LIMIT
    assert [v["revision"] for v in history] == list(range(HISTORY_LIMIT + 4, 4, -1))
    rejects(ValueError, get_version, reader, pid, revision=1)
    assert get_version(reader, pid, revision=5)["notes"] == "v5"
    for i in range(DRAFT_LIMIT - 1):
        draft(f"draft-{i}")
    rejects(ValueError, draft, "over limit")
    discard_draft(reader, pid, b)
    assert draft("one spot free")
    rejects(DraftChanged, discard_draft, reader, pid, b)
    with get_db_connection() as db:
        db.execute("DELETE FROM team_members WHERE user_id = ?", (reader,))
    rejects(PermissionError, list_versions, reader, pid)
    rejects(PermissionError, get_version, reader, pid, revision=5)
    rejects(PermissionError, draft, "signed out")
    add_team_member_by_username(owner, team, "reader", "viewer")
    move_to_trash(owner, team, [pid])
    rejects(PermissionError, list_versions, reader, pid)
    ticket = trashed_papers(owner, team, project)[0]["trash_id"]
    restore_paper(owner, team, pid, ticket)
    assert len(list_versions(reader, pid)) == HISTORY_LIMIT + DRAFT_LIMIT
    delete_team_papers(owner, team, [pid])
    with get_db_connection() as db:
        for table in ("reading_state", "reading_history", "reading_drafts"):
            assert not db.execute(f"SELECT * FROM {table}").fetchall()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    print("Private draft tickets, revision recovery, snapshot isolation, retention and cascade checks passed")


if __name__ == "__main__":
    main()
