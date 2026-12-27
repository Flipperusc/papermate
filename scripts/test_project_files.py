"""Cross-project filing must preserve every association and reject stale batches."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()

from scripts import worker
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import get_db_connection, save_qa_log
from src.feedback_service import save_feedback
from src.job_service import cancel_job, enqueue_job
from src.literature_card_service import save_literature_card
from src.paper_service import delete_team_papers, list_accessible_papers
from src.project_files import RELATED, move_papers, recent_moves
from src.reading_service import save_reading_notes, search_evidence
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.research_notebook import collect_excerpt, list_excerpts, list_notes
from src.team_service import (
    add_team_member_by_username,
    create_project,
    ensure_user_workspace,
    rename_project,
)


def rejects(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Unexpected success: {fn.__name__}")


def main():
    owner, admin, editor, outsider = [
        create_user(name, "offline-fixture")["user_id"] for name in ("owner", "admin", "editor", "outsider")
    ]
    scope = ensure_user_workspace(owner)
    team, source = scope["team_id"], scope["project_id"]
    foreign = ensure_user_workspace(outsider)["project_id"]
    add_team_member_by_username(owner, team, "admin", "admin")
    add_team_member_by_username(owner, team, "editor", "editor")
    target = create_project(owner, team, "Target")["project_id"]
    another = create_project(owner, team, "Other")["project_id"]
    rejects(PermissionError, rename_project, editor, team, target, "No", expected_name="Target")
    rejects(ValueError, rename_project, owner, team, target, "Other", expected_name="Target")
    rename_project(admin, team, target, " New name ", expected_name="Target")
    rejects(ValueError, rename_project, owner, team, target, "Oops", expected_name="Target")

    def add(name, project):
        result = save_uploaded_pdf_to_library(
            file_name=name + ".pdf",
            file_bytes=sample_pdf(name),
            user_id=owner,
            team_id=team,
            project_id=project,
        )
        assert not result["reused"]
        return result["paper"]["paper_id"]

    first = add("Source", source)
    second = add("Duplicated", source)
    conflict = add("Duplicated", another)
    selection = {first: (source, 0), second: (source, 0)}
    rejects(ValueError, move_papers, owner, team, target, selection)
    assert worker.run_worker(limit=6) == 6
    assert recent_moves(owner, team) == []
    save_reading_notes(editor, first, "reading", "private", revision=0, tags=["alpha"])
    hit = search_evidence(editor, first, "Marigold")[0]
    collect_excerpt(editor, first, hit["chunk_id"], "Marigold")
    save_literature_card(first, "# Original", editor, team_id=team, project_id=source)
    qid = save_qa_log(first, "question", "answer", user_id=editor)
    save_feedback(first, "", "", "不准确", "feedback", qa_log_id=qid, user_id=editor)
    for uid in (editor, outsider):
        rejects(PermissionError, move_papers, uid, team, target, selection)
        rejects(PermissionError, recent_moves, uid, team)
    rejects(ValueError, move_papers, admin, team, foreign, selection)
    rejects(ValueError, move_papers, admin, team, another, selection)
    move_to_trash(owner, team, [conflict])
    rejects(ValueError, move_papers, owner, team, another, selection)
    rejects(ValueError, move_papers, owner, team, target, {**selection, conflict: (another, 0)})
    assert recent_moves(owner, team) == []
    idx = enqueue_job("index", owner, team, source, first)
    rejects(ValueError, move_papers, owner, team, target, selection)
    assert cancel_job(owner, idx)
    assert len(list_accessible_papers(owner, team, source)) == 2

    def concurrent(uid):
        try:
            return move_papers(uid, team, target, selection)
        except ValueError:
            return 0

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(concurrent, [owner, admin])) == [0, 2]
    assert not list_accessible_papers(owner, team, source)
    assert len(list_accessible_papers(owner, team, target)) == 2
    assert not list_notes(editor, team, source) and not list_excerpts(editor, team, source)
    assert list_notes(editor, team, target)[0]["notes"] == "private"
    assert list_excerpts(editor, team, target)[0]["current"]
    assert not list_notes(owner, team, target) and not list_excerpts(owner, team, target)
    assert search_evidence(editor, first, "Marigold")[0]["chunk_id"] == hit["chunk_id"]
    with get_db_connection() as db:
        for table in RELATED:
            rows = db.execute(
                f"SELECT DISTINCT project_id FROM {table} WHERE paper_id=?", (first,)
            ).fetchall()
            assert [r[0] for r in rows] == [target], table
        assert not db.execute("PRAGMA foreign_key_check").fetchall()

    moves = recent_moves(admin, team)
    assert len(moves) == 2 and all(m["reversible"] and m["target"] == "New name" for m in moves)
    assert "private" not in str(moves)
    original = {first: 0, second: 0}
    rejects(ValueError, move_to_trash, editor, team, list(original), revisions=original)
    rollback = {m["paper_id"]: (target, m["library_revision"]) for m in moves}
    assert move_papers(admin, team, source, rollback) == 2
    rejects(ValueError, move_papers, owner, team, target, selection)
    assert sum(m["reversible"] for m in recent_moves(owner, team)) == 2
    rejects(ValueError, move_to_trash, editor, team, list(original), revisions=original)
    revisions = {p["paper_id"]: p["library_revision"] for p in list_accessible_papers(owner, team, source)}
    assert revisions == {first: 2, second: 2}
    assert move_to_trash(editor, team, [first], revisions={first: 2}) == 1
    restore_paper(editor, team, first, trashed_papers(editor, team, source)[0]["trash_id"])
    rejects(ValueError, move_to_trash, editor, team, list(revisions), revisions=revisions)
    rejects(ValueError, move_papers, admin, team, target, {first: (source, 2)})
    assert len(list_accessible_papers(owner, team, source)) == 2
    delete_team_papers(owner, team, [first])
    assert all(m["paper_id"] != first for m in recent_moves(owner, team))
    print("Project filing, rename, move conflicts, association integrity and scoped history passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
