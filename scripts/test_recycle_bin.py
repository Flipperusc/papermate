"""Exercise recoverable removal, visibility, tickets, and cleanup in a disposable library."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()
from scripts import worker
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import get_db_connection, init_db, save_qa_log
from src.document_assets import download_pdf
from src.job_service import cancel_job, enqueue_job, list_jobs, retry_job
from src.literature_card_service import delete_literature_cards, list_literature_cards, save_literature_card
from src.paper_service import delete_team_papers, get_accessible_paper, list_accessible_papers
from src.reading_service import export_notebook, reading_state, save_reading_notes
from src.reading_tags import list_reading_tags
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.team_service import add_team_member_by_username, ensure_user_workspace


def refuses(error, action, *args, **kwargs):
    try:
        action(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Unexpected success: {action.__name__}")


def main():
    owner, editor, viewer, other = [
        create_user(name, "offline-test")["user_id"] for name in ("owner", "writer", "reader", "outsider")
    ]
    scope = ensure_user_workspace(owner)
    team, project = scope["team_id"], scope["project_id"]
    add_team_member_by_username(owner, team, "writer", "editor")
    add_team_member_by_username(owner, team, "reader", "viewer")
    pdf = sample_pdf(illustrated=True)

    def upload():
        return save_uploaded_pdf_to_library(
            file_name="Example.pdf", file_bytes=pdf, user_id=owner, team_id=team, project_id=project
        )

    pid = upload()["paper"]["paper_id"]
    refuses(ValueError, move_to_trash, editor, team, [pid])
    assert worker.run_worker(once=True) == worker.run_worker(once=True) == 1
    paper = get_accessible_paper(pid, owner)
    path = Path(paper["save_path"])
    save_reading_notes(viewer, pid, "reading", "Private notebook", revision=0, tags=["phase 1"])
    card = save_literature_card(pid, "# Card", owner, team_id=team, project_id=project)
    save_qa_log(pid, "What?", "answer", user_id=owner)
    job = enqueue_job("parse", owner, team, project, pid)
    assert cancel_job(owner, job)
    for uid in (viewer, other):
        refuses(PermissionError, move_to_trash, uid, team, [pid])
        refuses(PermissionError, trashed_papers, uid, team, project)
    refuses(ValueError, move_to_trash, owner, team, [pid, "other"])
    assert download_pdf(viewer, pid) == pdf
    assert move_to_trash(editor, team, [pid, pid]) == 1
    init_db(force=True)
    (record,) = trashed_papers(owner, team, project, query="EXAMPLE")
    ticket = record["trash_id"]
    assert record["paper_id"] == pid and record["removed_by"] == "writer" and "save_path" not in record
    assert not trashed_papers(owner, team, project + 100)
    assert path.is_file() and not get_accessible_paper(pid, owner)
    assert not list_accessible_papers(owner, team, search_body=True, search_query="Marigold")
    assert not list_jobs(owner, team, paper_id=pid)
    assert not list_reading_tags(viewer, team, project)
    assert not list_literature_cards(viewer_id=owner, team_id=team)
    assert not delete_literature_cards([card], owner, team)
    refuses(PermissionError, reading_state, viewer, pid)
    refuses(PermissionError, download_pdf, owner, pid)
    refuses(PermissionError, save_qa_log, pid, "late", "reply", user_id=editor)
    refuses(PermissionError, save_literature_card, pid, "# new", owner)
    refuses(PermissionError, enqueue_job, "index", owner, team, project, pid)
    refuses(ValueError, retry_job, owner, job)
    refuses(ValueError, upload)
    refuses(PermissionError, delete_team_papers, editor, team, [pid], trash_receipts={pid: ticket})
    refuses(ValueError, delete_team_papers, owner, team, [pid])
    refuses(PermissionError, restore_paper, viewer, team, pid, ticket)

    def restore(_):
        try:
            restore_paper(editor, team, pid, ticket)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(restore, range(4))) == 1
    assert download_pdf(owner, pid) == pdf
    assert "Private notebook" in export_notebook(viewer, pid)
    assert "What?" in export_notebook(owner, pid)
    assert "Private notebook" not in export_notebook(owner, pid)
    assert list_literature_cards(viewer_id=owner, team_id=team)[0]["card_id"] == card
    assert upload()["reused"]
    assert move_to_trash(owner, team, [pid]) == 1
    refuses(ValueError, delete_team_papers, owner, team, [pid], trash_receipts={pid: ticket})
    refuses(ValueError, restore_paper, editor, team, pid, ticket)
    latest = trashed_papers(owner, team, None)[0]["trash_id"]
    assert latest != ticket and path.exists()
    assert delete_team_papers(owner, team, [pid], trash_receipts={pid: latest})["deleted"] == 1
    assert not path.exists() and not trashed_papers(editor, team, project)
    with get_db_connection() as db:
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        assert not db.execute("SELECT * FROM reading_state").fetchall()
        assert not db.execute("SELECT * FROM qa_logs").fetchall()
        assert not db.execute("SELECT * FROM literature_cards").fetchall()
    print(
        "Recycle bin, task isolation, private work, concurrent restoration and stale delete confirmation passed"
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
