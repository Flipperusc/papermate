"""Membership history and task revocation must commit together, across concurrent admins."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from test_support import use_test_runtime

runtime = use_test_runtime()

from src import team_service as teams
from src.application.study_workflow import answer_paper_question
from src.auth_service import create_user, get_user_by_id
from src.db import read_snapshot, save_paper_and_chunks, transaction
from src.job_service import claim_next_job_for_worker, complete_job, enqueue_job, get_job, retry_job
from src.reading_service import question_history
from ui import notes
from ui.common import Workspace


def reject(error, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except error:
        return
    raise AssertionError(fn.__name__)


def main():
    owner, admin, member = [
        create_user(name, "membership-test")["user_id"] for name in ("leader", "admin", "author")
    ]
    ws = teams.ensure_user_workspace(owner)
    team, project = ws["team_id"], ws["project_id"]
    independent = teams.ensure_user_workspace(member)
    assert teams.current_membership(owner, team) == ("owner", 0)
    teams.add_team_member_by_username(owner, team, "admin", "admin")
    added = teams.add_team_member_by_username(admin, team, "author", "editor")
    initial = added["revision"]
    assert teams.current_membership(member, team) == ("editor", initial)
    assert (
        next(m["membership_revision"] for m in teams.list_user_teams(member) if m["team_id"] == team)
        == initial
    )
    reject(PermissionError, teams.membership_history, member, team)
    reject(ValueError, teams.remove_team_member, admin, team, owner)
    reject(PermissionError, teams.rename_team, admin, team, "no", expected_name=ws["team_name"])
    teams.rename_team(owner, team, "Reading group", expected_name=ws["team_name"])
    reject(ValueError, teams.rename_team, owner, team, "old", expected_name=ws["team_name"])
    assert teams.get_team(team, admin)["name"] == "Reading group"
    pid = "paper"
    save_paper_and_chunks(
        dict(
            paper_id=pid,
            file_name="group.pdf",
            file_size_bytes=1,
            save_path="sample",
            owner_user_id=owner,
            team_id=team,
            project_id=project,
            total_chars=13,
            page_count=1,
        ),
        [
            dict(
                chunk_id="p_1",
                paper_id=pid,
                chunk_index=1,
                page_num=1,
                section_title="Findings",
                text="Original text",
            )
        ],
    )
    # Simulate a pre-upgrade removal with a queued job and no revocation event.
    orphan = enqueue_job("eval", admin, team, project)
    with transaction() as db:
        db.execute("DELETE FROM team_members WHERE team_id=? AND user_id=?", (team, admin))
    teams.add_team_member_by_username(owner, team, "admin", "admin")
    assert get_job(orphan)["status"] == "failed"
    active = enqueue_job("parse", member, team, project, pid)
    waiting = enqueue_job("index", member, team, project, pid)
    personal = enqueue_job("eval", member, independent["team_id"], independent["project_id"])
    other = enqueue_job("eval", owner, team, project)
    claim = claim_next_job_for_worker(("parse",), worker_id="before")
    assert claim["job_id"] == active
    # Roll back the entire transition even if the job code fails.
    with patch.object(teams, "revoke_member_jobs", side_effect=RuntimeError("unavailable")):
        reject(RuntimeError, teams.remove_team_member, owner, team, member, expected_revision=initial)
    assert teams.current_membership(member, team) == ("editor", initial)
    assert get_job(active)["status"] == "running"

    def revoke(uid):
        try:
            teams.update_team_member_role(uid, team, member, "viewer", expected_revision=initial)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(revoke, [admin, owner])) == 1
    assert get_job(active)["last_error_code"] == "ACCESS_DENIED"
    assert get_job(waiting)["status"] == "failed"
    assert get_job(personal)["status"] == get_job(other)["status"] == "queued"
    assert not complete_job(active, worker_id="before")
    history = teams.membership_history(owner, team)
    assert history[1]["attempts"] == [[orphan, "eval"]]
    assert len(history) == 4 and history[0]["stopped_jobs"] == 2
    assert history[0]["attempts"] == [[active, "parse"], [waiting, "index"]]
    assert history[0]["member"] == "author" and history[0]["new_role"] == "viewer"
    assert teams.membership_history(admin, team, limit=1, offset=1) == history[1:2]
    assert not teams.membership_history(member, independent["team_id"])
    assert teams.current_membership(member, team) == ("viewer", history[0]["change_id"])
    reject(ValueError, teams.remove_team_member, owner, team, member, expected_revision=initial)
    with read_snapshot() as db:
        assert (
            db.execute("SELECT parse_status FROM papers WHERE paper_id=?", (pid,)).fetchone()[0]
            == "succeeded"
        )
    previous = history[0]["change_id"]
    teams.remove_team_member(owner, team, member, expected_revision=previous)
    added = teams.add_team_member_by_username(owner, team, "author", "viewer")
    reject(
        ValueError, teams.update_team_member_role, owner, team, member, "admin", expected_revision=previous
    )
    reject(ValueError, teams.remove_team_member, owner, team, member, expected_revision=previous)
    assert get_job(active)["status"] == "failed" and get_job(waiting)["status"] == "failed"
    teams.update_team_member_role(owner, team, member, "editor", expected_revision=added["revision"])
    assert not claim_next_job_for_worker(("parse", "index"), worker_id="after")
    retry_job(member, active)
    assert claim_next_job_for_worker(("parse",), worker_id="after")["job_id"] == active
    assert not complete_job(active, worker_id="before")
    assert complete_job(active, worker_id="after")

    def editor_context(selected_project):
        return Workspace(
            member,
            "author",
            team,
            "Team",
            selected_project,
            "Project",
            "editor",
            get_user_by_id(member)["session_version"],
            teams.current_membership(member, team)[1],
        )

    old_page = editor_context(project)

    def rejoin(*args, **kw):
        teams.remove_team_member(owner, team, member)
        teams.add_team_member_by_username(owner, team, "author", "editor")
        return {"answer": "Discard after rejoin", "citations": []}

    with patch("src.application.study_workflow.rag_answer_question", side_effect=rejoin) as request:
        reject(ValueError, answer_paper_question, pid, "Original?", user_id=member)
        request.assert_called_once()
    assert not question_history(member, pid)
    # The old team role looks identical after a re-invitation, and a moved
    # paper still belongs to this team. Neither stale editor can publish.
    assert editor_context(project).authorized()
    for page in (old_page, editor_context(independent["project_id"])):
        with (
            patch.object(notes, "st") as ui,
            patch.object(notes, "save_draft") as draft,
            patch.object(notes, "save_reading_notes") as save,
        ):
            fields = dict(stage="reading", tags=[], notes="stale")
            ui.session_state = {
                "scope": page.scope,
                "editor_paper": 1,
                "version_paper": 0,
                **{f"{k}_paper_1": v for k, v in fields.items()},
            }
            notes._persist(page, pid, dict(**fields, revision=0))
            notes._publish(page, pid, "paper_1")
            draft.assert_not_called()
            save.assert_not_called()
    assert len({row["change_id"] for row in teams.membership_history(owner, team)}) == 9
    with read_snapshot() as db:
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    print(
        "Atomic job invalidation, concurrent admins, role changes, rename, re-invitation and stale QA passed"
    )


if __name__ == "__main__":
    main()
