"""Task counters, privacy and queue mutations must agree across projects and stale tabs."""

from __future__ import annotations

from test_support import use_test_runtime

runtime = use_test_runtime()

from src.auth_service import create_user
from src.db import save_paper_and_chunks, transaction
from src.job_service import (
    cancel_job,
    claim_next_job_for_worker,
    clear_team_queued_jobs,
    enqueue_job,
    get_job,
    list_jobs,
    queue_progress_summary,
    retry_job,
)
from src.queue_control import active_counts, preview_queue
from src.team_service import add_team_member_by_username, create_project, ensure_user_workspace


def reject(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(fn.__name__)


def main():
    owner, member = [create_user(n, "local-queue")["user_id"] for n in ("owner", "member")]
    home = ensure_user_workspace(owner)
    team, project = home["team_id"], home["project_id"]
    other = create_project(owner, team, "Another")["project_id"]
    add_team_member_by_username(owner, team, "member", "editor")
    reject(PermissionError, preview_queue, member, team)
    reject(PermissionError, clear_team_queued_jobs, member, team)
    pid = "document"
    save_paper_and_chunks(
        dict(
            paper_id=pid,
            file_name="paper.pdf",
            owner_user_id=owner,
            project_id=project,
            team_id=team,
            file_size_bytes=1,
            save_path="test",
            page_count=1,
            total_chars=1,
        ),
        [dict(paper_id=pid, chunk_id="c", chunk_index=0, page_num=1, section_title="", text="a")],
    )
    parse = enqueue_job("parse", owner, team, project, pid)
    child = enqueue_job("index", owner, team, project, pid)
    private = enqueue_job("card", member, team, project, pid, {"library_id": 1234, "memo": "personal"})
    sibling = enqueue_job("eval", owner, team, project)
    untouched = enqueue_job("eval", owner, team, other)
    assert active_counts(owner, team) == {"running": 0, "queued": 5}
    assert active_counts(owner, team, project_id=project)["queued"] == 4
    assert active_counts(owner, team, project_id=other, job_type="card")["queued"] == 0
    row = list_jobs(owner, team, job_type="card")[0]
    assert not row["payload"] and not row["result"] and "personal" not in row["payload_json"]
    assert list_jobs(member, team, job_type="card")[0]["payload"]["memo"] == "personal"
    assert not queue_progress_summary(owner, team, ("card",))["queued"][0]["payload"]
    plan = preview_queue(owner, team, project_id=project, job_types=("parse",))
    assert plan.counts() == {"parse": 1, "index": 1, "card": 1}
    assert [job.job_id for job in plan.tasks] == [parse, child, private]
    cancel_job(member, private)
    stamp = get_job(private)["status_revision"]
    # Requeue with the same job id, scope and second-resolution timestamps.
    cancel_job(owner, sibling)
    sibling_rev = get_job(sibling)["status_revision"]
    retry_job(owner, sibling, expected_revision=sibling_rev)
    assert not cancel_job(owner, sibling, expected_revision=0)
    assert get_job(sibling)["status"] == "queued"
    failed = preview_queue(owner, team, project_id=project, job_types=("eval",))
    cancel_job(owner, sibling)
    reject(ValueError, retry_job, owner, sibling, expected_revision=sibling_rev)
    retry_job(owner, sibling)
    reject(ValueError, clear_team_queued_jobs, owner, team, ("eval",), expected=failed, project_id=project)
    reject(ValueError, clear_team_queued_jobs, owner, team, ("parse",), expected=plan, project_id=project)
    assert get_job(parse)["status"] == "queued" and get_job(private)["status_revision"] == stamp
    plan = preview_queue(owner, team, project_id=project, job_types=("parse",))
    new_job = enqueue_job("translate", owner, team, project, pid)
    reject(ValueError, clear_team_queued_jobs, owner, team, ("parse",), expected=plan, project_id=project)
    plan = preview_queue(owner, team, project_id=project, job_types=("parse",))
    assert (
        clear_team_queued_jobs(owner, team, ("parse",), expected=plan, project_id=project)["cleared_count"]
        == 3
    )
    assert all(get_job(jid)["status"] == "canceled" for jid in (parse, child, new_job))
    assert all(get_job(jid)["status"] == "queued" for jid in (sibling, untouched))
    pending = preview_queue(owner, team, project_id=project)
    claim = claim_next_job_for_worker(("eval",), worker_id="local")
    assert claim["job_id"] == sibling
    assert active_counts(owner, team, project_id=project) == {"running": 1, "queued": 0}
    reject(ValueError, clear_team_queued_jobs, owner, team, expected=pending, project_id=project)
    with transaction() as db:
        db.executemany(
            "INSERT INTO jobs(job_type,team_id,project_id,user_id) VALUES ('eval',?,?,?)",
            [(team, project, member)] * 1024,
        )
    pending = preview_queue(owner, team, project_id=project)
    assert clear_team_queued_jobs(owner, team, expected=pending, project_id=project)["cleared_count"] == 1024
    assert get_job(sibling)["status"] == "running" and get_job(untouched)["status"] == "queued"
    print("Scoped task counts, private results, dependency previews, stale actions and 1024-row clear passed")


if __name__ == "__main__":
    main()
