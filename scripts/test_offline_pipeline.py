"""Exercise real offline PDF parsing, concurrent uploads, permissions and lease fencing."""

from __future__ import annotations

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from test_support import sample_pdf, use_test_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runtime = use_test_runtime()

from config import settings
from scripts import worker
from src.application import paper_workflow
from src.auth_service import create_user
from src.db import get_db_connection
from src.errors import UploadError
from src.job_service import (
    LeaseLostError,
    cancel_job,
    claim_next_job_for_worker,
    complete_job,
    enqueue_job,
    fail_job,
    get_job,
    requeue_expired_jobs,
    retry_job,
)
from src.paper_service import get_accessible_paper
from src.retrieval.bm25_store import BM25Store
from src.retrieval.hybrid_retriever import HybridRetriever
from src.team_service import (
    add_team_member_by_username,
    create_project,
    ensure_user_workspace,
    get_user_team_role,
)


def expect_error(kind, method, *args, **kwargs):
    try:
        method(*args, **kwargs)
    except kind:
        return
    raise AssertionError(f"Expected {kind} from {method.__name__}")


def main() -> None:
    assert settings.offline and settings.db_path.is_relative_to(Path(runtime.name))
    assert not any((settings.embedding_api_key, settings.deepseek_api_key, settings.mineru_api_token))
    owner = create_user("pm_owner", "offline-test")["user_id"]
    scope = ensure_user_workspace(owner)
    team, project = scope["team_id"], scope["project_id"]
    viewer = create_user("pm_viewer", "offline-test")["user_id"]
    other_team = ensure_user_workspace(viewer)
    add_team_member_by_username(owner, team, "pm_viewer")
    expect_error(ValueError, add_team_member_by_username, owner, team, "pm_owner")
    assert get_user_team_role(owner, team) == "owner"

    content = sample_pdf()

    def upload(index, user=owner, target=project, data=content):
        return paper_workflow.save_uploaded_pdf_to_library(
            file_name=f"Sample-{index}.pdf", file_bytes=data, user_id=user, team_id=team, project_id=target
        )

    expect_error(UploadError, upload, 1, data=b"plain text")
    expect_error(PermissionError, upload, 2, user=viewer)
    expect_error(PermissionError, upload, 3, target=other_team["project_id"])
    with patch.object(paper_workflow, "enqueue_job", side_effect=RuntimeError("simulated enqueue failure")):
        expect_error(RuntimeError, upload, 4)
    assert not list(settings.upload_dir.glob("*.pdf"))
    with get_db_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        uploads = list(pool.map(upload, range(6)))
    assert len({item["paper"]["paper_id"] for item in uploads}) == 1
    assert sum(not item["reused"] for item in uploads) == 1
    assert len(list(settings.upload_dir.glob("*.pdf"))) == 1
    assert (
        len({item["parse_job_id"] for item in uploads})
        == len({item["index_job_id"] for item in uploads})
        == 1
    )

    first = uploads[0]
    paper_id = first["paper"]["paper_id"]
    expect_error(
        PermissionError, paper_workflow.queue_upload_processing_pipeline, first["paper"], user_id=viewer
    )
    expect_error(
        PermissionError,
        enqueue_job,
        "parse",
        viewer,
        other_team["team_id"],
        other_team["project_id"],
        paper_id,
    )

    assert worker.run_worker(once=True, job_types=("index",)) == 0
    assert worker.run_worker(once=True, job_types=("parse",)) == 1
    assert get_job(first["parse_job_id"])["status"] == "succeeded"
    assert worker.run_worker(once=True, job_types=("index",)) == 1
    paper = get_accessible_paper(paper_id, owner)
    assert paper["page_count"] == 2 and paper["index_status"] == "partial"
    assert Path(paper["markdown_path"]).is_file()
    assert "Marigold" in Path(paper["markdown_path"]).read_text(encoding="utf-8")
    assert get_job(first["index_job_id"])["result"]["bm25_count"] >= 2
    hits = BM25Store().search(paper_id, "marigold")
    assert hits and hits[0]["page_num"] == 2
    results = HybridRetriever().retrieve(paper_id, "Marigold")
    assert results["strategy"] == "bm25_fallback" and results["final_results"][0]["page_num"] == 2
    assert not list(settings.bm25_dir.glob("*.pkl"))
    assert upload(9)["index_job_id"] is None

    # Cancel after the expensive work, immediately before the publication transaction.
    index_file = settings.bm25_dir / f"{paper_id}_payloads.json"
    original_index = index_file.stat()
    publish = worker.publish_result

    def cancel_at_publication(job, result):
        assert list(index_file.parent.glob(".pm-*.tmp"))
        assert cancel_job(owner, job["job_id"])
        publish(job, result)

    index_job = paper_workflow.queue_index_build_for_paper(paper_id, user_id=owner)["job_id"]
    with patch.object(worker, "publish_result", side_effect=cancel_at_publication):
        assert worker.run_worker(once=True, job_types=("index",)) == 1
    assert get_job(index_job)["status"] == "canceled"
    assert get_accessible_paper(paper_id, owner)["index_status"] == "partial"
    assert (
        index_file.stat().st_ino == original_index.st_ino
        and index_file.stat().st_mtime_ns == original_index.st_mtime_ns
    )
    assert not list(index_file.parent.glob(".pm-*.tmp"))
    assert HybridRetriever().retrieve(paper_id, "Marigold")["strategy"] == "bm25_fallback"

    # A failed or canceled replacement cannot make the published document disappear.
    reparse = paper_workflow.queue_paper_parse(paper_id, user_id=owner, auto_index=True)
    jid = reparse["parse_job_id"]
    assert get_job(jid)["payload"]["auto_index"]
    assert claim_next_job_for_worker(("parse",), worker_id="replacement")["job_id"] == jid
    assert fail_job(jid, "simulated parse failure", worker_id="replacement") == "failed"
    for action in ("failure", "cancellation"):
        if action == "cancellation":
            retry_job(owner, jid)
            assert cancel_job(owner, jid)
        previous = get_accessible_paper(paper_id, owner)
        assert previous["parse_status"] == "succeeded" and previous["index_status"] == "partial"
        assert previous["markdown_path"] == paper["markdown_path"]
        assert BM25Store().search(paper_id, "Marigold")[0]["page_num"] == 2
    retry_job(owner, jid)
    assert worker.run_worker(once=True, job_types=("parse",)) == 1
    assert get_job(get_job(jid)["result"]["index_job_id"])["status"] == "queued"
    replacement = get_accessible_paper(paper_id, owner)
    assert replacement["markdown_path"] != paper["markdown_path"]
    assert not replacement["index_channels"]
    assert worker.run_worker(once=True, job_types=("index",)) == 1
    assert get_accessible_paper(paper_id, owner)["index_channels"] == "bm25"

    project_two = create_project(owner, team, "Second")["project_id"]
    second = upload(10, target=project_two)
    assert second["paper"]["paper_id"] != paper_id
    claimed = claim_next_job_for_worker(("parse",), worker_id="old-attempt")
    assert claimed and cancel_job(owner, claimed["job_id"])
    assert not complete_job(claimed["job_id"], worker_id="old-attempt")
    assert not fail_job(claimed["job_id"], "stale", worker_id="old-attempt")
    expect_error(LeaseLostError, worker.publish_result, claimed, {})
    assert get_job(second["index_job_id"])["status"] == "canceled"
    retry_job(owner, claimed["job_id"])
    with get_db_connection() as conn:
        conn.execute("UPDATE jobs SET max_attempts = 1 WHERE job_id = ?", (claimed["job_id"],))
    final = claim_next_job_for_worker(("parse",), worker_id="last-attempt")
    assert final["attempt_count"] == 1
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE jobs SET lease_expires_at=datetime('now','-10 seconds') WHERE job_id=?",
            (final["job_id"],),
        )
    requeue_expired_jobs()
    assert get_job(final["job_id"])["status"] == "failed"
    assert get_accessible_paper(second["paper"]["paper_id"], owner)["parse_status"] == "failed"
    retry_job(owner, final["job_id"])
    assert get_job(final["job_id"])["attempt_count"] == 0
    assert worker.run_worker(once=True) == 1
    assert worker.run_worker(once=True) == 1
    assert get_accessible_paper(second["paper"]["paper_id"], owner)["index_status"] == "partial"
    print("offline pipeline, upload race, project scope and stale lease tests passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
