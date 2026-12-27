"""A queued upload must retain its original data destinations across restarts."""

from dataclasses import replace
from unittest.mock import patch

from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()

from config import settings
from scripts import worker
from scripts.worker_health import missing_lanes
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import transaction
from src.diagnostics import check_queue_state
from src.job_profiles import processing_profile
from src.job_service import (
    cancel_job,
    claim_next_job,
    enqueue_job,
    get_job,
    mark_worker_online,
    online_job_types,
    retry_job,
)
from src.team_service import ensure_user_workspace


def main() -> None:
    owner = create_user("local-researcher", "testing-offline")["user_id"]
    space = ensure_user_workspace(owner)
    team, project = space["team_id"], space["project_id"]
    upload = save_uploaded_pdf_to_library(
        file_name="study.pdf", file_bytes=sample_pdf(), user_id=owner, team_id=team, project_id=project
    )
    pid, jid = upload["paper"]["paper_id"], upload["parse_job_id"]
    mark_worker_online(None, instance_id="local")
    assert get_job(jid)["processing_profile"] == "local"
    online = replace(
        settings,
        offline=False,
        embedding_api_key="test-provider",
        embedding_base_url="https://vectors.invalid",
        pdf_parse_provider="mineru",
        mineru_api_token="test-parse",
        deepseek_api_key="test-model",
        translation_enabled=True,
    )
    with patch("src.job_profiles.settings", online):
        assert online_job_types() == {"eval"}
        assert not missing_lanes(settings.db_path, {"parse", "index", "eval"}, instance_id="local")
        assert missing_lanes(settings.db_path, {"parse", "index", "eval"}, check_profile=True) == {
            "parse",
            "index",
        }
        assert check_queue_state()[0].details["different_profile_count"] == 2
        # Incompatible queued work must not block a compatible job further down the queue.
        check = enqueue_job("eval", owner, team, project)
        assert worker.run_worker(once=True) == 1 and get_job(check)["status"] == "succeeded"
        assert claim_next_job() is None and get_job(jid)["attempt_count"] == 0
    assert worker.run_worker(once=True) == 1 and get_job(jid)["status"] == "succeeded"
    with patch("src.job_profiles.settings", online):
        assert claim_next_job(("index",)) is None
    assert worker.run_worker(once=True) == 1 and get_job(upload["index_job_id"])["status"] == "succeeded"

    with patch("src.job_profiles.settings", online):
        jobs = [enqueue_job(k, owner, team, project, pid) for k in ("translate", "card", "index")]
        mark_worker_online(("index",), instance_id="online")
        route = processing_profile("index")
        assert "test-provider" not in route and "vectors.invalid" not in route
        assert "index" in online_job_types()
        with patch("src.job_profiles.settings", replace(online, embedding_api_key="rotated")):
            assert processing_profile("index") == route
    assert claim_next_job() is None
    changed = replace(
        online, embedding_base_url="https://next.invalid", deepseek_base_url="https://next.invalid"
    )
    with patch("src.job_profiles.settings", changed):
        assert claim_next_job() is None
        assert cancel_job(owner, jobs[-1])
        for old in (None, route):
            try:
                retry_job(owner, jobs[-1], confirmed_profile=old)
            except ValueError as exc:
                assert "配置" in str(exc)
            else:
                raise AssertionError("Retry silently used a different provider")
        retry_job(owner, jobs[-1], confirmed_profile=processing_profile("index"))
        assert claim_next_job()["job_id"] == jobs[-1]
        assert cancel_job(owner, jobs[-1])
    with patch("src.job_profiles.settings", online):
        for expected in jobs[:2]:
            task = claim_next_job()
            assert task["job_id"] == expected
            assert cancel_job(owner, expected)
    # No credentials or URLs are stored. Even legacy jobs without a known
    # consent record can only be run by local-only handlers.
    legacy = enqueue_job("index", owner, team, project, pid)
    with transaction() as conn:
        conn.execute("UPDATE jobs SET processing_profile='' WHERE job_id=?", (legacy,))
        for row in conn.execute("SELECT processing_profile, payload_json FROM jobs"):
            assert ".invalid" not in str(tuple(row)) and "test-provider" not in str(tuple(row))
    with patch("src.job_profiles.settings", online):
        assert claim_next_job() is None
    assert worker.run_worker(once=True) == 1
    assert get_job(legacy)["status"] == "succeeded"
    print("Offline and configured worker routing, changed endpoints, legacy rows and explicit retry passed")


if __name__ == "__main__":
    main()
