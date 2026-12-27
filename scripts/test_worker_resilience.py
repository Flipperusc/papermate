"""Exercise per-request guards and optional provider failure with real queue state."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
from PIL import Image
from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()

from config import settings
from scripts import worker
from src import chunker, embedding_client, job_profiles
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import get_paper_chunks
from src.errors import EmbeddingError, ErrorCode, LeaseLostError
from src.external_call import before_request, guard_requests
from src.job_service import cancel_job, claim_next_job, enqueue_job, get_job, retry_job
from src.mineru_client import MinerUClient
from src.paper_service import get_accessible_paper
from src.pdf_parser import elements_from_content_list
from src.retrieval.bm25_store import BM25Store
from src.team_service import add_team_member_by_username, ensure_user_workspace, update_team_member_role
from src.vlm_client import VLMConfigError, image_url_for_qwen


def test_asset_boundary():
    directory = Path(runtime.name)
    folder = directory / "current-run"
    folder.mkdir()
    picture = folder / "diagram.png"
    another = directory / "other.png"
    Image.new("RGB", (17, 23), "green").save(picture)
    another.write_bytes(picture.read_bytes())
    invalid = folder / "text.png"
    invalid.write_text("plain text", encoding="utf-8")
    url = image_url_for_qwen({"path": str(picture)}, asset_root=folder)
    assert url.startswith("data:image/jpeg;base64,")
    for other in (another, invalid, "", "https://example.invalid/remote.jpg", picture.name, url):
        try:
            image_url_for_qwen({"path": str(other), "source_paths": [str(picture)]}, asset_root=folder)
        except (VLMConfigError, ValueError):
            pass
        else:
            raise AssertionError("Only decoded local assets from this attempt may be sent")
    elements = elements_from_content_list(
        [
            {"type": "text", "text": "A paragraph.", "page_idx": 0},
            {"type": "image", "img_path": str(another), "page_idx": 1, "image_caption": "Result"},
        ]
    )
    assert elements[1]["path"] == ""
    chunks = chunker.chunk_pages("sample", [], elements=elements, include_images=True)
    assert len(chunks) == 2 and chunks[1]["page_num"] == 2
    assert "Result" in chunks[1]["text"] and str(another) not in chunks[1]["text"]


def test_request_boundaries():
    calls = []

    def check():
        calls.append(1)
        if len(calls) > 1:
            raise LeaseLostError("stopped")

    transport = MagicMock()
    transport.post.return_value.json.return_value = {
        "code": 0,
        "data": {"batch_id": "b", "file_urls": ["https://example.invalid/ticket"]},
    }
    mineru = MinerUClient(session=transport)
    mineru.api_token = "test-only"
    current = Path(runtime.name) / "local.pdf"
    current.write_bytes(sample_pdf())
    try:
        with guard_requests(check):
            mineru.pdf_to_markdown(current, "sample")
    except LeaseLostError:
        pass
    else:
        raise AssertionError("Upload continued after the lease expired")
    transport.post.assert_called_once()
    transport.put.assert_not_called()
    before_request()  # Context is reset even after a failure.
    assert len(calls) == 2


def test_pipeline():
    owner = create_user("article-owner", "local-example")["user_id"]
    member = create_user("article-writer", "local-example")["user_id"]
    space = ensure_user_workspace(owner)
    team, project = space["team_id"], space["project_id"]
    add_team_member_by_username(owner, team, "article-writer", "editor")
    provider = replace(
        settings,
        offline=False,
        embedding_api_key="fixture",
        embedding_provider="zhipu",
        embedding_base_url="https://fixture.invalid",
        rag_chunk_strategy="semantic_multimodal",
        external_api_max_attempts=3,
        external_api_retry_base_seconds=0,
        external_api_retry_max_seconds=0,
    )
    with ExitStack() as stack:
        for module in (worker, job_profiles, chunker, embedding_client):
            stack.enter_context(patch.object(module, "settings", provider))

        def upload(title):
            return save_uploaded_pdf_to_library(
                file_name=title + ".pdf",
                file_bytes=sample_pdf(title),
                user_id=member,
                team_id=team,
                project_id=project,
            )

        blocked = upload("Canceled during embedding")

        def stop_during_retry(_):
            cancel_job(member, blocked["parse_job_id"])
            raise requests.Timeout("request timed out")

        with patch.object(
            embedding_client.EmbeddingClient, "_post_zhipu_embeddings", side_effect=stop_during_retry
        ) as send:
            assert worker.run_worker(once=True) == 1
            send.assert_called_once()
        for key in ("parse_job_id", "index_job_id"):
            assert get_job(blocked[key])["status"] == "canceled"
        assert not get_paper_chunks(blocked["paper"]["paper_id"])

        other = upload("Role changed")

        def revoke(_):
            update_team_member_role(owner, team, member, "viewer")
            raise requests.Timeout("request timed out")

        with patch.object(
            embedding_client.EmbeddingClient, "_post_zhipu_embeddings", side_effect=revoke
        ) as send:
            assert worker.run_worker(once=True) == 1
            send.assert_called_once()
        assert get_job(other["parse_job_id"])["last_error_code"] == "ACCESS_DENIED"
        assert get_job(other["index_job_id"])["status"] == "failed"
        retry_job(owner, other["parse_job_id"])
        assert get_job(other["parse_job_id"])["user_id"] == owner
        pid = other["paper"]["paper_id"]
        failure = EmbeddingError(ErrorCode.EMBEDDING_FAILED, detail="provider-body")
        with patch.object(embedding_client.EmbeddingClient, "embed", side_effect=failure) as embed:
            assert worker.run_worker(once=True) == 1
            embed.assert_called_once()  # No repeated retry on each remaining page/section.
            parsed = get_job(other["parse_job_id"])
            assert parsed["status"] == "succeeded" and "按句子" in parsed["result"]["warnings"][0]
            assert "provider-body" not in str(parsed["result"])
            assert {c["page_num"] for c in get_paper_chunks(pid)} == {1, 2}
            with patch.object(worker, "VectorStore", side_effect=RuntimeError("fixture outage")):
                assert worker.run_worker(once=True) == 1
        paper = get_accessible_paper(pid, owner)
        assert paper["index_status"] == "partial" and paper["index_channels"] == "bm25"
        assert BM25Store().search(pid, "Marigold", top_k=1)[0]["page_num"] == 2

        job = enqueue_job("parse", owner, team, project, pid)
        assert cancel_job(owner, job)
        index = enqueue_job("index", owner, team, project, pid)
        assert claim_next_job()["job_id"] == index
        try:
            retry_job(owner, job)
        except ValueError as exc:
            assert "正在处理" in str(exc)
        else:
            raise AssertionError("Reparse raced another running task")
        assert cancel_job(owner, index)


if __name__ == "__main__":
    test_asset_boundary()
    test_request_boundaries()
    test_pipeline()
    print("Local parse fallback, keyword retrieval, cancellation, role changes and picture boundaries passed")
