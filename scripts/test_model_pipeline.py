"""Run real SQLite, Chroma and OpenAI SDK clients against deterministic in-memory transport."""

from __future__ import annotations

import io
import json
import secrets
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_support import sample_pdf, use_test_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    # The native Chroma runtime can hold Windows file handles until interpreter exit.
    # Own the temporary tree in the parent and clean it only after the child exits.
    with use_test_runtime() as folder:
        result = subprocess.run(
            [sys.executable, "-c", "from test_model_pipeline import main; main()", folder],
            cwd=Path(__file__).resolve().parent,
            timeout=150,
            check=False,
        )
    assert not Path(folder).exists()
    raise SystemExit(result.returncode)

import httpx
import requests
from openai import OpenAI

from config import settings
from scripts import worker
from src.application import paper_workflow, study_workflow
from src.auth_service import create_user
from src.card_pipeline import generate_literature_card
from src.db import get_db_connection, get_paper_chunks
from src.embedding_client import EmbeddingClient
from src.errors import AppError
from src.job_service import cancel_job, get_job
from src.literature_card_service import ensure_default_card_library, list_literature_cards
from src.llm_client import DEEPSEEK_CALL_FAILED_MESSAGE, LLMClient
from src.markdown_translator import translate_chunk_with_retry, translate_markdown_to_chinese
from src.mineru_client import MinerUClient
from src.paper_service import delete_team_papers, get_accessible_paper
from src.reading_service import question_history, search_evidence
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.published import checked_hits
from src.team_service import ensure_user_workspace
from src.vector_cleanup import clean_deleted_vectors
from src.vector_snapshots import published_snapshot
from src.vector_store import VectorStore, _legacy_name, local_chroma


class ModelTransport:
    def __init__(self):
        self.chats = 0
        self.embeddings = 0
        self.mode = "qa"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            self.embeddings += 1
            values = []
            for i, text in enumerate(payload["input"]):
                hit = "marigold" in text.lower()
                values.append(
                    {"object": "embedding", "embedding": [float(hit), float(not hit), 0.01], "index": i}
                )
            return httpx.Response(
                200, json={"object": "list", "model": payload["model"], "data": values[::-1]}
            )
        assert request.url.path == "/v1/chat/completions"
        self.chats += 1
        prompt = payload["messages"][-1]["content"]
        if self.mode == "translation":
            text = prompt.split("\n---\n", 1)[1].rsplit("\n---", 1)[0]
            content = text.replace("Results", "结果").replace("Abstract", "摘要").replace("Text", "正文")
        elif self.mode == "card":
            assert "Marigold" in prompt
            content = "# 文献卡片\n\n## 论文标题\nLocal study\n\n## 作者\nLab"
        else:
            assert "91 percent" in prompt and "片段1" in prompt
            content = "Marigold 的召回率是 91% [片段1]。"
        return httpx.Response(
            200,
            json={
                "id": "local",
                "object": "chat.completion",
                "created": 1,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
        )


def must_fail(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (AppError, ValueError):
        return
    raise AssertionError(f"{fn.__name__} silently accepted bad data")


def check_mineru_format(root: Path) -> None:
    """Use a local in-memory response archive. No token or actual service call."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("result/full.md", "## Method\n\nText")
        z.writestr("result/content_list.json", json.dumps([{"type": "text", "text": "Text", "page_idx": 0}]))
    pdf = root / "source.pdf"
    pdf.write_bytes(sample_pdf())
    session = MagicMock(spec=requests.Session)
    upload_url = "https://upload.invalid/file"
    session.post.return_value.json.return_value = {
        "code": 0,
        "data": {"batch_id": "job", "file_urls": [upload_url]},
    }
    session.put.return_value.status_code = 200
    file = {"data_id": "source", "state": "done", "full_zip_url": "https://example.invalid/full.zip"}
    result = {"code": 0, "data": {"extract_result": [file]}}
    batch = MagicMock()
    batch.json.return_value = result
    data = MagicMock()
    data.iter_content.return_value = [archive.getvalue()]
    session.get.side_effect = [batch, data]
    with patch("src.mineru_client.requests.Session", return_value=session):
        miner = MinerUClient()
        miner.api_token = secrets.token_urlsafe()
        output = miner.pdf_to_markdown(pdf, "source")
        session.close.assert_called_once()
        assert output["markdown"].endswith("Text") and output["content_list"][0]["page_idx"] == 0
        assert not output["images"] and Path(output["markdown_path"]).is_file()
        assert session.put.call_args.args[0] == upload_url
        assert "Authorization" not in session.get.call_args.kwargs["headers"]
        assert miner.pick_file_result(result, "paper.pdf", "source") == file
        must_fail(miner.pick_file_result, result, "paper.pdf", "different")
        must_fail(miner.download_bytes, "file:result.zip", 1)
        session.post.return_value.json.return_value = {
            "code": 0,
            "data": {"batch_id": "job", "file_urls": "wrong"},
        }
        must_fail(miner.pdf_to_markdown, pdf, "source")
        assert session.close.call_count == 2
        session.put.assert_called_once()
    # A caller-provided connection is owned by the caller, even on failure.
    borrowed = MinerUClient(session=session)
    borrowed.api_token = secrets.token_urlsafe()
    must_fail(borrowed.pdf_to_markdown, pdf, "source")
    assert session.close.call_count == 2


def provider_roundtrip(transport: ModelTransport) -> None:
    account = create_user("OfflineLab", secrets.token_urlsafe(12))
    uid = account["user_id"]
    scope = ensure_user_workspace(uid)
    team, project = scope["team_id"], scope["project_id"]
    result = paper_workflow.save_uploaded_pdf_to_library(
        file_name="Lab.pdf", file_bytes=sample_pdf(), user_id=uid, team_id=team, project_id=project
    )
    pid = result["paper"]["paper_id"]
    assert worker.run_worker(once=True, job_types=("parse",)) == 1
    assert worker.run_worker(once=True, job_types=("index",)) == 1
    paper = get_accessible_paper(pid, uid)
    assert paper["index_channels"] == "bm25,vector", get_job(result["index_job_id"])["result"]
    assert transport.embeddings > 0
    # No question should be sent to a replacement model for an incompatible
    # snapshot. Model names can differ after the collection prefix limit.
    wrong = VectorStore(EmbeddingClient(model="new-model-" + "x" * 80))
    another = VectorStore(EmbeddingClient(model="new-model-" + "x" * 80 + "-2"))
    assert wrong.collection_name != another.collection_name and len(wrong.collection_name) <= 63
    before = transport.embeddings
    must_fail(wrong.search, pid, "wrong model", published=True)
    assert transport.embeddings == before
    answered = study_workflow.answer_paper_question(pid, "Marigold recall?", user_id=uid)
    assert answered["retrieval_details"]["strategy"] == "hybrid_rrf"
    assert answered["retrieval_details"]["citation_check"]["matched_references"] == 1
    assert "91%" in answered["answer"] and transport.chats == 1
    saved = question_history(uid, pid)[0]
    assert saved["retrieval_details"]["strategy"] == "hybrid_rrf"
    assert saved["retrieval_details"]["context_chunks"] == len(saved["citations"])
    refs = saved["citations"]
    assert any(c.get("bm25_score") is not None and "bm25" in c["source_ranks"] for c in refs)
    assert any(c.get("vector_distance") is not None and "vector" in c["source_ranks"] for c in refs)
    assert any("Marigold" in ref["text_preview"] for ref in refs)
    assert all(ref["chunk_id"].startswith(pid) for ref in refs)
    chunks = get_paper_chunks(pid)
    must_fail(checked_hits, pid, [dict(chunks[0], text="stale")])

    transport.mode = "translation"
    source = Path(paper["markdown_path"])
    original = source.read_bytes()
    target = source.with_suffix(".zh.md")
    jid = study_workflow.queue_markdown_translation(
        pid, user_id=uid, input_md_path=source, output_md_path=target
    )
    assert worker.run_worker(once=True, job_types=("translate",)) == 1
    assert get_job(jid)["status"] == "succeeded"
    assert source.read_bytes() == original and "结果" in target.read_text(encoding="utf-8")
    assert get_accessible_paper(pid, uid)["translated_markdown_path"] == str(target.resolve())
    payload = "Text with $x^2$ and [one](https://example.invalid/abc) and " + chr(96) + "x" + chr(96)
    assert translate_chunk_with_retry(LLMClient(), payload, "test", 1) == payload.replace("Text", "正文")
    previous = target.read_bytes()
    with patch.object(LLMClient, "generate", return_value=DEEPSEEK_CALL_FAILED_MESSAGE):
        must_fail(translate_markdown_to_chinese, str(source), str(target), force=True)
        must_fail(generate_literature_card, pid)
    with patch.object(LLMClient, "generate", return_value="missing formula"):
        must_fail(translate_chunk_with_retry, LLMClient(), payload, "test", 1, retries=0)
    assert previous == target.read_bytes()
    must_fail(translate_markdown_to_chinese, str(source), str(source))
    publish = worker.publish_result

    def cancel_at_publication(job, result):
        assert list(target.parent.glob(".pm-*.tmp"))
        assert cancel_job(uid, job["job_id"])
        publish(job, result)

    replace_id = study_workflow.queue_markdown_translation(
        pid, user_id=uid, input_md_path=source, output_md_path=target, force=True
    )
    with (
        patch.object(worker, "publish_result", side_effect=cancel_at_publication),
        patch.object(
            LLMClient,
            "generate",
            side_effect=lambda prompt, **_: (
                "这段译文不能覆盖已有结果。\n" + prompt.split("\n---\n", 1)[1].rsplit("\n---", 1)[0]
            ),
        ),
    ):
        assert worker.run_worker(once=True, job_types=("translate",)) == 1
    assert get_job(replace_id)["status"] == "canceled"
    assert get_accessible_paper(pid, uid)["translation_status"] == "succeeded"
    assert target.read_bytes() == previous and not list(target.parent.glob(".pm-*.tmp"))

    transport.mode = "card"
    lib = ensure_default_card_library(uid, team)
    card_job = study_workflow.queue_literature_card_generation(pid, user_id=uid, library_id=lib["library_id"])
    assert worker.run_worker(once=True, job_types=("card",)) == 1
    assert get_job(card_job)["status"] == "succeeded"
    assert list_literature_cards(viewer_id=uid, team_id=team)[0]["title"] == "Local study"

    # Cancel between completing the Chroma write and committing the job.
    # Neither a concurrent reader nor the deferred cleanup may see a partial build.
    original_snapshot = published_snapshot(pid)
    assert original_snapshot != pid
    staged = []

    def cancel_index(job, result):
        staged.append(result["_vector_snapshot"])
        assert original_snapshot != staged[0] and published_snapshot(pid) == original_snapshot
        assert clean_deleted_vectors() == 0
        with local_chroma() as client:
            collection = client.get_collection(VectorStore().collection_name)
            for key in [original_snapshot, staged[0]]:
                assert len(collection.get(where={"paper_id": key}, include=[])["ids"]) == len(chunks)
        assert cancel_job(uid, job["job_id"])
        publish(job, result)

    canceled = paper_workflow.queue_index_build_for_paper(pid, user_id=uid)["job_id"]
    with patch.object(worker, "publish_result", side_effect=cancel_index):
        assert worker.run_worker(once=True, job_types=("index",)) == 1
    assert get_job(canceled)["status"] == "canceled" and published_snapshot(pid) == original_snapshot
    assert clean_deleted_vectors() == 1
    with local_chroma() as client:
        collection = client.get_collection(VectorStore().collection_name)
        assert not collection.get(where={"paper_id": staged[0]}, include=[])["ids"]
        assert collection.count() == len(chunks)
    assert HybridRetriever().retrieve(pid, "Marigold")["strategy"] == "hybrid_rrf"

    # An index rebuild that loses one provider must not fall back to an old copy of that provider.
    with (
        patch.object(VectorStore, "add_chunks", side_effect=RuntimeError("simulated service failure")),
        patch.object(worker.logger, "exception") as logged,
    ):
        paper_workflow.queue_index_build_for_paper(pid, user_id=uid)
        assert worker.run_worker(once=True, job_types=("index",)) == 1
        logged.assert_called_once()
    assert get_accessible_paper(pid, uid)["index_channels"] == "bm25"
    count = transport.embeddings
    assert HybridRetriever().retrieve(pid, "Marigold")["strategy"] == "bm25_fallback"
    assert transport.embeddings == count
    with (
        patch.object(worker.BM25Store, "build_index", side_effect=RuntimeError("simulated storage failure")),
        patch.object(worker.logger, "exception") as logged,
    ):
        paper_workflow.queue_index_build_for_paper(pid, user_id=uid)
        assert worker.run_worker(once=True, job_types=("index",)) == 1
        logged.assert_called_once()
    assert get_accessible_paper(pid, uid)["index_channels"] == "vector"
    assert published_snapshot(pid) not in {original_snapshot, staged[0], pid}
    assert clean_deleted_vectors() == 1
    with local_chroma() as client:
        collection = client.get_collection(VectorStore().collection_name)
        assert not collection.get(where={"paper_id": original_snapshot}, include=[])["ids"]
    with patch("src.reading_service.BM25Store.search", side_effect=AssertionError("Unpublished index")):
        local = search_evidence(uid, pid, "Marigold")
        assert local[0]["retrieval_source"] == "literal" and local[0]["page_num"] == 2
    assert HybridRetriever().retrieve(pid, "Marigold")["strategy"] == "vector_fallback"

    store = VectorStore()
    assert len(chunks) > 1 and store.add_chunks(chunks[:1]) == 1
    assert len(store.search(pid, "Marigold")) == 1
    with local_chroma() as client:
        client.get_or_create_collection(name="unrelated").upsert(
            ids=["untouched"], embeddings=[[1.0, 0.0]], metadatas=[{"paper_id": pid}]
        )
    # Simulate an upgraded installation with a pre-snapshot collection.
    legacy = VectorStore(collection_name=_legacy_name(store.embedding_client))
    assert legacy.collection_name != store.collection_name
    assert legacy.add_chunks([{**chunks[0], "paper_id": "legacy-paper"}]) == 1
    matches = store.search("legacy-paper", "Marigold", published=True)
    assert len(matches) == 1 and matches[0]["paper_id"] == "legacy-paper"
    assert delete_team_papers(uid, team, [pid])["deleted"] == 1
    with get_db_connection() as conn:
        assert conn.execute("SELECT count(*) FROM pending_vector_deletes").fetchone()[0] == 1
    assert clean_deleted_vectors() == 1 and clean_deleted_vectors() == 0
    with local_chroma() as client:
        assert client.get_collection(store.collection_name).count() == 0
        assert client.get_collection("unrelated").count() == 1
        assert client.get_collection(legacy.collection_name).count() == 1


def main() -> None:
    root = Path(sys.argv[1])
    assert root.is_absolute() and root.name.startswith("pm-test-") and settings.offline
    assert settings.data_dir.resolve() == root / "data" and settings.db_path.is_relative_to(root)
    check_mineru_format(root)
    defaults = dict(
        embedding_provider="openai",
        embedding_api_key=secrets.token_hex(10),
        translation_enabled=True,
        deepseek_api_key=secrets.token_hex(10),
        external_api_max_attempts=1,
        rerank_enabled=False,
    )
    for name, value in defaults.items():
        object.__setattr__(settings, name, value)
    transport = ModelTransport()
    clients = []

    def new_client():
        client = httpx.Client(transport=httpx.MockTransport(transport))
        clients.append(client)
        return OpenAI(
            base_url="https://model.invalid/v1",
            api_key=secrets.token_hex(10),
            http_client=client,
            max_retries=0,
        )

    with (
        patch.object(LLMClient, "_create_client", side_effect=new_client),
        patch.object(EmbeddingClient, "_create_openai_client", side_effect=new_client),
    ):
        provider_roundtrip(transport)
    assert clients and all(client.is_closed for client in clients)
    print("Chroma, SDK adapter, hybrid QA, publishing, failure fallback and deletion checks passed")
