"""An unavailable index still permits local reading. Stale questions must not persist."""

from unittest.mock import patch

from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()

from scripts import worker
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.application.study_workflow import answer_paper_question
from src.auth_service import create_user, get_user_by_id
from src.db import transaction
from src.errors import AppError, ErrorCode
from src.external_call import before_request
from src.llm_client import LLMClient
from src.reading_service import find_in_document, question_history
from src.retrieval.bm25_store import BM25Store
from src.team_service import ensure_user_workspace


def main() -> None:
    uid = create_user("offline-view", "test-operator")["user_id"]
    ws = ensure_user_workspace(uid)
    other = create_user("another-reader", "test-operator")["user_id"]
    upload = save_uploaded_pdf_to_library(
        file_name="Evidence.pdf",
        file_bytes=sample_pdf("Rate = 17%_quality"),
        user_id=uid,
        team_id=ws["team_id"],
        project_id=ws["project_id"],
    )
    pid = upload["paper"]["paper_id"]
    assert worker.run_worker(once=True) == 1
    local = find_in_document(uid, pid, "MARIGOLD")
    assert local.method == "literal" and local.message and local.rows[0]["page_num"] == 2
    assert worker.run_worker(once=True) == 1
    assert find_in_document(uid, pid, "Marigold").method == "bm25"
    with patch.object(BM25Store, "search", side_effect=AssertionError("Unexpected keyword lookup")):
        assert len(find_in_document(uid, pid, "%_", exact=True).rows) == 1
        assert not find_in_document(uid, pid, "%17%", exact=True).rows
        assert not find_in_document(uid, pid, "marigold recall", exact=True).rows
        assert find_in_document(uid, pid, "91 PeRcEnT", exact=True).rows[0]["page_num"] == 2
        try:
            find_in_document(other, pid, "Marigold", exact=True)
        except PermissionError:
            pass
        else:
            raise AssertionError("Private project text disclosed")
    with patch.object(BM25Store, "search", side_effect=AppError(ErrorCode.BM25_INDEX_MISSING)):
        matches = find_in_document(uid, pid, "Marigold")
        assert "重建索引" in matches.message and matches.rows[0]["page_num"] == 2
    wrong = dict(local.rows[0], text="Unpublished")
    with patch.object(BM25Store, "search", return_value=[wrong]):
        result = find_in_document(uid, pid, "Marigold")
        assert "不一致" in result.message and "Unpublished" not in str(result.rows)

    def ask():
        version = get_user_by_id(uid)["session_version"]
        return answer_paper_question(pid, "What is Marigold recall?", user_id=uid, session_version=version)

    def changed_during_generation(_prompt):
        with transaction() as db:
            db.execute("UPDATE papers SET library_revision=library_revision+1 WHERE paper_id=?", (pid,))
        return "Stale answer [片段1]"

    def expired_during_generation(_prompt):
        with transaction() as db:
            db.execute("UPDATE users SET session_version=session_version+1 WHERE user_id=?", (uid,))
        before_request()
        raise AssertionError("A new model request after sign-out was allowed")

    for action, expected in (
        (changed_during_generation, ValueError),
        (expired_during_generation, PermissionError),
    ):
        with patch.object(LLMClient, "generate", side_effect=action) as generate:
            try:
                ask()
            except expected:
                pass
            else:
                raise AssertionError("Outdated answer was accepted")
            generate.assert_called_once()
        assert not question_history(uid, pid)
    with patch.object(LLMClient, "generate", return_value="Fresh answer [片段1]"):
        assert ask()["qa_id"] is not None
    assert len(question_history(uid, pid)) == 1
    print("Literal matching before indexing, missing or stale BM25 and in-flight QA state changes passed")


if __name__ == "__main__":
    main()
