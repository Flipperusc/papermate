"""Isolation, paper ownership, login recovery and safe file cleanup, without live data."""

from __future__ import annotations

import csv
import io
import logging
import os
import secrets
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from test_support import sample_pdf, use_test_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runtime = use_test_runtime()

from config import settings
from scripts import cleanup_runtime_data as cleanup
from scripts import worker
from src import auth_service as auth
from src import feedback_service as feedback
from src import literature_card_service as cards
from src import reading_service as reading
from src import team_service as teams
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.card_catalog import CardCatalog
from src.card_formats import CARD_FIELD_LABELS, EXPORT_FORMATS, UNKNOWN_VALUE, format_cards
from src.db import get_db_connection, save_qa_log
from src.document_assets import (
    available_images,
    download_image,
    download_markdown,
    download_pdf,
    find_pdf_pages,
    paper_file,
    pdf_page,
    pdf_text,
)
from src.embedding_client import redact_url
from src.files import atomic_writer, paper_output_path, paper_upload_path
from src.job_service import cancel_job, card_task_status, enqueue_job, paper_task_states, retry_job
from src.logger import redact_secrets
from src.paper_service import (
    delete_paper_files,
    delete_team_papers,
    get_accessible_paper,
    list_accessible_papers,
    paper_access_snapshot,
)
from src.reader_preferences import ReaderPreferences, reader_preferences, save_preferences
from src.reading_tags import list_reading_tags


def rejects(error, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"{function.__name__} accepted an invalid operation")


def accounts() -> int:
    initial = secrets.token_urlsafe(16)
    changed = secrets.token_urlsafe(16)
    code = secrets.token_urlsafe(16)
    with patch.object(auth, "settings", allow_registration=False):
        rejects(PermissionError, auth.create_user, "Closed", initial)
    with patch.object(auth, "settings", allow_registration=True, registration_code=code):
        rejects(ValueError, auth.create_user, "Alice", initial)
        owner = auth.create_user("Alice", initial, registration_code=code)["user_id"]
    rejects(ValueError, auth.create_user, "alice", changed)
    for _ in range(5):
        assert auth.authenticate_user("Alice", changed) is None
    assert auth.authenticate_user("Alice", initial) is None
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE users SET locked_until = datetime('now','-1 second') WHERE user_id = ?", (owner,)
        )
        assert initial not in conn.execute("SELECT password_hash FROM users").fetchone()[0]
    session = auth.authenticate_user("alice", initial)
    rejects(ValueError, auth.change_password, owner, changed, initial)
    auth.change_password(owner, initial, changed)
    assert auth.get_user_by_id(owner)["session_version"] > session["session_version"]
    assert auth.authenticate_user("alice", initial) is None
    assert auth.authenticate_user("alice", changed)["user_id"] == owner
    with patch.dict(os.environ, {"PAPERMATE_REGISTRATION_CODE": code}):
        line = redact_secrets(
            f"{code} Authorization: Bearer {initial} https://local.invalid/path?signature={changed}"
        )
        assert not any(value in line for value in (code, initial, changed))
    url = f"https://reader:{initial}@local.invalid/path?x={changed}#part"
    assert redact_url(url) == "https://local.invalid/path"
    assert redact_secrets(url) == "https://[REDACTED]@local.invalid/path?[REDACTED]"
    assert changed not in redact_secrets(f"HTTPS://local.invalid/#s={changed}")
    return owner


def session_controls(owner: int, editor: int, team: int) -> None:
    before = auth.get_user_by_id(owner)["session_version"]
    code = secrets.token_urlsafe(16)
    fn = feedback.verify_review_password
    args = (owner, team, before)
    with patch.object(feedback, "settings", admin_password=""):
        rejects(PermissionError, fn, *args, "")
    with patch.object(feedback, "settings", admin_password=code):
        rejects(PermissionError, fn, editor, team, auth.get_user_by_id(editor)["session_version"], code)
        assert not fn(*args, "incorrect")
        assert fn(*args, code)
        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(lambda _: fn(*args, "incorrect"), range(4)))
        assert outcomes == [False] * 4
        rejects(PermissionError, fn, *args, "incorrect")
        rejects(PermissionError, fn, *args, code)
        with get_db_connection() as conn:
            user = conn.execute(
                "SELECT locked_until,review_locked_until FROM users WHERE user_id=?", (owner,)
            ).fetchone()
            assert not user["locked_until"] and user["review_locked_until"]
            conn.execute(
                "UPDATE users SET review_locked_until=datetime('now','-1 second') WHERE user_id=?", (owner,)
            )
        assert fn(*args, code)
        auth.revoke_sessions(owner, session_version=before)
        rejects(PermissionError, auth.revoke_sessions, owner, session_version=before)
        rejects(PermissionError, fn, *args, code)
        assert fn(owner, team, before + 1, code)
        assert auth.get_user_by_id(owner)["session_version"] == before + 1


def notebook(paper_id: str, owner: int, editor: int, team: int) -> None:
    rejects(ValueError, ReaderPreferences, tone="arbitrary")
    choice = ReaderPreferences("large", "sans", "warm", "paragraph")
    save_preferences(editor, choice)
    assert reader_preferences(editor) == choice and reader_preferences(owner) == ReaderPreferences()
    save_preferences(editor, ReaderPreferences())
    assert reader_preferences(editor) == ReaderPreferences()
    reading.record_open(editor, paper_id)
    reading.set_favorite(editor, paper_id, True)
    value = "Review 50%_of cases"
    labels = [" 待复现 ", "ＲＡＧ", "rag", "Über", "研发 & 复盘", "相似度%_"]
    canonical = ["待复现", "ＲＡＧ", "Über", "研发 & 复盘", "相似度%_"]
    for invalid in ([" "], ["x" * 25], ["line\x00"], [str(i) for i in range(13)]):
        rejects(
            ValueError,
            reading.save_reading_notes,
            editor,
            paper_id,
            "reading",
            value,
            revision=0,
            tags=invalid,
        )
    assert reading.save_reading_notes(editor, paper_id, "reading", value, revision=0, tags=labels) == 1
    rejects(ValueError, reading.save_reading_notes, editor, paper_id, "reading", "stale", revision=0, tags=[])
    assert reading.reading_state(editor, paper_id)["tags"] == canonical
    assert set(list_reading_tags(editor, team)) == set(canonical)
    assert not list_reading_tags(editor, team, 99999)
    assert not list_reading_tags(owner, team)
    assert list_accessible_papers(editor, team, tag="RaG")[0]["tags"] == canonical
    assert list_accessible_papers(editor, team, search_query="ÜBER")[0]["tags"] == canonical
    assert list_accessible_papers(editor, team, tag="相似度%_")[0]["tags"] == canonical
    assert not list_accessible_papers(editor, team, tag="相似度")
    assert not list_accessible_papers(owner, team, tag="待复现")
    assert not list_accessible_papers(owner, team, search_query="待复现")
    assert "待复现" in reading.export_notebook(editor, paper_id)
    assert "待复现" not in reading.export_notebook(owner, paper_id)
    rejects(ValueError, reading.save_reading_notes, editor, paper_id, "finished", "conflict", revision=0)
    assert reading.reading_state(editor, paper_id)["notes"] == value
    assert reading.reading_state(owner, paper_id)["notes"] == ""
    assert not list_accessible_papers(owner, team, favorite_only=True)
    assert not list_accessible_papers(owner, team, search_query="%_")
    found = list_accessible_papers(
        editor, team, favorite_only=True, search_query="%_", summary=True, include_total=True
    )
    assert found[0]["result_count"] == 1 and "images_json" not in found[0]
    first = list_accessible_papers(owner, team, search_query="marigold", search_body=True, summary=True)[0]
    assert first["body_hit"]["match"] == "Marigold" and first["body_hit"]["page_num"] == 2
    assert first["body_hit"]["chunk_id"].startswith(paper_id) and "save_path" not in first
    assert not list_accessible_papers(owner, team, search_query="%_", search_body=True)
    reading.set_pdf_bookmark(editor, paper_id, 2)
    assert reading.reading_state(editor, paper_id)["pdf_bookmark"] == 2
    assert reading.reading_state(editor, paper_id)["revision"] == 1
    assert reading.reading_state(owner, paper_id)["pdf_bookmark"] is None
    assert list_accessible_papers(editor, team)[0]["pdf_bookmark"] == 2
    rejects(ValueError, reading.set_pdf_bookmark, editor, paper_id, 3)
    rejects(ValueError, reading.set_pdf_bookmark, editor, paper_id, -1)
    assert "PDF 书签 · 第 2 页" in reading.export_notebook(editor, paper_id)
    reading.set_pdf_bookmark(editor, paper_id, None)
    assert reading.reading_state(editor, paper_id)["pdf_bookmark"] is None
    assert not list_accessible_papers(owner, team, search_query="Marigold")
    assert reading.search_evidence(editor, paper_id, "marigold")[0]["page_num"] == 2

    citation = {"citation_id": 1, "page_num": 2, "text_preview": "Marigold", "section_title": "Results"}
    metrics = {"strategy": "hybrid_rrf", "vector_hits": 3, "bm25_hits": 4, "context_chunks": 1}
    qid = save_qa_log(
        paper_id,
        "What?",
        "91 percent.",
        user_id=editor,
        citations=[dict(citation, images_json="secret path", tables_json="full table")],
        retrieval_details=dict(
            metrics, vector_error_message="provider error", retrieved_chunks=["full text"]
        ),
    )
    history = reading.question_history(editor, paper_id)[0]
    assert history["citations"] == [citation] and history["retrieval_details"] == metrics
    with get_db_connection() as conn:
        raw = conn.execute(
            "SELECT citations_json, retrieval_json FROM qa_logs WHERE qa_log_id=?", (qid,)
        ).fetchone()
        assert "secret path" not in raw[0] and "full table" not in raw[0]
        assert "provider error" not in raw[1] and "full text" not in raw[1]
    assert not feedback.feedback_evidence(owner, team, qid)
    assert not reading.question_history(owner, paper_id)
    assert value not in reading.export_notebook(owner, paper_id)
    assert "第 2 页" in reading.export_notebook(editor, paper_id)
    rejects(PermissionError, feedback.save_feedback, paper_id, "", "", "不准确", qa_log_id=qid, user_id=owner)

    def vote(_index):
        return feedback.save_feedback(
            paper_id, "ignore", "ignore", "不准确", "check", qa_log_id=qid, user_id=editor
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        replies = list(pool.map(vote, range(5)))
    saved = replies[0]
    assert all(result == saved for result in replies)
    assert len(feedback.list_bad_cases(owner, team)) == len(feedback.list_feedback_records(owner, team)) == 1
    cid = saved["bad_case_id"]
    rejects(PermissionError, feedback.list_bad_cases, editor, team)
    rejects(PermissionError, feedback.list_feedback_records, editor, team)
    rejects(PermissionError, feedback.update_bad_case, editor, team, cid, "resolved", "done")
    rejects(ValueError, feedback.update_bad_case, owner, team, cid, "resolved", " ")
    feedback.update_bad_case(owner, team, cid, "resolved", "confirmed")
    record = feedback.list_bad_cases(owner, team)[0]
    assert record["answer"] == "91 percent." and record["status"] == "resolved"
    assert record["feedback_id"] == saved["feedback_id"]
    assert feedback.feedback_evidence(owner, team, saved["feedback_id"]) == {
        "citations": [citation],
        "retrieval_details": metrics,
    }
    rejects(PermissionError, feedback.feedback_evidence, editor, team, saved["feedback_id"])
    assert not feedback.feedback_evidence(owner, team, saved["feedback_id"] + 1)
    assert feedback.list_feedback_records(owner, team)[0]["question"] == "What?"
    assert feedback.save_feedback(paper_id, "", "", "不准确", "retry", qa_log_id=qid, user_id=editor) == saved
    assert len(feedback.list_feedback_records(owner, team)) == 1
    assert reading.question_history(editor, paper_id)[0]["review_status"] == "resolved"
    assert "solution" not in reading.question_history(editor, paper_id)[0]
    assert not feedback.list_bad_cases(owner, team, status="open")
    assert feedback.list_bad_cases(owner, team, query="Confirmed", status="resolved")[0]["bad_case_id"] == cid
    assert not reading.question_history(editor, paper_id, query="%_")
    for number in range(33):
        other = save_qa_log(paper_id, f"Other review {number}", "Evidence", user_id=editor)
        feedback.save_feedback(paper_id, "", "", "不准确", f"group {number}", qa_log_id=other, user_id=editor)
    assert reading.question_history(editor, paper_id, offset=33, limit=1)[0]["qa_log_id"] == qid
    assert reading.question_history(editor, paper_id, query="PERCENT", limit=1)[0]["qa_log_id"] == qid
    assert not reading.question_history(owner, paper_id, query="PERCENT")
    assert feedback.list_feedback_records(owner, team, offset=33, limit=1)[0]["qa_log_id"] == qid
    assert feedback.list_feedback_records(owner, team, query="WHAT?", limit=1)[0]["qa_log_id"] == qid
    assert feedback.list_bad_cases(owner, team, status="resolved", limit=1)[0]["bad_case_id"] == cid
    assert len(feedback.list_bad_cases(owner, team, status="open", offset=31)) == 2


def bibliography() -> None:
    data = {
        "card_id": 12,
        "title": "A & B: 20%_{x}",
        "authors": "Wang, Wei；张三 and Lin",
        "year": "2026",
        "research_field": UNKNOWN_VALUE,
        "research_question": "\t=3+5",
        "method_summary": "@value",
        "datasets": 'a,b\n"中文"',
    }
    exported = format_cards([data], "CSV")
    assert exported.startswith("\ufeff")
    header, record = list(csv.reader(io.StringIO(exported[1:])))
    assert header == list(CARD_FIELD_LABELS.values())
    assert record == [data["title"], data["authors"], "2026", "", "'=3+5", "'@value", data["datasets"]]
    bib = format_cards([data], "BibTeX")
    assert bib.startswith("@misc{PaperMate12,")
    assert r"title = {A \& B: 20\%\_\{x\}}" in bib
    assert "author = {Wang, Wei and 张三 and Lin}" in bib
    assert "year = {2026}" in bib and "keywords" not in bib
    ris = format_cards([data], "RIS")
    assert ris.startswith("TY  - GEN\r\nID  - PaperMate12\r\nTI  - A & B: 20%_{x}\r\n")
    assert ris.endswith("AU  - Wang, Wei\r\nAU  - 张三\r\nAU  - Lin\r\nPY  - 2026\r\nER  - \r\n")
    missing = dict(data, authors=UNKNOWN_VALUE, year="Spring 2026")
    assert "author =" not in format_cards([missing], "BibTeX")
    assert "PY  -" not in format_cards([missing], "RIS")
    rejects(ValueError, format_cards, [data], "other")


def visibility(paper_id: str, owner: int, editor: int, team: int, project: int) -> None:
    lib = cards.ensure_default_card_library(owner, team)["library_id"]
    card_task = enqueue_job("card", owner, team, project, paper_id, {"library_id": lib})
    assert paper_task_states(owner, team, paper_id)["card"]["job_id"] == card_task
    assert "card" not in paper_task_states(editor, team, paper_id)
    assert card_task_status(owner, team, paper_id, lib) == "queued"
    assert card_task_status(editor, team, paper_id, lib) is None
    rejects(PermissionError, cancel_job, editor, card_task)
    assert cancel_job(owner, card_task)
    rejects(PermissionError, retry_job, editor, card_task)
    source = cards.build_card_markdown({"title": "First", "method_summary": "A sketch"})
    card_id = cards.save_literature_card(paper_id, source, owner, lib, team, project)
    assert not cards.list_literature_cards(viewer_id=editor, team_id=team)
    rejects(ValueError, cards.save_literature_card, paper_id, source, editor, lib, team, project)
    rejects(PermissionError, cards.set_library_visibility, editor, team, lib, True)
    cards.set_library_visibility(owner, team, lib, True)
    assert cards.list_literature_cards(viewer_id=editor, team_id=team)[0]["title"] == "First"
    assert cards.delete_literature_cards([card_id], editor, team) == 0
    assert not cards.get_literature_card(card_id, editor, team)
    assert cards.get_literature_card(card_id, owner, team)["title"] == "First"
    catalog = CardCatalog(editor, team, project)
    assert catalog.details(card_id)[0]["library_visibility"] == "team"
    assert "A sketch" in catalog.export(card_id) and "A sketch" in catalog.export()
    assert not CardCatalog(editor, team, project + 99).details(card_id)
    for i in range(22):
        source = cards.build_card_markdown(
            {
                "title": f"Study {i:02}",
                "year": str(2000 + i),
                "research_field": "NLP",
                "research_question": "Über" if i == 1 else "Data",
            }
        )
        cards.save_literature_card(paper_id, source, owner, lib, team, project)
    assert len(catalog.options()["libraries"]) == 1
    rows, total, page = catalog.page(0)
    assert len(rows) == 20 and total == 23 and page == 0
    assert all("markdown" not in row for row in rows)
    rows, total, page = catalog.page(focus=card_id)
    assert page == 1 and len(rows) == 3 and rows[-1]["card_id"] == card_id
    assert CardCatalog(editor, team, project, order="title").page()[0][0]["title"] == "First"
    filtered = CardCatalog(editor, team, project, search="ÜBER", year="2001", field="NLP")
    assert filtered.page(400)[1:] == (1, 0)
    for kind in EXPORT_FORMATS:
        output = filtered.export(kind=kind)
        assert "Study 01" in output and "Study 21" not in output
        complete = catalog.export(kind=kind)
        assert complete.count("Study ") == 22 and "First" in complete
    assert catalog.export(kind="RIS").count("TY  - GEN") == 23
    assert catalog.export(kind="BibTeX").count("@misc{PaperMate") == 23
    assert len(list(csv.reader(io.StringIO(catalog.export(kind="CSV"))))) == 24
    assert not CardCatalog(editor, team, project, search="%_").page()[0]
    cards.set_library_visibility(owner, team, lib, False)
    assert not catalog.options() and not catalog.page()[0] and not catalog.details(card_id)
    rejects(PermissionError, catalog.export, card_id)
    for kind in EXPORT_FORMATS:
        rejects(PermissionError, catalog.export, kind=kind)
    assert not cards.list_literature_cards(viewer_id=editor, team_id=team)


def age(path: Path) -> None:
    old = time.time() - cleanup.GRACE_PERIOD - 120
    os.utime(path, (old, old))


def storage(paper: dict) -> None:
    pid = paper["paper_id"]
    source, text = Path(paper["save_path"]), Path(paper["markdown_path"])
    assert source.is_file() and text.is_file()
    assert "## 3 Results" in text.read_text(encoding="utf-8")
    original = source.read_bytes()
    preview, count = pdf_page(paper, 2)
    assert count == 2 and pdf_page(paper, 2, highlight="Marigold")[0] != preview
    assert pdf_page(paper, 2, highlight="nonexistentword")[0] == preview
    rotated = pdf_page(paper, 2, rotation=90)[0]
    assert int.from_bytes(rotated[16:20], "big") > int.from_bytes(rotated[20:24], "big")
    assert int.from_bytes(preview[16:20], "big") < int.from_bytes(preview[20:24], "big")
    assert source.read_bytes() == original and "Marigold" in pdf_text(paper, 2)
    first = find_pdf_pages(paper, "  marigold  ", limit=1)
    assert not first.pages and first.through == 1 and first.total == 2
    second = find_pdf_pages(paper, first.query, start=2)
    assert second.pages == (2,) and second.through == 2
    assert find_pdf_pages(paper, "the").pages == (1, 2)
    rejects(ValueError, find_pdf_pages, paper, " ")
    rejects(ValueError, find_pdf_pages, paper, "z" * 121)
    rejects(ValueError, find_pdf_pages, paper, "the", start=3)
    rejects(ValueError, pdf_page, paper, 2, rotation=40)
    rejects(ValueError, pdf_text, paper, 0)
    rejects(ValueError, pdf_page, paper, 3)
    rejects(ValueError, paper_upload_path, source, "different")
    rejects(ValueError, paper_output_path, text, "different")
    rejects(ValueError, paper_file, dict(paper, save_path=settings.db_path), "save_path")
    assert not available_images(dict(paper, images_json=[{"path": str(settings.db_path)}]))
    bad = {"paper_id": "different", "save_path": str(settings.db_path), "markdown_path": str(text)}
    assert delete_paper_files(bad)
    assert settings.db_path.is_file() and text.is_file()
    assert delete_paper_files(dict(bad, paper_id=".."))
    old = text.read_bytes()
    try:
        with atomic_writer(text) as stream:
            stream.write("partial file")
            raise RuntimeError("cancel")
    except RuntimeError:
        pass
    assert text.read_bytes() == old and not list(text.parent.glob("*.tmp"))
    unknown = settings.upload_dir / "thesis.pdf"
    unknown.write_bytes(b"private")
    orphan = settings.upload_dir / f"{uuid4().hex}_test.pdf"
    orphan.write_bytes(b"old")
    staged = settings.upload_dir / f"{uuid4().hex}.pdf"
    staged.write_bytes(b"staging")
    for path in (source, unknown, orphan):
        age(path)
    broken = settings.data_dir / "absent.db"
    rejects(ValueError, cleanup.load_paper_ids, broken)
    assert not broken.exists()
    broken.write_bytes(b"not a db")
    rejects(sqlite3.DatabaseError, cleanup.load_paper_ids, broken)
    with patch.object(cleanup, "PROJECT_ROOT", Path(runtime.name)):
        plan = cleanup.collect_cleanup_items()
        assert [item.path for item in plan] == [orphan]
        orphan.write_bytes(b"newer")
        rejects(ValueError, cleanup.apply_cleanup, plan)
        assert orphan.is_file()
        age(orphan)
        assert cleanup.apply_cleanup(cleanup.collect_cleanup_items()) == 1
        assert not orphan.exists()
        assert all(path.is_file() for path in (settings.db_path, source, unknown, staged, text))
    assert settings.markdown_dir / pid in text.parents


def main() -> None:
    assert settings.db_path.is_relative_to(Path(runtime.name))
    bibliography()
    owner = accounts()
    scope = teams.ensure_user_workspace(owner)
    team, project = scope["team_id"], scope["project_id"]
    editor = auth.create_user("Bob", secrets.token_urlsafe(15))["user_id"]
    outsider = auth.create_user("Charlie", secrets.token_urlsafe(15))["user_id"]
    teams.add_team_member_by_username(owner, team, "Bob", "editor")
    session_controls(owner, editor, team)
    document = sample_pdf()
    result = save_uploaded_pdf_to_library(
        file_name="Test.pdf", file_bytes=document, user_id=owner, team_id=team, project_id=project
    )
    pid = result["paper"]["paper_id"]
    assert not paper_access_snapshot(pid, owner)["page_count"]
    rejects(PermissionError, reading.set_pdf_bookmark, outsider, pid, 1)
    rejects(ValueError, reading.set_pdf_bookmark, owner, pid, 3)
    reading.set_pdf_bookmark(owner, pid, 2)
    assert reading.reading_state(owner, pid)["pdf_bookmark"] == 2
    reading.set_pdf_bookmark(owner, pid, None)
    assert worker.run_worker(once=True) == 1
    assert worker.run_worker(once=True) == 1
    paper = get_accessible_paper(pid, owner)
    assert download_pdf(editor, pid) == document
    rejects(PermissionError, download_pdf, outsider, pid)
    assert b"Marigold" in download_markdown(editor, pid)
    rejects(PermissionError, download_markdown, outsider, pid)
    rejects(PermissionError, download_image, editor, pid, settings.db_path)
    rejects(PermissionError, reading.reading_state, outsider, pid)
    rejects(PermissionError, enqueue_job, "parse", outsider, team, project, pid)
    notebook(pid, owner, editor, team)
    visibility(pid, owner, editor, team, project)
    storage(paper)
    teams.remove_team_member(owner, team, editor)
    assert paper_access_snapshot(pid, editor) is None
    rejects(PermissionError, reading.export_notebook, editor, pid)
    rejects(PermissionError, list_reading_tags, editor, team)
    rejects(PermissionError, save_qa_log, pid, "late question", "late reply", user_id=editor)
    rejects(PermissionError, save_qa_log, pid, "mismatched", "scope", user_id=owner, team_id=team + 100)
    rejects(PermissionError, cards.list_literature_cards, viewer_id=editor, team_id=team)
    rejects(PermissionError, delete_team_papers, editor, team, [pid])
    result = delete_team_papers(owner, team, [pid])
    assert result["deleted"] == 1 and not result["file_errors"]
    assert not Path(paper["save_path"]).exists()
    assert not (settings.markdown_dir / pid).exists()
    assert not (settings.bm25_dir / f"{pid}_payloads.json").exists()
    with get_db_connection() as conn:
        for table in ("chunks", "literature_cards", "jobs", "reading_state", "reading_tags"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
        assert conn.execute("SELECT paper_id FROM qa_logs").fetchone()[0] is None
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    rejects(ValueError, cleanup.load_paper_ids, settings.db_path)
    print("Account, notes, sharing, feedback, isolation and cleanup tests passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
