"""Private project Q&A, transfer, feedback retention and removal races."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from test_support import use_test_runtime

runtime = use_test_runtime()

from src.auth_service import create_user
from src.db import read_snapshot, save_paper_and_chunks, save_qa_log
from src.evaluation import citation_report, matches_source, page_label
from src.export_text import literal_markdown
from src.feedback_service import feedback_evidence, save_feedback, update_bad_case
from src.paper_service import delete_team_papers
from src.project_files import move_papers
from src.question_archive import QuestionArchive
from src.reading_service import export_notebook, question_history, save_reading_notes
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.research_notebook import collect_excerpt, export_excerpts
from src.team_service import (
    add_team_member_by_username,
    create_project,
    ensure_user_workspace,
    remove_team_member,
)

QUOTE = "Marigold 90%_1. Target [1].\n![remote](https://example.invalid/test)<img src='bad'>"


def rejects(error, action, *args, **kwargs):
    try:
        action(*args, **kwargs)
    except error:
        return
    raise AssertionError(action.__name__)


def main():
    owner = create_user("owner", "private-history")["user_id"]
    editor = create_user("editor", "private-history")["user_id"]
    info = ensure_user_workspace(owner)
    team, project = info["team_id"], info["project_id"]
    target = create_project(owner, team, "moved")["project_id"]
    add_team_member_by_username(owner, team, "editor", "editor")
    for i, pid in enumerate(("p1", "p2", "p3"), 1):
        save_paper_and_chunks(
            dict(
                paper_id=pid,
                team_id=team,
                project_id=target if i == 3 else project,
                file_name=f"Name_{i}.pdf",
                save_path="sample",
                file_size_bytes=1,
                total_chars=len(QUOTE),
                owner_user_id=owner,
                page_count=3,
            ),
            [
                dict(
                    chunk_id=pid + "_1",
                    paper_id=pid,
                    chunk_index=1,
                    page_num=3,
                    section_title="Test",
                    text=QUOTE,
                ),
                dict(
                    chunk_id=pid + "_2",
                    paper_id=pid,
                    chunk_index=2,
                    page_num=3,
                    section_title="Other",
                    text="unrelated",
                ),
            ],
        )
    refs = [
        dict(citation_id=1, chunk_id="p1_1", text_preview=QUOTE, page_num="第 3 页", section_title="Evidence")
    ]
    question = "Does 90%_1 appear?"
    answer = "Results [片段1] with 90%_1\n![hidden](https://example.invalid/a)\n<script>text</script>"
    a = save_qa_log("p1", question, answer, user_id=editor, citations=refs)
    b = save_qa_log("p2", question, "Other answer", user_id=editor)
    save_qa_log("p1", "Owner only", "Private", user_id=owner)
    save_qa_log("p3", "Other project", "Private", user_id=editor)
    scope = editor, team, project
    mine = QuestionArchive(*scope)
    for other in (QuestionArchive(owner, team, project), QuestionArchive(editor, team, target)):
        assert len(other.search()) == 1
        rejects(ValueError, other.export, a)
        rejects(ValueError, other.set_starred, a, True)
        rejects(ValueError, other.detail, a)
        rejects(ValueError, other.remove, a, feedback_id=None)
    assert [r["qa_log_id"] for r in mine.search(query="90%_1")] == [b, a]
    assert not mine.search(query="%_2") and not mine.search(query="Other project")
    assert mine.search(query="name_1.PDF")[0]["qa_log_id"] == a
    assert mine.search(limit=1, offset=1)[0]["qa_log_id"] == a
    assert not mine.search(submitted=True)
    assert "citations" not in mine.search()[0]
    mine.set_starred(a, True)
    assert len(mine.search(starred=True)) == 1 and question_history(editor, "p1")[0]["starred"]
    row, chunks = mine.detail(a)
    assert list(chunks) == ["p1_1"] and matches_source(row["citations"][0], chunks["p1_1"])
    assert citation_report(answer, refs + [{"citation_id": "²"}]) == {"matched": [1], "unknown": []}
    assert all(page_label(p) == "第 2 页" for p in [2, "2", "2页", "第 2 页", "第2页"])
    assert literal_markdown("Name_1.pdf") == "Name_1.pdf"
    save_reading_notes(editor, "p1", "reading", "private text", revision=0)
    collect_excerpt(editor, "p1", "p1_1", QUOTE)
    for data in (mine.export(a), export_notebook(editor, "p1"), export_excerpts(*scope)):
        assert literal_markdown("90%_1") in data and "![remote]" not in data and "![hidden]" not in data
        assert "<img" not in data and "<script" not in data
    assert "private text" not in mine.export(a) and "Owner only" not in mine.export(a)
    assert "[片段1] 第 3 页" in mine.export(a)

    def submit(qid):
        return save_feedback("p1", "", "", "引用不支持答案", "sent", qa_log_id=qid, user_id=editor)

    saved = submit(a)
    fid = saved["feedback_id"]
    update_bad_case(owner, team, saved["bad_case_id"], "resolved", "private resolution")
    rejects(ValueError, mine.remove, a, feedback_id=None)
    (review,) = mine.search(starred=True, submitted=True)
    assert review["review_status"] == "resolved" and "solution" not in review
    assert "private resolution" not in mine.export(a)
    mine.remove(a, feedback_id=fid)
    assert not mine.search(starred=True) and not question_history(editor, "p1")
    assert "Results [片段1]" not in export_notebook(editor, "p1")
    assert feedback_evidence(owner, team, fid)["citations"][0]["text_preview"] == QUOTE
    rejects(PermissionError, submit, a)
    rejects(ValueError, mine.export, a)
    rejects(ValueError, mine.set_starred, a, False)

    # Exercise both orders of a simultaneous submit vs private delete.
    for n in range(6):
        qid = save_qa_log("p1", f"Question {n}", "answer", user_id=editor)
        barrier = Barrier(2)

        def race(is_feedback, barrier=barrier, qid=qid):
            barrier.wait(timeout=5)
            try:
                if is_feedback:
                    submit(qid)
                else:
                    mine.remove(qid, feedback_id=None)
                return True
            except (ValueError, PermissionError):
                return False

        with ThreadPoolExecutor(2) as pool:
            assert sum(pool.map(race, [True, False])) == 1
        with read_snapshot() as db:
            assert (
                db.execute("SELECT count(*) FROM qa_logs WHERE qa_log_id=?", (qid,)).fetchone()[0]
                == db.execute("SELECT count(*) FROM feedback WHERE qa_log_id=?", (qid,)).fetchone()[0]
            )
    move_to_trash(owner, team, ["p2"])
    rejects(ValueError, mine.detail, b)
    rejects(ValueError, mine.remove, b, feedback_id=None)
    restore_paper(owner, team, "p2", trashed_papers(owner, team, project)[0]["trash_id"])
    with read_snapshot() as db:
        revision = db.execute("SELECT library_revision FROM papers WHERE paper_id='p2'").fetchone()[0]
    assert move_papers(owner, team, target, {"p2": (project, revision)}) == 1
    rejects(ValueError, mine.export, b)
    new_project = QuestionArchive(editor, team, target)
    assert "Other answer" in new_project.export(b)
    new_project.remove(b, feedback_id=None)
    with read_snapshot() as db:
        assert not db.execute("SELECT 1 FROM qa_logs WHERE qa_log_id=?", (b,)).fetchone()
    remove_team_member(owner, team, editor)
    rejects(PermissionError, new_project.search)
    delete_team_papers(owner, team, ["p1"], delete_files=False)
    assert feedback_evidence(owner, team, fid)["citations"][0]["text_preview"] == QUOTE
    with read_snapshot() as db:
        assert not db.execute("SELECT * FROM qa_logs WHERE user_id=?", (owner,)).fetchall()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    print(
        "Author-only history, export safety, starring, feedback retention, concurrent removal and transfer passed"
    )


if __name__ == "__main__":
    main()
