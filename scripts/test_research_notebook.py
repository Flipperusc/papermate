"""Exercise private cross-paper notes, immutable source selections and comparison."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from test_support import use_test_runtime

runtime = use_test_runtime()
from src.auth_service import create_user
from src.db import get_db_connection, save_paper_and_chunks
from src.note_versions import save_draft
from src.paper_service import delete_team_papers
from src.reading_service import export_notebook, save_reading_notes
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.research_notebook import (
    annotate_excerpt,
    collect_excerpt,
    delete_excerpt,
    export_excerpts,
    export_notes,
    list_excerpts,
    list_notes,
    selected_excerpts,
)
from src.team_service import add_team_member_by_username, create_project, ensure_user_workspace


def rejects(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Unexpected success: {fn.__name__}")


def paper(uid, team, project, pid, text):
    save_paper_and_chunks(
        {
            "paper_id": pid,
            "file_name": f"paper-{pid}.pdf",
            "file_size_bytes": 10,
            "save_path": "fixture",
            "team_id": team,
            "project_id": project,
            "owner_user_id": uid,
            "page_count": 3,
            "total_chars": len(text),
        },
        [
            {
                "paper_id": pid,
                "chunk_id": f"{pid}_1",
                "page_num": 3,
                "section_title": "Results",
                "chunk_index": 1,
                "text": text,
            }
        ],
    )


def bulk_exports(uid, team, project):
    """One cursor must cover all matches, independent of the list page size."""
    scope = uid, team, project
    total, text = 203, "复现实验。" * 100 + " 跟踪尾部"
    keys = [f"bulk-{i:03}" for i in range(total)]
    with get_db_connection() as conn:
        conn.executemany(
            """INSERT INTO papers(paper_id,file_name,file_size_bytes,save_path,owner_user_id,team_id,project_id)
               VALUES(?,?,1,'fixture',?,?,?)""",
            ((pid, pid + ".pdf", *scope) for pid in keys),
        )
        conn.executemany(
            """INSERT INTO reading_state(user_id,paper_id,revision,notes) VALUES(?,?,1,?)""",
            ((uid, pid, text) for pid in keys),
        )
        conn.executemany(
            """INSERT INTO reading_excerpts(user_id,paper_id,chunk_id,quote,page_num,section_title)
               VALUES(?,?,?,?,1,'Results')""",
            ((uid, pid, pid, text) for pid in keys),
        )
        conn.executemany(
            """INSERT INTO qa_logs(user_id,team_id,project_id,paper_id,question,answer)
               VALUES(?,?,?,?,?,?)""",
            ((*scope, keys[0], pid, text) for pid in keys),
        )
    preview = list_notes(*scope, query="跟踪尾部", preview=True)
    assert len(preview) == 10 and len(preview[0]["notes"]) == 261
    assert len(list_notes(*scope, query="跟踪尾部", offset=200)) == 3
    notes = export_notes(*scope, query="跟踪尾部")
    excerpts = export_excerpts(*scope, query="跟踪尾部")
    book = export_notebook(uid, keys[0])
    assert notes.count(text) == total and excerpts.count(text) == total
    assert notes.index(keys[0]) < notes.index(keys[-1])
    assert excerpts.index(keys[-1]) < excerpts.index(keys[0])
    assert book.count("### bulk-") == total and book.index("### " + keys[-1]) < book.index("### " + keys[0])


def main():
    owner, reader, outsider = [
        create_user(name, "local-fixture")["user_id"] for name in ("primary", "reader", "other")
    ]
    scope = ensure_user_workspace(owner)
    team, project = scope["team_id"], scope["project_id"]
    add_team_member_by_username(owner, team, "reader", "viewer")
    other_project = create_project(owner, team, "unrelated")["project_id"]
    reads = (reader, team, project)
    theirs = (owner, team, project)
    other = (reader, team, other_project)
    phrase = "Evidence 50%_done.\n结论和对照。"
    for pid in "abcd":
        paper(owner, team, other_project if pid == "c" else project, pid, f"Section {pid}. {phrase}")
    save_reading_notes(reader, "a", "reading", "private catch", revision=0, tags=["复现"])
    save_reading_notes(owner, "a", "finished", "team owner", revision=0, tags=["我"])
    save_reading_notes(reader, "c", "reading", "another project", revision=0)
    save_draft(reader, "d", "reading", "pending", revision=0, tags=[])
    save_draft(reader, "a", "reading", "will rewrite", revision=1, tags=[])
    (draft_only,) = list_notes(*reads, query="paper-d", preview=True)
    assert not draft_only["has_saved_matches"] and not draft_only["notes"]
    assert "paper-d" not in export_notes(*reads, query="paper-d")
    for offset in (0, 1):
        (match,) = list_notes(*reads, preview=True, limit=1, offset=offset)
        assert match["has_saved_matches"]
    assert len(list_notes(*reads)) == 2 and len(list_notes(*theirs)) == 1
    assert not list_notes(*reads, query="pending")
    assert not list_notes(*reads, query="team owner")
    (row,) = list_notes(*reads, query="复现", stage="reading")
    assert row["paper_id"] == "a" and row["draft_count"] == 1
    assert not list_notes(*reads, query="复现", stage="finished")
    assert len(list_notes(*reads, drafts_only=True)) == 2
    assert len(list_notes(*reads, limit=1, offset=1)) == 1
    notes = export_notes(*reads)
    assert "private catch" in notes and "复现" in notes
    assert all(
        word not in notes for word in ("another project", "team owner", "pending", "will rewrite", "paper-d")
    )
    rejects(PermissionError, list_notes, outsider, team, project)

    def add(pid):
        return collect_excerpt(reader, pid, f"{pid}_1", phrase)

    with ThreadPoolExecutor(4) as pool:
        ids = list(pool.map(add, ["a"] * 4))
    assert len(set(ids)) == 1
    first = ids[0]
    second = add("b")
    hidden = add("c")
    rejects(PermissionError, collect_excerpt, outsider, "a", "a_1", phrase)
    rejects(ValueError, collect_excerpt, reader, "a", "b_1", phrase)
    rejects(ValueError, collect_excerpt, reader, "a", "a_1", "fabricated")
    rejects(ValueError, collect_excerpt, reader, "a", "a_1", "")
    snippet = "结论和对照。"
    lookup = (reader, "a", "a_1", snippet)
    eid = collect_excerpt(*lookup)
    assert collect_excerpt(*lookup, annotation="Same") == eid
    assert collect_excerpt(*lookup, annotation="Same") == eid
    rejects(ValueError, collect_excerpt, *lookup, annotation="Conflicting change")
    rejects(ValueError, collect_excerpt, *lookup, annotation="x" * (2001))
    (entry,) = selected_excerpts(*reads, [eid])
    assert (entry["annotation"], entry["revision"]) == ("Same", 2)
    delete_excerpt(*reads, eid, revision=2)
    assert not list_excerpts(*theirs)
    assert len(list_excerpts(*other)) == 1
    assert not list_excerpts(*reads, query="50%_not")
    assert len(list_excerpts(*reads, query="50%_")) == 2
    excerpt = list_excerpts(*reads, query="paper-a")[0]
    assert excerpt["quote"] == phrase and excerpt["current"] and excerpt["page_num"] == 3
    rejects(ValueError, annotate_excerpt, *theirs, first, "not mine", revision=1)
    rejects(ValueError, annotate_excerpt, *reads, hidden, "wrong scope", revision=1)
    rejects(ValueError, annotate_excerpt, *reads, first, "x" * 2001, revision=1)
    annotate_excerpt(*reads, first, "Control group", revision=1)
    rejects(ValueError, annotate_excerpt, *reads, first, "stale", revision=1)
    rejects(ValueError, delete_excerpt, *reads, first, revision=1)
    assert list_excerpts(*reads, query="control")[0]["revision"] == 2
    assert "Control group" in export_notebook(reader, "a")
    assert "Control group" not in export_notebook(owner, "a")
    assert "paper-c" not in export_excerpts(*reads)
    comparison = export_excerpts(*reads, selected=[second, first])
    assert comparison.index("paper-b") < comparison.index("paper-a")
    assert "第 3 页" in comparison and "> 结论和对照。" in comparison
    rejects(ValueError, export_excerpts, *reads, selected=[first, hidden])
    rejects(ValueError, export_excerpts, *reads, selected=[])
    rejects(ValueError, export_excerpts, *reads, selected=list(range(5)))
    rejects(ValueError, export_excerpts, *theirs, selected=[first])
    paper(owner, team, project, "a", "Different text using the same chunk ID.")
    (old,) = selected_excerpts(*reads, [first])
    assert not old["current"] and old["quote"] == phrase and old["annotation"] == "Control group"
    assert "历史摘录" in export_notebook(reader, "a")
    move_to_trash(owner, team, ["b"])
    assert len(list_excerpts(*reads)) == 1
    rejects(ValueError, selected_excerpts, *reads, [second])
    rejects(ValueError, delete_excerpt, *reads, second, revision=1)
    ticket = trashed_papers(owner, team, project)[0]["trash_id"]
    restore_paper(owner, team, "b", ticket)
    assert len(selected_excerpts(*reads, [second, first])) == 2
    delete_excerpt(*reads, second, revision=1)
    assert not list_excerpts(*reads, query="paper-b")
    delete_team_papers(owner, team, ["a"], delete_files=False)
    with get_db_connection() as db:
        assert db.execute("SELECT count(*) FROM reading_excerpts").fetchone()[0] == 1
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    bulk_exports(reader, team, project)
    print(
        "Project notebook isolation, verified excerpt capture, history, annotation and comparison checks passed"
    )


if __name__ == "__main__":
    main()
