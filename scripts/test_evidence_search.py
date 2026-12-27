"""Cross-paper matching, saved criteria, FTS parity and project isolation."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor

from test_support import use_test_runtime

runtime = use_test_runtime()
from src.auth_service import create_user
from src.db import transaction
from src.evidence_search import (
    SearchCriteria,
    forget_search,
    passage_preview,
    save_search,
    saved_searches,
    search_passages,
)
from src.library_search import CANDIDATE_LIMIT, configure_index
from src.reading_service import save_reading_notes, set_favorite
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.research_notebook import collect_excerpt
from src.team_service import (
    add_team_member_by_username,
    create_project,
    ensure_user_workspace,
    remove_team_member,
)


def reject(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(fn.__name__)


def main():
    uid = create_user("reader_a", "evidence_test")["user_id"]
    user = ensure_user_workspace(uid)
    team, project = user["team_id"], user["project_id"]
    other = create_project(uid, team, "Elsewhere")["project_id"]
    peer = create_user("reader_b", "another_pass")["user_id"]
    scope, second = (uid, team, project), (peer, team, project)
    reject(PermissionError, search_passages, *second, SearchCriteria("word"))
    add_team_member_by_username(uid, team, "reader_b", "viewer")
    texts = {
        "a": [
            'Alpha | Beta test 50%_"quoted" 😀',
            "Alpha variants",
            "Shared sample: ALPHA with 90% recall",
            "table (a+b) and a literal !a_% and a!Xx",
        ],
        "b": ["Validation", "Recall versus accuracy 中英文", "Alpha recall 对照"],
        "c": ["shared sample"] * (CANDIDATE_LIMIT + 1),
        "d": ["Alpha recall hidden"],
    }
    with transaction() as db:
        for pid, rows in texts.items():
            db.execute(
                """INSERT INTO papers(paper_id,file_name,file_size_bytes,save_path,team_id,project_id,page_count)
                VALUES(?,?,1,'fixture',?,?,?)""",
                (pid, pid + ".pdf", team, other if pid == "d" else project, len(rows)),
            )
            db.executemany(
                "INSERT INTO chunks(chunk_id,paper_id,chunk_index,page_num,section_title,text) VALUES(?,?,?,?,?,?)",
                (
                    (f"{pid}_{n}", pid, n, n, "Results" if n > 1 else "Method", text)
                    for n, text in enumerate(rows, 1)
                ),
            )
    set_favorite(uid, "a", True)
    save_reading_notes(uid, "b", "reading", "Alpha recall hidden from source", revision=0, tags=["重点"])
    for value in ["", " \t", "||||", "x" * 401, "a|b|c|d|e|f|g", "q\0x"]:
        reject(ValueError, SearchCriteria, value)
    all_terms = SearchCriteria("Alpha ｜ alpha | recall")
    either = SearchCriteria("ALPHA | recall", False)
    assert all_terms.terms == ("Alpha", "recall")
    common = SearchCriteria("shared sample")
    assert [r["chunk_id"] for r in search_passages(*scope, SearchCriteria("!A_%"))] == ["a_4"]
    assert not search_passages(*scope, SearchCriteria("!aX%"))
    assert not search_passages(*scope, SearchCriteria("a!_%"))
    cases = [
        all_terms,
        either,
        common,
        SearchCriteria("50%_"),
        SearchCriteria('"quoted"'),
        SearchCriteria("A|中", False),
        SearchCriteria("a+b"),
        SearchCriteria("alpha|😀", False),
        SearchCriteria("中文|alpha"),
        SearchCriteria("对照|accuracy", False),
        SearchCriteria("recall", section="Resul"),
        SearchCriteria("recall", tag="重点"),
        SearchCriteria("alpha", favorite=True),
    ]
    baseline = [search_passages(*scope, c) for c in cases]
    assert [x["chunk_id"] for x in baseline[0]] == ["a_3", "b_3"]
    assert [x["chunk_id"] for x in baseline[1]] == ["a_3", "b_3", "a_1", "b_2", "a_2"]
    assert baseline[2][0]["hit_count"] == CANDIDATE_LIMIT + 2 and baseline[2][0]["paper_count"] == 2
    assert baseline[3][0]["chunk_id"] == "a_1" and len(baseline[10]) == 3
    assert len(baseline[11]) == 2 and len(baseline[12]) == 3
    for q in cases[-2:]:
        assert search_passages(*second, q) == []
    sample = "Alpha" + "xyz" * 200 + " a+b 上海" + "xyz" * 200
    parts = passage_preview(sample, ("alpha", "a+b", "上海"))
    assert [s for s, mark in parts if mark] == ["Alpha", "a+b", "上海"]
    assert len("".join(s for s, _ in parts)) < 400
    assert not search_passages(*scope, SearchCriteria("hidden"))
    try:
        with transaction() as db:
            configure_index(db, enabled=True)
    except sqlite3.OperationalError as exc:
        if "no such module" not in str(exc) and "no such tokenizer" not in str(exc):
            raise
    for q, rows in zip(cases, baseline, strict=True):
        assert search_passages(*scope, q) == rows, q
        assert search_passages(*scope, q, limit=2, offset=1) == rows[1:3]
    assert (
        search_passages(*scope, common, limit=6, offset=CANDIDATE_LIMIT)[-1]["page_num"]
        == CANDIDATE_LIMIT + 1
    )

    def save(_):
        try:
            return save_search(*scope, "跟踪 Alpha", all_terms)
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = [i for i in pool.map(save, range(4)) if i]
    assert len(ids) == 1
    sid = ids[0]
    reject(ValueError, save_search, *scope, " 跟踪  ALPHA ", either)
    assert not saved_searches(*second)
    forget_search(*second, sid)
    assert saved_searches(*scope) == {sid: ("跟踪 Alpha", all_terms)}
    reject(ValueError, collect_excerpt, uid, "d", "d_1", "Alpha", project_id=project)
    assert collect_excerpt(uid, "b", "b_3", "Alpha", project_id=project, page=3)
    move_to_trash(uid, team, ["b"])
    assert len(search_passages(*scope, saved_searches(*scope)[sid][1])) == 1
    restore_paper(uid, team, "b", trashed_papers(*scope)[0]["trash_id"])
    assert len(search_passages(*scope, all_terms)) == 2
    shared = save_search(*second, "my search", either)
    remove_team_member(uid, team, peer)
    reject(PermissionError, saved_searches, *second)
    reject(PermissionError, forget_search, *second, shared)
    reject(PermissionError, search_passages, *second, all_terms)
    forget_search(*scope, sid)
    assert not saved_searches(*scope)
    print("Project search, FTS parity, highlights, saved queries, race, trash and revocation passed")


if __name__ == "__main__":
    main()
