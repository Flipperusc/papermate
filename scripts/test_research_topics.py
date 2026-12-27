"""Round trips for private reviews, source unavailability and optional model synthesis."""

from __future__ import annotations

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

from test_support import use_test_runtime

runtime = use_test_runtime()

from config import settings
from src.auth_service import create_user, revoke_sessions
from src.db import save_paper_and_chunks, transaction
from src.errors import AppError
from src.llm_client import LLMClient
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.research_notebook import annotate_excerpt, collect_excerpt, delete_excerpt
from src.research_topics import TopicShelf
from src.team_service import (
    add_team_member_by_username,
    create_project,
    ensure_user_workspace,
    remove_team_member,
)
from src.topic_comparison import compare_topic, comparison_blocker
from src.topic_formats import render_topic


def reject(error, method, *args, **kwargs):
    try:
        method(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Unexpected success in {method.__name__}")


def check_exports(home, tid):
    frame = home.get(tid)
    for fmt in ("csv", "md", "html"):
        shared = home.export(tid, fmt, revision=frame["revision"], evidence_only=True)
        assert all(t in shared for t in ("论文 1", "论文 2", "Example 1", "Example 2", "Methods"))
        assert not any(
            t in shared
            for t in (
                "Confidential",
                "Internal",
                "private",
                "file_",
                "Which evidence",
                "Private text",
                "Two studies",
                "批注",
            )
        )
    rows = frame["sources"]
    rows.append(dict(rows[0], citation_id=8))
    rows[0].update(
        annotation="\t+34", quote='\ufeff ＝A1, B1\n"Text"', section_title="  @SUM", file_name="-3.pdf"
    )
    rows[1].update(quote="原文未明确说明")

    def sheet(shared):
        data = render_topic(frame, "csv", evidence_only=shared)
        assert data.startswith("\ufeff")
        return list(csv.reader(io.StringIO(data[1:], newline="")))

    public, full = sheet(True), sheet(False)
    assert [r[1] for r in public[1:]] == ["论文 1", "论文 2", "论文 1"]
    assert len(public[0]) == 6 and len(full[0]) == 7 and public[3][0] == "8"
    assert public[2][4] == "原文未明确说明" and full[1][2] == "1"
    for pos in (1, 3, 4, 6):
        assert full[1][pos].startswith("'")
    assert public[1][4] == "'" + rows[0]["quote"]


def main():
    user = create_user("author", "topic-tests")
    uid = user["user_id"]
    scope = ensure_user_workspace(uid)
    team, project = scope["team_id"], scope["project_id"]
    remote = create_project(uid, team, "remote")["project_id"]
    peer = create_user("invited", "topic-tests")["user_id"]
    add_team_member_by_username(uid, team, "invited", "viewer")
    home, other = TopicShelf(uid, team, project), TopicShelf(peer, team, project)
    excerpts = []
    for i in range(14):
        pid = f"file_{i}"
        text = f'Example {i} <script>alert("test")</script> ![hidden](https://example.invalid)'
        save_paper_and_chunks(
            {
                "paper_id": pid,
                "file_name": f"private-{i}.pdf",
                "team_id": team,
                "project_id": project,
                "owner_user_id": uid,
                "file_size_bytes": 3,
                "save_path": "sample",
                "total_chars": len(text),
                "page_count": 1,
            },
            [
                {
                    "chunk_id": pid + "_1",
                    "paper_id": pid,
                    "chunk_index": 1,
                    "page_num": 1,
                    "section_title": "Methods",
                    "text": text,
                }
            ],
        )
        excerpts.append(
            collect_excerpt(uid, pid, pid + "_1", text, page=1, annotation="Confidential annotation")
        )
    reject(ValueError, other.create, "topic", "question", [excerpts[0]])
    assert not other.topics()
    private = other.create("private")
    assert not home.topics()
    reject(ValueError, home.delete, private, revision=1)
    tid = home.create("Internal <topic>", "Which evidence?", excerpts[:2])
    assert home.topics()[0]["source_count"] == 2
    for shelf in (other, TopicShelf(uid, team, remote)):
        reject(ValueError, shelf.get, tid)
        reject(ValueError, shelf.export, tid, "md", revision=1)
        reject(ValueError, shelf.remove, tid, 1, revision=1)
    home.remove(tid, 1, revision=1)
    assert comparison_blocker(home.get(tid))
    reject(ValueError, home.add, tid, [excerpts[2]], revision=1)
    reject(ValueError, home.add, tid, excerpts[:2], revision=2)
    home.add(tid, excerpts[2:3], revision=2)
    assert [s["citation_id"] for s in home.get(tid)["sources"]] == [2, 3]
    values = dict(
        title="Internal <topic>", question="Which evidence?", notes="Private text [片段3] and [片段1]."
    )

    def edit(_):
        try:
            home.edit(tid, revision=3, **values)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(edit, range(4))) == 1
    frame = home.get(tid)
    args = dict(revision=4, evidence_key=frame["evidence_key"], session_version=user["session_version"])
    html = home.export(tid, "html", revision=4)
    assert "<script>" not in html and "&lt;script&gt;" in html and 'href="#source-3"' in html
    assert "片段1 · 不可用" in html and "source-1" not in html
    md = home.export(tid, "md", revision=4)
    assert "Private text" in md and "<script>" not in md and "![hidden]" not in md
    assert "Confidential annotation" in html and "Confidential annotation" in md
    reject(ValueError, home.export, tid, "html", revision=3)
    reject(ValueError, compare_topic, home, tid, **args)
    simulated = replace(settings, offline=False, deepseek_api_key="test-model")
    with patch("src.topic_comparison.settings", simulated), patch.object(LLMClient, "generate") as call:
        reject(PermissionError, compare_topic, other, private, **args)
        reject(ValueError, compare_topic, home, tid, **{**args, "evidence_key": "outdated"})
        call.assert_not_called()
        answer = "Two studies compare [片段2] and [片段3]."
        for failed in [
            "",
            "unverified",
            "Only [片段3]",
            answer + " [片段4]",
            answer + " [片段22,3]",
            answer + " [片段999999999]",
        ]:
            call.return_value = failed
            reject(ValueError if failed else AppError, compare_topic, home, tid, **args)
            assert not home.get(tid)["synthesis"]
        payload = call.call_args.args[0]
        assert not any(
            t in payload for t in ("Confidential", "Internal", "private-", "Private text", "file_")
        )
        wire = json.loads(payload)
        assert len(wire["材料"]) == 2 and [x["论文"] for x in wire["材料"]] == [1, 2]
        call.return_value = answer
        compare_topic(home, tid, **args)
        assert home.get(tid)["synthesis"] == answer
        check_exports(home, tid)
        annotate_excerpt(uid, team, project, excerpts[1], "New annotation", revision=1)
        assert not home.get(tid)["outdated"]
        move_to_trash(uid, team, ["file_1"])
        item = home.get(tid)
        assert item["outdated"] and not item["synthesis"] and not item["sources"][0]["quote"]
        hidden = home.export(tid, "html", revision=5)
        assert (
            "New annotation" not in hidden and "private-1.pdf" not in hidden and "Two studies" not in hidden
        )
        hidden_table = home.export(tid, "csv", revision=5, evidence_only=True)
        assert (
            "原文暂不可用" in hidden_table
            and "论文 2" not in hidden_table
            and "Example 1 " not in hidden_table
        )
        restore_paper(uid, team, "file_1", trashed_papers(uid, team, project)[0]["trash_id"])
        assert home.get(tid)["synthesis"] == answer
        args["revision"] = 5

        def change_source(*a, **kw):
            with transaction() as db:
                db.execute("UPDATE chunks SET text='updated text' WHERE paper_id='file_2'")
            return answer

        call.side_effect = change_source
        reject(ValueError, compare_topic, home, tid, **args)
        assert home.get(tid)["outdated"]
        with transaction() as db:
            db.execute("UPDATE chunks SET text=? WHERE paper_id='file_2'", (frame["sources"][1]["quote"],))

        def signout(*a, **kw):
            revoke_sessions(uid, session_version=user["session_version"])
            return answer

        call.side_effect = signout
        reject(PermissionError, compare_topic, home, tid, **args)
        assert home.get(tid)["revision"] == 5
    delete_excerpt(uid, team, project, excerpts[2], revision=1)
    deleted = home.get(tid)
    assert deleted["sources"][-1]["excerpt_id"] is None and deleted["revision"] == 6
    with transaction() as db:
        assert tuple(
            db.execute(
                "SELECT synthesis,synthesis_key FROM research_topics WHERE topic_id=?", (tid,)
            ).fetchone()
        ) == ("", "")
    reject(ValueError, home.discard_comparison, tid, revision=5)
    home.remove(tid, 3, revision=6)
    for i in range(3, 14):
        home.add(tid, [excerpts[i]], revision=home.get(tid)["revision"])
    reject(ValueError, home.add, tid, [excerpts[0]], revision=home.get(tid)["revision"])
    home.delete(tid, revision=home.get(tid)["revision"])
    assert not home.topics()
    remove_team_member(uid, team, peer)
    reject(PermissionError, other.get, private)
    print("Source-bound reviews, portable files, stale sessions, publication checks and limits passed")


if __name__ == "__main__":
    main()
