"""Check that a portable handout contains exactly the selected member's current records."""

from __future__ import annotations

import io
import json
import re
import zipfile
from unittest.mock import patch

from test_support import use_test_runtime

runtime = use_test_runtime()

from src.auth_service import create_user
from src.db import save_paper_and_chunks, save_qa_log, transaction
from src.evidence_search import SearchCriteria, save_search
from src.literature_card_service import save_literature_card
from src.note_versions import save_draft
from src.personal_export import PersonalExport
from src.project_files import move_papers
from src.reading_service import save_reading_notes, set_favorite, set_pdf_bookmark
from src.recycle_bin import move_to_trash
from src.research_notebook import collect_excerpt
from src.research_topics import TopicShelf
from src.team_service import (
    add_team_member_by_username,
    create_project,
    ensure_user_workspace,
    remove_team_member,
)


def reject(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise AssertionError(fn)


def read(bundle):
    with zipfile.ZipFile(io.BytesIO(bundle.download())) as archive:
        assert archive.namelist() == ["index.html", "research.json"] and archive.testzip() is None
        html = archive.read("index.html").decode()
        assert "<script" not in html and "<img" not in html and "default-src 'none'" in html
        identifiers = re.findall(r' id="([^"]+)"', html)
        assert len(set(identifiers)) == len(identifiers)
        assert all(h.startswith("#") and h[1:] in identifiers for h in re.findall(r' href="([^"]+)"', html))
        data = archive.read("research.json").decode()
        for value in (
            "unpublished",
            "peer-only",
            "hidden-answer",
            "old-note",
            "secret/path",
            "opaque-id",
            "credential",
            "retrieval_json",
            "password_hash",
        ):
            assert value not in data + html, value
        return json.loads(data), html


def main():
    user = create_user("reader", "export-tests")
    uid = user["user_id"]
    admin = create_user("curator", "export-tests")["user_id"]
    home = ensure_user_workspace(admin)
    team, project = home["team_id"], home["project_id"]
    remote = create_project(admin, team, "secondary")["project_id"]
    member = add_team_member_by_username(admin, team, "reader", "editor")
    bundle = PersonalExport(uid, team, project)
    assert bundle.estimate().warning
    reject(bundle.download)
    reject(PersonalExport(uid, team, project, ("passwords",)).estimate)
    reject(PersonalExport(uid, team, project, ()).download)
    quotes = []
    for i in range(3):
        pid = f"opaque-id-{i}"
        text = f'Study {i} <script>alert(1)</script> <img src="https://invalid.invalid">'
        save_paper_and_chunks(
            dict(
                paper_id=pid,
                file_name=f"Reading-{i}.pdf",
                team_id=team,
                project_id=project,
                owner_user_id=admin,
                file_size_bytes=8,
                save_path="secret/path",
                page_count=1,
                total_chars=len(text),
            ),
            [
                dict(
                    chunk_id=pid + "-1",
                    paper_id=pid,
                    chunk_index=1,
                    page_num=1,
                    text=text,
                    section_title="Findings",
                )
            ],
        )
        quotes.append(collect_excerpt(uid, pid, pid + "-1", text, annotation=f"my comment {i}"))
        collect_excerpt(admin, pid, pid + "-1", text, annotation="peer-only")

    pid = "opaque-id-0"
    save_reading_notes(uid, pid, "reading", "old-note", revision=0)
    save_reading_notes(uid, pid, "finished", "重要结果", revision=1, tags=["模型", "实验"])
    set_favorite(uid, pid, True)
    set_pdf_bookmark(uid, pid, 1)
    save_draft(uid, pid, "finished", "unpublished", revision=2, tags=["unpublished"])
    save_reading_notes(admin, pid, "reading", "peer-only", revision=0)
    save_literature_card(pid, "## 论文标题\n\n保存的索引卡", uid)
    save_literature_card(pid, "## 论文标题\n\npeer-only", admin)
    save_qa_log(
        pid,
        "请复述",
        "可以复核",
        uid,
        team,
        project,
        citations=[{"citation_id": 1, "text_preview": "原文", "chunk_id": "opaque-id-0-1", "page_num": 1}],
    )
    save_qa_log(pid, "peer-only", "another answer", admin, team, project)
    hidden = save_qa_log(pid, "hidden-answer", "hidden-answer", uid, team, project)
    with transaction() as db:
        db.execute("UPDATE qa_logs SET history_hidden_at=CURRENT_TIMESTAMP WHERE qa_log_id=?", (hidden,))
        db.execute(
            "INSERT INTO pdf_annotations(user_id,paper_id,page_num,phrase,note) VALUES (?,?,1,?,?)",
            (uid, pid, "Study", "边注"),
        )
    save_search(uid, team, project, "我的检索", SearchCriteria("Study|结果", False, tag="实验"))
    save_search(uid, team, remote, "peer-only", SearchCriteria("secondary"))
    save_search(admin, team, project, "peer-only", SearchCriteria("secondary"))

    shelf = TopicShelf(uid, team, project)
    tid = shelf.create("文献小结", "比较结果", quotes[:2])
    TopicShelf(admin, team, project).create("peer-only")
    shelf.store_comparison(
        tid,
        "对照结果 [片段1]",
        revision=1,
        evidence_key=shelf.get(tid)["evidence_key"],
        session_version=user["session_version"],
        membership_revision=member["revision"],
    )
    assert bundle.estimate().counts["excerpts"] == 3 and not bundle.estimate().warning
    data, html = read(bundle)
    assert len(data["papers"]) == 3 and len(data["topics"]) == len(data["searches"]) == 1
    assert "对照结果" in html and "&lt;script&gt;" in html
    item = data["papers"][0]
    assert (
        item["tags"] == ["模型", "实验"]
        and item["reading"]["favorite"]
        and item["reading"]["pdf_bookmark"] == 1
    )
    assert item["cards"][0]["title"] == "保存的索引卡" and item["annotations"][0]["note"] == "边注"
    assert item["answers"][0]["citations"] == [{"citation_id": 1, "page_num": 1, "text_preview": "原文"}]
    assert data["topics"][0]["sources"][0]["ref"] == item["excerpts"][0]["ref"]
    part, page = read(PersonalExport(uid, team, project, ("reading",)))
    assert not part["topics"] and not part["searches"] and "重要结果" in page
    assert set(part["papers"][0]) == {"name", "reading", "tags"}
    with patch("src.personal_export.MAX_BYTES", 1):
        assert bundle.estimate().warning
        reject(bundle.download)
    with patch("src.personal_export.MAX_ROWS", 1):
        reject(bundle.download)
    # The pack is rebuilt on demand, never from a previous preflight.
    with transaction() as db:
        revision = db.execute("SELECT library_revision FROM papers WHERE paper_id=?", (pid,)).fetchone()[0]
    move_papers(admin, team, remote, {pid: (project, revision)})
    move_to_trash(admin, team, ["opaque-id-2"])
    data, html = read(bundle)
    assert len(data["papers"]) == 1 and data["topics"][0]["outdated"]
    assert not data["topics"][0]["sources"][0]["ref"]
    assert not any(
        s in html
        for s in ("Reading-0", "Reading-2", "对照结果", "重要结果", "保存的索引卡", "边注", "可以复核")
    )
    remove_team_member(admin, team, uid)
    reject(bundle.estimate, PermissionError)
    reject(bundle.download, PermissionError)
    print("Private scoped ZIP, offline HTML, JSON, filters, limits, moved and revoked evidence passed")


if __name__ == "__main__":
    main()
