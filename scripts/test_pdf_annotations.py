"""Verify personal PDF comments, highlights and downloads on real text and scanned pages."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import read_snapshot
from src.document_assets import download_pdf, pdf_page
from src.job_service import clear_team_queued_jobs
from src.paper_service import delete_team_papers
from src.pdf_annotations import (
    annotated_copy,
    copy_preflight,
    delete_annotation,
    list_annotations,
    page_annotations,
    store_annotation,
)
from src.reading_service import export_notebook, reading_state
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.team_service import add_team_member_by_username, ensure_user_workspace, remove_team_member


def reject(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError(fn.__name__)


def main():
    owner = create_user("mark-owner", "sample-test")["user_id"]
    space = ensure_user_workspace(owner)
    team, project = space["team_id"], space["project_id"]
    peer = create_user("mark-guest", "sample-test")["user_id"]
    outsider = create_user("not-member", "sample-test")["user_id"]
    add_team_member_by_username(owner, team, "mark-guest", "viewer")
    original = sample_pdf()

    def upload(content):
        return save_uploaded_pdf_to_library(
            file_name="original.pdf", file_bytes=content, user_id=owner, team_id=team, project_id=project
        )["paper"]

    paper = upload(original)
    pid = paper["paper_id"]
    assert not paper["page_count"]
    for page, phrase, note in [
        (1, "Marigold", ""),
        (1, "", ""),
        (3, "", "out of bounds"),
        (-1, "", "negative"),
        (1, "A" * 121, ""),
        (1, "", "a" * 3001),
    ]:
        reject(ValueError, store_annotation, peer, pid, page, phrase=phrase, note=note)
    reject(PermissionError, store_annotation, outsider, pid, 1, note="blocked")
    reject(ValueError, annotated_copy, peer, pid)

    def add(_):
        return store_annotation(peer, pid, 2, phrase="Marigold", note="检查召回率")

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = set(pool.map(add, range(4)))
    assert len(ids) == 1
    mid = ids.pop()
    plain = store_annotation(peer, pid, 2, note="页边批注")
    store_annotation(owner, pid, 2, note="owner only")
    assert page_annotations(peer, pid, 2)[1] == {2: 2}
    assert page_annotations(owner, pid, 2)[1] == {2: 1}
    assert len(list_annotations(peer, team, project, query="Marigold")) == 1
    assert not list_annotations(peer, team, project, query="owner only")
    assert "检查召回率" in export_notebook(peer, pid)
    assert "owner only" not in export_notebook(peer, pid)
    assert reading_state(peer, pid)["revision"] == 0
    assert pdf_page(paper, 2, marks=("Marigold",))[0] != pdf_page(paper, 2)[0]
    assert pdf_page(paper, 2, marks=("not found",))[0] == pdf_page(paper, 2)[0]
    assert not copy_preflight(paper, 2)
    assert "500" in copy_preflight(paper, 501)
    content = annotated_copy(peer, pid)
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        page = doc[1]
        assert doc.page_count == 2 and page.search_for("Marigold")
        actual = [(mark.type[1], mark.info["content"]) for mark in page.annots()]
        assert actual == [("Highlight", "检查召回率"), ("Text", "页边批注")], actual
    assert download_pdf(peer, pid) == original
    store_annotation(peer, pid, 2, note="新的批注", annotation_id=mid, revision=1)
    reject(ValueError, store_annotation, peer, pid, 2, note="旧的表单", annotation_id=mid, revision=1)
    reject(ValueError, store_annotation, peer, pid, 1, note="其他页", annotation_id=mid, revision=2)
    reject(ValueError, delete_annotation, owner, pid, mid, revision=2)
    reject(ValueError, delete_annotation, peer, pid, mid, revision=1)
    delete_annotation(peer, pid, mid, revision=2)
    delete_annotation(peer, pid, plain, revision=1)
    assert not page_annotations(peer, pid, 2)[1]

    with pymupdf.open() as scan:
        scan.new_page()
        scan.new_page().draw_rect((30, 30, 150, 99), color=(1, 0, 0))
        original_scan = scan.tobytes()
    raw = upload(original_scan)
    scan_id = raw["paper_id"]
    reject(ValueError, store_annotation, peer, scan_id, 2, phrase="no layer", note="scan")
    store_annotation(peer, scan_id, 2, note="扫描件的示意图")
    with pymupdf.open(stream=annotated_copy(peer, scan_id), filetype="pdf") as doc:
        page = doc[1]
        assert page.first_annot.info["content"] == "扫描件的示意图"
    assert download_pdf(owner, scan_id) == original_scan
    clear_team_queued_jobs(owner, team)
    move_to_trash(owner, team, [scan_id])
    reject(PermissionError, annotated_copy, peer, scan_id)
    assert not list_annotations(peer, team, project)
    restore_paper(owner, team, scan_id, trashed_papers(owner, team, project)[0]["trash_id"])
    assert list_annotations(peer, team, project)[0]["page_num"] == 2
    remove_team_member(owner, team, peer)
    reject(PermissionError, annotated_copy, peer, scan_id)
    delete_team_papers(owner, team, [scan_id])
    with read_snapshot() as conn:
        assert not conn.execute("SELECT 1 FROM pdf_annotations WHERE paper_id=?", (scan_id,)).fetchone()
    with pymupdf.open() as restricted:
        restricted.new_page().insert_text((44, 45), "Private reading")
        content = restricted.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="fixture-only",
            user_pw="",
            permissions=pymupdf.PDF_PERM_PRINT,
        )
    blocked = upload(content)
    store_annotation(owner, blocked["paper_id"], 1, note="私人批注可用")
    assert "限制批注" in copy_preflight(blocked, 1)
    reject(ValueError, annotated_copy, owner, blocked["paper_id"])
    assert "私人批注可用" in export_notebook(owner, blocked["paper_id"])
    Path(paper["save_path"]).write_bytes(original_scan)
    assert "大小" in copy_preflight(paper, 1)
    reject(ValueError, annotated_copy, owner, pid)
    print("PDF annotations, scan notes, integrity, stale updates, search, permissions and PDF copy passed")


if __name__ == "__main__":
    main()
