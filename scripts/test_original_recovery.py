"""No real PDFs. Verify receipt, loss, local repair and provider input consistency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()

from config import settings
from scripts import worker
from src.application.original_recovery import restore_original
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import transaction
from src.document_assets import download_pdf, pdf_page
from src.job_service import get_job
from src.paper_service import get_accessible_paper
from src.pdf_annotations import annotated_copy, store_annotation
from src.pdf_integrity import parse_source, pdf_issue
from src.reading_service import reading_state, save_reading_notes
from src.team_service import add_team_member_by_username, ensure_user_workspace


def reject(err, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except err:
        return
    raise AssertionError(fn.__name__)


def main():
    uid = create_user("owner", "local-only")["user_id"]
    viewer = create_user("viewer", "local-only")["user_id"]
    scope = ensure_user_workspace(uid)
    team, project = scope["team_id"], scope["project_id"]
    add_team_member_by_username(uid, team, "viewer", "viewer")
    content = sample_pdf(illustrated=True)
    upload = save_uploaded_pdf_to_library(
        file_name="example.pdf", file_bytes=content, user_id=uid, team_id=team, project_id=project
    )
    p = upload["paper"]
    pid = p["paper_id"]
    source = Path(p["save_path"])

    def repair(data, actor=uid, version=p["library_revision"]):
        restore_original(actor, team, project, pid, data, revision=version)

    assert not pdf_issue(p) and not pdf_issue(p, cached=True)
    assert pdf_page(p, 1)[0].startswith(b"\x89PNG")
    store_annotation(uid, pid, 2, note="保留我的标注", phrase="Marigold")
    save_reading_notes(uid, pid, "reading", "保留笔记", revision=0)
    reject(ValueError, repair, content)
    changed = content[:-1] + bytes([content[-1] ^ 1])
    source.write_bytes(changed)
    assert pdf_issue(p, cached=True) == "pdf_digest"
    reject(ValueError, download_pdf, uid, pid)
    reject(ValueError, pdf_page, p, 1)
    reject(ValueError, annotated_copy, uid, pid)
    reject(ValueError, repair, content)
    assert list(settings.upload_dir.glob("*.pdf")) == [source]
    with patch("scripts.worker.parse_pdf") as submit:
        assert worker.run_worker(once=True, job_types=("parse",)) == 1
        submit.assert_not_called()
    assert get_job(upload["parse_job_id"])["status"] == "failed"
    reject(PermissionError, repair, content, viewer)
    reject(ValueError, repair, changed)
    reject(ValueError, repair, content, uid, 999)
    assert source.read_bytes() == changed

    def attempt(_):
        try:
            repair(content)
        except ValueError:
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(attempt, range(2))) == 1
    fresh = get_accessible_paper(pid, uid)
    assert source.read_bytes() == changed and Path(fresh["save_path"]) != source
    assert len(list(settings.upload_dir.glob("*.pdf"))) == 2
    assert download_pdf(viewer, pid) == content and reading_state(uid, pid)["notes"] == "保留笔记"
    assert annotated_copy(uid, pid).startswith(b"%PDF")
    # Simulate a file substitution after validating but before the remote
    # parser opens the source. Do not make any provider request.
    with patch("src.pdf_integrity.settings") as config:
        config.upload_dir = settings.upload_dir
        config.pdf_parse_provider = "mineru"
        with parse_source(fresh) as verified:
            assert verified.name == pid + ".pdf" and verified != Path(fresh["save_path"])
            Path(fresh["save_path"]).write_bytes(changed)
            assert verified.read_bytes() == content
        assert not verified.exists()
        try:
            with parse_source(fresh):
                raise AssertionError("damaged content accepted")
        except ValueError:
            pass
        assert not list(settings.upload_dir.glob(".source-*"))
    Path(fresh["save_path"]).unlink()
    assert pdf_issue(fresh) == "pdf_missing_or_inaccessible"
    with transaction() as db:
        db.execute("UPDATE papers SET file_sha256='' WHERE paper_id=?", (pid,))
    reject(ValueError, repair, content, uid, fresh["library_revision"])
    with transaction() as db:
        db.execute("UPDATE papers SET file_sha256=? WHERE paper_id=?", (p["file_sha256"], pid))
    repair(content, uid, fresh["library_revision"])
    assert download_pdf(uid, pid) == content
    assert len(list(settings.upload_dir.glob("*.pdf"))) == 2
    print("PDF digest, safe remote snapshot, missing original, conflict, viewer and preserved notes passed")


if __name__ == "__main__":
    main()
