"""Rehearse a portable cold restore, then open the isolated new library in a fresh interpreter."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from test_support import sample_pdf, use_test_runtime

runtime = use_test_runtime()

from config import settings
from scripts import worker
from scripts.isolated_runtime import isolated_env
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.backup import check_backup, create_backup
from src.db import get_db_connection
from src.evidence_search import SearchCriteria, save_search
from src.job_service import enqueue_job
from src.library_search import configure_index
from src.note_versions import save_draft
from src.pdf_annotations import store_annotation
from src.reading_service import save_reading_notes, set_pdf_bookmark
from src.research_notebook import annotate_excerpt, collect_excerpt
from src.research_topics import TopicShelf
from src.restore_paths import PathMapping
from src.team_service import ensure_user_workspace

ROOT = Path(__file__).resolve().parents[1]

# A different process must use only the restored folder and a fresh config.
PROBE = """
from pathlib import Path
import json, sys
from config import settings
from src.db import read_only_db
from src.document_assets import available_images,download_pdf,download_markdown
from src.library_audit import audit_library
from src.note_versions import list_versions
from src.paper_service import get_accessible_paper
from src.reading_service import reading_state, search_evidence, export_notebook
from src.research_notebook import list_excerpts
from src.research_topics import TopicShelf
from src.pdf_annotations import annotated_copy, page_annotations
from src.evidence_search import search_passages, saved_searches
from src.job_profiles import processing_profile
pid, root = sys.argv[1], Path(sys.argv[2])
assert settings.data_dir.resolve() == root.resolve() and settings.offline
with read_only_db() as db:
    assert not audit_library(db)['issues']
    uid,team,project=db.execute('SELECT owner_user_id,team_id,project_id FROM papers').fetchone()
    payload,route = db.execute("SELECT payload_json,processing_profile FROM jobs WHERE job_type='translate'").fetchone()
    assert route == processing_profile("translate")
    assert all(Path(json.loads(payload)[k]).is_relative_to(root) for k in ('input_md_path','output_md_path'))
    (images,) = db.execute("SELECT images_json FROM chunks WHERE images_json!='[]' LIMIT 1").fetchone()
    assert Path(json.loads(images)[0]['path']).is_relative_to(root)
paper=get_accessible_paper(pid,uid)
assert Path(paper['save_path']).is_relative_to(root)
assert download_pdf(uid,pid).startswith(b'%PDF-')
assert b'Marigold' in download_markdown(uid,pid)
assert available_images(paper) and all(p.is_relative_to(root) for p in available_images(paper))
assert reading_state(uid,pid)['pdf_bookmark']==2
assert list_versions(uid,pid)[0]['preview']=='pending'
assert list_excerpts(uid,team,project)[0]['annotation']=='confirmed'
assert search_evidence(uid,pid,'Marigold')
shelf=TopicShelf(uid,team,project)
topic=shelf.topics()[0]
assert topic['title']=='检索复核' and shelf.get(topic['topic_id'])['sources'][0]['current']
assert 'confirmed' in shelf.export(topic['topic_id'],'html',revision=topic['revision'])
label,query=next(iter(saved_searches(uid,team,project).values()))
assert label=='结果复查' and search_passages(uid,team,project,query)[0]['page_num']==2
assert page_annotations(uid,pid,2)[0][0]['note']=='重要结果'
assert annotated_copy(uid,pid).startswith(b'%PDF-')
notes=export_notebook(uid,pid)
assert 'confirmed' in notes and 'pending' not in notes and '重要结果' in notes
print('Fresh interpreter verified restored PDF, figures, Markdown, BM25, notebook, annotation, topic, query, draft and queue references')
"""


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (FileExistsError, ValueError):
        return
    raise AssertionError(f"Unexpected success: {fn.__name__}")


def check_foreign_paths(folder: Path):
    files = {"uploads/p.pdf", "markdown/p/新图.png"}
    win = PathMapping(r"C:\work\研究\data", folder, files)
    assert win.convert(r"c:\work\研究\data\uploads\p.pdf", "p", upload=True) == str(folder / "uploads/p.pdf")
    assert win.convert("C:/work/研究/data/markdown/p/新图.png", "p") == str(folder / "markdown/p/新图.png")
    posix = PathMapping("/srv/data", folder, files)
    assert posix.convert("/srv/data/uploads/p.pdf", "p", upload=True) == str(folder / "uploads/p.pdf")
    for path in (
        "/srv/data/../other",
        "/srv/data/markdown/p/missing",
        "/srv/data/markdown/q/新图.png",
        "/srv/data-old/uploads/p.pdf",
        "/srv/data/markdown/p/../../etc",
        r"C:\data\p\other.jpg",
    ):
        reject(posix.convert, path, "p")
    reject(posix.convert, "/srv/data/uploads/p.pdf", "q", upload=True)
    for root in ("/", "./data", "/old/../data", "C:\\", r"\\server\share\papers"):
        reject(PathMapping, root, folder, files)


def main():
    folder = Path(runtime.name)
    check_foreign_paths(folder)
    uid = create_user("owner", "offline-test")["user_id"]
    scope = ensure_user_workspace(uid)
    team, project = scope["team_id"], scope["project_id"]
    pid = save_uploaded_pdf_to_library(
        file_name="图文.pdf",
        file_bytes=sample_pdf(illustrated=True),
        user_id=uid,
        team_id=team,
        project_id=project,
        include_images=True,
    )["paper"]["paper_id"]
    assert worker.run_worker(once=True) == worker.run_worker(once=True) == 1
    with get_db_connection() as db:
        paper = dict(db.execute("SELECT * FROM papers").fetchone())
        (cid,) = db.execute("SELECT chunk_id FROM chunks WHERE instr(text,'Marigold') LIMIT 1").fetchone()
        assert json.loads(paper["images_json"])
        db.execute("UPDATE chunks SET images_json=? WHERE chunk_id=?", (paper["images_json"], cid))
        if db.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]:
            configure_index(db, enabled=True)
    save_reading_notes(uid, pid, "reading", "stable", revision=0, tags=["中文"])
    save_draft(uid, pid, "reading", "pending", revision=1, tags=[])
    set_pdf_bookmark(uid, pid, 2)
    eid = collect_excerpt(uid, pid, cid, "Marigold")
    annotate_excerpt(uid, team, project, eid, "confirmed", revision=1)
    save_search(uid, team, project, "结果复查", SearchCriteria("Marigold | recall"))
    store_annotation(uid, pid, 2, note="重要结果", phrase="Marigold")
    TopicShelf(uid, team, project).create("检索复核", "用什么方法？", [eid])
    enqueue_job(
        "translate",
        uid,
        team,
        project,
        pid,
        {
            "input_md_path": paper["markdown_path"],
            "output_md_path": str(Path(paper["markdown_path"]).with_suffix(".zh.md")),
        },
    )
    source = settings.data_dir.resolve()
    archive = folder / "m.zip"
    create_backup(settings, archive)
    digest = hashlib.sha256(archive.read_bytes()).digest()
    dest = folder / "副本" / "data"
    reject(check_backup, archive, dest, relocate_from=str(folder / "wrong"))
    assert not dest.exists()
    reject(check_backup, archive, relocate_from=str(source))
    subprocess.run(
        [
            sys.executable,
            "scripts/backup_runtime.py",
            "restore",
            archive,
            "--to",
            dest,
            "--relocate-from",
            str(source),
        ],
        cwd=ROOT,
        check=True,
        timeout=30,
    )
    reject(check_backup, archive, dest, relocate_from=str(source))
    assert hashlib.sha256(archive.read_bytes()).digest() == digest
    with closing(sqlite3.connect(settings.db_path.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("SELECT save_path FROM papers").fetchone()[0] == paper["save_path"]
    subprocess.run(
        [sys.executable, "-c", PROBE, pid, str(dest)],
        env=isolated_env(dest.parent),
        cwd=ROOT,
        check=True,
        timeout=40,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
