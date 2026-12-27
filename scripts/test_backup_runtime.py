"""Cold backup rehearsal with real local documents, WAL data, corruption and concurrent changes."""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from test_support import sample_pdf, use_test_runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
runtime = use_test_runtime()

from config import settings
from scripts import worker
from src import backup
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import get_db_connection
from src.reading_service import save_reading_notes
from src.team_service import ensure_user_workspace


def refused(action, *args) -> None:
    try:
        action(*args)
    except (ValueError, FileExistsError, zipfile.BadZipFile):
        return
    raise AssertionError("Expected protection to refuse this operation")


def cli(*args) -> None:
    subprocess.run([sys.executable, "scripts/backup_runtime.py", *args], cwd=ROOT, check=True, timeout=30)


def main() -> None:
    folder = Path(runtime.name)
    archive, destination = folder / "offline.zip", folder / "restored"
    refused(backup.create_backup, settings, archive)
    assert not settings.db_path.exists() and not archive.exists()
    uid = create_user("owner", "offline-test")["user_id"]
    scope = ensure_user_workspace(uid)
    data = sample_pdf()
    result = save_uploaded_pdf_to_library(
        file_name="试读.pdf",
        file_bytes=data,
        user_id=uid,
        team_id=scope["team_id"],
        project_id=scope["project_id"],
    )
    pid = result["paper"]["paper_id"]
    assert worker.run_worker(once=True) == 1 and worker.run_worker(once=True) == 1
    (settings.data_dir / ".env").write_text("skip", encoding="utf-8")
    (settings.upload_dir / ".env.local").write_text("skip", encoding="utf-8")
    (settings.chroma_dir / "sample.bin").write_bytes(b"index")
    with get_db_connection() as kept:
        assert kept.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
        save_reading_notes(uid, pid, "reading", "核对第二页", revision=0, tags=["实验复现"])
        assert settings.db_path.with_suffix(".db-wal").exists()
        cli("create", "--output", archive)
    cli("verify", archive)
    cli("restore", archive, "--to", destination)
    assert not list(destination.rglob(".env*"))
    assert (destination / "uploads" / (pid + ".pdf")).read_bytes() == data
    assert (destination / "chroma_db" / "sample.bin").read_bytes() == b"index"
    assert (destination / "bm25" / f"{pid}_payloads.json").exists()
    assert "Marigold" in next((destination / "markdown").rglob("*.md")).read_text(encoding="utf-8")
    with closing(sqlite3.connect((destination / "papermate.db").as_uri() + "?mode=ro", uri=True)) as copy:
        assert copy.execute("SELECT notes FROM reading_state").fetchone()[0] == "核对第二页"
        assert copy.execute("SELECT label FROM reading_tags").fetchone()[0] == "实验复现"
        assert copy.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] >= 2
    refused(backup.create_backup, settings, settings.data_dir / "recursive.zip")
    refused(backup.create_backup, settings, archive)
    refused(backup.check_backup, archive, destination)
    refused(backup.check_backup, archive, settings.data_dir)
    inaccessible = folder / "must-not-exist"
    for kind in ("bad-digest", "traversal", "unexpected"):
        broken = folder / (kind + ".zip")
        with zipfile.ZipFile(archive) as original, zipfile.ZipFile(broken, "x") as bad:
            manifest = json.loads(original.read(backup.MANIFEST))
            for name in original.namelist():
                if name != backup.MANIFEST:
                    bad.writestr(name, original.read(name))
            if kind == "bad-digest":
                manifest["files"][manifest["database"]]["sha256"] = "0" * 64
            elif kind == "traversal":
                manifest["files"]["../escape"] = {}
                bad.writestr("data/../escape", b"no")
            else:
                bad.writestr("data/extra", b"no")
            bad.writestr(backup.MANIFEST, json.dumps(manifest))
        refused(backup.check_backup, broken, inaccessible)
        assert not inaccessible.exists() and not (folder / "escape").exists()
    for name in ("D:/file", "C:relative", "foo\\bar", "NUL.txt", "./file", "../file", "/abs"):
        refused(backup._check_name, name)
    stream = backup._stream
    modified = False

    def modify_concurrently(reader, target):
        nonlocal modified
        if not modified:
            save_reading_notes(uid, pid, "finished", "新版本", revision=1)
            modified = True
        return stream(reader, target)

    unstable = folder / "unstable.zip"
    with patch.object(backup, "_stream", side_effect=modify_concurrently):
        refused(backup.create_backup, settings, unstable)
    assert modified and not unstable.exists()
    print("Verified backup, WAL snapshot, restore, overwrite refusal and change detection")


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
