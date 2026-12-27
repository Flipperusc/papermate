"""Check read-only probes, including missing, legacy and damaged disposable libraries."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
runtime = use_test_runtime()

from config import settings
from scripts import worker
from src.application.paper_workflow import save_uploaded_pdf_to_library
from src.auth_service import create_user
from src.db import read_only_db
from src.document_assets import available_images
from src.paper_service import get_accessible_paper
from src.team_service import ensure_user_workspace


def cli(*flags: str, expected: int) -> dict:
    result = subprocess.run(
        [sys.executable, "scripts/doctor_backend.py", "--json", "--strict", *flags],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert result.returncode == expected, (result.stdout[:1100], result.stderr[:300])
    return {check["name"]: check for check in json.loads(result.stdout)["checks"]}


def fingerprints() -> dict:
    return {
        path: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).digest())
        for path in settings.data_dir.rglob("*")
        if path.is_file() and not path.name.endswith(("-shm", "-wal"))
    }


def main() -> None:
    assert settings.data_dir.is_relative_to(Path(runtime.name))
    cli("--read-only", expected=1)
    assert not settings.data_dir.exists() and not settings.log_dir.exists()
    settings.data_dir.mkdir()
    with closing(sqlite3.connect(settings.db_path)) as fixture:
        fixture.execute("CREATE TABLE papers(paper_id TEXT)")
        fixture.commit()
    original = fingerprints()
    report = cli("--check-files", expected=1)
    assert report["sqlite:tables"]["status"] == "error" and fingerprints() == original
    with read_only_db() as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name='users'").fetchone()
    settings.db_path.rename(settings.data_dir / "legacy.db")
    user = create_user("reader", "offline-test")["user_id"]
    scope = ensure_user_workspace(user)
    original = sample_pdf(illustrated=True)
    saved = save_uploaded_pdf_to_library(
        file_name="Private specimen.pdf",
        file_bytes=original,
        user_id=user,
        team_id=scope["team_id"],
        project_id=scope["project_id"],
        include_images=True,
    )
    assert worker.run_worker(once=True) == 1 and worker.run_worker(once=True) == 1
    pid = saved["paper"]["paper_id"]
    paper = get_accessible_paper(pid, user)
    pictures = available_images(paper)
    assert len(pictures) == 1
    before = fingerprints()
    report = cli("--check-files", expected=0)["library:files"]
    assert (
        report["status"] == "ok"
        and report["details"]["pdf_digests_verified"] == 1
        and fingerprints() == before
    )

    from src.retrieval.tokenizer import TF_FIELD

    payloads = settings.bm25_dir / f"{pid}_payloads.json"
    index = json.loads(payloads.read_text(encoding="utf-8"))
    saved_counts = index[0][TF_FIELD]
    index[0][TF_FIELD] = {"unrelated": 1}
    payloads.write_text(json.dumps(index), encoding="utf-8")
    before = fingerprints()
    assert cli("--check-files", expected=1)["library:files"]["details"]["issues"] == {"bm25": 1}
    assert fingerprints() == before
    index[0][TF_FIELD] = saved_counts

    # Simulate four independent faults without touching any real documents.
    Path(paper["save_path"]).write_bytes(b"!" + original[1:])
    Path(paper["markdown_path"]).rename(Path(paper["markdown_path"]).with_suffix(".absent"))
    pictures[0].rename(pictures[0].with_suffix(".missing"))
    index[0]["text"] = "stale passage"
    payloads.write_text(json.dumps(index), encoding="utf-8")
    before = fingerprints()
    report = cli("--check-files", expected=1)["library:files"]
    assert report["details"]["issues"] == {"pdf_digest": 1, "markdown_path": 1, "images": 1, "bm25": 1}
    assert report["details"]["examples"][0]["paper_id"] == pid
    assert "Private specimen" not in str(report) and "stale passage" not in str(report)
    assert before == fingerprints()
    print("Read-only diagnostics, missing and legacy database, original digests and file audit passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
