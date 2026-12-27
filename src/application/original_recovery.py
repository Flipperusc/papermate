"""Relink an exact copy of a lost original without rebuilding private reading records."""

from __future__ import annotations

import hashlib
import os
from contextlib import suppress
from typing import Any
from uuid import uuid4

from config import settings
from src.db import read_snapshot, transaction
from src.files import paper_upload_path
from src.paper_service import get_accessible_paper
from src.pdf_integrity import pdf_issue

STALE = "论文已移动、恢复或更新，请重新打开后核对。"


def restore_original(
    user_id: int, team_id: int, project_id: int | None, paper_id: str, content: bytes, *, revision: int
) -> None:
    """Stage outside the writer lock and switch only the database reference on success."""

    def source() -> dict[str, Any]:
        item = get_accessible_paper(paper_id, user_id, "editor")
        if (
            not item
            or item["team_id"] != team_id
            or item["project_id"] != project_id
            or item["library_revision"] != revision
        ):
            raise ValueError(STALE)
        return item

    with read_snapshot():
        paper = source()
    expected = paper.get("file_sha256")
    if not expected:
        raise ValueError("这条旧记录没有文件摘要，请通过备份恢复。")
    if (
        not content
        or len(content) != paper["file_size_bytes"]
        or hashlib.sha256(content).hexdigest() != expected.lower()
    ):
        raise ValueError("内容与最初上传的 PDF 不一致。请使用未经修改的原始文件。")
    if not pdf_issue(paper):
        raise ValueError("原件已通过核验，无需补回。")

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    path = paper_upload_path(settings.upload_dir / f"{paper_id}_{uuid4().hex[:16]}.pdf", paper_id)
    created = committed = False
    try:
        with path.open("xb") as output:
            created = True
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        with transaction() as db:
            fresh = source()
            if any(fresh[k] != paper[k] for k in ("file_sha256", "file_size_bytes", "save_path")):
                raise ValueError(STALE)
            if db.execute(
                """SELECT 1 FROM jobs WHERE paper_id=? AND job_type='parse'
                        AND status IN ('queued','running') LIMIT 1""",
                (paper_id,),
            ).fetchone():
                raise ValueError("请等待或取消当前解析任务，再补回原件。")
            db.execute(
                """UPDATE papers SET save_path=?,library_revision=library_revision+1,
                    updated_at=CURRENT_TIMESTAMP WHERE paper_id=?""",
                (str(path), paper_id),
            )
        committed = True
    finally:
        if created and not committed:
            with suppress(OSError):
                path.unlink(missing_ok=True)
