"""Private page notes for original PDFs, even before text extraction succeeds."""

from __future__ import annotations

import sqlite3
from itertools import groupby
from typing import Any

from src.db import read_snapshot, transaction
from src.document_assets import mark_phrase, open_pdf, paper_file
from src.note_versions import check_access
from src.paper_service import get_accessible_paper
from src.team_service import require_team_role

MAX_NOTE = 3000
MAX_PHRASE = 120
MAX_PER_PAGE = 12
MAX_COPY_BYTES = 80 * 1024**2
MAX_COPY_MARKS = 500
CONFLICT = "批注已在另一窗口更新或删除。请复制当前文字，重新打开后再试。"


def _source(user_id: int, paper_id: str) -> dict[str, Any]:
    item = get_accessible_paper(paper_id, user_id)
    if not item:
        raise PermissionError("这篇论文已不再可用。")
    return item


def _validate(paper: dict[str, Any], page: int, phrase: str) -> None:
    if type(page) is not int or page < 1:
        raise ValueError("页码超出范围。")
    try:
        with open_pdf(paper, page) as pdf:
            if phrase:
                source = pdf[page - 1]
                actual = " ".join(source.get_text("text", sort=True).split())
                if phrase not in actual:
                    raise ValueError("本页没有这段连续原文。请从本页文字复制，或清空高亮原句只写批注。")
                mark_phrase(source, phrase)
    except RuntimeError as exc:
        raise ValueError("暂时无法核对这页 PDF，请先检查原件。") from exc


def store_annotation(
    user_id: int,
    paper_id: str,
    page: int,
    *,
    note: str,
    phrase: str = "",
    annotation_id: int | None = None,
    revision: int | None = None,
) -> int:
    """Validate visible text outside the write lock, then recheck identity and membership."""
    note = note.strip()
    phrase = " ".join(phrase.split())
    if not note and not phrase:
        raise ValueError("请写下页边批注或选择要高亮的原句。")
    if len(note) > MAX_NOTE or len(phrase) > MAX_PHRASE or "\0" in note + phrase:
        raise ValueError(f"原句最多 {MAX_PHRASE} 个字符，批注最多 {MAX_NOTE} 个字符。")
    if (annotation_id is None) != (revision is None):
        raise ValueError(CONFLICT)
    paper = _source(user_id, paper_id)
    _validate(paper, page, phrase)
    with transaction() as db:
        fresh = _source(user_id, paper_id)
        if any(fresh[k] != paper[k] for k in ("file_sha256", "save_path", "library_revision", "team_id")):
            raise ValueError("论文已变化，请重新打开原件。")
        rows = _rows(db, user_id, paper_id, page)
        if annotation_id is not None and not any(
            row["annotation_id"] == annotation_id and row["revision"] == revision for row in rows
        ):
            raise ValueError(CONFLICT)
        for row in rows:
            if row["phrase"] == phrase and row["note"] == note:
                if annotation_id is None or row["annotation_id"] == annotation_id:
                    return int(row["annotation_id"])
                raise ValueError("本页已有完全相同的批注。")
        if annotation_id is not None:
            changed = db.execute(
                """UPDATE pdf_annotations SET phrase=?,note=?,revision=revision+1,
                updated_at=strftime('%Y-%m-%d %H:%M:%f','now')
                WHERE annotation_id=? AND user_id=? AND paper_id=? AND page_num=? AND revision=?""",
                (phrase, note, annotation_id, user_id, paper_id, page, revision),
            )
            if not changed.rowcount:
                raise ValueError(CONFLICT)
            return annotation_id
        if len(rows) >= MAX_PER_PAGE:
            raise ValueError(f"每页最多保留 {MAX_PER_PAGE} 条批注，请先整理本页记录。")
        inserted = db.execute(
            """INSERT INTO pdf_annotations(user_id,paper_id,page_num,phrase,note,updated_at)
            VALUES(?,?,?,?,?,strftime('%Y-%m-%d %H:%M:%f','now'))""",
            (user_id, paper_id, page, phrase, note),
        )
        return int(inserted.lastrowid)


def delete_annotation(user_id: int, paper_id: str, annotation_id: int, *, revision: int) -> None:
    with transaction() as db:
        check_access(user_id, paper_id)
        changed = db.execute(
            """DELETE FROM pdf_annotations WHERE annotation_id=? AND user_id=? AND paper_id=?
                            AND revision=?""",
            (annotation_id, user_id, paper_id, revision),
        )
        if not changed.rowcount:
            raise ValueError(CONFLICT)


def _rows(
    db: sqlite3.Connection, user_id: int, paper_id: str, page: int | None = None
) -> list[dict[str, Any]]:
    sql = """SELECT annotation_id,page_num,phrase,note,revision,updated_at FROM pdf_annotations
        WHERE user_id=:uid AND paper_id=:pid"""
    if page is not None:
        sql += " AND page_num=:page"
    return [
        dict(row)
        for row in db.execute(
            sql + " ORDER BY page_num,annotation_id", {"uid": user_id, "pid": paper_id, "page": page}
        )
    ]


def page_annotations(user_id: int, paper_id: str, page: int) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """One page plus a compact directory, without hydrating notes on other pages."""
    with read_snapshot() as db:
        check_access(user_id, paper_id)
        counts = dict(
            db.execute(
                """SELECT page_num,COUNT(*) FROM pdf_annotations
            WHERE paper_id=? AND user_id=? GROUP BY page_num ORDER BY page_num""",
                (paper_id, user_id),
            )
        )
        return (_rows(db, user_id, paper_id, page) if page in counts else []), counts


def list_annotations(
    user_id: int, team_id: int, project_id: int, *, query: str = "", limit: int = 12, offset: int = 0
) -> list[dict[str, Any]]:
    with read_snapshot() as db:
        require_team_role(user_id, team_id, "viewer")
        params = dict(
            uid=user_id,
            team=team_id,
            project=project_id,
            phrase=query.strip()[:200],
            limit=min(max(1, limit), 100),
            offset=max(0, offset),
        )
        return [
            dict(row)
            for row in db.execute(
                """SELECT a.*,p.file_name FROM pdf_annotations a
            JOIN live_papers p ON p.paper_id=a.paper_id
            WHERE a.user_id=:uid AND p.team_id=:team AND p.project_id=:project
              AND (:phrase='' OR instr(lower(a.note),lower(:phrase)) OR instr(lower(a.phrase),lower(:phrase))
              OR instr(lower(p.file_name),lower(:phrase)))
            ORDER BY a.updated_at DESC,a.annotation_id DESC LIMIT :limit OFFSET :offset""",
                params,
            )
        ]


def annotations_markdown(user_id: int, paper_id: str) -> list[str]:
    from src.export_text import literal_markdown

    with read_snapshot() as db:
        check_access(user_id, paper_id)
        rows = _rows(db, user_id, paper_id)
        lines = ["", "## PDF 批注"] if rows else []
        for page, items in groupby(rows, key=lambda row: row["page_num"]):
            lines.extend(["", f"### 第 {page} 页"])
            for item in items:
                lines.append("")
                if item["phrase"]:
                    lines.append("> " + literal_markdown(item["phrase"]))
                    lines.append("")
                if item["note"]:
                    lines.append(literal_markdown(item["note"]))
        return lines


def copy_limit(paper: dict[str, Any], count: int) -> str:
    if int(paper["file_size_bytes"]) > MAX_COPY_BYTES or count > MAX_COPY_MARKS:
        return "原件超过 80 MB 或批注多于 500 条。请使用笔记的 Markdown 导出。"
    return ""


def _restriction(pdf: Any) -> str:
    import pymupdf

    if not pdf.permissions & pymupdf.PDF_PERM_ANNOTATE or pdf.get_sigflags() > 0:
        return "原件限制批注或含数字签名。请从「笔记」导出 Markdown，批注会保留在里面。"
    return ""


def copy_preflight(paper: dict[str, Any], count: int) -> str:
    """Only called on demand, before displaying the PDF download action."""
    if reason := copy_limit(paper, count):
        return reason
    try:
        if paper_file(paper, "save_path").stat().st_size != int(paper["file_size_bytes"]):
            return "原件大小已变更，请检查文件或导出 Markdown。"
        with open_pdf(paper) as pdf:
            return _restriction(pdf)
    except (OSError, RuntimeError, ValueError):
        return "原件暂时无法读取，请先导出 Markdown。"


def annotated_copy(user_id: int, paper_id: str) -> bytes:
    """Add standard PDF annotations to an in-memory copy. Never save the open file."""
    with read_snapshot() as db:
        paper = _source(user_id, paper_id)
        rows = _rows(db, user_id, paper_id)
    if not rows:
        raise ValueError("这篇论文还没有个人批注。")
    if reason := copy_limit(paper, len(rows)):
        raise ValueError(reason)
    with open_pdf(paper, verified_copy_limit=MAX_COPY_BYTES) as pdf:
        if reason := _restriction(pdf):
            raise ValueError(reason)
        for number, items in groupby(rows, key=lambda row: row["page_num"]):
            page = pdf[number - 1]
            for i, item in enumerate(items):
                if item["phrase"]:
                    annot = mark_phrase(page, item["phrase"])
                else:
                    # A text note is visible even on a scan without selectable text.
                    location = (12, min(18 + 24 * i, max(1, page.cropbox.height - 24)))
                    annot = page.add_text_annot(location, item["note"], icon="Note")
                annot.set_info(title="PaperMate", content=item["note"] or item["phrase"])
                annot.update()
        content = pdf.tobytes()
    # A download may outlive a membership or edit. Do not release stale private text.
    with read_snapshot() as db:
        check_access(user_id, paper_id)
        if _rows(db, user_id, paper_id) != rows:
            raise ValueError("个人批注已发生变化，请重新下载。")
    return content
