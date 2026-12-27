"""Private reading progress, notebook, and source-linked QA history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.db import db_session, read_snapshot, transaction
from src.document_assets import pdf_page_count
from src.errors import AppError, ErrorCode
from src.export_text import literal_markdown, portable_markdown
from src.note_versions import MAX_NOTES as MAX_NOTES
from src.note_versions import READING_STAGES as READING_STAGES
from src.note_versions import (
    DraftTicket,
    archive_previous,
    discard_draft,
    get_version,
    read_state,
    validate_notes,
)
from src.note_versions import check_access as _check_access
from src.pdf_annotations import annotations_markdown
from src.qa_records import decode_evidence
from src.question_archive import answer_markdown
from src.question_archive import question_history as question_history
from src.reading_tags import normalize_tags, replace_tags
from src.research_notebook import paper_excerpts_markdown
from src.retrieval.bm25_store import BM25Store
from src.retrieval.published import checked_hits, published_channels


def reading_state(user_id: int, paper_id: str) -> dict[str, Any]:
    with read_snapshot() as conn:
        _check_access(user_id, paper_id)
        return read_state(conn, user_id, paper_id)


def record_open(user_id: int, paper_id: str) -> None:
    """Record explicit opens only. A background UI rerun should never count."""
    with transaction() as conn:
        _check_access(user_id, paper_id)
        conn.execute(
            """INSERT INTO reading_state (user_id, paper_id, opened_at) VALUES (?, ?, strftime('%Y-%m-%d %H:%M:%f','now'))
               ON CONFLICT(user_id, paper_id) DO UPDATE SET opened_at = excluded.opened_at""",
            (user_id, paper_id),
        )


def set_favorite(user_id: int, paper_id: str, favorite: bool) -> None:
    with transaction() as conn:
        _check_access(user_id, paper_id)
        conn.execute(
            """INSERT INTO reading_state (user_id, paper_id, favorite) VALUES (?, ?, ?)
               ON CONFLICT(user_id, paper_id) DO UPDATE SET favorite = excluded.favorite,
               updated_at = CURRENT_TIMESTAMP""",
            (user_id, paper_id, int(bool(favorite))),
        )


def set_pdf_bookmark(user_id: int, paper_id: str, page: int | None) -> None:
    """Personal reading position, independent of note revision and team metadata."""
    # Read the actual PDF outside SQLite's writer lock if extraction did
    # not produce page metadata (for example a scanned paper without OCR).
    count = 0
    if page is not None:
        if type(page) is not int or page < 1:
            raise ValueError("页码已超出当前论文范围。")
        if not _check_access(user_id, paper_id)["page_count"]:
            count = pdf_page_count(user_id, paper_id)
    with transaction() as conn:
        paper = _check_access(user_id, paper_id)
        if page is not None and page > int(paper["page_count"] or count):
            raise ValueError("页码已超出当前论文范围。")
        conn.execute(
            """INSERT INTO reading_state (user_id, paper_id, pdf_bookmark) VALUES (?, ?, ?)
               ON CONFLICT(user_id, paper_id) DO UPDATE SET pdf_bookmark = excluded.pdf_bookmark,
               updated_at = CURRENT_TIMESTAMP""",
            (user_id, paper_id, page),
        )


def save_reading_notes(
    user_id: int,
    paper_id: str,
    stage: str,
    notes: str,
    *,
    revision: int,
    tags: list[str] | None = None,
    ticket: DraftTicket | None = None,
) -> int:
    """Publish exactly one draft and archive the previous version in the same transaction."""
    validate_notes(stage, notes, revision)
    labels = normalize_tags(tags) if tags is not None else None
    with transaction() as conn:
        _check_access(user_id, paper_id)
        current = read_state(conn, user_id, paper_id)
        if current["revision"] != revision:
            raise ValueError("另一窗口已保存新版本。请核对最新内容后再保存。")
        next_values = {
            "notes": notes,
            "stage": stage,
            "tags": list(labels.values()) if labels is not None else current["tags"],
        }
        if ticket:
            draft = get_version(user_id, paper_id, ticket=ticket)
            if draft["revision"] != revision or any(draft[k] != value for k, value in next_values.items()):
                raise ValueError("草稿和要保存的内容不一致，请核对后重试。")
            discard_draft(user_id, paper_id, ticket)
        if revision and all(current[k] == value for k, value in next_values.items()):
            return revision
        archive_previous(conn, user_id, paper_id, current)
        conn.execute(
            """INSERT INTO reading_state(user_id, paper_id, stage, notes, revision, notes_saved_at)
               VALUES(?,?,?,?,?,strftime('%Y-%m-%d %H:%M:%f','now'))
               ON CONFLICT(user_id,paper_id) DO UPDATE SET stage=excluded.stage, notes=excluded.notes,
               updated_at=CURRENT_TIMESTAMP, notes_saved_at=excluded.notes_saved_at,revision=excluded.revision""",
            (user_id, paper_id, stage, notes, revision + 1),
        )
        if labels is not None:
            replace_tags(conn, user_id, paper_id, labels)
        return revision + 1


@dataclass(frozen=True)
class DocumentMatches:
    rows: list[dict[str, Any]]
    method: str
    message: str = ""


def find_in_document(
    user_id: int,
    paper_id: str,
    query: str,
    limit: int = 8,
    *,
    exact: bool = False,
) -> DocumentMatches:
    """Search published BM25 or use literal matches in the authoritative text."""
    query = query.strip()
    if not query or len(query) > 300 or "\0" in query:
        raise ValueError("请输入 1 至 300 个字符的关键词。")
    limit = max(1, min(limit, 30))
    paper = _check_access(user_id, paper_id)
    message = ""
    hits = []
    if not exact:
        if "bm25" in published_channels(paper):
            try:
                hits = BM25Store().search(paper_id, query, top_k=limit)
            except AppError as exc:
                if exc.code not in (ErrorCode.BM25_INDEX_MISSING, ErrorCode.BM25_SEARCH_FAILED):
                    raise
                message = "关键词索引暂不可用，已按完整短语查找。可在文件处理选项中重建索引。"
        else:
            message = "关键词索引尚未就绪，已按完整短语查找。"

    with read_snapshot() as db:
        current = _check_access(user_id, paper_id)
        if current["project_id"] != paper["project_id"]:
            raise ValueError("论文已移动，请在新项目中打开。")
        if hits and "bm25" in published_channels(current):
            try:
                return DocumentMatches(checked_hits(paper_id, hits)[0], "bm25")
            except AppError as exc:
                if exc.code != ErrorCode.BM25_INDEX_MISSING:
                    raise
                message = "关键词索引与正文不一致，已按完整短语查找。请重新构建索引。"
        if current["parse_status"] != "succeeded" and not current.get("markdown_path"):
            raise ValueError("请等正文解析完成后再查找，也可以搜索 PDF 文字层。")
        # % and _ are literal. Short words and symbols need no tokenizer.
        rows = db.execute(
            """SELECT chunk_id,paper_id,chunk_index,page_num,section_title,text,chunk_type
                 FROM chunks WHERE paper_id=? AND instr(lower(text), lower(?)) > 0
                 ORDER BY chunk_index LIMIT ?""",
            (paper_id, query, limit),
        )
        matches = [dict(row, retrieval_source="literal") for row in rows]
        if matches and not exact and not message:
            message = "关键词检索未找到有效结果，以下为正文中包含完整短语的片段。"
        return DocumentMatches(matches, "literal", message)


def search_evidence(user_id: int, paper_id: str, query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Keep the simple list interface for callers that need no display hints."""
    return find_in_document(user_id, paper_id, query, limit).rows


@read_snapshot()
def export_notebook(user_id: int, paper_id: str) -> str:
    """Export a single user's notes, Q&A and citations as portable Markdown."""
    paper = _check_access(user_id, paper_id)
    state = reading_state(user_id, paper_id)
    lines = [
        f"# {literal_markdown(paper['file_name'])}",
        "",
        f"阅读状态 · {READING_STAGES[state['stage']]}",
        "",
        "## 阅读笔记",
        "",
        portable_markdown(state["notes"]) or "暂无笔记",
        *paper_excerpts_markdown(user_id, paper_id),
        *annotations_markdown(user_id, paper_id),
        "",
        "## 问答记录",
    ]
    if state["tags"]:
        lines.insert(3, "我的标签 · " + "、".join(map(literal_markdown, state["tags"])))
    if state.get("pdf_bookmark"):
        lines.insert(3, f"PDF 书签 · 第 {state['pdf_bookmark']} 页")
    # This export only needs the answer and its original citations. Avoid
    # loading moderation details and repeating the same scan for each page.
    with db_session() as conn:
        rows = conn.execute(
            """SELECT question, answer, citations_json FROM qa_logs
               WHERE user_id=? AND team_id=? AND paper_id=? AND project_id IS ? AND history_hidden_at IS NULL ORDER BY qa_log_id DESC""",
            (user_id, paper["team_id"], paper_id, paper["project_id"]),
        )
        for row in rows:
            refs = decode_evidence(row["citations_json"], None)["citations"]
            lines.extend(answer_markdown(row["question"], row["answer"], refs))
    return "\n".join(lines).rstrip() + "\n"
