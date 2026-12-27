"""Private reading progress, notebook, and source-linked QA history."""

from __future__ import annotations

from typing import Any

from src.db import db_session, transaction
from src.paper_service import paper_access_snapshot
from src.qa_records import decode_evidence
from src.reading_tags import TAG_LIST_SQL, normalize_tags, replace_tags, with_tags
from src.retrieval.bm25_store import BM25Store
from src.retrieval.published import checked_hits, published_channels

READING_STAGES = {"unread": "待读", "reading": "在读", "finished": "已读"}
MAX_NOTES = 30000


def _check_access(user_id: int, paper_id: str) -> dict[str, Any]:
    paper = paper_access_snapshot(paper_id, user_id)
    if not paper:
        raise PermissionError("论文已移除或不再对你开放。")
    return paper


def reading_state(user_id: int, paper_id: str) -> dict[str, Any]:
    _check_access(user_id, paper_id)
    with db_session() as conn:
        row = conn.execute(
            f"SELECT r.*, {TAG_LIST_SQL} FROM reading_state r WHERE r.user_id = ? AND r.paper_id = ?",
            (user_id, paper_id),
        ).fetchone()
    return (
        with_tags(row)
        if row
        else {"tags": [], "favorite": 0, "pdf_bookmark": None, "stage": "unread", "notes": "", "revision": 0}
    )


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
    with transaction() as conn:
        paper = _check_access(user_id, paper_id)
        if page is not None and (type(page) is not int or not 1 <= page <= int(paper["page_count"] or 0)):
            raise ValueError("页码已超出当前论文范围。")
        conn.execute(
            """INSERT INTO reading_state (user_id, paper_id, pdf_bookmark) VALUES (?, ?, ?)
               ON CONFLICT(user_id, paper_id) DO UPDATE SET pdf_bookmark = excluded.pdf_bookmark,
               updated_at = CURRENT_TIMESTAMP""",
            (user_id, paper_id, page),
        )


def save_reading_notes(
    user_id: int, paper_id: str, stage: str, notes: str, *, revision: int, tags: list[str] | None = None
) -> int:
    """Use optimistic concurrency so old tabs never silently overwrite a draft."""
    labels = normalize_tags(tags) if tags is not None else None
    if stage not in READING_STAGES or len(notes) > MAX_NOTES:
        raise ValueError("请检查阅读状态和笔记长度。")
    with transaction() as conn:
        _check_access(user_id, paper_id)
        conn.execute(
            "INSERT OR IGNORE INTO reading_state(user_id, paper_id) VALUES (?, ?)", (user_id, paper_id)
        )
        cursor = conn.execute(
            """UPDATE reading_state SET stage = ?, notes = ?, updated_at = CURRENT_TIMESTAMP, revision = revision + 1
               WHERE user_id = ? AND paper_id = ? AND revision = ?""",
            (stage, notes, user_id, paper_id, revision),
        )
        if not cursor.rowcount:
            raise ValueError("另一窗口已保存新版本。请先复制你的草稿，再载入最新笔记。")
        if labels is not None:
            replace_tags(conn, user_id, paper_id, labels)
        return revision + 1


def search_evidence(user_id: int, paper_id: str, query: str, limit: int = 8) -> list[dict[str, Any]]:
    """A strictly local path. Readers never need to submit text to a model."""
    paper = _check_access(user_id, paper_id)
    if paper["parse_status"] != "succeeded" or paper["index_status"] not in {"partial", "succeeded"}:
        raise ValueError("请等解析和索引完成后再查找原文。")
    query = query.strip()
    if not query or len(query) > 300:
        raise ValueError("请输入 1 至 300 个字符的关键词。")
    if "bm25" not in published_channels(paper):
        raise ValueError("这篇论文缺少关键词索引，请先重建索引。")
    hits = BM25Store().search(paper_id, query, top_k=max(1, min(limit, 30)))
    return checked_hits(paper_id, hits)[0]


def question_history(
    user_id: int, paper_id: str, *, limit: int = 30, offset: int = 0, query: str = ""
) -> list[dict[str, Any]]:
    """Load just this user's questions, with immutable excerpts for old citations."""
    paper = _check_access(user_id, paper_id)
    with db_session() as conn:
        rows = conn.execute(
            """SELECT q.qa_log_id, q.paper_id, q.question, q.answer, q.created_at, q.citations_json, q.retrieval_json,
                      f.feedback_id, b.status AS review_status
               FROM qa_logs q LEFT JOIN feedback f ON f.feedback_id = (
                   SELECT f2.feedback_id FROM feedback f2
                   WHERE f2.qa_log_id = q.qa_log_id AND f2.user_id = q.user_id AND f2.team_id = q.team_id
                   ORDER BY f2.feedback_id DESC LIMIT 1
               )
               LEFT JOIN bad_cases b ON b.feedback_id = f.feedback_id AND b.team_id=q.team_id AND b.user_id=q.user_id
               WHERE q.user_id = :uid AND q.team_id = :team AND q.paper_id = :paper
               AND (:query = '' OR instr(lower(q.question),lower(:query)) OR instr(lower(q.answer),lower(:query)))
               ORDER BY q.qa_log_id DESC LIMIT :limit OFFSET :offset""",
            {
                "uid": user_id,
                "team": paper["team_id"],
                "paper": paper_id,
                "query": query.strip()[:300],
                "limit": max(1, min(limit, 100)),
                "offset": max(0, offset),
            },
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item.update(decode_evidence(item.pop("citations_json"), item.pop("retrieval_json")))
        result.append(item)
    return result


def export_notebook(user_id: int, paper_id: str) -> str:
    """Export a single user's notes, Q&A and citations as portable Markdown."""
    paper = _check_access(user_id, paper_id)
    state = reading_state(user_id, paper_id)
    lines = [
        f"# {paper['file_name']}",
        "",
        f"阅读状态 · {READING_STAGES[state['stage']]}",
        "",
        "## 阅读笔记",
        "",
        state["notes"] or "暂无笔记",
        "",
        "## 问答记录",
    ]
    if state["tags"]:
        lines.insert(3, "我的标签 · " + "、".join(state["tags"]))
    if state.get("pdf_bookmark"):
        lines.insert(3, f"PDF 书签 · 第 {state['pdf_bookmark']} 页")
    offset = 0
    while True:
        rows = question_history(user_id, paper_id, limit=100, offset=offset)
        for row in rows:
            lines.extend(["", f"### {row['question']}", "", row["answer"]])
            for ref in row["citations"]:
                page = str(ref.get("page_num") or "未知页")
                label = f"第 {page} 页" if page.isdigit() else page
                lines.extend(
                    [
                        "",
                        f"> [片段{ref.get('citation_id')}] {label} · {ref.get('section_title', '')}  ",
                        f"> {ref.get('text_preview', '')}",
                    ]
                )
        if len(rows) < 100:
            break
        offset += len(rows)
    return "\n".join(lines).rstrip() + "\n"
