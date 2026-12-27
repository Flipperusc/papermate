"""Paper library persistence and access helpers."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from config import settings
from src.db import db_session, get_paper_chunks, init_db, read_snapshot, transaction
from src.files import is_paper_id, paper_output_path, paper_upload_path
from src.library_search import body_prefilter
from src.logger import get_logger
from src.reading_tags import TAG_LIST_SQL, tag_key, with_tags
from src.team_service import require_team_role


def file_sha256(file_bytes: bytes) -> str:
    """Return the SHA-256 digest for uploaded file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def format_file_size(size_bytes: int) -> str:
    """Format a byte count for display."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


@read_snapshot()
def list_accessible_papers(
    user_id: int,
    team_id: int,
    project_id: int | None = None,
    uploader_user_id: int | None = None,
    parse_status: str | None = None,
    index_status: str | None = None,
    search_query: str = "",
    limit: int = 300,
    *,
    offset: int = 0,
    favorite_only: bool = False,
    tag: str | None = None,
    stage: str | None = None,
    order: str = "updated",
    search_body: bool = False,
    summary: bool = False,
    include_total: bool = False,
) -> list[dict[str, Any]]:
    """Return papers visible to one team member."""
    require_team_role(user_id, team_id, "viewer")
    where_clauses = ["p.team_id = ?"]
    parameters: list[Any] = [int(user_id), int(team_id)]
    if project_id is not None:
        where_clauses.append("p.project_id = ?")
        parameters.append(int(project_id))
    if uploader_user_id is not None:
        where_clauses.append("p.owner_user_id = ?")
        parameters.append(int(uploader_user_id))
    if parse_status:
        where_clauses.append("p.parse_status = ?")
        parameters.append(parse_status)
    if index_status:
        where_clauses.append("p.index_status = ?")
        parameters.append(index_status)
    if stage:
        where_clauses.append("COALESCE(r.stage,'unread') = ?")
        parameters.append(stage)
    if favorite_only:
        where_clauses.append("r.favorite = 1")
    if tag:
        where_clauses.append(
            "EXISTS (SELECT 1 FROM reading_tags t WHERE t.user_id=r.user_id AND t.paper_id=p.paper_id AND t.tag_key=?)"
        )
        parameters.append(tag_key(tag))
    needle = search_query.strip()[:200]
    order_clause = {
        "updated": "p.updated_at DESC, p.created_at DESC",
        "opened": "r.opened_at DESC, p.updated_at DESC",
        "created": "p.created_at DESC",
        "name": "p.file_name COLLATE NOCASE",
    }.get(order, "p.updated_at DESC")
    media_sql = (
        ""
        if summary
        else """p.images_json, p.save_path, p.file_sha256,
        p.markdown_path, p.translated_markdown_path, p.content_list_path,
        (SELECT COUNT(*) FROM chunks c WHERE c.paper_id = p.paper_id) AS chunk_count,"""
    )
    count_sql = "COUNT(*) OVER () AS result_count," if include_total else ""

    init_db()
    with db_session() as connection:
        prefix = ""
        if needle:
            # Percent signs, underscores and quotes are literal substrings.
            fields = [
                "instr(lower(p.file_name),lower(?))",
                "instr(lower(p.paper_id),lower(?))",
                "instr(lower(r.notes),lower(?))",
            ]
            if search_body:
                prefix, guard, terms = body_prefilter(connection, needle)
                parameters = [*terms, *parameters]
                fields.append(
                    f"({guard}EXISTS (SELECT 1 FROM chunks c WHERE c.paper_id = p.paper_id "
                    "AND instr(lower(c.text),lower(?))))"
                )
            parameters.extend([needle] * len(fields))
            fields.append(
                "EXISTS (SELECT 1 FROM reading_tags t WHERE t.user_id=r.user_id AND t.paper_id=p.paper_id AND instr(t.tag_key,?))"
            )
            parameters.append(tag_key(needle))
            where_clauses.append("(" + " OR ".join(fields) + ")")
        parameters.extend([max(1, int(limit)), max(0, int(offset))])
        rows = connection.execute(
            f"""
            {prefix}
            SELECT
                p.paper_id,
                p.file_name,
                p.file_size_bytes,
                p.owner_user_id,
                u.username AS owner_username,
                p.team_id,
                t.name AS team_name,
                p.project_id,
                pr.name AS project_name,
                p.visibility,
                p.parse_status,
                p.index_status,
                p.index_channels,
                p.translation_status,
                p.parser,
                {media_sql}
                p.page_count,
                p.total_chars,
                p.created_at,
                p.updated_at,
                COALESCE(r.favorite, 0) AS favorite,
                COALESCE(r.stage, 'unread') AS stage,
                {count_sql}
                {TAG_LIST_SQL},
                r.pdf_bookmark,
                p.library_revision,
                r.opened_at
            FROM live_papers p
            LEFT JOIN reading_state r ON r.paper_id = p.paper_id AND r.user_id = ?
            LEFT JOIN users u ON u.user_id = p.owner_user_id
            LEFT JOIN teams t ON t.team_id = p.team_id
            LEFT JOIN projects pr ON pr.project_id = p.project_id
            WHERE {" AND ".join(where_clauses)}
            ORDER BY {order_clause}, p.paper_id
            LIMIT ? OFFSET ?
            """,
            parameters,
        ).fetchall()
        result = [with_tags(row) for row in rows]
        if search_body and needle and result:
            # Resolve a single excerpt only for each visible result on this page.
            # No source text or note contents from other projects enter the view.
            matches = _matching_excerpts(connection, [r["paper_id"] for r in result], needle)
            for paper in result:
                paper["body_hit"] = matches.get(paper["paper_id"])
        return result


def _matching_excerpts(conn, paper_ids: list[str], needle: str) -> dict[str, dict[str, Any]]:
    excerpts = {}
    for start in range(0, len(paper_ids), 500):
        selected = paper_ids[start : start + 500]
        slots = ",".join("?" for _ in selected)
        rows = conn.execute(
            f"""SELECT c.paper_id, c.chunk_id, c.page_num, c.text, instr(lower(c.text),lower(?)) AS position
            FROM live_papers p JOIN chunks c ON c.rowid = (
                SELECT item.rowid FROM chunks item
                WHERE item.paper_id = p.paper_id AND instr(lower(item.text),lower(?))
                ORDER BY item.chunk_index LIMIT 1
            ) WHERE p.paper_id IN ({slots})""",
            [needle, needle, *selected],
        )
        for row in rows:
            pos, text = row["position"] - 1, row["text"]
            end = pos + len(needle)
            excerpts[row["paper_id"]] = {
                "chunk_id": row["chunk_id"],
                "page_num": row["page_num"],
                "before": ("…" if pos > 55 else "") + text[max(0, pos - 55) : pos],
                "match": text[pos:end],
                "after": text[end : end + 75] + ("…" if end + 75 < len(text) else ""),
            }
    return excerpts


def paper_access_snapshot(paper_id: str, user_id: int) -> dict[str, Any] | None:
    """One narrow query for status polling and personal notebook access."""
    init_db()
    with db_session() as conn:
        row = conn.execute(
            """SELECT p.paper_id, p.team_id, p.project_id, p.file_name, p.page_count, p.parse_status, p.index_status, p.index_channels,
                      p.translation_status, p.markdown_path, p.translated_markdown_path
               FROM live_papers p JOIN team_members m ON m.team_id = p.team_id AND m.user_id = ?
               WHERE p.paper_id = ? AND m.role IN ('viewer','editor','admin','owner')""",
            (user_id, paper_id),
        ).fetchone()
    return dict(row) if row else None


def get_accessible_paper(paper_id: str, user_id: int, minimum_role: str = "viewer") -> dict[str, Any] | None:
    """Return one paper if user has access to its team."""
    init_db()
    with db_session() as connection:
        row = connection.execute(
            """
            SELECT
                p.*,
                u.username AS owner_username,
                t.name AS team_name,
                pr.name AS project_name
            FROM live_papers p
            LEFT JOIN users u ON u.user_id = p.owner_user_id
            LEFT JOIN teams t ON t.team_id = p.team_id
            LEFT JOIN projects pr ON pr.project_id = p.project_id
            WHERE p.paper_id = ?
            """,
            (paper_id,),
        ).fetchone()
    if not row:
        return None
    paper = dict(row)
    if paper.get("team_id") is None:
        return None
    require_team_role(user_id, int(paper["team_id"]), minimum_role)
    return paper


def find_team_duplicate_paper(team_id: int, file_digest: str) -> dict[str, Any] | None:
    """Return an existing parsed paper with the same file hash in a team."""
    return find_team_paper_by_hash(team_id, file_digest, statuses=["succeeded"])


def find_team_paper_by_hash(
    team_id: int,
    file_digest: str,
    statuses: list[str] | tuple[str, ...] | None = None,
    *,
    project_id: int | None = None,
    match_project: bool = False,
    include_trash: bool = False,
) -> dict[str, Any] | None:
    """Return an existing team paper with the same file hash."""
    if not file_digest:
        return None
    parameters: list[Any] = [int(team_id), file_digest]
    status_clause = ""
    if statuses:
        placeholders = ", ".join("?" for _ in statuses)
        status_clause = f"AND parse_status IN ({placeholders})"
        parameters.extend(str(status) for status in statuses)
    if match_project:
        status_clause += " AND project_id IS ?"
        parameters.append(project_id)
    init_db()
    with db_session() as connection:
        row = connection.execute(
            f"""
            SELECT p.*, t.trash_id
            FROM papers p LEFT JOIN paper_trash t USING(paper_id)
            WHERE team_id = ?
                AND file_sha256 = ?
                {"" if include_trash else "AND t.trash_id IS NULL"}
                {status_clause}
            ORDER BY t.trash_id IS NOT NULL,
                CASE parse_status
                    WHEN 'succeeded' THEN 1
                    WHEN 'running' THEN 2
                    WHEN 'queued' THEN 3
                    WHEN 'failed' THEN 4
                    ELSE 5
                END,
                updated_at DESC,
                created_at DESC
            LIMIT 1
            """,
            parameters,
        ).fetchone()
    return dict(row) if row else None


def update_paper_status(
    paper_id: str,
    parse_status: str | None = None,
    index_status: str | None = None,
    translation_status: str | None = None,
    translated_markdown_path: str | None = None,
) -> None:
    """Update paper status fields."""
    assignments: list[str] = []
    parameters: list[Any] = []
    if parse_status is not None:
        assignments.append("parse_status = ?")
        parameters.append(parse_status)
    if index_status is not None:
        assignments.append("index_status = ?")
        parameters.append(index_status)
    if translation_status is not None:
        assignments.append("translation_status = ?")
        parameters.append(translation_status)
    if translated_markdown_path is not None:
        assignments.append("translated_markdown_path = ?")
        parameters.append(translated_markdown_path)
    if not assignments:
        return

    assignments.append("updated_at = CURRENT_TIMESTAMP")
    parameters.append(paper_id)
    init_db()
    with db_session() as connection:
        connection.execute(
            f"""
            UPDATE papers
            SET {", ".join(assignments)}
            WHERE paper_id = ?
            """,
            parameters,
        )


def delete_team_papers(
    user_id: int,
    team_id: int,
    paper_ids: list[str] | tuple[str, ...],
    delete_files: bool = True,
    *,
    trash_receipts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Admin-only permanent removal. Recheck each recycle-bin ticket under the write lock."""
    require_team_role(user_id, team_id, "admin")
    clean_ids = [str(paper_id).strip() for paper_id in paper_ids if str(paper_id).strip()]
    if not clean_ids:
        return {"deleted": 0, "requested": 0, "missing": [], "file_errors": []}

    init_db()
    placeholders = ", ".join("?" for _ in clean_ids)
    with transaction() as connection:
        require_team_role(user_id, team_id, "admin")
        rows = connection.execute(
            f"""
            SELECT p.*, t.trash_id
            FROM papers p LEFT JOIN paper_trash t USING(paper_id)
            WHERE team_id = ?
                AND p.paper_id IN ({placeholders})
            """,
            [int(team_id), *clean_ids],
        ).fetchall()
        papers = [dict(row) for row in rows]
        if trash_receipts is not None:
            current = {p["paper_id"]: p["trash_id"] for p in papers if p["trash_id"] is not None}
            if set(clean_ids) != set(current) or current != trash_receipts:
                raise ValueError("回收站内容已变化，请刷新后重新选择。")
        elif any(p["trash_id"] is not None for p in papers):
            raise ValueError("请在回收站重新确认永久删除。")
        found_ids = {str(paper["paper_id"]) for paper in papers}
        missing = [paper_id for paper_id in clean_ids if paper_id not in found_ids]

        if found_ids:
            found_placeholders = ", ".join("?" for _ in found_ids)
            found_parameters = list(found_ids)
            if connection.execute(
                f"SELECT 1 FROM jobs WHERE paper_id IN ({found_placeholders}) AND status = 'running' LIMIT 1",
                found_parameters,
            ).fetchone():
                raise ValueError("选中的论文有正在处理的任务，请等待完成或先取消任务。")
            connection.execute(
                f"DELETE FROM jobs WHERE paper_id IN ({found_placeholders})",
                found_parameters,
            )
            # The paper FK uses SET NULL so submitted reviews can outlive
            # the document. Do not leave private questions
            # behind with no way for their author to find or remove them.
            connection.execute(
                f"""DELETE FROM qa_logs WHERE paper_id IN ({found_placeholders})
                    AND NOT EXISTS (SELECT 1 FROM feedback f WHERE f.qa_log_id=qa_logs.qa_log_id)""",
                found_parameters,
            )
            if delete_files and (settings.chroma_dir / "chroma.sqlite3").is_file():
                connection.executemany(
                    "INSERT OR IGNORE INTO pending_vector_deletes(paper_id) VALUES (?)",
                    [(pid,) for pid in found_ids],
                )
            connection.execute(
                f"DELETE FROM papers WHERE paper_id IN ({found_placeholders})",
                found_parameters,
            )

    file_errors: list[str] = []
    if delete_files:
        for paper in papers:
            failures = delete_paper_files(paper)
            if failures:
                get_logger(__name__).warning(
                    "Cleanup incomplete. paper_id=%s failures=%s", paper["paper_id"], failures
                )
                file_errors.extend(failures)

    return {
        "deleted": len(found_ids),
        "requested": len(clean_ids),
        "missing": missing,
        "file_errors": file_errors,
    }


def delete_paper_files(paper: dict[str, Any]) -> list[str]:
    """Remove only generated artifacts for this ID, never arbitrary paths from metadata."""
    paper_id = str(paper.get("paper_id") or "")
    if not is_paper_id(paper_id):
        return ["论文编号无效，已跳过文件清理。"]
    errors: list[str] = []
    if paper.get("save_path"):
        try:
            source = Path(paper["save_path"])
            verified = paper_upload_path(source, paper_id)
            if source.is_symlink() or source.absolute().name != verified.name:
                raise ValueError("文件为链接。")
            verified.unlink(missing_ok=True)
        except (OSError, ValueError):
            errors.append("原始 PDF 未清理。")

    for root in {settings.markdown_dir, settings.mineru_output_dir}:
        try:
            directory = root.resolve() / paper_id
            if directory.is_symlink() or directory.resolve() != directory:
                raise ValueError("检测到重定向目录。")
            if directory.is_dir():
                shutil.rmtree(directory)
        except (OSError, ValueError):
            errors.append("解析文件未清理。")

    for suffix in ("_payloads.json", "_bm25.pkl"):
        try:
            path = settings.bm25_dir.resolve() / f"{paper_id}{suffix}"
            if path.is_symlink() or path.resolve() != path:
                raise ValueError("文件为链接。")
            path.unlink(missing_ok=True)
        except (OSError, ValueError):
            errors.append("关键词索引未清理。")
    return errors


def paper_to_processed_pdf(paper: dict[str, Any]) -> dict[str, Any]:
    """Build the in-memory processed_pdf shape from persisted paper metadata."""
    chunks = get_paper_chunks(str(paper["paper_id"]))
    images = load_images_json(paper.get("images_json"))
    markdown_path = str(paper.get("markdown_path") or "")
    translated_path = str(paper.get("translated_markdown_path") or "")
    markdown = ""
    if markdown_path:
        try:
            source = paper_output_path(markdown_path, str(paper["paper_id"]))
            if source.suffix.lower() == ".md":
                markdown = source.read_text(encoding="utf-8")
        except (OSError, ValueError):
            markdown = ""
    if not markdown.strip() and chunks:
        markdown = chunks_to_markdown(chunks)
    preview = markdown[:1000]
    parsed_pdf: dict[str, Any] = {
        "paper_id": paper["paper_id"],
        "page_count": int(paper.get("page_count") or 0),
        "pages": [],
        "parser": paper.get("parser") or "persisted",
        "markdown": markdown,
        "markdown_path": markdown_path or None,
        "translated_markdown_path": translated_path or None,
        "content_list_path": paper.get("content_list_path"),
        "images": images,
    }
    return {
        "signature": f"persisted:{paper['paper_id']}:{paper.get('updated_at') or ''}",
        "saved_file": {
            "file_name": paper.get("file_name") or "",
            "paper_id": paper["paper_id"],
            "file_size_bytes": int(paper.get("file_size_bytes") or 0),
            "file_size": format_file_size(int(paper.get("file_size_bytes") or 0)),
            "save_path": paper.get("save_path") or "",
            "file_sha256": paper.get("file_sha256") or "",
        },
        "parsed_pdf": parsed_pdf,
        "chunks": chunks,
        "total_chars": int(paper.get("total_chars") or 0),
        "preview": preview,
        "db_save_failed": False,
        "team_id": paper.get("team_id"),
        "project_id": paper.get("project_id"),
        "parse_status": paper.get("parse_status") or "unknown",
        "index_status": paper.get("index_status") or "unknown",
        "translation_status": paper.get("translation_status") or "not_started",
    }


def chunks_to_markdown(chunks: list[dict[str, Any]]) -> str:
    """Rebuild readable full text from persisted chunks when the Markdown file is unavailable."""
    parts: list[str] = []
    last_page: int | None = None
    last_section = ""

    for chunk in chunks:
        text = str(chunk.get("text") or "").strip()
        if not text:
            continue

        section = str(chunk.get("section_title") or "").strip()
        if section and section != last_section:
            parts.append(f"## {section}")
            last_section = section

        page_num = int(chunk.get("page_num") or 0)
        if page_num and page_num != last_page:
            parts.append(f"<!-- page {page_num} -->")
            last_page = page_num

        parts.append(text)

    return "\n\n".join(parts)


def load_images_json(value: Any) -> list[dict[str, Any]]:
    """Parse stored images metadata."""
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []
