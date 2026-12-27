"""A private project notebook. Quotes retain source context across re-parsing."""

from __future__ import annotations

from io import StringIO
from typing import Any

from src.db import db_session, read_snapshot, transaction
from src.export_text import literal_markdown, portable_markdown
from src.note_versions import READING_STAGES, check_access
from src.reading_tags import TAG_LIST_SQL, tag_key, with_tags
from src.team_service import require_team_role

MAX_ANNOTATION = 2000
MAX_SELECTION = 4
MAX_QUOTE = 30000

# The paper reference cascades on permanent deletion. A chunk reference would
# erase the source snapshot each time a worker regenerates the chunk set.
EXCERPTS = """
 SELECT e.excerpt_id, e.paper_id, e.chunk_id, e.page_num, e.section_title, e.quote, e.annotation,
        e.revision, e.created_at, e.updated_at, p.file_name,
        (c.chunk_id IS NOT NULL AND c.page_num=e.page_num AND instr(c.text,e.quote)>0) AS current
 FROM reading_excerpts e JOIN live_papers p ON p.paper_id=e.paper_id
 LEFT JOIN chunks c ON c.paper_id=e.paper_id AND c.chunk_id=e.chunk_id
 WHERE e.user_id=:uid
"""
IN_PROJECT = " AND p.team_id=:team AND p.project_id=:project"


def _scope(user_id: int, team_id: int, project_id: int) -> dict[str, Any]:
    require_team_role(user_id, team_id, "viewer")
    return {"uid": user_id, "team": team_id, "project": project_id}


def _bounds(limit: int, offset: int) -> dict[str, int]:
    return {"limit": max(1, min(100, limit)), "offset": max(0, offset)}


def collect_excerpt(
    user_id: int,
    paper_id: str,
    chunk_id: str,
    quote: str,
    *,
    page: int | None = None,
    annotation: str = "",
    project_id: int | None = None,
) -> int:
    """Use server-owned source metadata and accept only an exact span of the current text."""
    annotation = _annotation_text(annotation)
    quote = quote.strip()
    if not quote or len(quote) > MAX_QUOTE:
        raise ValueError(f"请选择 1 至 {MAX_QUOTE} 个字符的原文。")
    with transaction() as conn:
        paper = check_access(user_id, paper_id)
        if project_id is not None and paper["project_id"] != project_id:
            raise ValueError("这篇论文已移出当前项目，请重新查找。")
        source = conn.execute(
            """SELECT page_num, section_title FROM chunks
               WHERE paper_id=? AND chunk_id=? AND instr(text,?)>0""",
            (paper_id, chunk_id, quote),
        ).fetchone()
        if not source or (page is not None and source["page_num"] != page):
            raise ValueError("当前论文已找不到相同原文，请刷新后重新选择。")
        values = (user_id, paper_id, chunk_id, source["page_num"], source["section_title"] or "", quote)
        # The serialized check avoids indexing potentially very large quote text.
        existing = conn.execute(
            """SELECT excerpt_id,annotation FROM reading_excerpts
               WHERE user_id=? AND paper_id=? AND chunk_id=? AND page_num=? AND section_title=? AND quote=?""",
            values,
        ).fetchone()
        if existing:
            if annotation and existing["annotation"] != annotation:
                if existing["annotation"]:
                    raise ValueError("这段原文已有其他批注。请在研究笔记中核对后修改，原批注已保留。")
                conn.execute(
                    """UPDATE reading_excerpts SET annotation=?,revision=revision+1,updated_at=CURRENT_TIMESTAMP
                              WHERE excerpt_id=?""",
                    (annotation, existing["excerpt_id"]),
                )
            return existing["excerpt_id"]
        cursor = conn.execute(
            """INSERT INTO reading_excerpts(user_id,paper_id,chunk_id,page_num,section_title,quote,annotation)
               VALUES(?,?,?,?,?,?,?)""",
            (*values, annotation),
        )
        return int(cursor.lastrowid)


def _edit(
    user_id: int,
    team_id: int,
    project_id: int,
    excerpt_id: int,
    revision: int,
    annotation: str | None,
) -> None:
    with transaction() as conn:
        params = _scope(user_id, team_id, project_id)
        params.update(excerpt=excerpt_id, rev=revision, note=annotation)
        action = (
            "DELETE FROM reading_excerpts"
            if annotation is None
            else "UPDATE reading_excerpts SET annotation=:note,revision=revision+1,updated_at=CURRENT_TIMESTAMP"
        )
        result = conn.execute(
            action
            + """
            WHERE user_id=:uid AND excerpt_id=:excerpt AND revision=:rev AND EXISTS (
                SELECT 1 FROM live_papers p WHERE p.paper_id=reading_excerpts.paper_id
                  AND p.team_id=:team AND p.project_id=:project
            )""",
            params,
        )
        if not result.rowcount:
            raise ValueError("摘录已变更或不在当前项目，请重新查看后再操作。")


def _annotation_text(annotation: str) -> str:
    if not isinstance(annotation, str) or len(annotation) > MAX_ANNOTATION:
        raise ValueError(f"批注最多 {MAX_ANNOTATION} 个字符。")
    return annotation.strip()


def annotate_excerpt(
    user_id: int,
    team_id: int,
    project_id: int,
    excerpt_id: int,
    annotation: str,
    *,
    revision: int,
) -> None:
    _edit(user_id, team_id, project_id, excerpt_id, revision, _annotation_text(annotation))


def delete_excerpt(
    user_id: int,
    team_id: int,
    project_id: int,
    excerpt_id: int,
    *,
    revision: int,
) -> None:
    _edit(user_id, team_id, project_id, excerpt_id, revision, None)


def _excerpt_query(params: dict[str, Any], query: str, annotated: bool) -> str:
    sql = EXCERPTS + IN_PROJECT
    if query.strip():
        params["query"] = query.strip()[:200]
        sql += """ AND (instr(lower(p.file_name), lower(:query)) OR instr(lower(e.quote),lower(:query))
            OR instr(lower(e.annotation),lower(:query)) OR instr(lower(e.section_title),lower(:query)))"""
    if annotated:
        sql += " AND e.annotation<>''"
    return sql + " ORDER BY e.excerpt_id DESC"


def list_excerpts(
    user_id: int,
    team_id: int,
    project_id: int,
    *,
    query: str = "",
    annotated: bool = False,
    limit: int = 10,
    offset: int = 0,
) -> list[dict[str, Any]]:
    with read_snapshot() as conn:
        params = {**_scope(user_id, team_id, project_id), **_bounds(limit, offset)}
        sql = _excerpt_query(params, query, annotated) + " LIMIT :limit OFFSET :offset"
        return [dict(row) for row in conn.execute(sql, params)]


@read_snapshot()
def selected_excerpts(
    user_id: int,
    team_id: int,
    project_id: int,
    selected: list[int],
) -> list[dict[str, Any]]:
    if not 1 <= len(selected) <= MAX_SELECTION or any(type(v) is not int for v in selected):
        raise ValueError(f"请选择 1 至 {MAX_SELECTION} 条摘录。")
    params = _scope(user_id, team_id, project_id)
    keys = {f"e{i}": value for i, value in enumerate(selected)}
    marks = ",".join(f":{k}" for k in keys)
    with db_session() as conn:
        rows = conn.execute(EXCERPTS + IN_PROJECT + f" AND e.excerpt_id IN ({marks})", {**params, **keys})
        found = {row["excerpt_id"]: dict(row) for row in rows}
    if len(found) != len(selected):
        raise ValueError("部分摘录不再可用，请重新选择。")
    return [found[i] for i in selected]


def _note_query(
    params: dict[str, Any],
    query: str,
    stage: str | None,
    drafts_only: bool,
    *,
    saved_only: bool = False,
    preview: bool = False,
) -> str:
    # Paging renders a short preview. Keep the full text out of the result
    # rows in that case, even when searching the entire body.
    body = "substr(r.notes,1,261)" if preview else "r.notes"
    sql = f"""SELECT p.paper_id,p.file_name,p.parse_status,r.notes_saved_at, {body} AS notes, r.revision, r.pdf_bookmark,
        coalesce(r.stage,'unread') AS stage, {TAG_LIST_SQL},
        (SELECT count(*) FROM reading_drafts d WHERE d.paper_id=p.paper_id AND d.user_id=:uid) AS draft_count,
        (SELECT max(updated_at) FROM reading_drafts d WHERE d.paper_id=p.paper_id AND d.user_id=:uid) AS last_draft
        FROM live_papers p LEFT JOIN reading_state r ON r.paper_id=p.paper_id AND r.user_id=:uid
        WHERE p.team_id=:team AND p.project_id=:project
    """
    if saved_only:
        sql += " AND r.revision>0"
    if drafts_only:
        sql += " AND draft_count>0"
    elif not saved_only:
        sql += " AND (r.revision>0 OR draft_count>0)"
    if stage:
        params["stage"] = stage
        sql += " AND coalesce(r.stage,'unread')=:stage"
    if query.strip():
        params["query"] = query.strip()[:200]
        params["tag"] = tag_key(params["query"])
        sql += """ AND (instr(lower(p.file_name),lower(:query)) OR instr(lower(r.notes),lower(:query))
                   OR EXISTS (SELECT 1 FROM reading_tags t WHERE t.user_id=:uid AND t.paper_id=p.paper_id
                              AND instr(t.tag_key,:tag)))"""
    return sql


_NOTE_ORDER = """ ORDER BY max(coalesce(r.notes_saved_at,r.updated_at,''),coalesce(last_draft,'')) DESC,
    p.paper_id"""


def list_notes(
    user_id: int,
    team_id: int,
    project_id: int,
    *,
    query: str = "",
    stage: str | None = None,
    drafts_only: bool = False,
    limit: int = 10,
    offset: int = 0,
    preview: bool = False,
) -> list[dict[str, Any]]:
    with read_snapshot() as conn:
        params = {**_scope(user_id, team_id, project_id), **_bounds(limit, offset)}
        sql = _note_query(params, query, stage, drafts_only, preview=preview)
        rows = [
            with_tags(row) for row in conn.execute(sql + _NOTE_ORDER + " LIMIT :limit OFFSET :offset", params)
        ]
        if preview and rows:
            # A page containing only drafts may still have a saved note on
            # another page. Check for a single match without sorting them all.
            saved = any(row["revision"] for row in rows)
            if not saved:
                check = _note_query(params, query, stage, drafts_only, saved_only=True, preview=True)
                saved = conn.execute(check + " LIMIT 1", params).fetchone() is not None
            for row in rows:
                row["has_saved_matches"] = saved
        return rows


def _excerpt_markdown(row: dict[str, Any]) -> list[str]:
    labels = [f"第 {row['page_num']} 页", literal_markdown(row["section_title"] or "正文")]
    if not row["current"]:
        labels.append("历史摘录")
    lines = ["", " · ".join(labels), ""]
    lines.extend("> " + line for line in literal_markdown(row["quote"]).splitlines())
    if row["annotation"]:
        lines.extend(["", "我的批注", "", literal_markdown(row["annotation"])])
    return lines


def paper_excerpts_markdown(user_id: int, paper_id: str) -> list[str]:
    with read_snapshot() as conn:
        check_access(user_id, paper_id)
        rows = conn.execute(
            EXCERPTS + " AND e.paper_id=:pid ORDER BY e.page_num,e.excerpt_id",
            {"pid": paper_id, "uid": user_id},
        )
        lines = []
        for row in rows:
            if not lines:
                lines.extend(["", "## 原文摘录"])
            lines.extend(_excerpt_markdown(dict(row)))
        return lines


def export_notes(
    user_id: int,
    team_id: int,
    project_id: int,
    *,
    query: str = "",
    stage: str | None = None,
    drafts_only: bool = False,
) -> str:
    """Stream one ordered snapshot. Never expose draft content in a download."""
    out = StringIO()
    out.write("# 我的研究笔记")
    with read_snapshot() as conn:
        params = _scope(user_id, team_id, project_id)
        sql = _note_query(params, query, stage, drafts_only, saved_only=True)
        for record in conn.execute(sql + _NOTE_ORDER, params):
            row = with_tags(record)
            labels = " · ".join([READING_STAGES[row["stage"]], *map(literal_markdown, row["tags"])])
            out.write(f"\n\n## {literal_markdown(row['file_name'])}\n\n{labels}")
            if row["pdf_bookmark"]:
                out.write(f"\nPDF 书签 · 第 {row['pdf_bookmark']} 页")
            out.write("\n\n" + (portable_markdown(row["notes"]) or "暂无笔记"))
    return out.getvalue().rstrip() + "\n"


def export_excerpts(
    user_id: int,
    team_id: int,
    project_id: int,
    *,
    query: str = "",
    annotated: bool = False,
    selected: list[int] | None = None,
) -> str:
    out = StringIO()
    out.write("# 摘录对照" if selected is not None else "# 我的原文摘录")
    with read_snapshot() as conn:
        if selected is not None:
            rows = selected_excerpts(user_id, team_id, project_id, selected)
        else:
            params = _scope(user_id, team_id, project_id)
            sql = _excerpt_query(params, query, annotated)
            rows = (dict(record) for record in conn.execute(sql, params))
        for row in rows:
            out.write(f"\n\n## {literal_markdown(row['file_name'])}\n")
            out.write("\n".join(_excerpt_markdown(row)))
    return out.getvalue().rstrip() + "\n"
