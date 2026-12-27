"""Reader-owned PDF marks and a searchable page notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.document_assets import pdf_text
from src.paper_service import get_accessible_paper
from src.pdf_annotations import (
    MAX_NOTE,
    MAX_PER_PAGE,
    MAX_PHRASE,
    annotated_copy,
    copy_preflight,
    delete_annotation,
    list_annotations,
    page_annotations,
    store_annotation,
)
from ui.common import Workspace, display_time, empty, esc, handle_errors, open_paper, paged_records, refresh


@st.dialog("PDF 页边批注", width="large")
def _edit(ctx: Workspace, pid: str, page: int, item: dict[str, Any] | None = None) -> None:
    ctx.ensure_current()
    paper = get_accessible_paper(pid, ctx.user_id)
    if not paper or paper["team_id"] != ctx.team_id or paper["project_id"] not in {None, ctx.project_id}:
        st.warning("这篇论文已移除或不在当前项目中。")
        return
    st.text(f"{paper['file_name']} · 第 {page} 页")
    current = item or {}
    aid = current.get("annotation_id")
    rev = current.get("revision")
    key = f"pdf_note_{pid}_{page}_{aid}_{rev}"
    if aid:
        rows, _ = page_annotations(ctx.user_id, pid, page)
        if not any(r["annotation_id"] == aid and r["revision"] == rev for r in rows):
            st.warning("另一窗口已更新或删除批注。请复制本次修改，重新打开后核对。")
    layer = st.expander("查看本页文字", on_change="rerun")
    if layer.open:
        with layer, handle_errors("读取本页文字"):
            text = pdf_text(paper, page)
            if text:
                st.code(text[:60000], language=None, wrap_lines=True, height=165)
                if len(text) > 60000:
                    st.caption("本页内容较长，仅显示前 60000 个字符。")
            else:
                st.caption("本页没有文字层。可以直接写下批注。")
    with st.form(key, border=False):
        phrase = st.text_input(
            "高亮原句（可选）",
            value=current.get("phrase", ""),
            max_chars=MAX_PHRASE,
            placeholder="从本页文字复制一段连续原文",
        )
        note = st.text_area(
            "页边批注",
            value=current.get("note", ""),
            height=140,
            max_chars=MAX_NOTE,
            placeholder="记录这页图表、公式或结论中需要核对的地方…",
        )
        st.caption("批注仅自己可见。绿色标出本页中匹配的短语，黄色用于临时查找。扫描件可以只写批注。")
        if st.form_submit_button("保存页边批注", type="primary"):
            with handle_errors("保存页边批注"):
                store_annotation(
                    ctx.user_id, pid, page, phrase=phrase, note=note, annotation_id=aid, revision=rev
                )
                refresh(f"已保存第 {page} 页的私人批注。")
    if aid and st.checkbox("删除这条批注和高亮", key=f"drop_{key}"):
        if st.button("确认删除批注"):
            with handle_errors("删除批注"):
                delete_annotation(ctx.user_id, pid, aid, revision=rev)
                refresh("批注和对应高亮已移除。")


def _body(row: dict[str, Any]) -> str:
    phrase = f"<p><mark>{esc(row['phrase'])}</mark></p>" if row["phrase"] else ""
    note = f"<p>{esc(row['note'])}</p>" if row["note"] else ""
    return phrase + note


def annotation_tools(ctx: Workspace, paper: dict[str, Any], page: int) -> list[dict[str, Any]]:
    pid = paper["paper_id"]
    rows, counts = page_annotations(ctx.user_id, pid, page)
    total = sum(counts.values())
    drawer = st.popover(
        f"批注 {total}" if total else "批注",
        icon=":material/ink_highlighter:",
        key=f"marks_{pid}_{page}_{total}",
        on_change="rerun",
    )
    if not drawer.open:
        return rows
    with drawer:
        if st.button(
            "写本页批注",
            key=f"new_mark_{pid}_{page}",
            type="primary",
            width="stretch",
            disabled=len(rows) >= MAX_PER_PAGE,
        ):
            _edit(ctx, pid, page)
        if len(rows) >= MAX_PER_PAGE:
            st.caption(f"本页已有 {MAX_PER_PAGE} 条批注，可以在预览下方编辑。")
        if total:
            if rows:
                st.caption(f"本页有 {len(rows)} 条批注，请在预览下方查看或编辑。")
            target = st.selectbox(
                "按页查看批注",
                list(counts),
                format_func=lambda n: f"第 {n} 页 · {counts[n]} 条",
                key=f"choose_page_{pid}",
            )
            st.button(
                "前往批注页",
                disabled=page == target,
                on_click=st.session_state.update,
                args=({f"pdf_page_{pid}": target},),
                width="stretch",
            )
            if reason := copy_preflight(paper, total):
                st.caption(reason)
            else:
                st.caption("副本含你在本篇的全部批注及原件自带的标记。分享前请核对内容。")
                st.download_button(
                    "下载批注版 PDF",
                    ctx.download(annotated_copy, ctx.user_id, pid),
                    file_name=f"{Path(paper['file_name']).stem}-批注.pdf",
                    mime="application/pdf",
                    on_click="ignore",
                    icon=":material/download:",
                    width="stretch",
                )
        else:
            st.caption("给扫描件留页边批注，或在文本 PDF 中高亮短语。原文件保持不变。")
    return rows


def render_page_comments(ctx: Workspace, pid: str, rows: list[dict[str, Any]]) -> None:
    for item in rows:
        with st.container(horizontal=True, gap="small", vertical_alignment="top"):
            st.html(f'<div class="pm-page-comment">{_body(item)}</div>')
            if st.button(
                "编辑批注", type="tertiary", key=f"page_edit_{item['annotation_id']}_{item['revision']}"
            ):
                _edit(ctx, pid, item["page_num"], item)


def render_annotations(ctx: Workspace) -> None:
    phrase = st.text_input(
        "搜索 PDF 批注",
        placeholder="论文名、高亮原句或页边批注",
        key="annotation_query",
        max_chars=200,
        icon=":material/search:",
    )
    items = paged_records(
        "annotation_page",
        (ctx.scope, phrase),
        lambda limit, offset: list_annotations(
            ctx.user_id, ctx.team_id, ctx.project_id, query=phrase, limit=limit, offset=offset
        ),
        size=10,
    )
    if not items:
        if phrase:
            empty("没有匹配的批注", "换一个关键词，或清空搜索框查看全部。")
        else:
            empty(
                "把想法留在 PDF 对应页",
                "打开论文的 PDF 模式，在「批注」中记录原句、图表或问题。无需先完成文字识别。",
            )
        return
    for item in items:
        pid = item["paper_id"]
        page = item["page_num"]
        key = f"{item['annotation_id']}_{item['revision']}"
        st.html(
            f'<article class="pm-journal pm-page-comment"><h2>{esc(item["file_name"])}</h2>'
            f'<div class="pm-meta">第 {page} 页 · {display_time(item["updated_at"], date_only=True)}</div>{_body(item)}</article>'
        )
        with st.container(horizontal=True, gap="xsmall"):
            if st.button(
                "打开批注页", key=f"view_mark_{key}", icon=":material/picture_as_pdf:", type="tertiary"
            ):
                open_paper(ctx, pid, pdf_page=page)
            if st.button("编辑批注", key=f"edit_mark_{key}", icon=":material/edit_note:", type="tertiary"):
                _edit(ctx, pid, page, item)
