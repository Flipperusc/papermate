"""Personal research material across the current project's papers."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from src.note_versions import READING_STAGES
from src.research_notebook import (
    MAX_ANNOTATION,
    MAX_SELECTION,
    annotate_excerpt,
    delete_excerpt,
    export_excerpts,
    export_notes,
    list_excerpts,
    list_notes,
    selected_excerpts,
)
from ui.answers import render_questions
from ui.common import (
    Workspace,
    empty,
    esc,
    handle_errors,
    heading,
    open_paper,
    paged_records,
    refresh,
    section,
)
from ui.evidence import page_label
from ui.pdf_notes import render_annotations
from ui.topics import render_topics, save_comparison


def _filter_key(ctx: Workspace, args: dict[str, Any]) -> str:
    return hashlib.sha256(repr((ctx.scope, args)).encode()).hexdigest()[:16]


def _filter_summary(*values: str) -> None:
    active = " · ".join(v for v in values if v)
    if active:
        st.html(f'<div class="pm-meta pm-query">当前筛选 · {esc(active)}</div>')


def _notes(ctx: Workspace) -> None:
    scope = (ctx.user_id, ctx.team_id, ctx.project_id)
    search, filters = st.columns([2, 1], gap="small")
    with search:
        query = st.text_input(
            "搜索笔记",
            placeholder="论文名、已保存的笔记或标签",
            max_chars=200,
            key="research_query",
            icon=":material/search:",
        )
    with filters:
        stage = st.selectbox(
            "阅读状态",
            [None, *READING_STAGES],
            format_func=lambda k: READING_STAGES.get(k, "全部状态"),
            key="research_stage",
        )
    drafts = st.checkbox("只看有草稿的论文", key="drafts_only")
    args = {"query": query, "stage": stage, "drafts_only": drafts}
    rows = paged_records(
        "research_notes_page",
        (ctx.scope, *args.values()),
        lambda limit, offset: list_notes(*scope, **args, limit=limit, offset=offset, preview=True),
        size=10,
    )
    if not rows:
        if query or stage or drafts:
            empty("没有找到匹配的笔记", "请换个关键词，或放宽阅读状态和草稿筛选。")
        else:
            empty(
                "这里收集你在项目里的笔记",
                "打开任意论文，切换到「笔记」开始记录。标签、阅读状态和待恢复的个人草稿也会出现在这里。",
            )
        return
    if not rows[0]["has_saved_matches"]:
        st.caption("当前结果只有草稿。打开笔记并保存后，即可导出正式版本。")
    st.download_button(
        "导出筛选后的笔记",
        ctx.download(export_notes, *scope, **args),
        disabled=not rows[0]["has_saved_matches"],
        icon=":material/download:",
        file_name="研究笔记.md",
        key=f"export_notes_{_filter_key(ctx, args)}",
        mime="text/markdown",
        on_click="ignore",
        help="按当前条件导出所有页的正式笔记和标签。草稿及历史版本仅在阅读器中查看。",
    )
    _filter_summary(query.strip(), READING_STAGES.get(stage, ""), "有草稿" if drafts else "")
    for item in rows:
        pid = item["paper_id"]
        flags = [READING_STAGES[item["stage"]], *item["tags"]]
        if item["pdf_bookmark"]:
            flags.append("PDF 书签 · " + page_label(item["pdf_bookmark"]))
        if item["draft_count"]:
            flags.append(f"{item['draft_count']} 份草稿")
        note = str(item["notes"] or "")
        short = note[:260].strip() + ("…" if len(note) > 260 else "")
        if not short:
            short = "尚未正式保存，打开笔记后可载入草稿。" if item["draft_count"] else "还没有笔记正文。"
        st.html(
            f'<article class="pm-journal"><h2>{esc(item["file_name"])}</h2>'
            f'<div class="pm-meta">{esc(" · ".join(flags))}</div><p>{esc(short)}</p></article>'
        )
        with st.container(horizontal=True, gap="xsmall"):
            if st.button("打开笔记", icon=":material/edit_note:", key=f"journal_{pid}", type="tertiary"):
                open_paper(ctx, pid, notes=True)
            if st.button("阅读论文", icon=":material/auto_stories:", key=f"read_{pid}", type="tertiary"):
                open_paper(ctx, pid)


def _quote(item: dict[str, Any]) -> None:
    meta = [page_label(item["page_num"]), item["section_title"] or "正文"]
    if not item["current"]:
        meta.append("历史摘录 · 当前原文已变化")
    note = f'<p class="pm-annotation">{esc(item["annotation"])}</p>' if item["annotation"] else ""
    st.html(
        f'<article class="pm-journal"><h2>{esc(item["file_name"])}</h2>'
        f'<div class="pm-meta">{esc(" · ".join(meta))}</div>'
        f'<blockquote tabindex="0">{esc(item["quote"])}</blockquote>{note}</article>'
    )


@st.dialog("编辑摘录")
def _annotation(ctx: Workspace, item: dict[str, Any]) -> None:
    ctx.ensure_current()
    scope = (ctx.user_id, ctx.team_id, ctx.project_id)
    with handle_errors("更新摘录"):
        eid = item["excerpt_id"]
        (latest,) = selected_excerpts(*scope, [eid])
        revision = item["revision"]
        changed = latest["revision"] != revision
        if changed:
            st.warning("另一窗口已修改批注。请复制当前内容，关闭并重新打开后核对。")
        st.text(f"{item['file_name']} · {page_label(item['page_num'])}")
        st.html(f'<div class="pm-quote-preview">{esc(item["quote"])}</div>')
        with st.form(f"comment_{eid}_{revision}", border=False):
            text = st.text_area(
                "我的批注",
                value=item["annotation"],
                height=130,
                max_chars=MAX_ANNOTATION,
                placeholder="记录这段证据的适用范围，或与另一篇论文的差异…",
            )
            if st.form_submit_button("保存批注", type="primary", disabled=changed):
                annotate_excerpt(*scope, eid, text, revision=revision)
                refresh("已更新个人批注。")
        if not changed and st.checkbox("同时删除这段摘录及我的批注", key=f"forget_{eid}_{revision}"):
            if st.button("确认删除摘录", key=f"delete_{eid}_{revision}"):
                delete_excerpt(*scope, eid, revision=revision)
                st.session_state["compare_excerpts"] = [
                    v for v in st.session_state.get("compare_excerpts", []) if v != eid
                ]
                refresh("摘录已删除，论文和笔记仍保留。")


def _toggle(eid: int) -> None:
    selected = list(st.session_state.get("compare_excerpts", []))
    if eid in selected:
        selected.remove(eid)
    elif len(selected) < MAX_SELECTION:
        selected.append(eid)
    st.session_state["compare_excerpts"] = selected


def _compare(ctx: Workspace, selected: list[int]) -> None:
    scope = (ctx.user_id, ctx.team_id, ctx.project_id)
    try:
        items = selected_excerpts(*scope, selected)
    except ValueError:
        st.session_state["compare_excerpts"] = []
        refresh("对照中的摘录已变化，请重新选择。")
    section("摘录对照", f"已选 {len(items)} / {MAX_SELECTION} 条")
    if len(items) == 1:
        st.caption("继续搜索并加入另一段原文，即可并排查看。")
    with st.container(key="pm_compare"):
        for start in range(0, len(items), 2):
            pair = items[start : start + 2]
            for col, item in zip(st.columns(len(pair), gap="medium"), pair, strict=True):
                with col:
                    _quote(item)
                    eid = item["excerpt_id"]
                    st.button(
                        "移出对照",
                        icon=":material/close:",
                        key=f"unselect_{eid}",
                        type="tertiary",
                        on_click=_toggle,
                        args=(eid,),
                    )
    with st.container(horizontal=True, gap="small"):
        st.download_button(
            "导出对照",
            ctx.download(export_excerpts, *scope, selected=selected),
            file_name="摘录对照.md",
            mime="text/markdown",
            on_click="ignore",
            icon=":material/download:",
        )
        save_comparison(ctx, selected)
        st.button("清空对照", on_click=st.session_state.update, args=({"compare_excerpts": []},))


def _excerpts(ctx: Workspace) -> None:
    scope = (ctx.user_id, ctx.team_id, ctx.project_id)
    selected = st.session_state.get("compare_excerpts", [])
    if selected:
        _compare(ctx, selected)
    query = st.text_input(
        "搜索摘录",
        placeholder="原文、批注、章节或论文名",
        key="excerpt_query",
        icon=":material/search:",
        max_chars=200,
    )
    annotated = st.checkbox("只看已批注的摘录", key="annotated_only")
    args = {"query": query, "annotated": annotated}
    rows = paged_records(
        "research_excerpts_page",
        (ctx.scope, *args.values()),
        lambda limit, offset: list_excerpts(*scope, **args, limit=limit, offset=offset),
        size=8,
    )
    if not rows:
        if query or annotated:
            empty("没有找到匹配的摘录", "请尝试其他关键词或取消批注筛选。")
        else:
            empty(
                "从原文留下第一段摘录",
                "在查找结果、原文导读或问答引用中点击「保存摘录」。在这里添加批注、对照不同论文的证据。",
            )
        return
    st.download_button(
        "导出筛选后的摘录",
        ctx.download(export_excerpts, *scope, **args),
        icon=":material/download:",
        file_name="原文摘录.md",
        key=f"export_excerpts_{_filter_key(ctx, args)}",
        mime="text/markdown",
        on_click="ignore",
    )
    _filter_summary(query.strip(), "已批注" if annotated else "")
    for item in rows:
        eid = item["excerpt_id"]
        _quote(item)
        with st.container(horizontal=True, gap="xsmall"):
            if item["current"] and st.button(
                "回到原文", key=f"locate_{eid}", icon=":material/my_location:", type="tertiary"
            ):
                open_paper(ctx, item["paper_id"], source_id=item["chunk_id"])
            if item["page_num"] and st.button(
                "查看 PDF", key=f"original_{eid}", icon=":material/picture_as_pdf:", type="tertiary"
            ):
                open_paper(ctx, item["paper_id"], pdf_page=item["page_num"])
            if st.button("编辑摘录", key=f"annotate_{eid}", icon=":material/edit_note:", type="tertiary"):
                _annotation(ctx, item)
            st.button(
                "已加入对照" if eid in selected else "加入对照",
                type="tertiary",
                icon=":material/check:" if eid in selected else ":material/compare_arrows:",
                key=f"compare_{eid}",
                disabled=eid in selected or len(selected) >= MAX_SELECTION,
                on_click=_toggle,
                args=(eid,),
            )


def render_research(ctx: Workspace) -> None:
    heading("研究笔记", f"{ctx.project_name} · 仅你可见")
    if target := st.session_state.pop("pending_research", None):
        st.session_state["research_view"] = target
    notes, excerpts, topics, annotations, questions = st.tabs(
        ["论文笔记", "原文摘录", "研究专题", "PDF 批注", "问答"], key="research_view", on_change="rerun"
    )
    if notes.open:
        with notes:
            _notes(ctx)
    if excerpts.open:
        with excerpts:
            _excerpts(ctx)
    if topics.open:
        with topics:
            render_topics(ctx)
    if annotations.open:
        with annotations:
            render_annotations(ctx)
    if questions.open:
        with questions:
            render_questions(ctx)
