"""Evidence lookup, model-assisted QA, feedback, and a private notebook."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import settings
from src.application.study_workflow import answer_paper_question
from src.reading_service import (
    find_in_document,
    question_history,
)
from src.summary_pipeline import SummaryPipeline
from ui.answers import render_answer, render_reference
from ui.cards import render_card_composer
from ui.common import (
    Workspace,
    empty,
    handle_errors,
    named_choice,
    paged_records,
    section,
)
from ui.evidence import page_label
from ui.notes import render_notes
from ui.quote import select_quote


def _guide(ctx: Workspace, paper: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> None:
    panel = st.expander("原文导读", icon=":material/format_list_bulleted:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        items = SummaryPipeline.highlights(chunks.values())
        if not items:
            st.caption("没有找到适合摘录的段落。请直接阅读原文。")
            return
        st.caption("按章节从论文中选取的原句。点击回到原文，可查看完整上下文。")
        for i, item in enumerate(items, 1):
            render_reference(ctx, paper, item, i, "guide", chunks)


def _browse(ctx: Workspace, paper: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> None:
    """All parsed chunks are browsable even if indexing hasn't finished."""
    if not chunks:
        return
    pid = paper["paper_id"]
    panel = st.expander("浏览全部片段", icon=":material/subject:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        sections = list(dict.fromkeys(str(c.get("section_title") or "正文") for c in chunks.values()))
        choice = st.selectbox(
            "片段章节", [None, *sections], format_func=lambda s: s or "全部章节", key=f"browse_section_{pid}"
        )
        candidates = [
            (i, c)
            for i, c in enumerate(chunks.values(), 1)
            if not choice or (c.get("section_title") or "正文") == choice
        ]
        if not candidates:
            st.caption("当前章节没有可显示的片段。")
            return
        controls = {i: c for i, c in candidates}
        index = st.selectbox(
            "选择原文片段",
            list(controls),
            key=f"browse_piece_{pid}",
            format_func=lambda i: (
                f"#{i} · {page_label(controls[i].get('page_num'))} · {str(controls[i].get('text', '')).strip()[:48]}"
            ),
        )
        current = controls[index]
        kind = {"text": "正文", "table": "表格", "multimodal": "图文"}.get(current.get("chunk_type"), "正文")
        st.caption(f"{kind} · 共 {len(controls)} 个片段")
        render_reference(ctx, paper, current, index, "browse", chunks)
        if st.button("自选原句并批注", icon=":material/format_quote:", key=f"custom_{pid}_{index}"):
            select_quote(ctx, pid, current)


def _lookup(ctx: Workspace, paper: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> None:
    pid = paper["paper_id"]
    with st.form(f"search_form_{pid}", border=False):
        query = st.text_input(
            "查找原文",
            placeholder="关键词或图表编号",
            max_chars=300,
            key=f"find_{pid}",
            icon=":material/search:",
        )
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            exact = st.checkbox(
                "完整短语", key=f"exact_{pid}", help="仅查找连续出现的文本，英文字母不区分大小写。"
            )
            submitted = st.form_submit_button("查找片段", type="primary")
    if submitted:
        st.session_state["pm_search"] = (pid, query.strip(), exact)
    active = st.session_state.get("pm_search")
    if not active or active[0] != pid:
        st.caption("在本机查找关键词或图表编号。勾选「完整短语」可精确匹配符号和原句。")
        return
    if not active[1]:
        st.info("请输入关键词。")
        return
    with handle_errors("查找原文"):
        matches = find_in_document(ctx.user_id, pid, active[1], exact=active[2])
        if matches.message:
            st.caption(matches.message)
        if not matches.rows:
            empty("未找到匹配段落", "试试较短的关键词或论文中的原文术语。")
        for i, result in enumerate(matches.rows, 1):
            render_reference(ctx, paper, result, i, "search", chunks, highlight=active[1])


def _qa(ctx: Workspace, paper: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> None:
    pid = paper["paper_id"]
    if not ctx.editable:
        st.caption("只读成员可以浏览原文和个人历史，提问需要编辑权限。")
    elif not settings.deepseek_api_key:
        st.info("当前未启用模型问答。可在“查找原文”中直接搜索证据，或到“账户与设置”查看配置。")
    elif paper["parse_status"] != "succeeded" or paper["index_status"] not in {"succeeded", "partial"}:
        st.caption("完成索引后就可以开始提问。")
    else:
        with st.form(f"ask_{pid}", border=False):
            question = st.text_area(
                "向论文提问", placeholder="例如，作者如何验证方法的有效性？", max_chars=3000, height=105
            )
            ask = st.form_submit_button(
                "提交问题", icon=":material/arrow_upward:", type="primary", width="stretch"
            )
        st.caption("所选论文片段和问题将发送给已配置的模型。请核对引用原文。")
        if ask:
            with handle_errors("提问"), st.spinner("正在检索论文并整理证据…"):
                result = answer_paper_question(
                    pid, question, user_id=ctx.user_id, session_version=ctx.session_version
                )
                ctx.ensure_current()
                st.session_state["recent_answer"] = result["qa_record"]
                for key in ("history", "qa_search", "qa_page"):
                    st.session_state.pop(f"{key}_{pid}", None)
                if result["qa_log_save_failed"]:
                    st.warning("本次回答未能保存，请及时复制。")

    search_key = f"qa_search_{pid}"
    phrase = st.session_state.get(search_key, "").strip()
    history = paged_records(
        f"qa_page_{pid}",
        (ctx.scope, phrase),
        lambda limit, offset: question_history(ctx.user_id, pid, limit=limit, offset=offset, query=phrase),
    )
    latest = st.session_state.get("recent_answer", {})
    if latest.get("paper_id") == pid and not latest.get("qa_log_id") and not phrase:
        history.insert(0, latest)
    if not history and not phrase:
        return
    section("我的问答")
    st.text_input(
        "搜索问答记录",
        placeholder="搜索问题或回答",
        max_chars=300,
        key=search_key,
        label_visibility="collapsed",
    )
    if not history:
        st.caption("没有匹配的问答，清空搜索框可查看全部记录。")
        return
    records = {row["qa_log_id"] or 0: row for row in history}
    selected = named_choice(
        "查看历史提问",
        f"history_{pid}",
        {k: " ".join(row["question"].split())[:85] for k, row in records.items()},
        collapsed=True,
    )
    record = records[selected]
    if latest.get("paper_id") == pid and selected and latest.get("qa_log_id") == selected:
        record = {**record, **latest}
    render_answer(ctx, paper, record, chunks)


def render_study_tools(ctx: Workspace, paper: dict[str, Any], document: dict[str, Any]) -> None:
    pid = paper["paper_id"]
    clipped = st.session_state.pop("show_notes", None) == pid
    if clipped:
        st.session_state[f"tools_{pid}"] = "笔记"
    if st.session_state.pop("reset_notes", None) == pid or clipped:
        st.session_state.pop(f"version_{pid}", None)
    with st.container(key="pm_tools"):
        find, ask, notes, cards = st.tabs(
            ["查找原文", "问答", "笔记", "卡片"], key=f"tools_{pid}", on_change="rerun"
        )
        if find.open or ask.open:
            chunks = {c["chunk_id"]: c for c in document["chunks"]}
            if find.open:
                with find:
                    _lookup(ctx, paper, chunks)
                    _guide(ctx, paper, chunks)
                    _browse(ctx, paper, chunks)
            else:
                with ask:
                    _qa(ctx, paper, chunks)
        if notes.open:
            with notes:
                render_notes(ctx, paper)
        if cards.open:
            with cards:
                render_card_composer(ctx, paper)
