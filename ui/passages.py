"""Project-wide, local source search with private saved criteria."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from src.evidence_search import (
    MAX_INPUT,
    MAX_NAME,
    MAX_SECTION,
    SearchCriteria,
    forget_search,
    passage_preview,
    save_search,
    saved_searches,
    search_passages,
)
from src.paper_service import paper_access_snapshot
from src.reading_tags import list_reading_tags
from src.research_notebook import MAX_QUOTE, MAX_SELECTION, collect_excerpt
from ui.common import Workspace, empty, esc, go, handle_errors, open_paper, refresh, section
from ui.evidence import page_label
from ui.quote import select_quote

PAGE_SIZE = 6


def _load(criteria: SearchCriteria | None) -> None:
    st.session_state.update(evidence_query=criteria, evidence_page=0)
    # Replace the whole form so the browser cannot submit stale inputs
    # after clearing criteria or switching to a saved search.
    st.session_state["evidence_form"] = st.session_state.get("evidence_form", 0) + 1


def open_passages(ctx: Workspace, query: str = "", *, waiting_for: list[str] | None = None) -> None:
    st.session_state[f"library_view_{ctx.scope}"] = "跨篇检索"
    if query:
        _load(SearchCriteria(query))
    st.session_state["evidence_pending"] = waiting_for
    go("论文库")


@st.fragment(run_every=2)
def _wait_for_samples(ctx: Workspace, papers: list[str]) -> None:
    ctx.ensure_current()
    current = [paper_access_snapshot(pid, ctx.user_id) for pid in papers]
    ready = [row for row in current if row and row["parse_status"] == "succeeded"]
    if all(row and row["parse_status"] in ("queued", "running", "succeeded") for row in current):
        if len(ready) == len(papers):
            st.session_state.pop("evidence_pending", None)
            refresh("可以分别点击两篇论文的「摘录并对照」，再打开「查看对照」。")
        st.progress(len(ready) / len(papers), text=f"正在解析示例论文 · {len(ready)} / {len(papers)}")
        st.caption("正文就绪后将自动显示检索结果。等待时间较长时，请在任务中心检查后台状态。")
    else:
        st.warning("部分示例论文未能解析，可在任务中心查看详情。")
    if st.button("直接进入检索", key="skip_example_wait"):
        st.session_state.pop("evidence_pending", None)
        st.rerun()


def _saved(ctx: Workspace) -> None:
    scope = (ctx.user_id, ctx.team_id, ctx.project_id)
    saved = saved_searches(*scope)
    if not saved:
        return
    with st.popover(
        "已保存的检索",
        icon=":material/bookmarks:",
        key=f"saved_queries_{st.session_state.get('evidence_form', 0)}",
    ):
        sid = st.selectbox(
            "我的检索", list(saved), format_func=lambda k: saved[k][0], key=f"choose_search_{ctx.scope}"
        )
        _, criteria = saved[sid]
        st.text(criteria.text)
        st.caption(_summary(criteria))
        st.button("载入检索", on_click=_load, args=(criteria,), key=f"restore_search_{sid}", type="primary")
        if st.checkbox("移除这组检索条件", key=f"remove_search_{sid}"):
            if st.button("确认移除检索", key=f"forget_search_{sid}"):
                with handle_errors("移除检索"):
                    forget_search(*scope, sid)
                    refresh("已移除这组检索。论文和摘录都保留。")


def _save(ctx: Workspace, criteria: SearchCriteria) -> None:
    with st.popover("保存检索", icon=":material/bookmark_add:"):
        st.caption("保存条件后可以再次查找，也会包含后来导入的论文。仅你可见。")
        st.text(criteria.text)
        with st.form(f"keep_search_{ctx.scope}", border=False, clear_on_submit=True):
            name = st.text_input("检索名称", max_chars=MAX_NAME, placeholder="例如，基线与评价指标")
            if st.form_submit_button("保存检索条件", type="primary"):
                with handle_errors("保存检索"):
                    save_search(ctx.user_id, ctx.team_id, ctx.project_id, name, criteria)
                    refresh("已保存，可在「已保存的检索」中载入。")


def _summary(criteria: SearchCriteria) -> str:
    labels = ["全部包含" if criteria.match_all else "任一匹配"]
    if criteria.favorite:
        labels.append("仅收藏")
    if criteria.tag:
        labels.append("标签 " + criteria.tag)
    if criteria.section.strip():
        labels.append("章节 " + criteria.section.strip())
    return " · ".join(labels)


def _form(ctx: Workspace) -> SearchCriteria | None:
    criteria = st.session_state.get("evidence_query")
    tags = list_reading_tags(ctx.user_id, ctx.team_id, ctx.project_id)
    # Even after a label disappears, a saved query should yield no matches
    # instead of silently widening a user's filter to all papers.
    if criteria and criteria.tag and criteria.tag not in tags:
        tags.insert(0, criteria.tag)
    key = f"passage_{ctx.scope}_{st.session_state.get('evidence_form', 0)}"
    with st.form(key, border=False):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            text = st.text_input(
                "跨篇关键词",
                placeholder="多个词用 | 分开，空格保留在短语中",
                value=criteria.text if criteria else "",
                label_visibility="collapsed",
                icon=":material/search:",
                key=f"{key}_text",
                max_chars=MAX_INPUT,
            )
            submitted = st.form_submit_button("检索原文", type="primary", icon=":material/manage_search:")
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            match = st.segmented_control(
                "关键词关系",
                ["全部包含", "任一匹配"],
                default="任一匹配" if criteria and not criteria.match_all else "全部包含",
                key=f"{key}_match",
                required=True,
                label_visibility="collapsed",
            )
            favorite = st.checkbox(
                "只看收藏", key=f"{key}_favorite", value=bool(criteria and criteria.favorite)
            )
            with st.popover("限定范围", icon=":material/tune:"):
                part = st.text_input(
                    "章节名包含",
                    placeholder="如 Results 或 方法",
                    key=f"{key}_section",
                    max_chars=MAX_SECTION,
                    value=criteria.section if criteria else "",
                )
                labels = ["", *tags]
                tag = st.selectbox(
                    "限定标签",
                    labels,
                    index=labels.index(criteria.tag) if criteria else 0,
                    format_func=lambda label: label or "全部标签",
                    key=f"{key}_tag",
                )
    if submitted:
        try:
            criteria = SearchCriteria(text.strip(), match == "全部包含", part.strip(), favorite, tag)
        except ValueError as exc:
            st.session_state.pop("evidence_query", None)
            st.error(str(exc))
            return None
        st.session_state.update(evidence_query=criteria, evidence_page=0)
    return criteria


def _row(ctx: Workspace, row: dict[str, Any], criteria: SearchCriteria) -> None:
    pid, page, chunk = row["paper_id"], int(row["page_num"]), row["chunk_id"]
    # Bind each button to its source contents, never to a row number.
    key = hashlib.sha256(repr((pid, chunk, page, row["text"])).encode()).hexdigest()[:24]
    spans = passage_preview(row["text"], criteria.terms)
    preview = "".join(f"<mark>{esc(s)}</mark>" if hit else esc(s) for s, hit in spans)
    detail = " · ".join([page_label(page), row["section_title"] or "正文"])
    if len(criteria.terms) > 1:
        detail += f" · 命中 {row['coverage']} / {len(criteria.terms)} 个词"
    st.html(
        f'<article class="pm-passage"><h3>{esc(row["file_name"])}</h3>'
        f'<div class="pm-meta">{esc(detail)}</div><div class="pm-match">{preview}</div></article>'
    )
    with st.container(horizontal=True, gap="xsmall"):
        if st.button("定位原文", icon=":material/my_location:", key=f"jump_passage_{key}", type="tertiary"):
            open_paper(ctx, pid, source_id=chunk)
        if page > 0 and st.button(
            f"PDF 第 {page} 页", icon=":material/picture_as_pdf:", key=f"pdf_passage_{key}", type="tertiary"
        ):
            open_paper(ctx, pid, pdf_page=page)
        selected = st.session_state.get("compare_excerpts", [])
        if len(row["text"].strip()) <= MAX_QUOTE and st.button(
            "摘录并对照",
            key=f"compare_passage_{key}",
            type="tertiary",
            icon=":material/compare_arrows:",
            disabled=len(selected) >= MAX_SELECTION,
            help="保存此片段为个人摘录，并加入当前对照。最多同时对照四条。",
        ):
            with handle_errors("加入对照"):
                eid = collect_excerpt(
                    ctx.user_id, pid, chunk, row["text"], page=page, project_id=ctx.project_id
                )
                if eid in selected:
                    st.toast("这段原文已在对照中。")
                else:
                    st.session_state["compare_excerpts"] = [*selected, eid]
                    refresh("已保存摘录并加入对照。")
        if st.button("自选原句", key=f"exact_passage_{key}", icon=":material/format_quote:", type="tertiary"):
            select_quote(ctx, pid, row)


def render_passages(ctx: Workspace) -> None:
    if pending := st.session_state.get("evidence_pending"):
        _wait_for_samples(ctx, pending)
        return
    criteria = _form(ctx)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        _saved(ctx)
        if criteria:
            _save(ctx, criteria)
            st.button("清空条件", on_click=_load, args=(None,), type="tertiary")
        if selected := st.session_state.get("compare_excerpts"):
            if st.button(f"查看对照（{len(selected)}）", icon=":material/compare_arrows:"):
                st.session_state["pending_research"] = "原文摘录"
                go("研究笔记")
    if not criteria:
        st.caption("在本机搜索当前项目的已解析正文，无需模型或向量索引。每组最多 6 个关键词。")
        empty(
            "从不同论文中寻找同一项证据",
            "例如输入 precision | recall，选择「全部包含」，查找同时提到两个指标的片段。选「任一匹配」可以查找同义词或中英文术语。",
        )
        return
    page = st.session_state.get("evidence_page", 0)
    rows = search_passages(
        ctx.user_id, ctx.team_id, ctx.project_id, criteria, limit=PAGE_SIZE, offset=page * PAGE_SIZE
    )
    if not rows and page:
        st.session_state["evidence_page"] = 0
        st.rerun()
    summary = " · ".join((" / ".join(criteria.terms), _summary(criteria)))
    if not rows:
        st.html(f'<div class="pm-meta">{esc(summary)}</div>')
        empty("没有找到匹配片段", "请换用原文中的短语，尝试「任一匹配」，或检查论文是否已经解析。")
        return
    total = rows[0]["hit_count"]
    section(f"{rows[0]['paper_count']} 篇论文 · {total} 个片段", "优先展示不同论文的证据")
    st.html(f'<div class="pm-meta pm-query">{esc(summary)}</div>')
    for row in rows:
        _row(ctx, row, criteria)
    if total > PAGE_SIZE:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button(
                "上一页",
                key="prev_evidence",
                disabled=not page,
                on_click=st.session_state.update,
                args=({"evidence_page": page - 1},),
            )
            st.caption(f"第 {page + 1} / {(total + PAGE_SIZE - 1) // PAGE_SIZE} 页")
            st.button(
                "下一页",
                key="next_evidence",
                disabled=(page + 1) * PAGE_SIZE >= total,
                on_click=st.session_state.update,
                args=({"evidence_page": page + 1},),
            )
