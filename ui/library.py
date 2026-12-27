"""Project library, paged search, recent papers, and guarded bulk actions."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from src.application.paper_workflow import queue_index_build_for_paper, queue_upload_processing_pipeline
from src.paper_service import delete_team_papers, format_file_size, list_accessible_papers
from src.reading_service import READING_STAGES, set_favorite
from src.reading_tags import list_reading_tags
from ui.common import (
    STATUS,
    Workspace,
    empty,
    esc,
    go,
    handle_errors,
    heading,
    illustration,
    open_paper,
    refresh,
    section,
    status,
)

PAGE_SIZE = 12
PAPER_ICON = """<svg viewBox="0 0 26 30" width="26" height="30" fill="none" stroke="#116b5d"
 stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
 <path d="M4 2h12l6 6v20H4zM16 2v7h6M8 14h10M8 18h10M8 22h6"/></svg>"""


def _paper_status(paper: dict[str, Any]) -> str:
    if paper["parse_status"] != "succeeded":
        return status(paper["parse_status"], "解析")
    index = paper["index_status"]
    if index == "succeeded":
        return '<span class="pm-status pm-success">可检索</span>'
    if index == "partial":
        channel = {"bm25": "关键词检索", "vector": "向量检索"}.get(
            paper.get("index_channels"), "可检索（单路）"
        )
        return f'<span class="pm-status pm-success">{channel}</span>'
    return status(index, "索引")


def paper_row(ctx: Workspace, paper: dict[str, Any], prefix: str) -> None:
    pid = paper["paper_id"]
    key = f"{prefix}_{pid}"
    page_info = (
        f"{int(paper['page_count'])} 页"
        if paper["page_count"]
        else format_file_size(paper["file_size_bytes"])
    )
    info = [page_info, READING_STAGES.get(paper["stage"], "待读")]
    if prefix == "library":
        info.extend(
            (paper.get("project_name"), paper.get("owner_username"), str(paper.get("created_at", ""))[:10])
        )
    if paper["translation_status"] == "succeeded":
        info.append("含译文")
    if paper.get("pdf_bookmark"):
        info.append(f"书签在第 {paper['pdf_bookmark']} 页")
    tags = paper.get("tags") or []
    labels = " · ".join(tags[:3]) + (f" 等 {len(tags)} 个" if len(tags) > 3 else "")
    if labels:
        info.append("标签 " + labels)
    hit = paper.get("body_hit")
    snippet = ""
    if hit:
        snippet = (
            f'<div class="pm-match">第 {esc(hit["page_num"])} 页 · {esc(hit["before"])}'
            f"<mark>{esc(hit['match'])}</mark>{esc(hit['after'])}</div>"
        )
    meta = "".join(f"<span>{esc(item)}</span>" for item in info if item)
    with st.container(key=f"pm_row_{key}", horizontal=True, vertical_alignment="center", gap="small"):
        st.html(f"""<div class="pm-line">{illustration(PAPER_ICON, "pm-paper-icon")}<div>
            <strong>{esc(paper["file_name"])}</strong>
            <div class="pm-meta">{_paper_status(paper)}{meta}</div>{snippet}</div></div>""")
        with st.container(horizontal=True, width="content", vertical_alignment="center", gap="xsmall"):
            if st.button(
                "已收藏" if paper["favorite"] else "收藏",
                type="tertiary",
                key=f"favorite_{key}",
                icon=":material/bookmark:" if paper["favorite"] else ":material/bookmark_border:",
            ):
                set_favorite(ctx.user_id, pid, not paper["favorite"])
                st.rerun()
            if st.button(
                "定位原文" if hit else "打开",
                key=f"open_{key}",
                icon=":material/arrow_outward:",
                icon_position="right",
            ):
                open_paper(ctx, pid, source_id=hit["chunk_id"] if hit else None)


def recent_papers(ctx: Workspace) -> None:
    papers = list_accessible_papers(
        ctx.user_id, ctx.team_id, project_id=ctx.project_id, limit=5, order="opened", summary=True
    )
    if not papers:
        if not ctx.editable:
            empty("当前项目暂无论文", "请选择其他项目，或请团队编辑者上传 PDF。")
        else:
            section("开始阅读")
            st.caption("上传后会自动解析和建立索引。等候期间可以离开此页，稍后从论文库继续阅读。")
            if st.button("查看论文库", icon=":material/folder_open:"):
                go("论文库")
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        section("最近阅读" if papers[0].get("opened_at") else "最近更新", ctx.project_name)
        if st.button("全部论文", type="tertiary", icon=":material/arrow_forward:", icon_position="right"):
            go("论文库")
    for paper in papers:
        paper_row(ctx, paper, "recent")


@st.dialog("删除论文")
def _confirm_delete(ctx: Workspace, papers: list[dict[str, Any]]) -> None:
    ctx.ensure_current()
    st.write(f"将从团队删除 {len(papers)} 篇论文。所有成员的文件、阅读笔记、卡片和关联任务也会移除。")
    for paper in papers[:5]:
        st.text(paper["file_name"])
    if len(papers) > 5:
        st.caption(f"另有 {len(papers) - 5} 篇。")
    st.caption("向量数据由后台清理，已留存的问答与反馈记录会解除论文关联。此操作无法撤销。")
    if st.button("确认删除论文", type="primary", width="stretch"):
        with handle_errors("删除论文"):
            ids = [paper["paper_id"] for paper in papers]
            result = delete_team_papers(ctx.user_id, ctx.team_id, ids)
            if st.session_state.get("active_paper_id") in ids:
                st.session_state.pop("active_paper_id", None)
                st.session_state.pop("document", None)
            msg = f"已删除 {result['deleted']} 篇论文。"
            if result["file_errors"]:
                msg += "部分运行文件未清理，请管理员查看日志。"
            refresh(msg)


def _bulk_actions(ctx: Workspace, rows: list[dict[str, Any]]) -> None:
    with st.expander("批量处理", icon=":material/checklist:"):
        papers = {row["paper_id"]: row for row in rows}
        selection = hashlib.sha256(",".join(papers).encode()).hexdigest()[:16]
        chosen = st.multiselect(
            "选择本页论文",
            list(papers),
            format_func=lambda pid: papers[pid]["file_name"],
            placeholder="按文件名选择一篇或多篇",
            key=f"selected_{ctx.scope}_{selection}",
        )
        with st.container(horizontal=True):
            process = st.button("补全解析与索引", disabled=not chosen, icon=":material/play_arrow:")
            rebuild = st.button("重建索引", disabled=not chosen, icon=":material/refresh:")
            if st.button("删除所选", disabled=not chosen, icon=":material/delete_outline:"):
                _confirm_delete(ctx, [papers[pid] for pid in chosen])
        if process or rebuild:
            queued, skipped = 0, 0
            for pid in chosen:
                try:
                    if process:
                        result = queue_upload_processing_pipeline(papers[pid], user_id=ctx.user_id)
                        if not (result["parse_job_id"] or result["index_job_id"]):
                            skipped += 1
                            continue
                    else:
                        queue_index_build_for_paper(pid, user_id=ctx.user_id)
                    queued += 1
                except (PermissionError, ValueError):
                    skipped += 1
            refresh(f"{queued} 篇已提交或正在处理，{skipped} 篇无需处理或暂不符合条件。")


def render_library(ctx: Workspace) -> None:
    heading("论文库", "查找项目论文、筛选阅读进度，或按正文中的关键词定位资料。")
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    query = left.text_input(
        "搜索论文",
        placeholder="文件名、论文编号、我的笔记或标签",
        max_chars=200,
        icon=":material/search:",
        key=f"library_search_{ctx.scope}",
    )
    sort = right.selectbox("排序", ["最近更新", "最近阅读", "最新上传", "按文件名"])
    with st.container(horizontal=True, vertical_alignment="center"):
        stage = st.segmented_control(
            "阅读状态",
            ["全部", *READING_STAGES.values()],
            required=True,
            default="全部",
            label_visibility="collapsed",
        )
        starred = st.checkbox("仅收藏")
        fulltext = st.checkbox("搜索正文")
    with st.expander("更多筛选", icon=":material/tune:"):
        from src.team_service import list_team_members

        members = {m["user_id"]: m["username"] for m in list_team_members(ctx.user_id, ctx.team_id)}
        left, right = st.columns(2)
        entire = left.checkbox("包含团队其他项目")
        uploader = right.selectbox(
            "上传人", [0, *members], format_func=lambda uid: members.get(uid, "全部上传人")
        )
        parse = left.selectbox(
            "解析状态",
            ["", "not_started", "queued", "running", "succeeded", "failed"],
            format_func=lambda x: STATUS[x][0] if x else "全部状态",
        )
        index = right.selectbox(
            "索引状态",
            ["", "unknown", "queued", "running", "succeeded", "partial", "failed"],
            format_func=lambda x: STATUS[x][0] if x else "全部状态",
        )
        tag = ""
        labels = list_reading_tags(ctx.user_id, ctx.team_id, None if entire else ctx.project_id)
        if labels:
            tag = st.selectbox(
                "我的标签",
                ["", *labels],
                format_func=lambda value: value or "全部标签",
                key=f"library_tag_{ctx.scope}_{entire}",
            )
    filters = dict(
        tag=tag,
        project_id=None if entire else ctx.project_id,
        search_query=query,
        uploader_user_id=uploader or None,
        parse_status=parse,
        index_status=index,
        stage=next((k for k, v in READING_STAGES.items() if v == stage), None),
        favorite_only=starred,
        search_body=fulltext,
        order={"最近更新": "updated", "最近阅读": "opened", "最新上传": "created", "按文件名": "name"}[sort],
    )
    fingerprint = hashlib.sha256(repr((ctx.scope, filters)).encode()).hexdigest()
    if st.session_state.get("paper_filters") != fingerprint:
        st.session_state.update(library_page=0, paper_filters=fingerprint)
    page = st.session_state.get("library_page", 0)
    papers = list_accessible_papers(
        ctx.user_id,
        ctx.team_id,
        limit=PAGE_SIZE,
        offset=page * PAGE_SIZE,
        summary=True,
        include_total=True,
        **filters,
    )
    if tag:
        st.html(f'<div class="pm-meta">按我的标签筛选 · {esc(tag)}</div>')
    if not papers:
        if page:
            st.session_state["library_page"] = page - 1
            st.rerun()
        empty("暂时没有匹配的论文", "试试更短的关键词，或调整阅读状态、项目和收藏筛选。")
        if st.button("返回工作台", icon=":material/arrow_back:"):
            st.session_state.pop("active_paper_id", None)
            go("论文工作台")
        return
    total = int(papers[0]["result_count"])
    section(f"{total} 篇论文", "整个团队" if entire else ctx.project_name)
    if ctx.editable:
        _bulk_actions(ctx, papers)
    for row in papers:
        paper_row(ctx, row, "library")
    if total > PAGE_SIZE:
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button("上一页", disabled=not page):
                st.session_state["library_page"] = page - 1
                st.rerun()
            st.caption(f"第 {page + 1} / {(total + PAGE_SIZE - 1) // PAGE_SIZE} 页")
            if st.button("下一页", disabled=(page + 1) * PAGE_SIZE >= total):
                st.session_state["library_page"] = page + 1
                st.rerun()
