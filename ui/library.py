"""Project library, paged search, recent papers, and guarded bulk actions."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from config import settings
from src.application.paper_workflow import queue_index_build_for_paper, queue_upload_processing_pipeline
from src.example_paper import sample_pdf
from src.paper_service import delete_team_papers, format_file_size, list_accessible_papers
from src.project_files import move_papers
from src.reading_service import READING_STAGES, set_favorite
from src.reading_tags import list_reading_tags
from src.recycle_bin import move_to_trash, restore_paper, trashed_papers
from src.team_service import list_projects
from ui.common import (
    STATUS,
    Workspace,
    display_time,
    empty,
    esc,
    go,
    handle_errors,
    heading,
    illustration,
    open_paper,
    paged_records,
    refresh,
    section,
    status,
)
from ui.passages import open_passages, render_passages
from ui.return_path import reset_library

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
            (
                paper.get("project_name"),
                paper.get("owner_username"),
                display_time(paper.get("created_at"), date_only=True),
            )
        )
    if paper["translation_status"] == "succeeded":
        info.append("含译文")
    bookmark = paper.get("pdf_bookmark")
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
            if bookmark and st.button(
                f"从第 {int(bookmark)} 页继续",
                type="tertiary",
                key=f"resume_{key}",
                icon=":material/auto_stories:",
            ):
                open_paper(ctx, pid, pdf_page=int(bookmark))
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


_SAMPLE_SPREAD = """<svg viewBox="0 0 308 178" fill="none" stroke-linejoin="round">
<g transform="translate(38 26) rotate(-9 57 69)">
 <rect x="3" y="4" width="111" height="135" rx="3" fill="#dfe8de"/>
 <rect width="111" height="135" rx="3" fill="#fffffc" stroke="#79988c"/>
 <path d="M13 16h84" stroke="#116b5d" stroke-width="2"/>
 <path d="M13 30h54m-54 6h42m-42 27h21m-21 31h26" stroke="#294b47" stroke-width="3"/>
 <path d="M13 46h84m-84 5h73m-73 21h84m-84 5h80m-80 5h62m-62 21h84m-84 5h74m-74 5h62" stroke="#9db4aa" stroke-width="1.5"/>
</g>
<g transform="translate(129 14) rotate(6 61 74)">
 <rect x="4" y="4" width="121" height="148" rx="3" fill="#dce8df"/>
 <rect width="121" height="148" rx="3" fill="#fffffc" stroke="#568375"/>
 <path d="M14 18h94" stroke="#116b5d" stroke-width="2"/>
 <path d="M91 -1h14v35l-7-6-7 6z" fill="#bd623b"/>
 <text x="14" y="39" fill="#183f37" font-family="Georgia,serif" font-size="12" font-weight="bold">3 Results</text>
 <path d="M13 52h69" stroke="#f7d69c" stroke-width="7"/>
 <path d="M14 52h79m-79 6h93m-93 6h58m-58 64h93m-93 6h66" stroke="#82998f" stroke-width="1.6"/>
 <rect x="14" y="79" width="93" height="35" rx="2" fill="#eef4ef"/>
 <text x="20" y="94" fill="#105d51" font-family="Georgia,serif" font-size="12" font-weight="bold">91%</text>
 <path d="M20 103h81" stroke="#c4d7ce" stroke-width="6"/><path d="M20 103h74" stroke="#167360" stroke-width="6"/>
</g>
<path d="M225 67q38-24 63 4l-10-2m10 2-2-10" stroke="#b15531" stroke-width="1.8" stroke-linecap="round"/>
</svg>"""


def _starter() -> None:
    with st.container(key="pm_starter"):
        text, image = st.columns([2, 1], vertical_alignment="center")
        with text:
            section("试读一篇两页短文")
            st.write(
                "下载示例后，在上方选择这个文件。搜索 **Marigold**，在第 2 页核对图表里的召回率，再给这一页加个书签。"
            )
            st.html(
                '<p class="pm-sample-caption">示例数据为虚构。下载不会写入论文库，导入后按当前设置处理。</p>'
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                st.download_button(
                    "下载示例 PDF",
                    lambda: sample_pdf(illustrated=True),
                    file_name="PaperMate 示例论文.pdf",
                    mime="application/pdf",
                    on_click="ignore",
                    icon=":material/download:",
                )
                if st.button("查看论文库", type="tertiary", icon=":material/folder_open:"):
                    go("论文库")
        image.html(illustration(_SAMPLE_SPREAD, "pm-sample-spread"))


def recent_papers(ctx: Workspace) -> None:
    papers = list_accessible_papers(
        ctx.user_id, ctx.team_id, project_id=ctx.project_id, limit=5, order="opened", summary=True
    )
    if not papers:
        if not ctx.editable:
            empty("当前项目暂无论文", "请选择其他项目，或请团队编辑者上传 PDF。")
        elif not settings.preview:
            _starter()
        else:
            section("开始阅读")
            st.caption("上传后会自动解析和建立索引。等候期间可以离开此页，稍后从论文库继续阅读。")
            if st.button("查看论文库", icon=":material/folder_open:"):
                go("论文库")
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        section("最近阅读" if papers[0].get("opened_at") else "最近更新", ctx.project_name)
        if len(papers) > 1 and st.button("跨篇检索", type="tertiary", icon=":material/manage_search:"):
            open_passages(ctx)
        if st.button("全部论文", type="tertiary", icon=":material/arrow_forward:", icon_position="right"):
            go("论文库")
    for paper in papers:
        paper_row(ctx, paper, "recent")


@st.dialog("移入回收站")
def _confirm_move(ctx: Workspace, papers: list[dict[str, Any]]) -> None:
    ctx.ensure_current()
    st.write(f"将从团队论文库移走 {len(papers)} 篇论文。恢复后，所有成员的笔记、问答和卡片也会恢复。")
    for paper in papers[:5]:
        st.text(paper["file_name"])
    if len(papers) > 5:
        st.caption(f"另有 {len(papers) - 5} 篇。")
    st.caption("文件继续占用磁盘，回收站不会自动清空。编辑成员可以恢复，管理员可以永久删除。")
    if st.button("确认移入回收站", type="primary", width="stretch"):
        with handle_errors("移入回收站"):
            ids = [paper["paper_id"] for paper in papers]
            revisions = {p["paper_id"]: p["library_revision"] for p in papers}
            count = move_to_trash(ctx.user_id, ctx.team_id, ids, revisions=revisions)
            if st.session_state.get("active_paper_id") in ids:
                for key in ("active_paper_id", "document", "reader_html", "pdf_render", "source_request"):
                    st.session_state.pop(key, None)
            refresh(f"已将 {count} 篇论文移入回收站。")


@st.dialog("永久删除论文")
def _confirm_purge(ctx: Workspace, row: dict[str, Any]) -> None:
    ctx.ensure_current()
    st.text(row["file_name"])
    st.warning(
        "永久删除会清除 PDF、解析文件、所有成员的笔记、卡片和未反馈的私人问答。已提交反馈的问答和处理记录会保留。此操作无法撤销。"
    )
    sure = st.checkbox("我确认永久删除这篇论文及相关资料", key=f"purge_check_{row['trash_id']}")
    if st.button("确认永久删除", type="primary", disabled=not sure, width="stretch"):
        with handle_errors("永久删除"):
            pid = row["paper_id"]
            result = delete_team_papers(
                ctx.user_id, ctx.team_id, [pid], trash_receipts={pid: row["trash_id"]}
            )
            message = "已永久删除论文。"
            if result["file_errors"]:
                message += "部分文件未清理，请管理员检查日志。"
            refresh(message)


def _recycle_bin(ctx: Workspace) -> None:
    st.caption("当前团队所有项目 · 论文按移除时间排序。恢复后会回到原项目，回收站不会自动清空。")
    phrase = st.text_input(
        "搜索回收站",
        placeholder="搜索论文文件名",
        key=f"trash_search_{ctx.team_id}",
        max_chars=200,
        icon=":material/search:",
    )
    rows = paged_records(
        "trash_page",
        (ctx.team_id, phrase),
        lambda limit, offset: trashed_papers(
            ctx.user_id, ctx.team_id, None, query=phrase, limit=limit, offset=offset
        ),
        size=PAGE_SIZE,
    )
    if not rows:
        empty(
            "没有匹配的论文" if phrase else "回收站是空的",
            "换一个文件名试试。" if phrase else "移入回收站的论文会显示在这里。",
        )
    for row in rows:
        rid = row["trash_id"]
        info = [
            row["project_name"] or "未分配项目",
            format_file_size(row["file_size_bytes"]),
            f"{row['removed_by'] or '原成员'} 移除",
            display_time(row["removed_at"]),
        ]
        meta = "".join(f"<span>{esc(s)}</span>" for s in info)
        with st.container(key=f"pm_row_bin_{rid}", horizontal=True, vertical_alignment="center", gap="small"):
            st.html(
                f'<div class="pm-line">{illustration(PAPER_ICON, "pm-paper-icon")}<div><strong>{esc(row["file_name"])}</strong><div class="pm-meta">{meta}</div></div></div>'
            )
            with st.container(horizontal=True, width="content", gap="xsmall"):
                if st.button("恢复论文", key=f"restore_{rid}", icon=":material/restore:"):
                    with handle_errors("恢复论文"):
                        restore_paper(ctx.user_id, ctx.team_id, row["paper_id"], rid)
                        refresh("已恢复到原项目。")
                if ctx.manager and st.button(
                    "永久删除", key=f"purge_{rid}", type="tertiary", icon=":material/delete_forever:"
                ):
                    _confirm_purge(ctx, row)


@st.dialog("移至其他项目")
def _transfer(ctx: Workspace, rows: list[dict[str, Any]]) -> None:
    ctx.ensure_current()
    sources = {r["project_id"] for r in rows}
    targets = {
        p["project_id"]: p["name"]
        for p in list_projects(ctx.user_id, ctx.team_id)
        if p["project_id"] not in sources
    }
    if not targets:
        st.info("请先在团队管理中创建另一个项目，或只选择同一项目中的论文。")
        return
    st.caption("仅在本团队内移动。所有成员的笔记、卡片、问答和历史任务随论文保留。")
    for row in rows:
        st.text(f"{row['file_name']} · {row['project_name'] or '未归档'}")
    target = st.selectbox(
        "目标项目", list(targets), index=None, format_func=targets.get, placeholder="选择接收论文的项目"
    )
    if st.button("确认移动", type="primary", disabled=target is None, key=f"move_to_{target}"):
        with handle_errors("移动论文"):
            selection = {r["paper_id"]: (r["project_id"], r["library_revision"]) for r in rows}
            count = move_papers(ctx.user_id, ctx.team_id, target, selection)
            st.session_state.pop("active_paper_id", None)
            st.session_state["pending_project"] = target
            go("论文库", f"已移动 {count} 篇论文，并切换到目标项目。")


def _bulk_actions(ctx: Workspace, rows: list[dict[str, Any]]) -> None:
    with st.expander("批量处理", icon=":material/checklist:"):
        papers = {row["paper_id"]: row for row in rows}
        revisions = [(r["paper_id"], r["library_revision"]) for r in rows]
        selection = hashlib.sha256(repr(revisions).encode()).hexdigest()[:16]
        labels = {pid: r["file_name"] for pid, r in papers.items()}
        if len(set(labels.values())) != len(labels):
            # A select widget serializes its labels. Always make them unique
            # when two PDFs share a filename, even within the same project.
            labels = {
                pid: f"{i} · {r['file_name']} · {r['project_name'] or '未归档'} · {r['owner_username'] or '已移除用户'}"
                for i, (pid, r) in enumerate(papers.items(), 1)
            }
        chosen = st.multiselect(
            "选择本页论文",
            list(papers),
            format_func=labels.get,
            placeholder="按文件名选择一篇或多篇",
            key=f"selected_{ctx.scope}_{selection}",
        )
        with st.container(horizontal=True):
            process = st.button("补全解析与索引", disabled=not chosen, icon=":material/play_arrow:")
            rebuild = st.button("重建索引", disabled=not chosen, icon=":material/refresh:")
            if ctx.manager and st.button(
                "移动到项目", disabled=not chosen, icon=":material/drive_file_move:"
            ):
                _transfer(ctx, [papers[pid] for pid in chosen])
            if st.button("移入回收站", disabled=not chosen, icon=":material/delete_outline:"):
                _confirm_move(ctx, [papers[pid] for pid in chosen])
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
    view_key = f"library_view_{ctx.scope}"
    views = ["项目论文", "跨篇检索"] + (["回收站"] if ctx.editable else [])
    if st.session_state.get(view_key) not in views:
        st.session_state.pop(view_key, None)
    view = st.segmented_control(
        "论文库视图",
        views,
        default=None if view_key in st.session_state else views[0],
        required=True,
        label_visibility="collapsed",
        key=view_key,
    )
    if view == "跨篇检索":
        render_passages(ctx)
        return
    if view == "回收站":
        _recycle_bin(ctx)
        return
    with st.container(key="pm_library_search"):
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        query = left.text_input(
            "搜索论文",
            placeholder="文件名、论文编号、我的笔记或标签",
            max_chars=200,
            icon=":material/search:",
            key=f"library_search_{ctx.scope}",
        )
        sort = right.selectbox(
            "排序", ["最近更新", "最近阅读", "最新上传", "按文件名"], key=f"library_sort_{ctx.scope}"
        )
    with st.container(horizontal=True, vertical_alignment="center"):
        stage = st.segmented_control(
            "阅读状态",
            ["全部", *READING_STAGES.values()],
            required=True,
            default=None if f"library_stage_{ctx.scope}" in st.session_state else "全部",
            key=f"library_stage_{ctx.scope}",
            label_visibility="collapsed",
        )
        with st.container(horizontal=True, width="content", gap="small"):
            starred = st.checkbox("仅收藏", key=f"library_star_{ctx.scope}")
            fulltext = st.checkbox("搜索正文", key=f"library_body_{ctx.scope}")
    with st.expander("更多筛选", icon=":material/tune:"):
        from src.team_service import list_team_members

        members = {m["user_id"]: m["username"] for m in list_team_members(ctx.user_id, ctx.team_id)}
        left, right = st.columns(2)
        entire = left.checkbox("包含团队其他项目", key=f"library_all_{ctx.scope}")
        upload_key = f"library_uploader_{ctx.scope}"
        if st.session_state.get(upload_key, 0) not in (0, *members):
            st.session_state.pop(upload_key, None)
        uploader = right.selectbox(
            "上传人", [0, *members], format_func=lambda uid: members.get(uid, "全部上传人"), key=upload_key
        )
        parse = left.selectbox(
            "解析状态",
            ["", "not_started", "queued", "running", "succeeded", "failed"],
            format_func=lambda x: STATUS[x][0] if x else "全部状态",
            key=f"library_parse_{ctx.scope}",
        )
        index = right.selectbox(
            "索引状态",
            ["", "unknown", "queued", "running", "succeeded", "partial", "failed"],
            format_func=lambda x: STATUS[x][0] if x else "全部状态",
            key=f"library_index_{ctx.scope}",
        )
        tag = ""
        labels = list_reading_tags(ctx.user_id, ctx.team_id, None if entire else ctx.project_id)
        tag_widget = f"library_tag_{ctx.scope}_{entire}"
        if st.session_state.get(tag_widget) and st.session_state[tag_widget] not in labels:
            st.session_state.pop(tag_widget, None)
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
    if any(
        (query, sort != "最近更新", stage != "全部", tag, starred, fulltext, entire, uploader, parse, index)
    ):
        st.button(
            "清除筛选",
            key="library_reset",
            type="tertiary",
            icon=":material/filter_alt_off:",
            on_click=reset_library,
            args=(ctx.scope,),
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
