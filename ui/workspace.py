"""Entrypoint for batch imports and the selected paper."""

from __future__ import annotations

import sqlite3
from typing import Any

import streamlit as st

from config import settings
from src.application import paper_workflow
from src.errors import AppError
from src.job_service import online_job_types, paper_task_states
from src.logger import get_logger
from src.paper_service import format_file_size, get_accessible_paper
from src.reading_service import reading_state, set_favorite
from ui.common import (
    ACTIVE,
    Workspace,
    esc,
    go,
    handle_errors,
    heading,
    open_paper,
    paper_content,
    refresh,
    section,
)
from ui.jobs import job_progress, processing_state, watch_paper
from ui.library import recent_papers
from ui.reader import render_pdf_viewer, render_reader
from ui.shell import worker_notice
from ui.study import render_study_tools

logger = get_logger(__name__)


def _privacy_hint() -> str:
    if settings.offline:
        return "离线模式 · PDF 解析和关键词检索均在本机完成。"
    services = []
    if settings.pdf_parse_provider == "mineru":
        services.append("PDF 将交给 MinerU 解析")
    if settings.embedding_api_key:
        services.append("文本将发送至向量服务")
    return "，".join(services) + "。" if services else "本地解析文本型 PDF，使用关键词检索。"


def _figure_choice(key: str, *, default: bool | None = None) -> bool:
    if settings.pdf_parse_provider == "mineru":
        selected = st.checkbox("保留插图、表格与公式截图", value=bool(default), key=key)
        if selected and settings.vlm_enabled and settings.vlm_api_key:
            st.caption("部分图片将发送至视觉模型生成描述。")
        return selected
    return st.checkbox(
        "保留 PDF 内嵌插图",
        value=True if default is None else default,
        key=key,
        help="本机提取正文页中的位图，同一张图片只保留一次。矢量图和完整排版请在 PDF 中查看。",
    )


def _import_files(ctx: Workspace, files: list[Any], include_images: bool) -> None:
    saved, reused, problems = [], 0, []
    with st.spinner("正在保存论文并安排后台任务…"):
        for upload in files:
            try:
                result = paper_workflow.save_uploaded_pdf_to_library(
                    file_name=upload.name,
                    file_bytes=upload.getvalue(),
                    user_id=ctx.user_id,
                    team_id=ctx.team_id,
                    project_id=ctx.project_id,
                    include_images=include_images,
                )
                saved.append(result["paper"]["paper_id"])
                reused += int(result["reused"])
            except AppError as exc:
                problems.append(f"{upload.name} · {exc.user_message}")
            except (OSError, sqlite3.Error, ValueError) as exc:
                logger.exception("Could not save an upload")
                message = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    and not isinstance(exc, UnicodeError)
                    or isinstance(exc, PermissionError)
                    and exc.errno is None
                    else "文件或数据库暂时无法写入"
                )
                problems.append(f"{upload.name} · {message}")
    st.session_state["upload_seq"] = st.session_state.get("upload_seq", 0) + 1
    if problems:
        st.session_state["import_errors"] = problems
    if saved:
        counts = f"新导入 {len(saved) - reused} 篇" + (f"，复用已有论文 {reused} 篇" if reused else "")
        if len(saved) == 1 and not problems:
            open_paper(ctx, saved[0], counts + "。")
        refresh(counts + "。可在任务中心查看处理进度。")
    st.rerun()


def _home(ctx: Workspace) -> None:
    heading("论文工作台", f"{ctx.team_name}  /  {ctx.project_name}")
    for error in st.session_state.pop("import_errors", []):
        st.html(f'<p class="pm-error">{esc(error)}</p>')
    if ctx.editable:
        with st.container(key="pm_drop", gap="small"):
            section("导入论文", f"支持多选 · 单篇上限 {settings.max_upload_mb} MB")
            if settings.preview:
                st.caption(
                    "这是独立的临时资料库，停止后会清除。示例论文的数据为虚构，可搜索 Marigold 核对第 2 页插图。"
                )
                if st.button("导入示例论文", icon=":material/auto_stories:"):
                    from src.example_paper import sample_pdf

                    with handle_errors("导入示例论文"):
                        result = paper_workflow.save_uploaded_pdf_to_library(
                            file_name="PaperMate 示例论文.pdf",
                            file_bytes=sample_pdf(illustrated=True),
                            user_id=ctx.user_id,
                            team_id=ctx.team_id,
                            project_id=ctx.project_id,
                            include_images=True,
                        )
                        open_paper(ctx, result["paper"]["paper_id"])
            figures = _figure_choice(f"import_figures_{ctx.scope}")
            st.caption(_privacy_hint())
            files = st.file_uploader(
                "选择 PDF，选中后自动导入",
                label_visibility="collapsed",
                type=["pdf"],
                accept_multiple_files=True,
                key=f"uploads_{ctx.scope}_{st.session_state.get('upload_seq', 0)}",
                max_upload_size=settings.max_upload_mb,
            )
            if files:
                _import_files(ctx, files, figures)
        if not {"parse", "index"}.issubset(online_job_types()):
            worker_notice({"parse", "index"})
    else:
        st.caption("当前团队角色为只读。你仍然可以收藏论文、查找原文并记录私人笔记。")
    recent_papers(ctx)


def _processing_panel(ctx: Workspace, paper: dict[str, Any]) -> None:
    pid = paper["paper_id"]
    active = any(paper[field] in ACTIVE for field in ("parse_status", "index_status", "translation_status"))
    latest = paper_task_states(ctx.user_id, ctx.team_id, pid)
    card = latest.get("card")
    card_id = card["job_id"] if card and card["status"] in ACTIVE else None
    if active or card_id:
        watch_paper(ctx, pid, processing_state(paper), card_id)
    elif paper["parse_status"] != "succeeded" or paper["index_status"] not in {"succeeded", "partial"}:
        st.html(job_progress(paper))

    for task, field in (
        ("parse", "parse_status"),
        ("index", "index_status"),
        ("translate", "translation_status"),
    ):
        if paper[field] == "failed":
            last = latest.get(task)
            message = (last or {}).get("error_message", "") or "请在任务中心查看详情。"
            st.html(f'<p class="pm-error">{esc(message[:250])}</p>')
            break
    if paper["parse_status"] == "succeeded":
        for task, label, field in (
            ("parse", "解析", "parse_status"),
            ("index", "构建索引", "index_status"),
            ("translate", "翻译", "translation_status"),
        ):
            previous = latest.get(task)
            if paper[field] in {"succeeded", "partial"} and previous and previous["status"] == "failed":
                st.warning(f"上次{label}没有完成，仍保留上一次成功的结果。可在任务中心查看原因并重试。")
    elif paper["parse_status"] in ACTIVE and paper.get("markdown_path"):
        st.caption("正在重新解析，当前显示上一次成功解析的版本。完成后会自动更新。")
    else:
        if not active and ctx.editable:
            if st.button("重新解析并构建索引", type="primary", icon=":material/restart_alt:"):
                with handle_errors("提交解析"):
                    paper_workflow.queue_upload_processing_pipeline(paper, user_id=ctx.user_id)
                    refresh("已提交解析和索引任务。")
        preview = st.expander("先查看 PDF 原件", on_change="rerun")
        if preview.open:
            with preview:
                render_pdf_viewer(paper)


def _file_tools(ctx: Workspace, paper: dict[str, Any], document: dict[str, Any]) -> None:
    pid = paper["paper_id"]
    panel = st.expander("文件信息与处理选项", icon=":material/tune:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        st.caption(
            f"{format_file_size(paper['file_size_bytes'])} · {paper['page_count']} 页 · "
            f"{paper['total_chars']:,} 字符 · {len(document['chunks'])} 个检索片段 · {paper['parser']}"
        )
        st.html(job_progress(paper))
        available = str(paper.get("index_channels") or "").split(",")
        if paper.get("index_channels") and paper["index_status"] in {"partial", "succeeded"}:
            channels = [
                title for field, title in (("vector", "向量"), ("bm25", "关键词")) if field in available
            ]
            st.caption("可用检索通道 · " + "、".join(channels))
        if not ctx.editable:
            return
        busy = any(paper[field] in ACTIVE for field in ("parse_status", "index_status", "translation_status"))
        if st.button("重建索引", disabled=busy, icon=":material/refresh:"):
            with handle_errors("提交索引"):
                paper_workflow.queue_index_build_for_paper(pid, user_id=ctx.user_id)
                refresh("已提交索引任务。")
        st.caption("重新解析成功后会替换正文、清除旧译文的关联并自动重建索引。个人笔记和卡片会保留。")
        figures = _figure_choice(f"reparse_figures_{pid}", default=bool(document.get("images")))
        st.caption(_privacy_hint())
        if st.button("重新解析论文", disabled=busy, icon=":material/document_scanner:"):
            with handle_errors("提交解析"):
                paper_workflow.queue_paper_parse(
                    pid, user_id=ctx.user_id, include_images=figures, auto_index=True
                )
                refresh("已提交重新解析任务。")


def _open_document(ctx: Workspace, paper: dict[str, Any]) -> None:
    pid = paper["paper_id"]
    info = [
        f"{paper['page_count']} 页" if paper["page_count"] else "PDF",
        format_file_size(paper["file_size_bytes"]),
        paper["project_name"],
        paper.get("owner_username"),
    ]
    progress = reading_state(ctx.user_id, pid)
    favorite = progress["favorite"]
    paper = dict(paper, pdf_bookmark=progress.get("pdf_bookmark"))
    if paper["pdf_bookmark"]:
        info.append(f"PDF 书签 · 第 {paper['pdf_bookmark']} 页")
    with st.container(horizontal=True, gap="xsmall", vertical_alignment="center"):
        if st.button("工作台", icon=":material/arrow_back:", type="tertiary", key="return_workspace"):
            for key in ("active_paper_id", "document", "reader_html", "pdf_render", "source_request"):
                st.session_state.pop(key, None)
            st.rerun()
        if st.button(
            "已收藏" if favorite else "收藏",
            icon=":material/bookmark:" if favorite else ":material/bookmark_border:",
            type="tertiary",
        ):
            set_favorite(ctx.user_id, pid, not favorite)
            st.rerun()
        if st.button("查看任务", icon=":material/checklist:", type="tertiary"):
            go("任务中心")
    heading(paper["file_name"], "  ·  ".join(str(item) for item in info if item))
    _processing_panel(ctx, paper)
    if paper["parse_status"] != "succeeded" and not (
        paper["parse_status"] in ACTIVE and paper.get("markdown_path")
    ):
        return
    document = paper_content(paper)
    key = f"layout_{pid}"
    if st.session_state.get("source_request"):
        st.session_state[key] = "阅读与工具"
    mode = st.segmented_control(
        "工作台布局",
        ["阅读与工具", "专注阅读", "研究工具"],
        required=True,
        key=key,
        default=None if key in st.session_state else "阅读与工具",
        label_visibility="collapsed",
    )
    if mode == "专注阅读":
        render_reader(ctx, paper, document)
    elif mode == "研究工具":
        render_study_tools(ctx, paper, document)
    else:
        with st.container(key="pm_reading_grid"):
            left, right = st.columns([1.6, 1], gap="medium")
            with left:
                render_reader(ctx, paper, document)
            with right:
                render_study_tools(ctx, paper, document)
    _file_tools(ctx, paper, document)


def render_workspace(ctx: Workspace) -> None:
    pid = st.session_state.get("active_paper_id")
    if pid:
        try:
            paper = get_accessible_paper(pid, ctx.user_id)
        except PermissionError:
            paper = None
        if paper and paper["team_id"] == ctx.team_id and paper["project_id"] in {None, ctx.project_id}:
            _open_document(ctx, paper)
            return
        for key in ("active_paper_id", "document", "reader_html", "pdf_render", "source_request"):
            st.session_state.pop(key, None)
        st.warning("原论文已移除或无法在当前项目中访问。")
    _home(ctx)
