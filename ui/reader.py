"""Paper-first reader with optional translation, figures, and page previews."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import streamlit as st

from config import settings
from src.application.study_workflow import queue_markdown_translation
from src.bilingual_aligner import align_markdown_bilingual
from src.document_assets import (
    MAX_ARCHIVE_BYTES,
    PdfMatches,
    available_images,
    download_image,
    download_markdown,
    download_pdf,
    figure_preview,
    find_pdf_pages,
    image_archive,
    paper_file,
    pdf_page,
    pdf_page_count,
    pdf_text,
)
from src.pdf_integrity import pdf_issue
from src.reader_preferences import ReaderPreferences, reader_preferences, save_preferences
from src.reading_service import set_pdf_bookmark
from ui.common import ACTIVE, Workspace, esc, handle_errors, refresh
from ui.document import add_chunk_anchors_to_markdown, chunk_anchor_id, markdown_for_display, render_markdown
from ui.inline_figures import InlineFigures
from ui.original import render_recovery
from ui.pdf_notes import annotation_tools, render_page_comments


def request_source(paper_id: str, chunk_id: str) -> None:
    st.session_state["source_request"] = (paper_id, chunk_id)
    st.rerun()


def _source_link(anchor: str) -> str:
    """Only application-generated IDs can request a scroll. Rendering remains script-free."""
    if not re.fullmatch(r"pm-source-[a-zA-Z0-9_-]+", anchor):
        return ""
    return f' data-pm-source="{anchor}" data-pm-jump="{uuid4().hex}"'


def _existing(paper: dict[str, Any], field: str) -> Path | None:
    try:
        return paper_file(paper, field)
    except (ValueError, OSError):
        return None


def _find_in_pdf(paper: dict[str, Any], signature: tuple[Any, ...], key: str) -> str:
    pid = paper["paper_id"]
    saved = st.session_state.get("pdf_find")
    result: PdfMatches | None = saved[1] if saved and saved[0] == signature else None

    def show_page(page: int) -> None:
        st.session_state[key] = page

    def clear_find() -> None:
        st.session_state.pop("pdf_find", None)
        st.session_state[f"pdf_term_{pid}"] = ""

    with st.form(f"pdf_search_{pid}", border=False):
        with st.container(horizontal=True, gap="xsmall", vertical_alignment="center"):
            text = st.text_input(
                "PDF 原文词句",
                placeholder="在 PDF 中查找",
                max_chars=120,
                key=f"pdf_term_{pid}",
                label_visibility="collapsed",
                icon=":material/find_in_page:",
            )
            submitted = st.form_submit_button(
                "查找页码", help="每轮查找最多 80 页，仅检索 PDF 文字层。扫描版请在解析后查找正文。"
            )
    if submitted:
        try:
            result = find_pdf_pages(paper, text)
        except ValueError as exc:
            st.warning(str(exc))
        except (OSError, RuntimeError):
            st.warning("暂时无法读取 PDF 文字层。")
        else:
            if result.pages:
                show_page(result.pages[0])
            st.session_state["pdf_find"] = (signature, result)
    if result is None:
        return ""
    pages = result.pages
    current = int(st.session_state.get(key, 1))
    status = f"匹配 {len(pages)} 页" if pages else "没有匹配页"
    with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
        st.html(
            f'<div class="pm-meta pm-pdf-query">“{esc(result.query)}” · {status} · 已查 {result.through}/{result.total} 页</div>',
            width="content",
        )
        if pages and (len(pages) > 1 or current not in pages):
            previous = next((p for p in reversed(pages) if p < current), pages[-1])
            following = next((p for p in pages if p > current), pages[0])
            st.button("上一匹配页", key=f"find_prev_{pid}", on_click=show_page, args=(previous,))
            st.button("下一匹配页", key=f"find_next_{pid}", on_click=show_page, args=(following,))
        if result.through < result.total and st.button("继续查找", key=f"find_more_{pid}"):
            try:
                more = find_pdf_pages(paper, result.query, start=result.through + 1)
            except (ValueError, OSError, RuntimeError):
                st.warning("暂时无法读取后续页面。")
            else:
                if more.pages:
                    show_page(more.pages[0])
                st.session_state["pdf_find"] = (
                    signature,
                    PdfMatches(result.query, pages + more.pages, more.through, more.total),
                )
                st.rerun()
        st.button("清除查找", key=f"find_clear_{pid}", type="tertiary", on_click=clear_find)
    return result.query if current in pages else ""


def render_pdf_viewer(paper: dict[str, Any], ctx: Workspace | None = None) -> None:
    """Called only if a user has explicitly selected the PDF mode."""
    pid = paper["paper_id"]
    path = _existing(paper, "save_path")
    issue = pdf_issue(paper, cached=True)
    key = f"pdf_page_{pid}"
    pending = f"pdf_recovery_page_{pid}"
    if issue or not path:
        # The page input is unmounted while the recovery form is active.
        # Keep the requested page independent of the input's widget state.
        if key in st.session_state:
            st.session_state[pending] = st.session_state[key]
        render_recovery(ctx, paper, issue or "pdf_missing_or_inaccessible")
        return
    if pending in st.session_state:
        st.session_state[key] = st.session_state.pop(pending)
    source_key = (pid, paper.get("library_revision"), path.stat().st_mtime_ns)
    if ctx and not paper.get("page_count") and not st.session_state.get(f"pdf_total_{pid}"):
        try:
            st.session_state[f"pdf_total_{pid}"] = pdf_page_count(ctx.user_id, pid)
        except ValueError as exc:
            st.warning(str(exc))
            return
        except (OSError, RuntimeError):
            st.warning("暂时无法读取 PDF 原件。可以下载文件后在本机检查。")
            return
    highlight = _find_in_pdf(paper, source_key, key)
    with st.container(key="pm_pdf_controls", horizontal=True, vertical_alignment="center", gap="xsmall"):
        maximum = st.session_state.get(f"pdf_total_{pid}") or int(paper.get("page_count") or 1)
        bookmark = paper.get("pdf_bookmark")
        if key not in st.session_state or not 1 <= st.session_state[key] <= maximum:
            st.session_state[key] = min(bookmark or 1, maximum)
        page = int(st.number_input("页码", 1, maximum, key=key, width=116, label_visibility="collapsed"))
        st.caption(f"共 {maximum} 页", width="content")

        def step(delta: int) -> None:
            st.session_state[key] = max(1, min(maximum, page + delta))

        st.button("上一页", key=f"prev_{pid}", disabled=page == 1, on_click=step, args=(-1,))
        st.button("下一页", key=f"next_{pid}", disabled=page >= maximum, on_click=step, args=(1,))
        if ctx and page <= maximum:
            marked = bookmark == page
            if st.button(
                "移除本页书签" if marked else "把书签放在此页",
                key=f"bookmark_{pid}",
                icon=":material/bookmark_remove:" if marked else ":material/bookmark_add:",
            ):
                with handle_errors("更新书签"):
                    set_pdf_bookmark(ctx.user_id, pid, None if marked else page)
                    refresh("已移除个人页码书签。" if marked else f"下次打开 PDF 时会回到第 {page} 页。")
            if bookmark and not marked and bookmark <= maximum:
                st.button(
                    f"回到第 {bookmark} 页", key=f"resume_{pid}", on_click=step, args=(bookmark - page,)
                )
        rotation_key = f"pdf_rotation_{pid}"
        rotation = st.session_state.get(rotation_key, 0)
        if st.button(
            "旋转",
            icon=":material/rotate_right:",
            help="仅旋转预览，每次顺时针旋转 90°。",
            key=f"rotate_{pid}",
        ):
            rotation = (rotation + 90) % 360
            st.session_state[rotation_key] = rotation
        zoom = 100
        notes = []
        if ctx:
            with st.popover("缩放", icon=":material/zoom_in:"):
                zoom = st.segmented_control(
                    "预览比例",
                    [100, 150, 200, 300],
                    format_func=lambda n: "适宽" if n == 100 else f"{n}%",
                    default=100,
                    required=True,
                    key=f"zoom_{pid}",
                )
                st.caption("放大后可在页内横向滚动查看细节。")
            notes = annotation_tools(ctx, paper, page)
    phrases = tuple(row["phrase"] for row in notes if row["phrase"])
    signature = (*source_key, page, highlight, rotation, zoom, phrases)
    cached = st.session_state.get("pdf_render")
    if not cached or cached[0] != signature:
        try:
            options = {"marks": phrases} if phrases else {}
            if zoom > 100:
                options["width"] = 1800
            image, count = pdf_page(paper, page, highlight=highlight, rotation=rotation, **options)
        except (RuntimeError, OSError, ValueError):
            st.error("无法预览这一页。请检查 PDF 文件是否完整，也可以下载原件。")
            return
        cached = (signature, image)
        st.session_state["pdf_render"] = cached
        if count != maximum:
            st.session_state[f"pdf_total_{pid}"] = count
            st.rerun()
    with st.container(key=f"pm_zoom_{zoom}"):
        st.image(cached[1], width="stretch", caption=f"第 {page} 页")
    if ctx and notes:
        render_page_comments(ctx, pid, notes)
    panel = st.expander("本页文字", icon=":material/text_snippet:", on_change="rerun", key=f"pdf_text_{pid}")
    if panel.open:
        with panel:
            try:
                text = pdf_text(paper, page)
            except (RuntimeError, OSError, ValueError):
                st.warning("无法读取本页文字。")
            else:
                if text:
                    st.caption("以下内容来自 PDF 文字层。多栏、公式和表格的顺序请对照原件。")
                    st.code(text[:60000], language=None, wrap_lines=True, height=260)
                    if len(text) > 60000:
                        st.caption("本页文字较长，仅展示前 60000 个字符。")
                else:
                    st.info("本页没有文字层，请对照扫描件或解析后的正文。")


def _bilingual(source: str, target: str, level: str) -> str:
    blocks = align_markdown_bilingual(source, target, mode=level)
    parts = []
    if blocks and (
        blocks[0].get("alignment_warning") or any(not b["source"] or not b["target"] for b in blocks)
    ):
        parts.append('<p class="pm-missing">原文与译文的结构有差异，以下按顺序对照，请核对原文。</p>')
    for block in blocks:
        if block["source"]:
            parts.append(render_markdown(block["source"]))
        if block["target"]:
            parts.append(
                '<div class="pm-translation" lang="zh-CN">' + render_markdown(block["target"]) + "</div>"
            )
        else:
            parts.append('<p class="pm-missing">此段暂无译文</p>')
    return "".join(parts)


def _display_text(
    paper: dict[str, Any], document: dict[str, Any], mode: str, translation: Path | None, level: str
) -> tuple[str, set[str]]:
    key = (
        document["key"],
        mode,
        level,
        translation.stat().st_mtime_ns if translation and mode != "原文" else 0,
    )
    cache = st.session_state.get("reader_html")
    if cache and key == cache[0]:
        return cache[1], cache[2]
    missing: set[str] = set()
    figures = InlineFigures(paper)
    source = ""
    if mode != "中文译文" or not translation:
        source = markdown_for_display(document["source"], document["images"], figure=figures.mark)
    if mode == "原文" or not translation:
        anchored, unmatched = add_chunk_anchors_to_markdown(source, document["chunks"])
        missing = {str(c["chunk_id"]) for c in unmatched}
        body = render_markdown(anchored)
    else:
        target = markdown_for_display(
            translation.read_text(encoding="utf-8"),
            document["images"],
            figure=(lambda _image: "") if mode == "双语对照" else figures.mark,
        )
        body = _bilingual(source, target, level) if mode == "双语对照" else render_markdown(target)
    body = figures.expand(body)
    st.session_state["reader_html"] = (key, body, missing)
    return body, missing


def _figures(ctx: Workspace, paper: dict[str, Any]) -> None:
    if not paper.get("images_json") or paper["images_json"] == "[]":
        return
    panel = st.expander("论文插图与公式截图", icon=":material/image:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        images = available_images(paper)
        if not images:
            st.caption("没有可用的本地图片，请重新解析或查看 PDF。")
            return
        i = st.selectbox(
            "选择图片", range(len(images)), format_func=lambda n: f"图片 {n + 1} / {len(images)}"
        )
        preview = figure_preview(images[i], max_width=1600)
        if preview:
            st.image(preview, width="stretch", caption=f"图片 {i + 1}")
        else:
            st.caption("这张图片无法预览，请在 PDF 中核对。")
        with st.container(horizontal=True):
            st.download_button(
                "下载这张图片",
                ctx.download(download_image, ctx.user_id, paper["paper_id"], images[i]),
                file_name=images[i].name,
                on_click="ignore",
            )
            if sum(p.stat().st_size for p in images) <= MAX_ARCHIVE_BYTES:
                st.download_button(
                    "打包下载",
                    ctx.download(image_archive, ctx.user_id, paper["paper_id"]),
                    file_name="figures.zip",
                    mime="application/zip",
                    on_click="ignore",
                )


def _outline(paper_id: str, chunks: list[dict[str, Any]]) -> None:
    """Use actual parsed sections. Repeated chunks within a section share one target."""
    entries = {}
    previous = ""
    for chunk in chunks:
        title = str(chunk.get("section_title") or "").strip()
        if title and title != previous and chunk.get("chunk_id"):
            number = chunk.get("page_num")
            entries[str(chunk["chunk_id"])] = f"{title[:95]} · 第 {number} 页" if number else title[:95]
        previous = title
    if not entries:
        return
    with st.popover("目录", icon=":material/format_list_bulleted:"):
        target = st.selectbox("论文章节", list(entries), format_func=entries.get, key=f"outline_{paper_id}")
        if st.button("定位到原文", width="stretch", icon=":material/my_location:"):
            request_source(paper_id, target)


def _typography(ctx: Workspace) -> ReaderPreferences:
    key = f"saved_typography_{ctx.user_id}"
    if key not in st.session_state:
        st.session_state[key] = reader_preferences(ctx.user_id)
    saved = st.session_state[key]

    def choice(title: str, name: str, labels: dict[str, str]) -> str:
        return st.segmented_control(
            title,
            list(labels),
            format_func=labels.get,
            default=getattr(saved, name),
            required=True,
            key=f"reader_{name}",
        )

    sizes = {"small": "小", "medium": "中", "large": "大"}
    size = choice("字号", "size", sizes)
    family = choice("字体", "family", {"serif": "衬线", "sans": "无衬线"})
    tone = choice("纸色", "tone", {"white": "白色", "warm": "暖色"})
    alignments = {"section": "按章节", "paragraph": "按段落"}
    alignment = st.selectbox(
        "双语对齐",
        list(alignments),
        format_func=alignments.get,
        index=list(alignments).index(saved.alignment),
        key="reader_alignment",
    )
    active = ReaderPreferences(size, family, tone, alignment)
    if st.button("保存为默认排版", disabled=active == saved, width="stretch"):
        with handle_errors("保存排版"):
            ctx.ensure_current()
            save_preferences(ctx.user_id, active)
            st.session_state[key] = active
            refresh("已保存当前账户的默认排版。")
    return active


def _downloads(ctx: Workspace, paper: dict[str, Any], translation: Path | None, download: Any) -> None:
    pid = paper["paper_id"]
    with download:
        title = Path(paper["file_name"]).stem
        if pdf_issue(paper, cached=True):
            st.caption("原件暂不可用。请切换到 PDF 阅读模式核对文件。")
        else:
            st.download_button(
                "PDF 原件",
                ctx.download(download_pdf, ctx.user_id, pid),
                file_name=f"{title}.pdf",
                mime="application/pdf",
                on_click="ignore",
                width="stretch",
            )
        st.download_button(
            "原文 Markdown",
            ctx.download(download_markdown, ctx.user_id, pid),
            file_name=f"{title}.md",
            mime="text/markdown",
            on_click="ignore",
            width="stretch",
        )
        if translation:
            st.download_button(
                "中文 Markdown",
                ctx.download(download_markdown, ctx.user_id, pid, True),
                file_name=f"{title}.zh.md",
                mime="text/markdown",
                on_click="ignore",
                width="stretch",
            )


def _reader_actions(
    ctx: Workspace, paper: dict[str, Any], document: dict[str, Any], translation: Path | None
) -> tuple[str, str]:
    pid = paper["paper_id"]
    with st.container(horizontal=True, gap="xsmall"):
        _outline(pid, document["chunks"])
        with st.popover("排版", icon=":material/format_size:"):
            prefs = _typography(ctx)
        download = st.popover("下载", icon=":material/download:", on_change="rerun")
        if download.open:
            _downloads(ctx, paper, translation, download)
        source = _existing(paper, "markdown_path")
        if ctx.editable and settings.translation_enabled and settings.deepseek_api_key and source:
            if st.button(
                "重新翻译" if translation else "翻译为中文",
                icon=":material/translate:",
                disabled=paper["translation_status"] in ACTIVE or paper["parse_status"] != "succeeded",
            ):
                with handle_errors("提交翻译"):
                    jid = queue_markdown_translation(
                        pid,
                        user_id=ctx.user_id,
                        input_md_path=source,
                        output_md_path=source.with_suffix(".zh.md"),
                        force=bool(translation),
                    )
                    refresh(f"翻译任务 #{jid} 已入队。")
    css = {"small": "pm-small", "medium": "", "large": "pm-large"}[prefs.size]
    css += " pm-sans" if prefs.family == "sans" else ""
    css += " pm-warm" if prefs.tone == "warm" else ""
    return css, prefs.alignment


def render_reader(ctx: Workspace, paper: dict[str, Any], document: dict[str, Any]) -> None:
    pid = paper["paper_id"]
    pending = st.session_state.pop("source_request", None)
    key = f"reader_{pid}"
    translation = _existing(paper, "translated_markdown_path")
    options = ["原文", "中文译文", "双语对照", "PDF"] if translation else ["原文", "PDF"]
    pdf = st.session_state.pop("pdf_request", None)
    if pdf and pdf[0] == pid and 1 <= pdf[1] <= (paper.get("page_count") or 0):
        st.session_state[key] = "PDF"
        st.session_state[f"pdf_page_{pid}"] = pdf[1]
    elif pending or st.session_state.get(key, "原文") not in options:
        st.session_state[key] = "原文"
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        mode = st.segmented_control(
            "阅读模式",
            options,
            default=None if key in st.session_state else "原文",
            key=key,
            required=True,
            label_visibility="collapsed",
        )
        if mode == "PDF" and paper.get("save_path") and not pdf_issue(paper, cached=True):
            st.download_button(
                "PDF 原件",
                ctx.download(download_pdf, ctx.user_id, pid),
                file_name=paper["file_name"],
                mime="application/pdf",
                on_click="ignore",
                icon=":material/download:",
                type="tertiary",
            )
    if mode == "PDF":
        render_pdf_viewer(paper, ctx)
        return
    css, level = _reader_actions(ctx, paper, document, translation)
    _figures(ctx, paper)
    body, missing = _display_text(paper, document, mode, translation, level)
    if pending and pending[1] in missing:
        st.caption("未找到完全一致的原文，已定位到相邻段落。请结合引用页码核对。")
    if not body.strip():
        st.warning("暂无可显示的正文。请查看 PDF 或重新解析。")
        return
    link = _source_link(chunk_anchor_id(pending[1])) if pending and pending[0] == pid else ""
    st.html(f'<article class="pm-article {esc(css)}"{link}><div>{body}</div></article>')
