"""Paper-first reader with optional translation, figures, and page previews."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

from config import settings
from src.application.study_workflow import queue_markdown_translation
from src.bilingual_aligner import align_markdown_bilingual
from src.document_assets import (
    MAX_ARCHIVE_BYTES,
    available_images,
    download_image,
    download_markdown,
    download_pdf,
    figure_preview,
    image_archive,
    paper_file,
    pdf_page,
)
from src.reader_preferences import ReaderPreferences, reader_preferences, save_preferences
from src.reading_service import set_pdf_bookmark
from ui.common import ACTIVE, Workspace, esc, handle_errors, refresh
from ui.document import add_chunk_anchors_to_markdown, chunk_anchor_id, markdown_for_display, render_markdown
from ui.inline_figures import InlineFigures


def request_source(paper_id: str, chunk_id: str) -> None:
    st.session_state["source_request"] = (paper_id, chunk_id)
    st.rerun()


def _scroll_to_source(anchor: str) -> None:
    if not re.fullmatch(r"pm-source-[a-zA-Z0-9_-]+", anchor):
        return
    # This script receives only our own ASCII anchor ID, never document HTML.
    st.html(
        """<script>
        (function () {
            const id = """
        + json.dumps(anchor)
        + """;
            let attempts = 0;
            const locate = () => {
                const target = document.getElementById(id);
                if (!target || !target.closest('.pm-article')) {
                    if (++attempts < 12) setTimeout(locate, 80);
                    return;
                }
                const para = target.closest('p,li,td,pre,h1,h2,h3,h4,blockquote');
                const line = para && !para.textContent.trim() ? para.nextElementSibling : para;
                document.querySelectorAll('.pm-highlight').forEach(el => el.classList.remove('pm-highlight'));
                (line || target).classList.add('pm-highlight');
                target.scrollIntoView({block:'center', behavior:'instant'});
            };
            requestAnimationFrame(locate);
        })();
        </script>""",
        unsafe_allow_javascript=True,
    )


def _existing(paper: dict[str, Any], field: str) -> Path | None:
    try:
        return paper_file(paper, field)
    except (ValueError, OSError):
        return None


def render_pdf_viewer(paper: dict[str, Any], ctx: Workspace | None = None) -> None:
    """Called only if a user has explicitly selected the PDF mode."""
    pid = paper["paper_id"]
    path = _existing(paper, "save_path")
    if not path:
        st.warning("找不到 PDF 源文件。仍可查看已保存的正文。")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        key = f"pdf_page_{pid}"
        maximum = st.session_state.get(f"pdf_total_{pid}") or int(paper.get("page_count") or 1)
        bookmark = paper.get("pdf_bookmark")
        if key not in st.session_state or not 1 <= st.session_state[key] <= maximum:
            st.session_state[key] = min(bookmark or 1, maximum)
        page = int(st.number_input("页码", 1, maximum, key=key, width=120))
        st.caption(f"共 {maximum} 页")

        def step(delta: int) -> None:
            st.session_state[key] = max(1, min(maximum, page + delta))

        st.button("上一页", key=f"prev_{pid}", disabled=page == 1, on_click=step, args=(-1,))
        st.button("下一页", key=f"next_{pid}", disabled=page >= maximum, on_click=step, args=(1,))
        if ctx and paper.get("page_count") and page <= paper["page_count"]:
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
    signature = (pid, path.stat().st_mtime_ns, page)
    cached = st.session_state.get("pdf_render")
    if not cached or cached[0] != signature:
        try:
            image, count = pdf_page(paper, page)
        except (RuntimeError, OSError, ValueError):
            st.error("无法预览这一页。请检查 PDF 文件是否完整，也可以下载原件。")
            return
        cached = (signature, image)
        st.session_state["pdf_render"] = cached
        if count != maximum:
            st.session_state[f"pdf_total_{pid}"] = count
            st.rerun()
    st.image(cached[1], width="stretch", caption=f"第 {page} 页")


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


def _reader_actions(
    ctx: Workspace, paper: dict[str, Any], document: dict[str, Any], translation: Path | None
) -> tuple[str, str]:
    pid = paper["paper_id"]
    with st.container(horizontal=True, gap="xsmall"):
        _outline(pid, document["chunks"])
        with st.popover("排版", icon=":material/format_size:"):
            prefs = _typography(ctx)
        with st.popover("下载", icon=":material/download:"):
            title = Path(paper["file_name"]).stem
            if _existing(paper, "save_path"):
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
    if pending or st.session_state.get(key, "原文") not in options:
        st.session_state[key] = "原文"
    mode = st.segmented_control(
        "阅读模式",
        options,
        default=None if key in st.session_state else "原文",
        key=key,
        required=True,
        label_visibility="collapsed",
    )
    css, level = _reader_actions(ctx, paper, document, translation)
    if mode == "PDF":
        render_pdf_viewer(paper, ctx)
        return
    _figures(ctx, paper)
    body, missing = _display_text(paper, document, mode, translation, level)
    if pending and pending[1] in missing:
        st.caption("未找到完全一致的原文，已定位到相邻段落。请结合引用页码核对。")
    if not body.strip():
        st.warning("暂无可显示的正文。请查看 PDF 或重新解析。")
        return
    st.html(f'<article class="pm-article {esc(css)}"><div>{body}</div></article>')
    if pending and pending[0] == pid:
        _scroll_to_source(chunk_anchor_id(pending[1]))
