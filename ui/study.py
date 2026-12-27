"""Evidence lookup, model-assisted QA, feedback, and a private notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from config import settings
from src.application.study_workflow import answer_paper_question
from src.evaluation import citation_report
from src.feedback_service import FEEDBACK_OPTIONS, save_feedback
from src.reading_service import (
    MAX_NOTES,
    READING_STAGES,
    export_notebook,
    question_history,
    reading_state,
    save_reading_notes,
    search_evidence,
)
from src.reading_tags import MAX_TAG_LENGTH, MAX_TAGS, list_reading_tags
from src.summary_pipeline import SummaryPipeline
from ui.cards import render_card_composer
from ui.common import REVIEW_STATUS, Workspace, empty, esc, handle_errors, paged_records, refresh, section
from ui.document import render_markdown
from ui.evidence import page_label, render_excerpt, render_metrics
from ui.reader import request_source


def _clip(ctx: Workspace, pid: str, label: str, excerpt: str) -> None:
    """Add to the current draft, leaving the explicit save/revision check in place."""
    draft = dict(st.session_state.get(f"draft_{pid}") or reading_state(ctx.user_id, pid))
    quoted = "\n".join("> " + line for line in excerpt.strip().splitlines())
    clip = f"{quoted}\n\n— {label}"
    if clip in draft["notes"]:
        st.info("这段原文已经在笔记中。")
        return
    text = (draft["notes"].rstrip() + "\n\n" + clip).strip()
    if len(text) > MAX_NOTES:
        st.warning("笔记空间不足，请先整理已有笔记。")
        return
    draft["notes"] = text
    st.session_state[f"draft_{pid}"] = draft
    st.session_state["show_notes"] = pid
    st.rerun()


def _reference(
    ctx: Workspace,
    paper: dict[str, Any],
    ref: dict[str, Any],
    index: int,
    prefix: str,
    chunks: dict[str, dict[str, Any]],
) -> None:
    chunk_id = ref.get("chunk_id")
    excerpt = str(ref.get("text_preview") or ref.get("text") or "")
    current = chunks.get(chunk_id)
    matches = current and (not excerpt or excerpt.strip() in str(current["text"]))
    title = str(ref.get("section_title") or "正文")
    render_excerpt(ref, index)
    if not matches:
        st.caption("当前版本已找不到相同片段，以上为历史引用。")
    with st.container(horizontal=True, gap="xsmall"):
        if matches and st.button(
            "回到原文", icon=":material/my_location:", key=f"jump_{prefix}_{index}", type="tertiary"
        ):
            request_source(paper["paper_id"], str(chunk_id))
        if excerpt and st.button(
            "摘到笔记", icon=":material/note_add:", key=f"clip_{prefix}_{index}", type="tertiary"
        ):
            label = f"{page_label(ref.get('page_num'))} · {title}"
            _clip(ctx, paper["paper_id"], label if matches else "历史引用 · " + label, excerpt)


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
            _reference(ctx, paper, item, i, "guide", chunks)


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
        _reference(ctx, paper, current, index, "browse", chunks)


def _lookup(ctx: Workspace, paper: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> None:
    pid = paper["paper_id"]
    if paper["index_status"] not in {"succeeded", "partial"}:
        st.caption("索引完成后可按关键词查找原文。")
        return
    if paper.get("index_channels") == "vector":
        st.info("目前只有向量索引。请在文件处理选项中重建索引，以启用本地查找。")
        return
    with st.form(f"search_form_{pid}", border=False):
        query = st.text_input(
            "查找原文",
            placeholder="关键词或图表编号",
            max_chars=300,
            key=f"find_{pid}",
            icon=":material/search:",
        )
        submitted = st.form_submit_button("查找片段", type="primary", width="stretch")
    if submitted:
        st.session_state["pm_search"] = (pid, query.strip())
    active = st.session_state.get("pm_search")
    if not active or active[0] != pid:
        st.caption("仅使用本机关键词索引。英文论文可以用英文术语或图表编号查找。")
        return
    if not active[1]:
        st.info("请输入关键词。")
        return
    with handle_errors("查找原文"):
        results = search_evidence(ctx.user_id, pid, active[1])
        if not results:
            empty("未找到匹配段落", "试试较短的关键词或论文中的原文术语。")
        for i, result in enumerate(results, 1):
            _reference(ctx, paper, result, i, "search", chunks)


def _feedback(ctx: Workspace, record: dict[str, Any]) -> None:
    qid = record.get("qa_log_id")
    if not qid or not ctx.editable:
        return
    if record.get("feedback_id"):
        st.caption("已收到你对这条回答的反馈。")
        if record.get("review_status") in REVIEW_STATUS:
            st.caption("反馈处理状态 · " + REVIEW_STATUS[record["review_status"]])
        return
    with st.expander("评价这条回答", icon=":material/reviews:"):
        with st.form(f"feedback_{qid}", border=False):
            rating = st.selectbox("反馈类型", FEEDBACK_OPTIONS)
            comment = st.text_area("补充说明（可选）", max_chars=2000)
            st.caption("提交后，团队管理员可查看这次问答、引用节选、检索指标和反馈。")
            if st.form_submit_button("提交反馈"):
                with handle_errors("提交反馈"):
                    save_feedback(
                        record["paper_id"],
                        record["question"],
                        record["answer"],
                        rating,
                        comment,
                        qa_log_id=qid,
                        user_id=ctx.user_id,
                        team_id=ctx.team_id,
                        project_id=ctx.project_id,
                    )
                    refresh("反馈已提交。")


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
                result = answer_paper_question(pid, question, user_id=ctx.user_id)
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
    selected = st.selectbox(
        "查看历史提问",
        list(records),
        format_func=lambda k: records[k]["question"][:85],
        key=f"history_{pid}",
        label_visibility="collapsed",
    )
    record = records[selected]
    if latest.get("paper_id") == pid and selected and latest.get("qa_log_id") == selected:
        record = {**record, **latest}
    st.html(
        f'<div class="pm-excerpt">{esc(record["question"])}</div>'
        f'<div class="pm-answer">{render_markdown(record["answer"])}</div>'
    )
    refs = record["citations"]
    if refs:
        report = citation_report(record["answer"], refs)
        if report["unknown"]:
            numbers = "、".join(str(n) for n in report["unknown"])
            st.warning(f"回答提到了未提供的片段编号 {numbers}。请对照下面的原文核实。")
        elif not report["matched"] and "没有找到足够依据" not in record["answer"]:
            st.caption("回答中没有标注片段编号，请展开原文依据核对。")
        with st.expander(f"查看 {len(refs)} 条原文依据", icon=":material/format_quote:"):
            for i, ref in enumerate(refs, 1):
                _reference(ctx, paper, ref, ref.get("citation_id", i), f"answer_{selected}", chunks)
    else:
        st.caption("此回答没有留存原文引用。")
    details = record.get("retrieval_details")
    if details:
        panel = st.expander("检索详情", on_change="rerun")
        if panel.open:
            with panel:
                render_metrics(details, refs)
                if st.checkbox("显示技术参数", key=f"qa_debug_{pid}_{selected}"):
                    st.json(details, expanded=False)
                    if refs:
                        st.json(
                            [
                                {
                                    key: ref[key]
                                    for key in (
                                        "citation_id",
                                        "chunk_id",
                                        "chunk_index",
                                        "rrf_score",
                                        "rerank_score",
                                        "final_score",
                                        "source_ranks",
                                    )
                                    if key in ref
                                }
                                for ref in refs
                            ],
                            expanded=False,
                        )
    _feedback(ctx, record)


def _capture_draft(pid: str) -> None:
    st.session_state[f"draft_{pid}"] = {
        "notes": st.session_state[f"notes_{pid}"],
        "tags": st.session_state[f"tags_{pid}"],
        "stage": st.session_state[f"stage_{pid}"],
        "revision": st.session_state[f"version_{pid}"],
    }


def _notes(ctx: Workspace, paper: dict[str, Any]) -> None:
    pid = paper["paper_id"]
    saved = reading_state(ctx.user_id, pid)
    draft = st.session_state.get(f"draft_{pid}", saved)
    conflict = draft["revision"] != saved["revision"]
    st.session_state[f"version_{pid}"] = draft["revision"]
    stage = st.segmented_control(
        "阅读状态",
        list(READING_STAGES),
        format_func=READING_STAGES.get,
        default=draft["stage"],
        required=True,
        key=f"stage_{pid}",
        on_change=_capture_draft,
        args=(pid,),
    )
    options = list_reading_tags(ctx.user_id, ctx.team_id, ctx.project_id)
    tags = st.multiselect(
        "我的标签",
        list(dict.fromkeys([*draft["tags"], *options])),
        default=draft["tags"],
        accept_new_options=True,
        max_selections=MAX_TAGS,
        placeholder="输入标签后按回车，例如待复现",
        help=f"每篇最多 {MAX_TAGS} 个标签，每个不超过 {MAX_TAG_LENGTH} 个字符。只对你可见。",
        key=f"tags_{pid}",
        on_change=_capture_draft,
        args=(pid,),
    )
    notes = st.text_area(
        "我的笔记",
        value=draft["notes"],
        key=f"notes_{pid}",
        height=250,
        max_chars=MAX_NOTES,
        placeholder="写下研究问题、方法、实验结论或待核对的页码…",
        on_change=_capture_draft,
        args=(pid,),
    )
    st.caption("笔记、标签和阅读状态仅你可见。导出包含已保存的笔记、标签和历史问答。")
    if any(draft[key] != saved[key] for key in ("notes", "stage", "tags")):
        st.caption("有未保存的修改，切换账户或刷新浏览器前请保存。")
    if conflict:
        st.warning("另一窗口已保存新版本，请先复制你的草稿。")
        if st.button("放弃草稿并载入最新笔记"):
            st.session_state.pop(f"draft_{pid}", None)
            st.session_state["reset_notes"] = pid
            st.rerun()
    with st.container(horizontal=True, gap="xsmall"):
        if st.button("保存笔记", type="primary", key=f"save_notes_{pid}", disabled=conflict):
            with handle_errors("保存笔记"):
                save_reading_notes(ctx.user_id, pid, stage, notes, revision=draft["revision"], tags=tags)
                st.session_state["reset_notes"] = pid
                st.session_state.pop(f"draft_{pid}", None)
                refresh("笔记已保存。")
        st.download_button(
            "导出 Markdown",
            ctx.download(export_notebook, ctx.user_id, pid),
            file_name=f"{Path(paper['file_name']).stem}-笔记.md",
            mime="text/markdown",
            on_click="ignore",
        )


def render_study_tools(ctx: Workspace, paper: dict[str, Any], document: dict[str, Any]) -> None:
    pid = paper["paper_id"]
    clipped = st.session_state.pop("show_notes", None) == pid
    if clipped:
        st.session_state[f"tools_{pid}"] = "笔记"
    if st.session_state.pop("reset_notes", None) == pid or clipped:
        for name in ("stage", "tags", "notes", "version"):
            st.session_state.pop(f"{name}_{pid}", None)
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
                _notes(ctx, paper)
        if cards.open:
            with cards:
                render_card_composer(ctx, paper)
