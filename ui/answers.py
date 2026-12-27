"""Private answer history, original evidence and the user's feedback actions."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.evaluation import citation_report, matches_source
from src.feedback_service import FEEDBACK_OPTIONS, save_feedback
from src.question_archive import QuestionArchive
from src.research_notebook import MAX_QUOTE, collect_excerpt
from ui.common import (
    REVIEW_STATUS,
    Workspace,
    display_time,
    empty,
    esc,
    handle_errors,
    open_paper,
    paged_records,
    refresh,
)
from ui.document import render_markdown
from ui.evidence import page_label, render_excerpt, render_metrics
from ui.notes import append_clip
from ui.reader import request_source


def _archive(ctx: Workspace) -> QuestionArchive:
    return QuestionArchive(ctx.user_id, ctx.team_id, ctx.project_id)


def render_reference(
    ctx: Workspace,
    paper: dict[str, Any],
    ref: dict[str, Any],
    index: int,
    prefix: str,
    chunks: dict[str, dict[str, Any]],
    *,
    highlight: str = "",
    from_project: bool = False,
) -> None:
    chunk_id = ref.get("chunk_id")
    excerpt = str(ref.get("text_preview") or ref.get("text") or "")
    current = chunks.get(chunk_id)
    page = int(current.get("page_num") or 0) if current else 0
    matches = matches_source(ref, current)
    title = str(ref.get("section_title") or "正文")
    render_excerpt(ref, index, highlight=highlight)
    if not matches:
        st.caption("当前版本已找不到相同片段，以上为历史引用。")
    with st.container(horizontal=True, gap="xsmall"):
        if matches and st.button(
            "回到原文", icon=":material/my_location:", key=f"jump_{prefix}_{index}", type="tertiary"
        ):
            if from_project:
                open_paper(ctx, paper["paper_id"], source_id=str(chunk_id))
            request_source(paper["paper_id"], str(chunk_id))
        if (
            matches
            and 1 <= page <= int(paper.get("page_count") or 0)
            and st.button(
                f"PDF 第 {page} 页",
                icon=":material/picture_as_pdf:",
                key=f"pdf_{prefix}_{index}",
                type="tertiary",
            )
        ):
            if from_project:
                open_paper(ctx, paper["paper_id"], pdf_page=page)
            st.session_state["pdf_request"] = (paper["paper_id"], page)
            st.rerun()
        if (
            matches
            and 0 < len(excerpt.strip()) <= MAX_QUOTE
            and st.button(
                "保存摘录",
                icon=":material/format_quote:",
                key=f"keep_{prefix}_{index}",
                type="tertiary",
            )
        ):
            with handle_errors("保存摘录"):
                collect_excerpt(
                    ctx.user_id,
                    paper["paper_id"],
                    str(chunk_id),
                    excerpt,
                    page=page,
                    project_id=ctx.project_id,
                )
                st.toast("已存入研究笔记。可在「原文摘录」中添加批注和对照。")
        if (
            not from_project
            and excerpt
            and st.button(
                "摘到笔记", icon=":material/note_add:", key=f"clip_{prefix}_{index}", type="tertiary"
            )
        ):
            label = f"{page_label(ref.get('page_num'))} · {title}"
            append_clip(ctx, paper["paper_id"], label if matches else "历史引用 · " + label, excerpt)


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


@st.dialog("从我的问答中移除")
def _remove(ctx: Workspace, record: dict[str, Any]) -> None:
    ctx.ensure_current()
    qid = record["qa_log_id"]
    submitted = record.get("feedback_id")
    st.text(record["question"])
    if submitted:
        st.warning(
            "此问答已提交反馈。移除后，个人历史和笔记导出将不再包含它。团队反馈仍会保留问答和引用，供管理员处理。"
        )
    else:
        st.warning("将永久删除这条私人问答和它的引用记录。已保存的摘录与笔记保持不变。")
    if st.button("确认从个人历史移除" if submitted else "确认删除问答", type="primary"):
        with handle_errors("移除问答"):
            _archive(ctx).remove(qid, feedback_id=submitted)
            state = st.session_state
            if (state.get("recent_answer") or {}).get("qa_log_id") == qid:
                state.pop("recent_answer", None)
            if state.get("page") == "研究笔记":
                state["pending_research"] = "问答"
            if state.get("archive_open") == qid:
                state.pop("archive_open", None)
            refresh("已从个人历史移除，提交给团队的反馈仍保留。" if submitted else "已删除这条私人问答。")


def _star(ctx: Workspace, row: dict[str, Any]) -> None:
    starred = bool(row.get("starred"))
    if st.button(
        "取消收藏问答" if starred else "收藏问答",
        icon=":material/star:" if starred else ":material/star_border:",
        key=f"archive_star_{row['qa_log_id']}",
        type="tertiary",
    ):
        with handle_errors("更新收藏"):
            _archive(ctx).set_starred(row["qa_log_id"], not starred)
            st.rerun()


def _actions(ctx: Workspace, record: dict[str, Any]) -> None:
    qid = record["qa_log_id"]
    with st.container(horizontal=True, gap="xsmall", vertical_alignment="center"):
        _star(ctx, record)
        st.download_button(
            "下载问答",
            ctx.download(_archive(ctx).export, qid),
            file_name=f"问答-{qid}.md",
            mime="text/markdown",
            key=f"export_qa_{qid}",
            icon=":material/download:",
            on_click="ignore",
            type="tertiary",
            help="只含此问题、回答和当时的引用节选。",
        )
        if st.button(
            "移出历史" if record.get("feedback_id") else "删除问答",
            icon=":material/delete_outline:",
            key=f"remove_qa_{qid}",
            type="tertiary",
        ):
            _remove(ctx, record)


def render_answer(
    ctx: Workspace,
    paper: dict[str, Any],
    record: dict[str, Any],
    chunks: dict[str, dict[str, Any]],
    *,
    from_project: bool = False,
) -> None:
    pid, selected = paper["paper_id"], record.get("qa_log_id")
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
                render_reference(
                    ctx,
                    paper,
                    ref,
                    ref.get("citation_id", i),
                    f"answer_{selected}_{i}",
                    chunks,
                    from_project=from_project,
                )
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
    if selected:
        _actions(ctx, record)


def _back_to_list() -> None:
    st.session_state.pop("archive_open", None)


def _clear_filters() -> None:
    _back_to_list()
    st.session_state.update(archive_query="", archive_starred=False, archive_submitted=False)


def render_questions(ctx: Workspace) -> None:
    archive = _archive(ctx)
    query = st.text_input(
        "搜索项目问答",
        placeholder="论文名、问题或回答",
        key="archive_query",
        max_chars=300,
        icon=":material/search:",
        on_change=_back_to_list,
    )
    with st.container(horizontal=True, gap="medium"):
        starred = st.checkbox("仅看收藏的问答", key="archive_starred", on_change=_back_to_list)
        submitted = st.checkbox("已提交反馈", key="archive_submitted", on_change=_back_to_list)
        if query or starred or submitted:
            st.button("清除筛选", key="reset_qa", type="tertiary", on_click=_clear_filters)

    if selected := st.session_state.get("archive_open"):
        st.button("返回问答列表", icon=":material/arrow_back:", type="tertiary", on_click=_back_to_list)
        with handle_errors("查看问答"):
            row, chunks = archive.detail(selected)
            st.html(
                f'<div class="pm-meta pm-query">{esc(row["file_name"])} · {display_time(row["created_at"])}</div>'
            )
            render_answer(ctx, row, row, chunks, from_project=True)
        return

    rows = paged_records(
        "archive_page",
        (ctx.scope, query, starred, submitted),
        lambda limit, offset: archive.search(
            query=query, starred=starred, submitted=submitted, limit=limit, offset=offset
        ),
        size=8,
    )
    if not rows:
        if query or starred or submitted:
            empty("没有符合条件的问答", "换个关键词，或取消上方的筛选条件。")
        else:
            empty("还没有提问记录", "在论文工作台打开“问答”。保存的问答和引用会出现在这里。")
        return
    for row in rows:
        metadata = [row["file_name"], display_time(row["created_at"], minutes=True)]
        if row["feedback_id"]:
            metadata.append(REVIEW_STATUS.get(row["review_status"], "已反馈"))
        title, answer = row["question"], row["answer"]
        st.html(
            '<article class="pm-journal pm-question">'
            f"<h2>{esc(title[:180])}{'…' if len(title) > 180 else ''}</h2>"
            f'<div class="pm-meta">{esc(" · ".join(metadata))}</div>'
            f"<p>{esc(answer[:220])}{'…' if len(answer) > 220 else ''}</p></article>"
        )
        with st.container(horizontal=True, gap="small"):
            st.button(
                "查看问答",
                icon=":material/forum:",
                type="tertiary",
                key=f"read_qa_{row['qa_log_id']}",
                on_click=st.session_state.update,
                args=({"archive_open": row["qa_log_id"]},),
            )
            _star(ctx, row)
