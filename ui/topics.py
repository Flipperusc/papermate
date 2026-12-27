"""Edit personal cross-paper reviews and open each citation in the reader."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import settings
from src.evaluation import citation_report
from src.research_notebook import MAX_SELECTION, list_excerpts
from src.research_topics import MAX_NOTES, MAX_QUESTION, MAX_SOURCES, MAX_TITLE, TopicShelf
from src.topic_comparison import compare_topic, comparison_blocker
from ui.common import Workspace, empty, esc, handle_errors, named_choice, open_paper, refresh, section
from ui.document import render_markdown
from ui.evidence import page_label


def _shelf(ctx: Workspace) -> TopicShelf:
    return TopicShelf(ctx.user_id, ctx.team_id, ctx.project_id)


def _show(tid: int, message: str) -> None:
    st.session_state.update(pending_research="研究专题", pending_topic=tid)
    refresh(message)


@st.dialog("新建研究专题")
def new_topic(ctx: Workspace, selected: list[int] | None = None) -> None:
    ctx.ensure_current()
    if selected:
        st.caption(f"按对照顺序引用 {len(selected)} 条个人摘录。专题只对你可见。")
    with st.form("create_topic", border=False):
        title = st.text_input("专题名称", max_chars=MAX_TITLE, placeholder="例如，检索质量与读者核查成本")
        question = st.text_area(
            "研究问题", max_chars=MAX_QUESTION, placeholder="希望对照哪些实验条件、指标或局限？"
        )
        if st.form_submit_button("创建专题", type="primary", width="stretch"):
            with handle_errors("创建专题"):
                tid = _shelf(ctx).create(title, question, selected)
                if selected:
                    st.session_state["compare_excerpts"] = []
                _show(tid, "专题已保存，可继续添加原文或编辑笔记。")


@st.dialog("编辑专题", width="large")
def _edit(ctx: Workspace, item: dict[str, Any]) -> None:
    ctx.ensure_current()
    tid = item["topic_id"]
    with st.form(f"edit_topic_{tid}_{item['revision']}", border=False):
        title = st.text_input("专题名称", value=item["title"], max_chars=MAX_TITLE)
        question = st.text_area("研究问题", value=item["question"], max_chars=MAX_QUESTION, height=88)
        if item["sources"]:
            options = "、".join(f"[片段{row['citation_id']}]" for row in item["sources"] if row["excerpt_id"])
            st.caption(
                f"可以在笔记中引用 {options}。删除某条依据后，其余编号保持不变。"
                if options
                else "原文暂不可用。"
            )
        notes = st.text_area(
            "专题笔记",
            value=item["notes"],
            height=250,
            max_chars=MAX_NOTES,
            placeholder="写下你的判断，注明依据并记录尚未解决的问题。",
        )
        st.caption("请保存后再关闭。修改研究问题会让已有的模型对照失效。")
        if st.form_submit_button("保存专题", type="primary"):
            with handle_errors("保存专题"):
                _shelf(ctx).edit(tid, title=title, question=question, notes=notes, revision=item["revision"])
                _show(tid, "已保存专题。")


def _labels(rows: list[dict[str, Any]]) -> dict[int, str]:
    return {r["topic_id"]: f"{r['title']} · #{r['topic_id']}" for r in rows}


def save_comparison(ctx: Workspace, selected: list[int]) -> None:
    if st.button("保存为专题", icon=":material/topic:"):
        new_topic(ctx, selected)
    shelf = _shelf(ctx)
    available = shelf.topics()
    if available:
        with st.popover("加入已有专题", icon=":material/playlist_add:"):
            tid = named_choice("目标专题", "append_topic", _labels(available))
            item = next(r for r in available if r["topic_id"] == tid)
            st.caption("按当前顺序追加。原有编号不变，重复摘录不会再次添加。")
            if st.button("确认加入专题", type="primary", key=f"add_to_topic_{tid}_{item['revision']}"):
                with handle_errors("添加依据"):
                    shelf.add(tid, selected, revision=item["revision"])
                    st.session_state["compare_excerpts"] = []
                    _show(tid, "选中摘录已加入专题。")


@st.dialog("添加原文依据", width="large")
def _add(ctx: Workspace, item: dict[str, Any]) -> None:
    ctx.ensure_current()
    existing = {s["excerpt_id"] for s in item["sources"]}
    remaining = min(MAX_SELECTION, MAX_SOURCES - len(item["sources"]))
    search = st.text_input(
        "查找我的摘录", max_chars=200, icon=":material/search:", placeholder="文件名、原句、章节或批注"
    )
    offset = st.session_state.get("topic_pick_offset", (None, 0))
    key = (item["topic_id"], search)
    start = offset[1] if offset[0] == key else 0
    rows = list_excerpts(ctx.user_id, ctx.team_id, ctx.project_id, query=search, limit=31, offset=start)
    available = {r["excerpt_id"]: r for r in rows[:30] if r["excerpt_id"] not in existing}
    st.caption("从本项目的私人摘录中选择。也可以先去「论文库 → 跨篇检索」查找新的依据。")
    if available:
        labels = {
            i: f"{r['file_name']} · {page_label(r['page_num'])} · {r['quote'][:65]} · #{i}"
            for i, r in available.items()
        }
        selected = st.multiselect(
            "选择原文",
            list(available),
            format_func=labels.get,
            placeholder=f"最多选择 {remaining} 条",
            max_selections=remaining,
        )
        for eid in selected:
            st.html(f'<div class="pm-quote-preview">{esc(available[eid]["quote"])}</div>')
        if st.button("加入专题", disabled=not selected, type="primary"):
            with handle_errors("添加依据"):
                _shelf(ctx).add(item["topic_id"], selected, revision=item["revision"])
                refresh("已加入原文依据。")
    else:
        st.caption("本页没有可加入的摘录。")
    if start or len(rows) > 30:
        with st.container(horizontal=True):
            for label, delta, disabled in (("上一页", -30, start == 0), ("下一页", 30, len(rows) <= 30)):
                st.button(
                    label,
                    disabled=disabled,
                    on_click=st.session_state.update,
                    args=({"topic_pick_offset": (key, start + delta)},),
                )


@st.dialog("删除研究专题")
def _delete(ctx: Workspace, item: dict[str, Any]) -> None:
    ctx.ensure_current()
    st.text(item["title"])
    st.warning("将永久删除这个专题的笔记和模型对照。论文、原文摘录及批注仍会保留。")
    if st.button("确认删除专题", type="primary"):
        with handle_errors("删除专题"):
            _shelf(ctx).delete(item["topic_id"], revision=item["revision"])
            refresh("已删除专题。")


def _downloads(ctx: Workspace, item: dict[str, Any], *, evidence_only: bool) -> None:
    tid, revision = item["topic_id"], item["revision"]
    shelf = _shelf(ctx)
    name = "原文依据" if evidence_only else f"研究专题-{tid}"
    for public_label, private_label, fmt, mime in (
        ("原文依据 HTML", "离线阅读与打印", "html", "text/html"),
        ("原文依据 Markdown", "Markdown 文件", "md", "text/markdown"),
        ("原文依据 CSV", "含批注的证据表 CSV", "csv", "text/csv"),
    ):
        st.download_button(
            public_label if evidence_only else private_label,
            ctx.download(shelf.export, tid, fmt, revision=revision, evidence_only=evidence_only),
            file_name=f"{name}.{fmt}",
            key=f"topic_export_{tid}_{revision}_{fmt}_{evidence_only}",
            mime=mime,
            on_click="ignore",
            width="stretch",
            disabled=not item["sources"] and (evidence_only or fmt == "csv"),
        )


def _actions(ctx: Workspace, item: dict[str, Any]) -> None:
    tid = item["topic_id"]
    revision = item["revision"]
    shelf = _shelf(ctx)
    with st.container(horizontal=True, gap="xsmall"):
        if st.button("编辑专题", icon=":material/edit_note:", type="primary"):
            _edit(ctx, item)
        if st.button(
            "添加依据", icon=":material/playlist_add:", disabled=len(item["sources"]) >= MAX_SOURCES
        ):
            _add(ctx, item)
        with st.popover("导出专题", icon=":material/download:"):
            evidence, complete = st.tabs(["仅原文依据", "完整专题"])
            with evidence:
                st.caption(
                    "用论文编号替换文件名，去掉专题名称、问题、个人笔记、批注和模型对照。原句与章节仍可能透露出处。"
                )
                _downloads(ctx, item, evidence_only=True)
            with complete:
                st.caption(
                    "HTML 和 Markdown 包含笔记、批注及有效的模型对照。CSV 只含原文依据、文件名和批注。分享前请检查。"
                )
                _downloads(ctx, item, evidence_only=False)
        with st.popover("更多操作", icon=":material/more_horiz:"):
            if item["synthesis"] or item["outdated"]:
                if st.checkbox("清除已生成的模型对照", key=f"discard_comparison_{tid}"):
                    if st.button("确认清除对照"):
                        with handle_errors("清除模型对照"):
                            shelf.discard_comparison(tid, revision=revision)
                            refresh("已清除模型对照。")
            if st.button("删除专题", icon=":material/delete_outline:"):
                _delete(ctx, item)


def _analysis(ctx: Workspace, item: dict[str, Any]) -> None:
    if item["notes"]:
        st.html(f'<div class="pm-topic-notes">{esc(item["notes"])}</div>')
        available = [s for s in item["sources"] if s["excerpt_id"]]
        unknown = citation_report(item["notes"], available)["unknown"]
        if unknown:
            st.warning("笔记中的这些片段暂不可用，请核对编号。" + "、".join(map(str, unknown)))
    if item["outdated"]:
        st.caption("研究问题或依据已有变化。旧模型对照已隐藏，导出也会跳过它。")
    if item["synthesis"]:
        section("模型对照", "编号已匹配，请对照原文核实结论")
        st.html(f'<div class="pm-answer">{render_markdown(item["synthesis"])}</div>')
    if not ctx.editable or not settings.deepseek_api_key:
        return
    with st.expander(
        "重新生成跨篇对照" if item["synthesis"] else "生成跨篇对照", icon=":material/compare_arrows:"
    ):
        if reason := comparison_blocker(item):
            st.caption(reason)
            return
        st.caption(
            "会将研究问题、下方引用原文、页码和匿名编号发送给当前语言模型。文件名、私人批注和专题笔记不会随请求发送。"
        )
        if item["synthesis"]:
            st.caption("核对通过的新结果会替换上一次模型对照，个人笔记保持不变。")
        if st.button(
            "发送所选原文并生成",
            key=f"synthesize_{item['topic_id']}_{item['revision']}_{item['evidence_key']}",
            type="primary",
        ):
            with handle_errors("生成跨篇对照"), st.spinner("正在对照原文并核对引用编号…"):
                compare_topic(
                    _shelf(ctx),
                    item["topic_id"],
                    revision=item["revision"],
                    evidence_key=item["evidence_key"],
                    session_version=ctx.session_version,
                )
                ctx.ensure_current()
                refresh("已完成跨篇对照，请核对原文。")


def _sources(ctx: Workspace, item: dict[str, Any]) -> None:
    rows = item["sources"]
    if not rows:
        empty("还没有引用原文", "点击「添加依据」从已有摘录中选择，或去论文库跨篇检索。")
        return
    section("原文依据", f"{len(rows)} / {MAX_SOURCES} 条")
    for row in rows:
        n = row["citation_id"]
        eid = row["excerpt_id"]
        key = f"topic_{item['topic_id']}_{n}"
        if eid:
            info = page_label(row["page_num"]) + " · " + (row["section_title"] or "正文")
            if not row["current"]:
                info += " · 历史摘录"
            comment = f'<p class="pm-annotation">{esc(row["annotation"])}</p>' if row["annotation"] else ""
            st.html(
                f'<article class="pm-journal pm-source-entry"><h2><span>[片段{n}]</span>{esc(row["file_name"])}</h2>'
                f'<div class="pm-meta">{esc(info)}</div><blockquote tabindex="0">{esc(row["quote"])}</blockquote>{comment}</article>'
            )
        else:
            st.caption(f"[片段{n}] 原文暂不可用。摘录可能已删除，或论文已移出当前项目。")
        with st.container(horizontal=True, gap="xsmall"):
            if row["current"] and st.button(
                "回到原文", key=f"origin_{key}", type="tertiary", icon=":material/my_location:"
            ):
                open_paper(ctx, row["paper_id"], source_id=row["chunk_id"])
            if (
                eid
                and row["page_num"]
                and st.button("查看 PDF", key=f"pdf_{key}", type="tertiary", icon=":material/picture_as_pdf:")
            ):
                open_paper(ctx, row["paper_id"], pdf_page=row["page_num"])
            with st.popover("移出专题", key=f"remove_{key}"):
                st.caption(f"片段 {n} 仍会保留在原文摘录中。请同步核对个人笔记的引用。")
                if st.button("确认移出", key=f"confirm_remove_{key}_{item['revision']}"):
                    with handle_errors("移出专题"):
                        _shelf(ctx).remove(item["topic_id"], n, revision=item["revision"])
                        refresh("已移出专题，其余引用编号不变。")


def render_topics(ctx: Workspace) -> None:
    shelf = _shelf(ctx)
    rows = shelf.topics()
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        if rows:
            tid = named_choice(
                "选择研究专题", "active_topic", _labels(rows), st.session_state.pop("pending_topic", None)
            )
        if st.button("新建专题", icon=":material/add:"):
            new_topic(ctx)
    if not rows:
        empty(
            "把多篇论文放到同一个问题下",
            "新建专题，选择自己的原文摘录。可以写下判断，核对每条依据，最后导出便于打印的专题。",
        )
        return
    item = shelf.get(tid)
    question = esc(item["question"] or "编辑专题，写下想要核对的研究问题。")
    st.html(f'<header class="pm-topic"><h2>{esc(item["title"])}</h2><p>{question}</p></header>')
    _actions(ctx, item)
    _analysis(ctx, item)
    _sources(ctx, item)
