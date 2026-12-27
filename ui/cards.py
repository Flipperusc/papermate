"""Structured literature cards and explicit team sharing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st

from config import settings
from src import publication
from src.application.study_workflow import queue_literature_card_generation, save_literature_card_markdown
from src.card_catalog import CardCatalog
from src.card_formats import EXPORT_FORMATS, UNKNOWN_VALUE
from src.job_service import card_task_status
from src.literature_card_service import (
    CARD_FIELD_LABELS,
    build_card_markdown,
    configure_library,
    create_card_library,
    delete_literature_cards,
    get_literature_card_by_paper,
    list_card_libraries,
    update_literature_card,
)
from ui.common import (
    ACTIVE,
    Workspace,
    empty,
    esc,
    go,
    handle_errors,
    heading,
    named_choice,
    open_paper,
    refresh,
    section,
)


def _fields(record: dict[str, Any], prefix: str) -> dict[str, str]:
    fields = {}
    for name, label in CARD_FIELD_LABELS.items():
        value = record.get(name) or ""
        widget = (
            st.text_area if name in {"research_question", "method_summary", "datasets"} else st.text_input
        )
        fields[name] = widget(
            label, value="" if value == UNKNOWN_VALUE else value, key=f"{prefix}_{name}", max_chars=5000
        ).strip()
    return fields


def render_card_composer(ctx: Workspace, paper: dict[str, Any]) -> None:
    if not ctx.editable:
        st.caption("需要编辑权限才能创建卡片。可在文献卡片库查看团队共享的内容。")
        return
    pid = paper["paper_id"]
    libraries = {item["library_id"]: item for item in list_card_libraries(ctx.user_id, ctx.team_id)}
    library = named_choice("保存到", f"target_{pid}", {lid: item["name"] for lid, item in libraries.items()})
    if libraries[library]["visibility"] == "team":
        st.caption("这个卡片库对当前团队成员可见。")
    else:
        st.caption("此卡片库仅自己可见。")
    can_generate = bool(settings.deepseek_api_key and paper["parse_status"] == "succeeded")
    if can_generate:
        current = card_task_status(ctx.user_id, ctx.team_id, pid, library)
        busy = current in ACTIVE
        if st.button(
            "正在生成卡片" if busy else "根据原文生成卡片",
            disabled=busy,
            width="stretch",
            icon=":material/auto_awesome:",
        ):
            with handle_errors("生成卡片"):
                jid = queue_literature_card_generation(pid, user_id=ctx.user_id, library_id=library)
                refresh(f"卡片任务 #{jid} 已入队。")
        if current == "failed":
            st.error("生成失败，可前往任务中心重试。")
    manual = st.expander("手工创建卡片", expanded=not can_generate, icon=":material/edit_note:")
    with manual, st.form(f"new_card_{pid}", border=False):
        fields = _fields({"title": Path(paper["file_name"]).stem}, f"new_card_{pid}")
        st.caption("保存后可在卡片库补充 DOI、出处与页码。")
        if st.form_submit_button("保存卡片", width="stretch", type="primary"):
            if not fields["title"]:
                st.error("请填写论文标题。")
            else:
                with handle_errors("保存卡片"):
                    save_literature_card_markdown(
                        pid, build_card_markdown(fields), user_id=ctx.user_id, library_id=library
                    )
                    refresh("文献卡片已保存。")
    card = get_literature_card_by_paper(pid, user_id=ctx.user_id, team_id=ctx.team_id)
    if card:
        section("最近保存")
        st.text(card["title"])
        if st.button("查看文献卡片", icon=":material/arrow_outward:"):
            st.session_state["pending_card"] = card["card_id"]
            go("文献卡片库")


def _library_tools(ctx: Workspace, libraries: dict[int, dict[str, Any]]) -> None:
    with st.expander("管理我的卡片库", icon=":material/folder_open:"):
        with st.form("create_library", border=False):
            name = st.text_input("新卡片库名称", max_chars=40)
            if st.form_submit_button("创建卡片库"):
                with handle_errors("创建卡片库"):
                    create_card_library(ctx.user_id, name, ctx.team_id)
                    refresh("已创建个人卡片库。")
        if not libraries:
            return
        selected = st.selectbox(
            "要管理的卡片库", list(libraries), format_func=lambda lid: libraries[lid]["name"]
        )
        library = libraries[selected]
        expected = (library["name"], library["visibility"])
        with st.form(f"rename_{selected}_{hash(expected)}", border=False):
            name = st.text_input("名称", value=library["name"], max_chars=40)
            share = st.checkbox("允许当前团队成员查看整个卡片库", value=library["visibility"] == "team")
            st.caption("共享包含这个库在各项目中的现有和后续卡片。只有你能编辑或删除。")
            if st.form_submit_button("保存卡片库设置"):
                with handle_errors("更新卡片库"):
                    configure_library(ctx.user_id, ctx.team_id, selected, name, share, expected=expected)
                    refresh("卡片库设置已保存。")


@st.dialog("删除文献卡片")
def _confirm_delete(ctx: Workspace, cards: list[dict[str, Any]]) -> None:
    ctx.ensure_current()
    st.write(f"将删除 {len(cards)} 张卡片，原论文和笔记会保留。此操作无法撤销。")
    for card in cards[:5]:
        st.text(card["title"])
    if st.button("确认删除", type="primary"):
        with handle_errors("删除卡片"):
            count = delete_literature_cards(
                [c["card_id"] for c in cards],
                user_id=ctx.user_id,
                team_id=ctx.team_id,
                revisions={c["card_id"]: c["revision"] for c in cards},
            )
            refresh(f"已删除 {count} 张卡片。")


@st.dialog("编辑文献卡片", width="large")
def _edit_card(ctx: Workspace, card: dict[str, Any]) -> None:
    ctx.ensure_current()
    cid = card["card_id"]
    prefix = f"edit_card_{cid}_{card['revision']}"
    with st.form(prefix, border=False):
        section("出版信息", "选填。请对照论文填写，系统只检查 DOI 格式。")
        kind, venue = st.columns([1, 2])
        types = list(publication.TYPES)
        reference = {
            "publication_type": kind.selectbox(
                "出版类型",
                types,
                index=types.index(card["publication_type"]),
                format_func=publication.TYPES.get,
            ),
            "venue": venue.text_input(
                "期刊或会议论文集", value=card["venue"], max_chars=publication.LIMITS["venue"]
            ),
        }
        for col, key in zip(st.columns([1, 1, 2]), ("volume", "issue", "pages"), strict=True):
            reference[key] = col.text_input(
                publication.LABELS[key], value=card[key], max_chars=publication.LIMITS[key]
            )
        reference["doi"] = st.text_input(
            "DOI",
            value=card["doi"],
            max_chars=publication.LIMITS["doi"],
            placeholder="粘贴 DOI 编号或 doi.org 链接",
        )
        section("论文与研究要点")
        fields = _fields(card, prefix)
        if st.form_submit_button("保存修改", type="primary"):
            if not fields["title"]:
                st.error("请填写论文标题。")
            else:
                with handle_errors("编辑卡片"):
                    update_literature_card(
                        cid,
                        fields,
                        user_id=ctx.user_id,
                        team_id=ctx.team_id,
                        revision=card["revision"],
                        reference=reference,
                    )
                    refresh("卡片修改已保存。")


def _card_details(ctx: Workspace, card: dict[str, Any], catalog: CardCatalog) -> None:
    cid = card["card_id"]
    section(card["title"], "团队共享" if card.get("library_visibility") == "team" else "仅自己可见")
    st.html(f'<div class="pm-meta">{esc(card.get("library_name"))} · {esc(card.get("file_name"))}</div>')
    # Put reference metadata on a few lines. An incomplete card should not
    # show the same unknown-value placeholder for every research field.
    shown = {k: v for k in CARD_FIELD_LABELS if (v := card[k]) and v != UNKNOWN_VALUE}
    info = publication.displayed(card)
    byline = " · ".join(shown[k] for k in ("authors", "year") if k in shown)
    citation = " · ".join(
        prefix + info[k]
        for k, prefix in (
            ("publication_type", ""),
            ("venue", ""),
            ("volume", "卷 "),
            ("issue", "期 "),
            ("pages", "页码或编号 "),
        )
        if k in info
    )
    summary = [("作者与年份", byline), ("出处", citation), ("DOI", info.get("doi"))]
    analysis = [k for k in CARD_FIELD_LABELS if k not in {"authors", "year", "title"}]
    summary.extend((CARD_FIELD_LABELS[k], shown[k]) for k in analysis if k in shown)
    missing = [CARD_FIELD_LABELS[k] for k in CARD_FIELD_LABELS if k != "title" and k not in shown]
    if missing:
        summary.append(("待核对", "、".join(missing)))
    detail = "".join(f"<dt>{label}</dt><dd>{esc(value)}</dd>" for label, value in summary if value)
    st.html(f'<dl class="pm-card-detail">{detail}</dl>')
    with st.container(horizontal=True):
        if st.button("打开原论文", icon=":material/open_in_new:"):
            open_paper(ctx, card["paper_id"])
        st.download_button(
            "下载卡片",
            ctx.download(catalog.export, cid),
            file_name=f"文献卡片-{cid}.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
        )
    if ctx.editable and ctx.user_id == card["user_id"]:
        if st.button("编辑卡片", icon=":material/edit:", key=f"edit_card_{cid}"):
            _edit_card(ctx, card)
        if st.button("删除这张卡片", type="tertiary", icon=":material/delete_outline:"):
            _confirm_delete(ctx, [card])


def render_cards(ctx: Workspace) -> None:
    heading("文献卡片库", "整理当前项目的研究问题、方法与数据集。可查看自己的卡片和团队共享卡片。")
    libraries = (
        {item["library_id"]: item for item in list_card_libraries(ctx.user_id, ctx.team_id)}
        if ctx.editable
        else {}
    )
    if ctx.editable:
        _library_tools(ctx, libraries)
    catalog = CardCatalog(ctx.user_id, ctx.team_id, ctx.project_id)
    options = catalog.options()
    if not options:
        empty("当前项目暂无卡片", "打开一篇已解析的论文，在“卡片”中填写研究要点，或使用已配置的模型生成。")
        if st.button("选择论文", icon=":material/folder_open:"):
            go("论文库")
        return
    pending = st.session_state.pop("pending_card", None)
    if pending or st.session_state.get("cards_scope") != ctx.scope:
        for key in ("cards_search", "cards_lib", "cards_field", "cards_year", "cards_sort", "card_selected"):
            st.session_state.pop(key, None)
        st.session_state["cards_scope"] = ctx.scope
    left, right = st.columns([2, 1])
    query = left.text_input(
        "搜索卡片",
        key="cards_search",
        icon=":material/search:",
        max_chars=150,
        placeholder="标题、作者、研究要点、期刊或 DOI",
    ).strip()
    names = {
        c["library_id"]: c["name"] + ("（共享）" if c["user_id"] != ctx.user_id else "")
        for c in options["libraries"]
    }
    with right:
        library = named_choice("卡片库", "cards_lib", {0: "所有卡片库", **names})
    with st.expander("筛选与排序", icon=":material/tune:"):
        a, b, c = st.columns(3)
        field = a.selectbox(
            "领域", ["", *options["fields"]], format_func=lambda f: f or "全部领域", key="cards_field"
        )
        year = b.selectbox(
            "年份", ["", *options["years"]], format_func=lambda y: y or "全部年份", key="cards_year"
        )
        orders = {"recent": "最近更新", "title": "标题", "year": "年份"}
        order = c.selectbox("排序", list(orders), format_func=orders.get, key="cards_sort")
    catalog = replace(catalog, library_id=library or None, search=query, field=field, year=year, order=order)
    if st.session_state.get("card_filters") != catalog:
        st.session_state["card_filters"] = catalog
        st.session_state["card_page"] = 0
    size = 20
    rows, total, page = catalog.page(st.session_state.get("card_page", 0), size, focus=pending)
    st.session_state["card_page"] = page
    if not rows:
        empty("没有匹配的卡片", "请更换关键词或调整筛选条件。")
        return
    by_id = {row["card_id"]: row for row in rows}

    def label(cid: int) -> str:
        return f"{by_id[cid]['title'][:100]} · #{cid}"

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        section(f"{total} 张卡片")
        cid = named_choice("查看卡片", "card_selected", {cid: label(cid) for cid in by_id}, pending)
        if total > size:
            with st.container(horizontal=True, vertical_alignment="center"):
                if st.button("上一页", disabled=page == 0):
                    st.session_state["card_page"] = page - 1
                    st.rerun()
                st.caption(f"第 {page + 1} / {(total + size - 1) // size} 页")
                if st.button("下一页", disabled=(page + 1) * size >= total):
                    st.session_state["card_page"] = page + 1
                    st.rerun()
        kind = st.selectbox(
            "导出格式",
            list(EXPORT_FORMATS),
            key="export_format",
            help="Markdown 和扩展 CSV 包含出版信息。普通 CSV 保留原七列。BibTeX 和 RIS 只导出已填写的题录信息。",
        )
        extension, mime = EXPORT_FORMATS[kind]
        st.download_button(
            f"导出筛选结果 · {kind}",
            ctx.download(catalog.export, None, kind),
            file_name=f"文献卡片合集.{extension}",
            mime=mime,
            on_click="ignore",
        )
        own = [row["card_id"] for row in rows if row["user_id"] == ctx.user_id]
        if own and ctx.editable:
            with st.expander("批量删除"):
                selected = st.multiselect(
                    "选择本页自己的卡片", own, format_func=label, placeholder="按标题选择"
                )
                if st.button("删除所选卡片", disabled=not selected):
                    _confirm_delete(ctx, [by_id[k] for k in selected])
    with right:
        detail = catalog.details(cid)
        if detail:
            _card_details(ctx, detail[0], catalog)
        else:
            st.info("卡片已移除或共享范围已变化，请刷新列表。")
