"""A private notebook editor with recoverable drafts and explicit publication."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import streamlit as st

from src.db import read_snapshot, transaction
from src.note_versions import (
    HISTORY_LIMIT,
    MAX_NOTES,
    READING_STAGES,
    DraftChanged,
    discard_draft,
    get_version,
    list_versions,
    read_state,
    save_draft,
)
from src.paper_service import paper_access_snapshot
from src.reading_service import export_notebook, reading_state, save_reading_notes
from src.reading_tags import MAX_TAG_LENGTH, MAX_TAGS, list_reading_tags, normalize_tags
from ui.common import Workspace, display_time, handle_errors, refresh

FIELDS = ("stage", "tags", "notes")


def _in_project(ctx: Workspace, pid: str) -> bool:
    current = paper_access_snapshot(pid, ctx.user_id)
    return bool(
        current and current["team_id"] == ctx.team_id and current["project_id"] in {None, ctx.project_id}
    )


def _persist(ctx: Workspace, pid: str, draft: dict[str, Any]) -> None:
    """Callbacks run before the main router. Check the session again under the write lock."""
    if st.session_state.get("scope") != ctx.scope:
        return
    draft = dict(draft)
    draft.pop("error", None)
    try:
        with transaction():
            if not ctx.authorized() or not _in_project(ctx, pid):
                return
            fields = {key: draft[key] for key in (*FIELDS, "revision")}
            try:
                draft["ticket"] = save_draft(ctx.user_id, pid, **fields, ticket=draft.get("ticket"))
            except DraftChanged:
                # The other tab already saved, edited or removed this draft.
                draft.pop("ticket", None)
                draft["ticket"] = save_draft(ctx.user_id, pid, **fields)
                draft["forked"] = True
            # Streamlit can interrupt at a session-state access when several controls
            # change quickly. Roll the write back if it could not store its ticket.
            st.session_state[f"draft_{pid}"] = draft
        return
    except ValueError as exc:
        draft["error"] = str(exc)
    except (sqlite3.Error, OSError):
        draft["error"] = "暂时无法写入草稿，请复制笔记内容或稍后重试。"
    st.session_state[f"draft_{pid}"] = draft


def _mounted_values(ctx: Workspace, pid: str, editor: str) -> dict[str, Any] | None:
    """Ignore delayed events from an editor replaced by a version or account change."""
    state = st.session_state
    if (
        state.get("scope") != ctx.scope
        or editor != f"{pid}_{state.get(f'editor_{pid}')}"
        or f"version_{pid}" not in state
        or any(f"{name}_{editor}" not in state for name in FIELDS)
    ):
        return None
    return {name: state[f"{name}_{editor}"] for name in FIELDS}


def _capture(ctx: Workspace, pid: str, editor: str, rendered: dict[str, Any]) -> None:
    values = _mounted_values(ctx, pid, editor)
    if not values or st.session_state.get(f"saved_notice_{pid}") == values:
        return
    draft = dict(st.session_state.get(f"draft_{pid}", {}))
    # A combobox can emit on_change on close even when its selection
    # never changed. Compare with what *this* editor displayed, not the
    # current database row, which a second editor may have just replaced.
    previous = draft or rendered
    if not previous.get("error") and all(previous[k] == v for k, v in values.items()):
        return
    draft.update(values)
    draft["revision"] = st.session_state[f"version_{pid}"]
    _persist(ctx, pid, draft)


def append_clip(ctx: Workspace, pid: str, label: str, excerpt: str) -> None:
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
    _persist(ctx, pid, {**draft, "notes": text})
    st.session_state["show_notes"] = pid
    st.rerun()


def _reload(pid: str, message: str) -> None:
    st.session_state["reset_notes"] = pid
    st.session_state.pop(f"draft_{pid}", None)
    refresh(message)


def _preview(value: dict[str, Any]) -> None:
    st.caption(" · ".join([READING_STAGES[value["stage"]], *value["tags"]]))
    st.code(
        value["notes"] or "（空白笔记）",
        language=None,
        wrap_lines=True,
        height="content" if len(value["notes"]) < 500 else 240,
    )


def _version_title(item: dict[str, Any]) -> str:
    title = "草稿" if item["ticket"] else f"第 {item['revision']} 版"
    when = item["updated_at"]
    date = display_time(when, minutes=True) if when else "早期版本"
    snippet = " ".join(item["preview"].split())[:24]
    return f"{title} · {date} · {snippet or READING_STAGES[item['stage']]}"


@st.dialog("草稿与历史版本")
def _versions(ctx: Workspace, pid: str) -> None:
    ctx.ensure_current()
    with handle_errors("查看版本"):
        items = list_versions(ctx.user_id, pid)
        if not items:
            st.info("还没有草稿和历史版本。")
            return
        draft = st.session_state.get(f"draft_{pid}") or {}
        active = draft.get("ticket")
        choices = {
            f"d{v['draft_id']}_{v['version']}" if v["ticket"] else f"r{v['revision']}": v for v in items
        }
        selected = st.selectbox(
            "选择版本",
            list(choices),
            format_func=lambda k: _version_title(choices[k]),
            key=f"recover_version_{pid}",
        )
        item = choices[selected]
        ticket = item["ticket"]
        value = get_version(ctx.user_id, pid, ticket=ticket, revision=None if ticket else item["revision"])
        _preview(value)
        st.caption(f"最多保留最近 {HISTORY_LIMIT} 份旧版。载入后可继续编辑，点击“保存笔记”才会更新正式版本。")
        editing = ticket and ticket == active
        if editing:
            st.info("这是当前正在编辑的草稿。")
        elif draft.get("error"):
            st.warning("当前编辑内容还没写入草稿，请先处理保存提示。")
        elif st.button(
            "载入这份草稿" if ticket else "载入为新草稿", type="primary", key=f"load_{pid}_{selected}"
        ):
            if ticket:
                st.session_state[f"draft_{pid}"] = {**value, "ticket": ticket}
            else:
                current = reading_state(ctx.user_id, pid)
                _persist(ctx, pid, {**value, "revision": current["revision"]})
            st.session_state["reset_notes"] = pid
            refresh("已载入草稿，请核对后保存。")
        if ticket and st.checkbox("我确认不再需要这份草稿", key=f"discard_ack_{pid}_{selected}"):
            if st.button("删除这份草稿", key=f"discard_{pid}_{selected}"):
                discard_draft(ctx.user_id, pid, ticket)
                if editing and not draft.get("error"):
                    _reload(pid, "草稿已删除，已载入正式笔记。")
                refresh("已删除这份草稿。")


def _rebase(ctx: Workspace, pid: str, editor: str, revision: int) -> None:
    # A click can include a last edit from a textarea that has just lost focus.
    # The displayed revision is fixed, but the editable fields must be read now.
    values = _mounted_values(ctx, pid, editor)
    if values:
        draft = st.session_state.get(f"draft_{pid}") or {}
        _persist(ctx, pid, {**draft, **values, "revision": revision})


def _compare(ctx: Workspace, pid: str, editor: str, draft: dict[str, Any], saved: dict[str, Any]) -> None:
    st.warning("另一窗口已保存了新版本。核对以下内容后，再决定要保留的修改。")
    st.caption(f"最新笔记 · 第 {saved['revision']} 版")
    _preview(saved)
    with st.container(horizontal=True, gap="xsmall"):
        if st.button("载入最新笔记", disabled=bool(draft.get("error"))):
            _reload(pid, "原草稿仍可在“草稿与历史版本”中找到。")
        st.button(
            "基于这一版继续编辑",
            help="继续使用上方编辑区的文字和标签。再次点击保存后，新内容才会写入笔记，原版本将进入历史记录。",
            on_click=_rebase,
            args=(ctx, pid, editor, saved["revision"]),
            key=f"rebase_{pid}_{saved['revision']}",
        )


def _publish(ctx: Workspace, pid: str, editor: str) -> None:
    """Handle the click before rendering. Never infer the edited revision from a newly loaded record."""
    state = st.session_state
    values = _mounted_values(ctx, pid, editor)
    if not values:
        return
    error_key = f"save_error_{pid}"
    expected = state[f"version_{pid}"]
    draft = state.get(f"draft_{pid}") or {}
    try:
        with transaction():
            if not ctx.authorized() or not _in_project(ctx, pid):
                return
            # A blur and click may be delivered in one event. Refresh the
            # expected draft with the clicked widget values before publishing.
            ticket = draft.get("ticket") if not draft.get("error") else None
            if ticket and any(values[key] != draft[key] for key in FIELDS):
                ticket = save_draft(ctx.user_id, pid, **values, revision=expected, ticket=ticket)
            revision = save_reading_notes(
                ctx.user_id,
                pid,
                **values,
                revision=expected,
                ticket=ticket,
            )
            state.pop(error_key, None)
            state.pop(f"draft_{pid}", None)
            if list(normalize_tags(values["tags"]).values()) != values["tags"]:
                state.pop(f"version_{pid}", None)
            else:
                state[f"version_{pid}"] = revision
            state[f"saved_notice_{pid}"] = values
    except (sqlite3.Error, OSError, ValueError) as exc:
        state[error_key] = str(exc) if isinstance(exc, ValueError) else "无法保存笔记。请保留草稿，稍后重试。"


@st.fragment
def render_notes(ctx: Workspace, paper: dict[str, Any]) -> None:
    ctx.ensure_current()
    pid = paper["paper_id"]
    with read_snapshot() as db:
        # A fragment rerun bypasses the workspace router. Another team member
        # may have moved or removed this paper while this editor was open.
        if not _in_project(ctx, pid):
            st.rerun()
        saved = read_state(db, ctx.user_id, pid)
        versions = list_versions(ctx.user_id, pid)
        options = list_reading_tags(ctx.user_id, ctx.team_id, ctx.project_id)
    draft = st.session_state.get(f"draft_{pid}", saved)
    conflict = draft["revision"] != saved["revision"]
    if st.session_state.get(f"version_{pid}") != draft["revision"]:
        # Deleting a widget key alone does not reset a mounted frontend textarea.
        # Give all three controls a new identity on an explicit version change.
        st.session_state[f"editor_{pid}"] = st.session_state.get(f"editor_{pid}", 0) + 1
    st.session_state[f"version_{pid}"] = draft["revision"]
    editor = f"{pid}_{st.session_state[f'editor_{pid}']}"
    other = sum(1 for v in versions if v["ticket"] and v["ticket"] != draft.get("ticket"))
    # Keep the inputs in the same position when the first draft appears.
    label = "草稿与历史版本" + (f" · {other} 份可恢复" if other else "")
    if st.button(
        label, icon=":material/history:", type="tertiary", key=f"versions_{pid}", disabled=not versions
    ):
        _versions(ctx, pid)

    st.segmented_control(
        "阅读状态",
        list(READING_STAGES),
        format_func=READING_STAGES.get,
        default=draft["stage"],
        required=True,
        key=f"stage_{editor}",
        on_change=_capture,
        args=(ctx, pid, editor, draft),
    )
    st.multiselect(
        "我的标签",
        list(dict.fromkeys([*draft["tags"], *options])),
        default=draft["tags"],
        accept_new_options=True,
        max_selections=MAX_TAGS,
        placeholder="输入标签后按回车，例如待复现",
        help=f"每篇最多 {MAX_TAGS} 个标签，每个不超过 {MAX_TAG_LENGTH} 个字符。只对你可见。",
        key=f"tags_{editor}",
        on_change=_capture,
        args=(ctx, pid, editor, draft),
    )
    st.text_area(
        "我的笔记",
        value=draft["notes"],
        key=f"notes_{editor}",
        height=250,
        max_chars=MAX_NOTES,
        placeholder="写下研究问题、方法、实验结论或待核对的页码…",
        on_change=_capture,
        args=(ctx, pid, editor, draft),
    )
    if draft.get("error"):
        st.warning("当前修改只在此页面保留。" + draft["error"])
        st.button("重试暂存", on_click=_persist, args=(ctx, pid, draft))
    elif draft.get("ticket"):
        if draft.get("forked"):
            st.caption("另一窗口已更改原草稿，这里的内容已另存一份。")
        st.caption("已暂存为个人草稿。点击保存后才会更新笔记和导出内容。")
    else:
        label = f"已保存第 {saved['revision']} 版" if saved["revision"] else "仅你可见"
        st.caption(f"{label}。离开输入框或按 Ctrl+Enter 后暂存草稿。")
    if conflict:
        _compare(ctx, pid, editor, draft, saved)
    with st.container(horizontal=True, gap="xsmall"):
        st.button(
            "保存笔记",
            type="primary",
            key=f"save_notes_{pid}",
            disabled=conflict,
            on_click=_publish,
            args=(ctx, pid, editor),
        )
        st.download_button(
            "导出 Markdown",
            ctx.download(export_notebook, ctx.user_id, pid),
            file_name=f"{Path(paper['file_name']).stem}-笔记.md",
            mime="text/markdown",
            on_click="ignore",
            help="只导出你已保存的笔记、标签、摘录和历史问答。草稿和旧版本不会写入文件。",
        )

    if issue := st.session_state.pop(f"save_error_{pid}", None):
        st.warning(issue)
    if st.session_state.pop(f"saved_notice_{pid}", False):
        st.toast("笔记已保存。")
