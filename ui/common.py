"""Small presentation primitives shared by the Streamlit pages."""

from __future__ import annotations

import base64
import html
import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import streamlit as st

from config import settings
from src.auth_service import get_user_by_id
from src.errors import AppError
from src.logger import get_logger
from src.paper_service import get_accessible_paper, paper_to_processed_pdf
from src.reading_service import record_open
from src.team_service import can_manage_team, can_write, current_membership
from ui.return_path import remember

logger = get_logger(__name__)

REVIEW_STATUS = {"open": "待处理", "reviewing": "处理中", "resolved": "已解决"}

STATUS = {
    "queued": ("等待中", "waiting"),
    "running": ("处理中", "working"),
    "succeeded": ("已完成", "success"),
    "failed": ("失败", "error"),
    "canceled": ("已取消", "muted"),
    "partial": ("单路可检索", "success"),
    "not_started": ("未开始", "muted"),
    "unknown": ("未构建", "muted"),
}
ROLE = {"owner": "所有者", "admin": "管理员", "editor": "编辑者", "viewer": "只读成员"}
JOB = {"parse": "解析", "index": "索引", "translate": "翻译", "card": "文献卡片", "eval": "项目检查"}
ACTIVE = {"queued", "running"}
STYLE_PATH = Path(__file__).with_name("styles.css")
LOGO = """<svg viewBox="0 0 40 40" width="36" height="36" fill="none" aria-hidden="true">
<rect width="40" height="40" rx="11" fill="#116b5d"/>
<path d="M9 10.5C13 10.5 16.7 11.2 20 14V31C16.7 28.4 13 27.5 9 27.5Z" fill="#fafff8"/>
<path d="M22 14Q26.3 10.5 32 10.5V27.5Q26.5 27.5 22 31Z" fill="#b5e6d1"/>
<path d="M13 8Q17 8.5 20 11" stroke="#fafff8" stroke-width="1.6" stroke-linecap="round"/></svg>"""


@dataclass(frozen=True)
class Workspace:
    user_id: int
    username: str
    team_id: int
    team_name: str
    project_id: int
    project_name: str
    role: str
    session_version: int
    membership_revision: int = 0

    def ensure_current(self) -> None:
        """Dialogs and fragments can rerun without going through the main router."""
        account = st.session_state.get("account") or {}
        if account.get("user_id") != self.user_id or self.scope != st.session_state.get("scope"):
            st.rerun()
        user = get_user_by_id(self.user_id)
        if not user or self.session_version != user["session_version"]:
            switch_account("登录状态已变化，请重新登录。")
        if current_membership(self.user_id, self.team_id) != (self.role, self.membership_revision):
            refresh("团队权限已更新。")

    def authorized(self) -> bool:
        """Also usable in write transactions and deferred callbacks without a Streamlit context."""
        user = get_user_by_id(self.user_id)
        return bool(
            user
            and user["session_version"] == self.session_version
            and current_membership(self.user_id, self.team_id) == (self.role, self.membership_revision)
        )

    def download(
        self, action: Callable[..., str | bytes], *args: Any, **kwargs: Any
    ) -> Callable[[], str | bytes]:
        """Recheck the account and team in the deferred thread before reading the resource."""
        account = st.session_state["account"]

        def authorize() -> None:
            if account.get("signed_out") or not self.authorized():
                raise PermissionError("登录状态或团队权限已变化，请刷新后重试。")

        def read() -> str | bytes:
            authorize()
            data = action(*args, **kwargs)
            authorize()
            return data

        return read

    @property
    def editable(self) -> bool:
        return can_write(self.role)

    @property
    def manager(self) -> bool:
        return can_manage_team(self.role)

    @property
    def scope(self) -> str:
        return f"{self.user_id}_{self.team_id}_{self.project_id}_{self.membership_revision}"


def named_choice(
    label: str, key: str, names: dict[int, str], target: int | None = None, *, collapsed: bool = False
) -> int:
    # Streamlit sends labels back to the server. Resolve duplicate names and
    # resync the selected label when an item changes name in any session.
    if len(set(names.values())) < len(names):
        names = {i: f"{name}（#{i}）" for i, name in names.items()}
    state = st.session_state
    selected = target if target in names else state.get(key)
    previous = f"_{key}_labels"
    if selected not in names:
        state[key] = next(iter(names))
    elif target in names or names != state.get(previous):
        state[key] = selected
    state[previous] = names
    return st.selectbox(
        label,
        list(names),
        format_func=names.__getitem__,
        key=key,
        label_visibility="collapsed" if collapsed else "visible",
    )


def display_time(value: Any, *, date_only: bool = False, minutes: bool = False) -> str:
    """Render SQLite UTC timestamps in the viewer's zone, including historical DST."""
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        return "时间未记录"
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    name = st.context.timezone
    try:
        zone = ZoneInfo(name) if isinstance(name, str) and 0 < len(name) < 128 else UTC
        local = stamp.astimezone(zone)
    except (KeyError, ValueError, OSError, OverflowError):
        try:
            local = stamp.astimezone(UTC)
        except OverflowError:
            return "时间未记录"
    if date_only:
        return local.date().isoformat()
    # Numeric offsets stay unambiguous across the two occurrences of a repeated hour.
    offset = local.strftime("%z")
    suffix = "" if offset == "+0000" else f"{offset[:3]}:{offset[3:5]}"
    return local.strftime("%Y-%m-%d %H:%M" if minutes else "%Y-%m-%d %H:%M:%S") + f" UTC{suffix}"


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def illustration(svg: str, css_class: str) -> str:
    """Render only static, application-owned SVGs as decorative images."""
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    data = base64.b64encode(svg.encode()).decode("ascii")
    return f'<img alt="" class="{css_class}" src="data:image/svg+xml;base64,{data}">'


def brand() -> str:
    return f'<div class="pm-brand">{illustration(LOGO, "pm-book")}<span>{esc(settings.app_name)}</span></div>'


def heading(title: str, subtitle: str = "") -> None:
    copy = f"<p>{esc(subtitle)}</p>" if subtitle else ""
    st.html(f'<header class="pm-heading"><h1>{esc(title)}</h1>{copy}</header>')


def section(title: str, sub: str = "") -> None:
    st.html(f'<div class="pm-section"><h2>{esc(title)}</h2><span>{esc(sub)}</span></div>')


def status(value: str, label: str = "") -> str:
    text, kind = STATUS.get(value, ("暂无状态", "muted"))
    return f'<span class="pm-status pm-{kind}">{esc(label)}{esc(text)}</span>'


def empty(title: str, detail: str) -> None:
    st.html(f'<div class="pm-empty"><strong>{esc(title)}</strong><p>{esc(detail)}</p></div>')


def inform(message: str) -> None:
    st.session_state["notice"] = message


def go(page: str, message: str = "") -> None:
    if message:
        inform(message)
    st.session_state["page"] = page
    st.rerun()


def refresh(message: str) -> None:
    inform(message)
    st.rerun()


def open_paper(
    ctx: Workspace,
    paper_id: str,
    message: str = "",
    *,
    source_id: str | None = None,
    pdf_page: int | None = None,
    notes: bool = False,
) -> None:
    paper = get_accessible_paper(paper_id, ctx.user_id)
    if not paper or paper["team_id"] != ctx.team_id:
        raise PermissionError("论文已移除或当前团队无法访问。")
    if paper.get("project_id") and paper["project_id"] != ctx.project_id:
        st.session_state["pending_project"] = paper["project_id"]
    record_open(ctx.user_id, paper_id)
    remember(ctx, paper_id)
    st.session_state["active_paper_id"] = paper_id
    for key in ("source_request", "pdf_request", "show_notes", "original_reader"):
        st.session_state.pop(key, None)
    if source_id:
        st.session_state["source_request"] = (paper_id, source_id)
    elif pdf_page:
        st.session_state.pop(f"pdf_recovery_page_{paper_id}", None)
        st.session_state["pdf_request"] = (paper_id, pdf_page)
    elif notes:
        st.session_state["show_notes"] = paper_id
        st.session_state[f"layout_{paper_id}"] = "研究工具"
    go("论文工作台", message)


def paged_records(
    key: str, filters: tuple[Any, ...], read: Callable[[int, int], list[dict[str, Any]]], *, size: int = 20
) -> list[dict[str, Any]]:
    """Read one extra row to offer the next page without counting a large result set."""
    previous, page = st.session_state.get(key, (None, 0))
    if previous != filters:
        page = 0
    rows = read(size + 1, size * page)
    if page and not rows:
        page = 0
        rows = read(size + 1, 0)
    st.session_state[key] = (filters, page)
    if page or len(rows) > size:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            if st.button("上一页", key=f"prev_{key}", disabled=not page):
                st.session_state[key] = (filters, page - 1)
                st.rerun()
            st.caption(f"第 {page + 1} 页")
            if st.button("下一页", key=f"next_{key}", disabled=len(rows) <= size):
                st.session_state[key] = (filters, page + 1)
                st.rerun()
    return rows[:size]


def content_key(paper: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        paper.get(key)
        for key in ("paper_id", "parse_status", "markdown_path", "content_list_path", "total_chars")
    )


def paper_content(paper: dict[str, Any]) -> dict[str, Any]:
    """Load large files once per open document, after a fresh access check by the caller."""
    key = content_key(paper)
    cached = st.session_state.get("document")
    if not cached or cached["key"] != key:
        loaded = paper_to_processed_pdf(paper)
        cached = {
            "key": key,
            "chunks": loaded["chunks"],
            "source": loaded["parsed_pdf"]["markdown"],
            "images": loaded["parsed_pdf"]["images"],
        }
        st.session_state["document"] = cached
    return cached


@contextmanager
def handle_errors(action: str) -> Iterator[None]:
    """Expose safe user-facing errors and keep provider details in redacted logs."""
    try:
        yield
    except AppError as exc:
        message = f"{action}失败。{exc.user_message}"
    except sqlite3.IntegrityError:
        message = f"{action}失败。请检查名称是否重复，或刷新后重试。"
    except (ValueError, sqlite3.Error, OSError) as exc:
        if isinstance(exc, PermissionError) and exc.errno is None:
            message = str(exc)
        elif isinstance(exc, ValueError) and not isinstance(exc, UnicodeError):
            message = str(exc)
        else:
            logger.exception("Storage operation failed during %s", action)
            message = f"{action}失败。请检查文件和数据库是否可用，再重试。"
    else:
        return
    # Validation errors may contain a filename or a user-supplied label.
    st.html(f'<p class="pm-error" role="alert">{esc(message)}</p>')


def switch_account(message: str = "") -> None:
    if st.session_state.get("account"):
        st.session_state["account"]["signed_out"] = True
    st.session_state.clear()
    if message:
        inform(message)
    st.rerun()
