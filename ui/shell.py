"""Account access, team selection, and scoped navigation."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import settings
from src.auth_service import authenticate_user, create_user, get_user_by_id
from src.job_service import online_job_types
from src.team_service import ensure_user_workspace, list_projects, list_user_teams
from ui.common import (
    ROLE,
    Workspace,
    brand,
    esc,
    go,
    handle_errors,
    illustration,
    named_choice,
    switch_account,
)
from ui.return_path import restore


def _folded_pages() -> str:
    """A geometric open folio drawn in the brand's two inks."""
    paths = []
    for i in range(21):
        h, y, x = i * 3.2, 35 + i * 3.3, 14 + i * 1.4
        paths.append(
            f'<path d="M{x} {y} C86 {5 + h} 132 {26 + h} 196 {104 + 2 * i} C260 {26 + h} 306 {5 + h} {392 - x} {y}"/>'
        )
    return (
        '<svg viewBox="0 0 392 172" fill="none" stroke="#348578" '
        'stroke-width="1.35" aria-hidden="true">'
        + "".join(paths)
        + '<path d="M266 47 L266 96 L280 82 L294 86 L294 34 Z" stroke="none" fill="#b46a3b"/></svg>'
    )


def logged_in_user() -> dict[str, Any] | None:
    session = st.session_state.get("account")
    if not session:
        return None
    user = get_user_by_id(session["user_id"])
    if not user or user["session_version"] != session.get("session_version"):
        switch_account("登录状态已变化，请重新登录。")
    return user


def _sign_in(user: dict[str, Any]) -> None:
    scope = ensure_user_workspace(user["user_id"])
    st.session_state.clear()
    st.session_state["account"] = user
    st.session_state["team_id"] = scope["team_id"]
    st.session_state["project_id"] = scope["project_id"]
    st.rerun()


def render_auth() -> None:
    with st.container(key="pm_auth"):
        left, right = st.columns([1.15, 1], vertical_alignment="center", gap="large")
        with left:
            st.html(f"""<div class="pm-intro">
                {brand()}
                <h1>论文阅读与研究笔记</h1>
                <p>随时查找原文、核对引用，<br>把问答、笔记和文献卡片放在一起。</p>
                {illustration(_folded_pages(), "pm-folio")}
            </div>""")
        with right, st.container(key="pm_login"):
            if settings.preview:
                st.caption("临时体验 · 请注册一个测试账户。退出启动器后，体验数据会清除。")
            if settings.allow_registration:
                login, signup = st.tabs(["登录", "注册"], key="account_mode", on_change="rerun")
                if signup.open:
                    with signup:
                        _registration()
                else:
                    with login:
                        _login()
            else:
                st.subheader("登录工作区")
                _login()
                st.caption("当前已关闭注册。需要账户请联系管理员。")


def _login() -> None:
    with st.form("login_form", border=False):
        username = st.text_input(
            "用户名", key="login_user", max_chars=32, placeholder="输入用户名", autocomplete="username"
        )
        password = st.text_input(
            "密码",
            key="login_password",
            type="password",
            autocomplete="current-password",
            placeholder="输入密码",
            max_chars=1024,
        )
        submit = st.form_submit_button("登录 PaperMate", type="primary", width="stretch")
    if submit:
        if not username.strip() or not password:
            st.error("请填写用户名和密码。")
            return
        with handle_errors("登录"):
            user = authenticate_user(username, password)
            if user:
                _sign_in(user)
            else:
                st.error("用户名或密码不正确。连续 5 次失败后，请等 1 分钟再试。")


def _registration() -> None:
    with st.form("register_form", border=False):
        name = st.text_input("用户名", placeholder="3 至 32 个字符", key="signup_user", max_chars=32)
        password = st.text_input(
            "密码",
            type="password",
            placeholder=f"至少 {settings.password_min_length} 位",
            key="signup_password",
            autocomplete="new-password",
            max_chars=1024,
        )
        confirm = st.text_input(
            "确认密码",
            type="password",
            placeholder="再次输入密码",
            autocomplete="new-password",
            max_chars=1024,
        )
        code = st.text_input("注册码", type="password") if settings.registration_code else ""
        submit = st.form_submit_button("创建账户", type="primary", width="stretch")
    if submit:
        if password != confirm:
            st.error("两次输入的密码不一致。")
            return
        with handle_errors("注册"):
            _sign_in(create_user(name, password, registration_code=code))


def _select_scope(user: dict[str, Any]) -> Workspace:
    user_id = int(user["user_id"])
    teams = {int(t["team_id"]): t for t in list_user_teams(user_id)}
    if not teams:
        ensure_user_workspace(user_id)
        teams = {int(t["team_id"]): t for t in list_user_teams(user_id)}
    selected = st.session_state.pop("pending_team", None)
    team_id = named_choice("团队", "team_id", {i: item["name"] for i, item in teams.items()}, selected)
    projects = {int(p["project_id"]): p for p in list_projects(user_id, team_id)}
    target = st.session_state.pop("pending_project", None)
    project_id = named_choice("项目", "project_id", {i: item["name"] for i, item in projects.items()}, target)
    ctx = Workspace(
        user_id,
        user["username"],
        team_id,
        teams[team_id]["name"],
        project_id,
        projects[project_id]["name"],
        teams[team_id]["role"],
        user["session_version"],
        teams[team_id]["membership_revision"],
    )
    if st.session_state.get("scope") != ctx.scope:
        for key in (
            "document",
            "feedback_scope",
            "recent_answer",
            "pm_search",
            "pdf_render",
            "pdf_find",
            "reader_html",
            "selected_cards",
            "compare_excerpts",
            "active_topic",
            "annotation_query",
            "annotation_page",
            "archive_open",
            "archive_page",
            "archive_query",
            "archive_starred",
            "archive_submitted",
            "pending_topic",
            "pending_research",
            "evidence_query",
            "evidence_page",
            "evidence_pending",
            "research_view",
            "research_query",
            "excerpt_query",
            "drafts_only",
            "annotated_only",
            "research_stage",
            "selection",
            "library_page",
            "card_page",
        ):
            st.session_state.pop(key, None)
        if target != project_id:
            st.session_state.pop("reader_origin", None)
            st.session_state.pop("active_paper_id", None)
            st.session_state.pop("source_request", None)
            st.session_state.pop("pdf_request", None)
            st.session_state.pop("show_notes", None)
            st.session_state.pop("original_reader", None)
        st.session_state["scope"] = ctx.scope
    return ctx


def render_sidebar(user: dict[str, Any]) -> tuple[Workspace, str]:
    with st.sidebar:
        st.html(brand())
        if settings.preview:
            st.caption("离线体验 · 停止后清除数据")
        with st.container(key="pm_context", gap="small"):
            ctx = _select_scope(user)
        restore(ctx)
        pages = {
            "论文工作台": "auto_stories",
            "论文库": "folder_open",
            "研究笔记": "edit_note",
            "文献卡片库": "style",
            "任务中心": "checklist",
        }
        if ctx.manager:
            pages.update({"团队管理": "group", "反馈记录": "forum"})
        pages["账户与设置"] = "settings"
        page = st.session_state.get("page", "论文工作台")
        if page not in pages:
            page = "论文工作台"
        st.session_state["page"] = page

        with st.container(key="pm_nav", gap="xsmall"):
            for name, icon in pages.items():
                if st.button(
                    name,
                    icon=f":material/{icon}:",
                    type="secondary" if name == page else "tertiary",
                    width="stretch",
                    key=f"nav_{icon}",
                ):
                    go(name)
        with st.container(key="pm_account"):
            st.html(f'<div class="pm-account"><b>{esc(ctx.username)}</b><span>{ROLE[ctx.role]}</span></div>')
            if st.button("退出登录", icon=":material/logout:", type="tertiary", width="stretch"):
                switch_account()
    return ctx, page


def worker_notice(types: set[str]) -> None:
    missing = types - online_job_types()
    if missing:
        human = {"parse": "解析", "index": "索引", "translate": "翻译", "card": "卡片", "eval": "检查"}
        names = "、".join(human[k] for k in sorted(missing))
        st.warning(f"暂未检测到配置匹配的{names}进程。请用与网页相同的配置启动后台，等待中的任务会保留。")
        st.code("python scripts/worker.py", language="bash")
